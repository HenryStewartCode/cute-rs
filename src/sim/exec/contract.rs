// SPDX-License-Identifier: MIT OR Apache-2.0

//! The simulator's FMA contraction mode ([`SimOptions::fp_contract`](crate::sim::SimOptions)):
//! which floating-point additions and subtractions the toolchain fuses with a multiplication
//! into one `fma.rn`, so that the simulator can compute them as the device does.
//!
//! cute-rs emits every Float16, BFloat16, Float32 and Float64 `+`, `-` and `*` that is not in
//! an exact scope with `fastmath<contract>` (`CompileOptions::fp_contract`, on by default).
//! LLVM's NVPTX backend then fuses in its SelectionDAG combiner, one basic block at a time
//! (`DAGCombiner::visitFADDForFMACombine` and `visitFSUBForFMACombine`; NVPTX asks for
//! aggressive fusion, so a multiplication with several uses is fused into each of them and
//! also kept), and the PTX it emits already holds the `fma.rn` instructions. The rule, with
//! both the multiplication and the addition contractable and in the same block:
//!
//! * `(x * y) + z` and `z + (x * y)` become `fma(x, y, z)`; when both operands are
//!   multiplications, the one with fewer uses is fused, the first on a tie;
//! * `(x * y) - z` becomes `fma(x, y, -z)` and `z - (x * y)` becomes `fma(-x, y, z)`; when both
//!   are multiplications, the first is fused unless it has more uses than the second.
//!
//! LLVM's reassociating forms (an FMA chain folded into another) need `reassoc`, which cute-rs
//! never sets, and its fusion through a widening conversion is not enabled for NVPTX.
//!
//! Before that, LLVM's instruction simplification removes an addition of zero that changes
//! nothing, which changes what the next addition sees: `x + -0.0` and `-0.0 + x` are `x`, and
//! so are `x + 0.0` and `0.0 + x` when `x` cannot be -0, which LLVM knows of a square `x * x`.
//! A reduction `0 + x0*x0 + x1*x1 + ...` is therefore `fma(x0, x0, x1*x1) + ...`. The mode
//! applies that rule to a multiplication's sum with a constant zero.
//! (`x * 1.0`, `x * 2.0` and the like, which LLVM also rewrites, give the same value fused or
//! not, since the product is exact.)
//!
//! The rule was read off LLVM 21's PTX for small kernels (`tests/fp_contract.rs` checks the
//! number of `fma.rn` when `mlir-opt` is found) and for the sum of squares of `cta_norm` and
//! `rmsnorm_cluster`. Neg (`-x`) is emitted as inline PTX, which LLVM does not see through, so
//! it is never part of a fusion. With contraction off, LLVM emits `mul.rn` and `add.rn`, which
//! `ptxas` may not fuse either.
//!
//! What this module cannot see, and the mode does not imitate: LLVM's block structure after
//! its IR optimisations (here a block is one region of the kernel IR, so a loop that LLVM
//! unrolls completely, an `if` it flattens or a multiplication it hoists out of a loop can
//! change what is in one block), its other rewrites, use counts that change while the
//! combiner runs, and `ptxas`, which the PTX ISA allows to fuse the `mul.f32` and `add.f32`
//! (without `.rn`) that LLVM leaves, such as a multiplication in one block and an addition in
//! another (whether it does could not be observed without the machine code).

use std::collections::HashMap;

use crate::ir::{BinaryOp, DType, KernelIr, Op, Region, ValueId};

/// A fused addition: its result is `fma(neg_xy ? -x : x, y, neg_z ? -z : z)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fused {
    pub(super) x: ValueId,
    pub(super) y: ValueId,
    pub(super) z: ValueId,
    pub(super) neg_xy: bool,
    pub(super) neg_z: bool,
}

/// The additions and subtractions of `ir` that LLVM's NVPTX backend fuses, by result.
pub(super) fn fused_adds(ir: &KernelIr) -> HashMap<ValueId, Fused> {
    // Where each contractable multiplication is defined (by region), its operands, and how
    // many times each value is used.
    let mut muls: HashMap<ValueId, (usize, ValueId, ValueId)> = HashMap::new();
    let mut uses: HashMap<ValueId, usize> = HashMap::new();
    // Float constants that are zero: whether negative.
    let mut zeros: HashMap<ValueId, bool> = HashMap::new();
    let mut regions: Vec<&Region> = vec![&ir.body];
    let mut i = 0;
    while i < regions.len() {
        let r = regions[i];
        for inst in &r.insts {
            for v in inst.op.operands() {
                *uses.entry(v).or_insert(0) += 1;
            }
            if let Op::Binary { result, op: BinaryOp::Mul, lhs, rhs } = inst.op
                && contractable(ir, result)
            {
                muls.insert(result, (i, lhs, rhs));
            }
            if let Op::Const { result, value } = &inst.op
                && contractable(ir, *result)
            {
                let (bits, w) = (value.bits(), ir.dtype(*result).bits());
                if bits & !(1u64 << (w - 1)) == 0 {
                    zeros.insert(*result, bits != 0);
                }
            }
            regions.extend(inst.op.regions());
        }
        for &v in &r.yields {
            *uses.entry(v).or_insert(0) += 1;
        }
        i += 1;
    }
    // A multiplication's sum with zero that LLVM removes: it stands for the multiplication.
    for r in &regions {
        for inst in &r.insts {
            let Op::Binary { result, op, lhs, rhs } = inst.op else { continue };
            let (m, z) = match op {
                BinaryOp::Add if zeros.contains_key(&lhs) => (rhs, lhs),
                BinaryOp::Add | BinaryOp::Sub if zeros.contains_key(&rhs) => (lhs, rhs),
                _ => continue,
            };
            let Some(&mul) = muls.get(&m) else { continue };
            // x + -0.0, x - 0.0: always x; x + 0.0, x - -0.0: x when x cannot be -0 (a square).
            let neg_zero = zeros[&z] == (op == BinaryOp::Add);
            if contractable(ir, result) && ir.dtype(result) == ir.dtype(m) && (neg_zero || mul.1 == mul.2) {
                muls.insert(result, mul);
                let n = uses.get(&result).copied().unwrap_or(0) + uses.get(&m).copied().unwrap_or(1) - 1;
                uses.insert(result, n);
            }
        }
    }
    let mut out = HashMap::new();
    for (i, r) in regions.iter().enumerate() {
        for inst in &r.insts {
            let Op::Binary { result, op, lhs, rhs } = inst.op else { continue };
            // An addition of zero that LLVM removes is not fused (its value is the product's
            // either way).
            if !matches!(op, BinaryOp::Add | BinaryOp::Sub) || !contractable(ir, result) || muls.contains_key(&result) {
                continue;
            }
            // A multiplication of the same block (and type) as the addition.
            let mul = |v: ValueId| muls.get(&v).filter(|m| m.0 == i && ir.dtype(v) == ir.dtype(result)).copied();
            let n = |v: ValueId| uses.get(&v).copied().unwrap_or(0);
            let fused = match (op, mul(lhs), mul(rhs)) {
                // The one with fewer uses, the first on a tie.
                (BinaryOp::Add, Some(_), Some((_, x, y))) if n(lhs) > n(rhs) => {
                    Fused { x, y, z: lhs, neg_xy: false, neg_z: false }
                }
                (BinaryOp::Add, Some((_, x, y)), _) => Fused { x, y, z: rhs, neg_xy: false, neg_z: false },
                (BinaryOp::Add, None, Some((_, x, y))) => Fused { x, y, z: lhs, neg_xy: false, neg_z: false },
                // `x - y*z` first when the first has more uses, else `x*y - z`.
                (BinaryOp::Sub, Some(_), Some((_, x, y))) if n(lhs) > n(rhs) => {
                    Fused { x, y, z: lhs, neg_xy: true, neg_z: false }
                }
                (BinaryOp::Sub, Some((_, x, y)), _) => Fused { x, y, z: rhs, neg_xy: false, neg_z: true },
                (BinaryOp::Sub, None, Some((_, x, y))) => Fused { x, y, z: lhs, neg_xy: true, neg_z: false },
                _ => continue,
            };
            out.insert(result, fused);
        }
    }
    out
}

/// Whether `v`, the result of a `+`, `-` or `*`, is emitted contractable: a Float16,
/// BFloat16, Float32 or Float64 operation outside an exact scope.
fn contractable(ir: &KernelIr, v: ValueId) -> bool {
    matches!(ir.dtype(v), DType::F16 | DType::BF16 | DType::F32 | DType::F64) && !ir.exact_float.contains(&v)
}

/// `fma(x, y, z)` of type `ty` with one rounding (to nearest even), and the PTX ISA's NaN.
pub(super) fn fma(ty: DType, x: u64, y: u64, z: u64) -> u64 {
    let r = match ty {
        DType::F64 => f64::from_bits(x).mul_add(f64::from_bits(y), f64::from_bits(z)).to_bits(),
        DType::F16 | DType::BF16 => super::super::float::fma_rn(ty, x, y, z),
        _ => super::from_f32(ty, super::to_f32(ty, x).mul_add(super::to_f32(ty, y), super::to_f32(ty, z))),
    };
    super::ptx_nan(ty, &[x, y, z], r)
}

/// `bits` of type `ty` negated (a sign flip, as LLVM's `fneg`).
pub(super) fn neg(ty: DType, bits: u64) -> u64 {
    bits ^ (1u64 << (ty.bits() - 1))
}
