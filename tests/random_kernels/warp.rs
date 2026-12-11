// SPDX-License-Identifier: MIT OR Apache-2.0

//! Warp-wide instructions, executed by every lane of each warp together (the kernels that
//! hold them have no divergent control flow): shuffles of every kind with random offsets
//! and segment masks, votes, `match.sync`, `redux.sync`, the lane registers; and the
//! tensor-core instructions sm_89 has, `mma.sync` (FP16, BF16, TF32, FP64, both FP8
//! formats, dense and sparse) and `ldmatrix`. For sm_90 also `elect.sync`, `activemask` and
//! `stmatrix`.

use cute_rs::ir::*;

use super::prog::Tol;
use super::scalar::Gen;
use super::values;

fn v(x: ValueId) -> String {
    format!("%{}", x.0)
}

fn args(xs: &[ValueId]) -> String {
    xs.iter().map(|&x| v(x)).collect::<Vec<_>>().join(", ")
}

/// The dense and sparse `mma.sync` kinds an sm_89 GPU runs.
pub const MMA_KINDS: [PreHopperMmaKind; 23] = [
    PreHopperMmaKind::M16N8K16F32F16,
    PreHopperMmaKind::M16N8K8F32F16,
    PreHopperMmaKind::M16N8K16F16F16,
    PreHopperMmaKind::M16N8K8F16F16,
    PreHopperMmaKind::M16N8K16F32BF16,
    PreHopperMmaKind::M16N8K8F32BF16,
    PreHopperMmaKind::M16N8K4Tf32,
    PreHopperMmaKind::M16N8K8Tf32,
    PreHopperMmaKind::M8N8K4F64,
    PreHopperMmaKind::M16N8K32F32E4M3,
    PreHopperMmaKind::M16N8K32F16E4M3,
    PreHopperMmaKind::M16N8K16F32E4M3,
    PreHopperMmaKind::M16N8K16F16E4M3,
    PreHopperMmaKind::M16N8K32F32E5M2,
    PreHopperMmaKind::M16N8K32F16E5M2,
    PreHopperMmaKind::M16N8K16F32E5M2,
    PreHopperMmaKind::M16N8K16F16E5M2,
    PreHopperMmaKind::SpM16N8K16F32F16,
    PreHopperMmaKind::SpM16N8K16F16F16,
    PreHopperMmaKind::SpM16N8K16F32BF16,
    PreHopperMmaKind::SpM16N8K32F32F16,
    PreHopperMmaKind::SpM16N8K32F16F16,
    PreHopperMmaKind::SpM16N8K32F32BF16,
];

/// The encoding of the small integer `k` (`|k| <= 7`) in a float type.
fn small_int(ty: DType, k: i32) -> u128 {
    let x = k as f32;
    match ty {
        DType::F32 => x.to_bits() as u128,
        DType::F64 => (k as f64).to_bits() as u128,
        DType::F16 => cute_rs::F16::from_f32(x).0 as u128,
        DType::BF16 => (x.to_bits() >> 16) as u128,
        DType::F8E4M3FN | DType::F8E5M2 => {
            if k == 0 {
                return 0;
            }
            let (bias, man) = if ty == DType::F8E4M3FN { (7, 3) } else { (15, 2) };
            let a = k.unsigned_abs();
            let e = 31 - a.leading_zeros();
            let frac = (a - (1 << e)) << man >> e;
            let bits = ((e + bias) << man) | frac;
            (bits | if k < 0 { 0x80 } else { 0 }) as u128
        }
        _ => unreachable!("not an mma operand type"),
    }
}

impl Gen<'_> {
    /// A full lane mask.
    fn full_mask(&mut self) -> ValueId {
        let m = self.p.konst(Literal::U32(u32::MAX));
        self.p.line(format!("{} u32 = const 0xffffffff", v(m)));
        m
    }

    pub fn warp_ops(&mut self, n: usize) {
        let mask = self.full_mask();
        for _ in 0..n {
            match self.rng.below(if self.sm90 { 8 } else { 6 }) {
                6 => {
                    let r = self.p.value(DType::Bool);
                    self.p.push(Op::ElectOne { result: r, mask });
                    let label = format!("{} bool = elect.sync", v(r));
                    self.emit(r, label, "ElectOne".into(), vec![], Tol::Exact);
                }
                7 => {
                    let r = self.p.value(DType::U32);
                    self.p.push(Op::ActiveMask { result: r });
                    let label = format!("{} u32 = activemask", v(r));
                    self.emit(r, label, "ActiveMask".into(), vec![], Tol::Exact);
                }
                0 | 1 => self.shuffle(mask),
                2 => {
                    let kind = self.rng.pick(&[VoteKind::All, VoteKind::Any, VoteKind::Uni, VoteKind::Ballot]);
                    let pred = self.pick(DType::Bool);
                    let rt = if kind == VoteKind::Ballot { DType::U32 } else { DType::Bool };
                    let r = self.p.value(rt);
                    self.p.push(Op::Vote { result: r, kind, pred, mask });
                    let label = format!("{} {} = vote.sync.{kind:?} {}", v(r), rt.name(), v(pred));
                    self.emit(r, label, format!("Vote {kind:?}"), vec![], Tol::Exact);
                }
                3 => {
                    let ty = self.rng.pick(&[DType::I32, DType::U32, DType::I64, DType::U64]);
                    let x = self.pick(ty);
                    // Few distinct values, so that lanes match.
                    let few = self.p.konst(Literal::from_i128(ty, self.rng.pick(&[1, 3, 0x11, -1])));
                    let y = self.p.raw_binary(BinaryOp::And, x, few);
                    let kind = self.rng.pick(&[MatchKind::Any, MatchKind::All]);
                    let r = self.p.value(DType::U32);
                    self.p.push(Op::Match { result: r, kind, value: y, mask });
                    let label = format!("{} u32 = match.{kind:?}.sync {} & {}", v(r), v(x), v(few));
                    self.emit(r, label, format!("Match {kind:?} {}", ty.name()), vec![], Tol::Exact);
                }
                4 => {
                    let kind = self.rng.pick(&[
                        ReduxKind::Add,
                        ReduxKind::And,
                        ReduxKind::Or,
                        ReduxKind::Xor,
                        ReduxKind::Max,
                        ReduxKind::Min,
                        ReduxKind::Umax,
                        ReduxKind::Umin,
                    ]);
                    let ty = self.rng.pick(&[DType::I32, DType::U32]);
                    let x = self.pick(ty);
                    let r = self.p.value(ty);
                    self.p.push(Op::Redux { result: r, kind, value: x, mask, abs: false, nan: false });
                    let label =
                        format!("{} {} = {} {}", v(r), ty.name(), redux_inst_name(kind, false, false, ty), v(x));
                    self.emit(r, label, format!("Redux {}", kind.name()), vec![], Tol::Exact);
                }
                _ => {
                    let reg = self.rng.pick(&[
                        SpecialReg::LaneId,
                        SpecialReg::LaneMask(LaneMask::Eq),
                        SpecialReg::LaneMask(LaneMask::Le),
                        SpecialReg::LaneMask(LaneMask::Lt),
                        SpecialReg::LaneMask(LaneMask::Ge),
                        SpecialReg::LaneMask(LaneMask::Gt),
                        SpecialReg::WarpSize,
                    ]);
                    let r = self.p.special(reg);
                    let label = format!("{} {} = {reg:?}", v(r), reg.dtype().name());
                    self.emit(r, label, format!("Special {reg:?}"), vec![], Tol::Exact);
                }
            }
        }
    }

    fn shuffle(&mut self, mask: ValueId) {
        let kind = self.rng.pick(&[ShuffleKind::Idx, ShuffleKind::Up, ShuffleKind::Down, ShuffleKind::Bfly]);
        let ty = self.rng.pick(&[DType::I32, DType::U32, DType::F32]);
        let value = self.pick(ty);
        let offset = if self.rng.chance(50) {
            let o = self.rng.below(40) as i32;
            let c = self.p.i32c(o);
            self.p.line(format!("{} i32 = const {o}", v(c)));
            c
        } else {
            self.pick(DType::I32)
        };
        let seg = self.rng.pick(&[0u32, 0x10, 0x18, 0x1c, 0x1e, 0x1f]);
        let cval = match self.rng.below(3) {
            0 => 0,
            1 => 0x1f,
            _ => self.rng.below(32) as u32,
        };
        let clamp_bits = (seg << 8 | cval) as i32;
        let clamp = self.p.i32c(clamp_bits);
        let r = self.p.value(ty);
        self.p.push(Op::Shuffle { result: r, kind, value, offset, mask, clamp });
        let label = format!(
            "{} {} = shfl.sync.{kind:?} {}, offset {}, c 0x{clamp_bits:04x}",
            v(r),
            ty.name(),
            v(value),
            v(offset)
        );
        self.emit(r, label, format!("Shuffle {kind:?}"), vec![value, offset], Tol::Exact);
    }

    /// One `mma.sync` per warp on fragments loaded from the inputs: small integers (exact
    /// whatever the tensor core's internal rounding) or edge and random values.
    pub fn mma(&mut self) {
        let kind = self.rng.pick(&MMA_KINDS);
        let exact = self.rng.chance(50);
        let (na, nb, nc) = kind.fragment_sizes();
        let (ta, tb, tc) = kind.dtypes();
        let threads = self.p.threads;
        let fragment = |g: &mut Self, ty: DType, n: usize, what: &str| -> Vec<ValueId> {
            let mut data = Vec::with_capacity(threads * n * ty.bytes());
            for _ in 0..threads * n {
                let bits = if exact {
                    let k = g.rng.below(7) as i32 - 3;
                    small_int(ty, k)
                } else {
                    values::input_bits(ty, g.rng)
                };
                data.extend_from_slice(&bits.to_le_bytes()[..ty.bytes()]);
            }
            let (buffer, base, arg) = g.p.input(ty, n, data);
            let x = g.p.load(buffer, base, 0, 1, arg, n);
            let mut xs = x;
            for k in 1..n {
                xs.extend(g.p.load(buffer, base, k, 1, arg, n));
            }
            g.p.line(format!("({what} fragment)"));
            xs
        };
        let a = fragment(self, ta, na, "A");
        let b = fragment(self, tb, nb, "B");
        let c = fragment(self, tc, nc, "C");
        let e = kind.is_sparse().then(|| {
            // Valid ordered metadata: each nibble two distinct increasing indices.
            const PAIRS: [u32; 6] = [0b0100, 0b1000, 0b1100, 0b1001, 0b1101, 0b1110];
            let mut data = Vec::new();
            for _ in 0..threads {
                let word = (0..8).fold(0u32, |w, k| w | self.rng.pick(&PAIRS) << (4 * k));
                data.extend_from_slice(&word.to_le_bytes());
            }
            let (buffer, base, arg) = self.p.input(DType::U32, 1, data);
            self.p.load(buffer, base, 0, 1, arg, 1)[0]
        });
        let d: Vec<ValueId> = (0..nc).map(|_| self.p.value(tc)).collect();
        self.p.push(Op::Mma { kind, d: d.clone(), a: a.clone(), b: b.clone(), c: c.clone(), e });
        self.p.line(format!(
            "{} = mma {kind:?} a({}) b({}) c({}){}",
            args(&d),
            args(&a),
            args(&b),
            args(&c),
            e.map(|e| format!(" e({})", v(e))).unwrap_or_default()
        ));
        let tol = if exact { Tol::Exact } else { Tol::TensorCore };
        let inputs = if exact { "small integers" } else { "edge values" };
        for (i, &x) in d.iter().enumerate() {
            let label = format!("{} {} = D[{i}] of mma {kind:?}", v(x), tc.name());
            self.p.store(super::prog::Slot {
                value: x,
                label,
                class: format!("Mma {kind:?} on {inputs}"),
                operands: Vec::new(),
                tol,
            });
        }
    }

    /// One FP8 `mma.sync` per warp on operands chosen to show how the tensor core lines up
    /// and cuts its terms: each element of A and B is zero or, with a chance the kernel draws,
    /// a finite value anywhere in its format's range, so that a dot product holds zero, one,
    /// two (often of opposite sign) or a few products at all exponents; C is zero, a finite
    /// value of the products' scale, or one of the accumulator's edge values.
    pub fn mma_fp8_targeted(&mut self) {
        let kind = self.rng.pick(&MMA_KINDS[9..17]);
        let (na, nb, nc) = kind.fragment_sizes();
        let (ta, tb, tc) = kind.dtypes();
        let threads = self.p.threads;
        let density = self.rng.pick(&[4u64, 8, 15, 30, 100]);
        // 0: C zero; 1: finite C near the products' scale; 2: the accumulator's edge values.
        let c_mode = self.rng.below(3);
        let fp8 = |g: &mut Self, ty: DType| -> u128 {
            let x = g.rng.next() as u128 & 0xff;
            // Finite: E4M3's NaN is S.1111.111; E5M2's infinities and NaNs have exponent 31.
            match ty {
                DType::F8E4M3FN if x & 0x7f == 0x7f => x & 0xfe,
                DType::F8E5M2 if x & 0x7c == 0x7c => x & 0x83,
                _ => x,
            }
        };
        let fragment = |g: &mut Self, ty: DType, n: usize, what: &str, c: bool| -> Vec<ValueId> {
            let mut data = Vec::with_capacity(threads * n * ty.bytes());
            for _ in 0..threads * n {
                let bits = match (c, c_mode) {
                    (false, _) if g.rng.chance(density) => fp8(g, ty),
                    (false, _) | (true, 0) => 0,
                    (true, 1) => {
                        // A product's exponent is from -18 (E4M3) or -32 (E5M2) up to 31.
                        let e = g.rng.range(0, 64) as i32 - 32;
                        let sign = (g.rng.next() & 1) as u32;
                        let mant = (g.rng.next() & 0x7f_ffff) as u32;
                        let f = f32::from_bits(sign << 31 | ((127 + e) as u32) << 23 | mant);
                        if ty == DType::F16 { cute_rs::F16::from_f32(f).0 as u128 } else { f.to_bits() as u128 }
                    }
                    (true, _) => values::input_bits(ty, g.rng),
                };
                data.extend_from_slice(&bits.to_le_bytes()[..ty.bytes()]);
            }
            let (buffer, base, arg) = g.p.input(ty, n, data);
            let mut xs = g.p.load(buffer, base, 0, 1, arg, n);
            for k in 1..n {
                xs.extend(g.p.load(buffer, base, k, 1, arg, n));
            }
            g.p.line(format!("({what} fragment)"));
            xs
        };
        let a = fragment(self, ta, na, "A", false);
        let b = fragment(self, tb, nb, "B", false);
        let c = fragment(self, tc, nc, "C", true);
        let d: Vec<ValueId> = (0..nc).map(|_| self.p.value(tc)).collect();
        self.p.push(Op::Mma { kind, d: d.clone(), a: a.clone(), b: b.clone(), c: c.clone(), e: None });
        self.p.line(format!("{} = mma {kind:?} a({}) b({}) c({})", args(&d), args(&a), args(&b), args(&c)));
        for (i, &x) in d.iter().enumerate() {
            let label = format!("{} {} = D[{i}] of mma {kind:?}", v(x), tc.name());
            self.p.store(super::prog::Slot {
                value: x,
                label,
                class: format!("Mma {kind:?} on sparse FP8 values"),
                operands: Vec::new(),
                tol: Tol::TensorCore,
            });
        }
    }

    /// `ldmatrix` of 8x8 16-bit matrices from shared memory the block filled, with every lane
    /// giving the address of a random row.
    pub fn ldmatrix(&mut self) {
        let ty = self.rng.pick(&[DType::I16, DType::U16, DType::F16, DType::BF16]);
        let block = self.p.block_threads();
        // Each thread stores one 16-byte row: as many rows as threads.
        let smem = self.p.shared(ty, block * 8, 16);
        let data = values::input_bytes(ty, self.p.threads * 8, self.rng);
        let (input, base, arg) = self.p.input(ty, 8, data);
        let row = self.p.load(input, base, 0, 8, arg, 8);
        let eight = self.p.i32c(8);
        let mine = self.p.raw_binary(BinaryOp::Mul, self.p.tid, eight);
        self.p.store_at(smem, mine, row);
        self.p.push(Op::Barrier);
        self.p.line("smem row t = in row t; bar.sync".into());
        let num = self.rng.pick(&[1u32, 2, 4]);
        let trans = self.rng.chance(50);
        // The row each lane points at: (tid * a + b) mod block, a odd.
        let (ka, kb) = (2 * self.rng.below(16) as i32 + 1, self.rng.below(block) as i32);
        let ca = self.p.i32c(ka);
        let cb = self.p.i32c(kb);
        let cm = self.p.i32c(block as i32);
        let t1 = self.p.raw_binary(BinaryOp::Mul, self.p.tid, ca);
        let t2 = self.p.raw_binary(BinaryOp::Add, t1, cb);
        let src = self.p.raw_binary(BinaryOp::Rem, t2, cm);
        let index = self.p.raw_binary(BinaryOp::Mul, src, eight);
        let rt = ty;
        let results: Vec<ValueId> = (0..2 * num).map(|_| self.p.value(rt)).collect();
        self.p.push(Op::LdMatrix {
            results: results.clone(),
            buffer: smem,
            index,
            num,
            trans,
            form: LdMatrixForm::M8n8B16,
        });
        let name = LdMatrixForm::M8n8B16.ptx(num, trans);
        self.p.line(format!("{} = {name} row (t*{ka}+{kb}) mod {block}", args(&results)));
        for (i, &x) in results.iter().enumerate() {
            let label = format!("{} {} = register {i} of {name}", v(x), rt.name());
            self.emit(x, label, format!("LdMatrix x{num}{}", if trans { " trans" } else { "" }), vec![], Tol::Exact);
        }
    }

    /// `stmatrix` of 8x8 16-bit matrices into shared memory the block filled first, with
    /// the lanes of each warp giving the addresses of distinct rows of the warp's own 32
    /// rows, then a barrier and a read of another thread's row.
    pub fn stmatrix(&mut self) {
        let ty = self.rng.pick(&[DType::I16, DType::U16, DType::F16, DType::BF16]);
        let block = self.p.block_threads();
        let smem = self.p.shared(ty, block * 8, 16);
        let data = values::input_bytes(ty, self.p.threads * 8, self.rng);
        let (input, base, arg) = self.p.input(ty, 8, data);
        let row = self.p.load(input, base, 0, 8, arg, 8);
        let eight = self.p.i32c(8);
        let mine = self.p.raw_binary(BinaryOp::Mul, self.p.tid, eight);
        self.p.store_at(smem, mine, row);
        self.p.push(Op::Barrier);
        self.p.line("smem row t = in row t; bar.sync".into());
        let num = self.rng.pick(&[1u32, 2, 4]);
        let trans = self.rng.chance(50);
        let rty = self.rng.pick(&[DType::I32, DType::U32]);
        let values: Vec<ValueId> = (0..num).map(|_| self.pick(rty)).collect();
        // The row each lane points at: warp base + (lane * a + b) mod 32, a odd.
        let (ka, kb) = (2 * self.rng.below(16) as i32 + 1, self.rng.below(32) as i32);
        let c31 = self.p.i32c(31);
        let lane = self.p.raw_binary(BinaryOp::And, self.p.tid, c31);
        let warp_base = self.p.raw_binary(BinaryOp::Sub, self.p.tid, lane);
        let ca = self.p.i32c(ka);
        let cb = self.p.i32c(kb);
        let t1 = self.p.raw_binary(BinaryOp::Mul, lane, ca);
        let t2 = self.p.raw_binary(BinaryOp::Add, t1, cb);
        let t3 = self.p.raw_binary(BinaryOp::And, t2, c31);
        let dst = self.p.raw_binary(BinaryOp::Add, warp_base, t3);
        let index = self.p.raw_binary(BinaryOp::Mul, dst, eight);
        self.p.push(Op::StMatrix {
            values: values.clone(),
            buffer: smem,
            index,
            num,
            trans,
            form: StMatrixForm::M8n8B16,
        });
        self.p.push(Op::Barrier);
        let t = if trans { ".trans" } else { "" };
        self.p.line(format!(
            "stmatrix.sync.aligned.m8n8.x{num}{t}.shared.b16 row warp + (lane*{ka}+{kb}) mod 32, {}; bar.sync",
            args(&values)
        ));
        self.read_row(smem, 8, &format!("StMatrix x{num}{}", if trans { " trans" } else { "" }));
    }
}
