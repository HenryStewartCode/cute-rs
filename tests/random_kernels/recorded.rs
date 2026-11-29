// SPDX-License-Identifier: MIT OR Apache-2.0

//! Kernels the random runs found the simulator wrong on, reduced to one instruction, with
//! what an RTX 2000 Ada (SM89) gave for them written down.

use cute::ir::*;
use cute::prelude::*;

use super::prog::{Prog, Slot, Tol};

/// The D fragments of every lane after one `mma.sync` of `kind` on fragments given per lane
/// and value, in the simulator.
pub fn mma_d(
    kind: MmaKind,
    a: &dyn Fn(usize, usize) -> u128,
    b: &dyn Fn(usize, usize) -> u128,
    c: &dyn Fn(usize, usize) -> u128,
    e: Option<u32>,
) -> Vec<Vec<u128>> {
    let (na, nb, nc) = kind.fragment_sizes();
    let (ta, tb, tc) = kind.dtypes();
    let mut p = Prog::new("recorded_mma", 1, 32);
    let frag = |p: &mut Prog, ty: DType, n: usize, f: &dyn Fn(usize, usize) -> u128| {
        let mut data = Vec::new();
        for lane in 0..32 {
            for i in 0..n {
                data.extend_from_slice(&f(lane, i).to_le_bytes()[..ty.bytes()]);
            }
        }
        let (buf, base, arg) = p.input(ty, n, data);
        (0..n).map(|i| p.load(buf, base, i, 1, arg, n)[0]).collect::<Vec<_>>()
    };
    let av = frag(&mut p, ta, na, a);
    let bv = frag(&mut p, tb, nb, b);
    let cv = frag(&mut p, tc, nc, c);
    let ev = e.map(|m| {
        let (buf, base, arg) = p.input(DType::U32, 1, (0..32).flat_map(|_| m.to_le_bytes()).collect());
        p.load(buf, base, 0, 1, arg, 1)[0]
    });
    let d: Vec<ValueId> = (0..nc).map(|_| p.value(tc)).collect();
    p.push(Op::Mma { kind, d: d.clone(), a: av, b: bv, c: cv, e: ev });
    for &x in &d {
        p.store(Slot { value: x, label: String::new(), class: String::new(), operands: vec![], tol: Tol::Exact });
    }
    let cfg = p.cfg();
    let (ir, mut f) = p.finish();
    let arg = f.outs[0].arg;
    Kernel::from_ir(ir).unwrap().simulate(cfg, &mut f.args).unwrap();
    let KernelArg::Bytes { data, .. } = &f.args[arg] else { unreachable!() };
    let words: Vec<u128> = data
        .chunks(tc.bytes())
        .map(|ch| {
            let mut b = [0u8; 16];
            b[..ch.len()].copy_from_slice(ch);
            u128::from_le_bytes(b)
        })
        .collect();
    words.chunks(nc).map(|c| c.to_vec()).collect()
}

/// `mma.sync` gives the canonical NaN whatever NaNs its operands hold, a product past Float32's
/// range is no infinity by itself, and a sparse A's pruned elements do not take part (a pruned
/// zero times an infinity of B is no NaN).
pub fn check_mma() {
    let one16 = 0x3c00u128;
    // A NaN with a payload in lane 0's a0 (row 0, column 0) and in lane 5's c1, all else 1.
    let d = mma_d(
        MmaKind::M16N8K16F32F16,
        &|lane, i| if lane == 0 && i == 0 { 0x7d01 } else { one16 },
        &|_, _| one16,
        &|lane, i| if lane == 5 && i == 1 { 0xffc0_0001 } else { 0 },
        None,
    );
    for (lane, d) in d.iter().enumerate() {
        let nan_row = lane < 4;
        let want = [
            if nan_row { 0x7fff_ffff } else { 0x4180_0000 },
            if nan_row || lane == 5 { 0x7fff_ffff } else { 0x4180_0000 },
            0x4180_0000,
            0x4180_0000,
        ];
        assert_eq!(d, &want, "m16n8k16 f32.f16 lane {lane}");
    }
    let d = mma_d(
        MmaKind::M16N8K16F16F16,
        &|lane, i| if lane == 0 && i == 0 { 0xfd01 } else { one16 },
        &|_, _| one16,
        &|_, _| 0,
        None,
    );
    for (lane, d) in d.iter().enumerate() {
        let n = if lane < 4 { 0x7fff } else { 0x4c00 };
        assert_eq!(d, &[n, n, 0x4c00, 0x4c00], "m16n8k16 f16.f16 lane {lane}");
    }
    let d = mma_d(
        MmaKind::M16N8K8Tf32,
        &|lane, i| if lane == 0 && i == 0 { 0x7fa0_0001 } else { 0x3f80_0000 },
        &|_, _| 0x3f80_0000,
        &|_, _| 0,
        None,
    );
    for (lane, d) in d.iter().enumerate() {
        let n = if lane < 4 { 0x7fff_ffff } else { 0x4100_0000 };
        assert_eq!(d, &[n, n, 0x4100_0000, 0x4100_0000], "m16n8k8 tf32 lane {lane}");
    }
    // Products past Float32's range: max * 2 + max * -2 in row 0 (lane 0's a0 and a2 hold A[0][0]
    // and A[0][4]; B is 2 in row 0 and -2 in row 4). The sum overflows to +inf, not NaN.
    let d = mma_d(
        MmaKind::M16N8K8Tf32,
        &|lane, i| if lane == 0 && (i == 0 || i == 2) { 0x7f7f_e000 } else { 0 },
        &|lane, i| match (lane % 4, i) {
            (0, 0) => 0x4000_0000,
            (0, _) => 0xc000_0000,
            _ => 0,
        },
        &|_, _| 0,
        None,
    );
    for (lane, d) in d.iter().enumerate() {
        let n = if lane < 4 { 0x7f80_0000 } else { 0 };
        assert_eq!(d, &[n, n, 0, 0], "m16n8k8 tf32 overflow lane {lane}");
    }
    // Sparse: the metadata keeps positions 0 and 1 of every chunk of four, and B is +inf in
    // the rows of the pruned positions.
    let d = mma_d(
        MmaKind::SpM16N8K16F32F16,
        &|_, _| one16,
        &|lane, i| {
            let k = 2 * (lane % 4) + (i & 1) + 8 * (i >> 1);
            if k % 4 >= 2 { 0x7c00 } else { one16 }
        },
        &|_, _| 0,
        Some(0x4444_4444),
    );
    for (lane, d) in d.iter().enumerate() {
        assert_eq!(d, &[0x4100_0000; 4], "sparse m16n8k16 lane {lane}");
    }
}

/// An `if` whose lanes diverge, yielding 128-bit values: every lane gets the whole value of its
/// branch (the lanes of the `then` branch kept the high word of an older value).
pub fn check_if_128() {
    use cute::ir::{BinaryOp, CmpPred, Literal, Region};
    for ty in [DType::I128, DType::U128] {
        let mut p = Prog::new("recorded_if_128", 1, 32);
        let one = p.i32c(1);
        let odd = p.raw_binary(BinaryOp::And, p.tid, one);
        let zero = p.i32c(0);
        let even = p.raw_cmp(CmpPred::Eq, odd, zero);
        p.open();
        let m22 = p.i32c(-22);
        let a = p.raw_cast(m22, ty);
        let then_region = p.close(vec![a]);
        p.open();
        let b = p.konst(Literal::from_bits128(ty, (u64::MAX as u128) << 64 | 4));
        let else_region: Region = p.close(vec![b]);
        let r = p.value(ty);
        p.push(Op::If { cond: even, then_region, else_region, results: vec![r] });
        p.store(Slot { value: r, label: String::new(), class: String::new(), operands: vec![], tol: Tol::Exact });
        let cfg = p.cfg();
        let (ir, mut f) = p.finish();
        let arg = f.outs[0].arg;
        Kernel::from_ir(ir).unwrap().simulate(cfg, &mut f.args).unwrap();
        let KernelArg::Bytes { data, .. } = &f.args[arg] else { unreachable!() };
        for (t, v) in data.chunks(16).enumerate() {
            let v = u128::from_le_bytes(v.try_into().unwrap());
            // -22 sign-extended, as an RTX 2000 Ada gives it, in the even lanes.
            let want = if t % 2 == 0 { (-22i128) as u128 } else { (u64::MAX as u128) << 64 | 4 };
            assert_eq!(v, want, "{ty} lane {t}");
        }
    }
}
