// SPDX-License-Identifier: MIT OR Apache-2.0

//! Kernels the random runs found the simulator wrong on, reduced to one instruction, with
//! what an RTX 2000 Ada (SM89), or an H100 (SM90) where it says so, gave for them written down.

use cute_rs::ir::*;
use cute_rs::prelude::*;

use cute_rs::sim::{MmaModel, SimOptions};

use super::prog::{Prog, Slot, Tol};

/// The D fragments of every lane after one `mma.sync` of `kind` on fragments given per lane
/// and value, in the simulator.
pub fn mma_d(
    kind: PreHopperMmaKind,
    a: &dyn Fn(usize, usize) -> u128,
    b: &dyn Fn(usize, usize) -> u128,
    c: &dyn Fn(usize, usize) -> u128,
    e: Option<u32>,
) -> Vec<Vec<u128>> {
    mma_d_as(MmaModel::Ada, kind, a, b, c, e)
}

/// [`mma_d`] with the tensor cores of `model`.
pub fn mma_d_as(
    model: MmaModel,
    kind: PreHopperMmaKind,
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
    let opts = SimOptions { mma_model: model, ..SimOptions::default() };
    Kernel::from_ir(ir).unwrap().simulate_with(cfg, &mut f.args, &opts).unwrap();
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
        PreHopperMmaKind::M16N8K16F32F16,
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
        PreHopperMmaKind::M16N8K16F16F16,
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
        PreHopperMmaKind::M16N8K8Tf32,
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
        PreHopperMmaKind::M16N8K8Tf32,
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
        PreHopperMmaKind::SpM16N8K16F32F16,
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

/// One element of D, `c + sum(a[k] * b[k])`, from a row of A, a column of B and an element
/// of C (the bits of each), put at D[0][0] of a dense `mma.sync` of `kind` whose other
/// elements are zero.
pub fn mma_element(model: MmaModel, kind: PreHopperMmaKind, a: &[u128], b: &[u128], c: u128) -> u128 {
    let k = kind.shape_mnk().2;
    assert_eq!((a.len(), b.len()), (k, k), "{kind:?}");
    let nc = kind.fragment_sizes().2;
    let coords = fragment_coords(kind);
    let d = mma_d_as(
        model,
        kind,
        &|lane, i| match coords.a[lane][i] {
            (0, j) => a[j],
            _ => 0,
        },
        &|lane, i| match coords.b[lane][i] {
            (j, 0) => b[j],
            _ => 0,
        },
        &|lane, i| if coords.c[lane][i] == (0, 0) { c } else { 0 },
        None,
    );
    let (lane, i) =
        (0..32).flat_map(|l| (0..nc).map(move |i| (l, i))).find(|&(l, i)| coords.c[l][i] == (0, 0)).unwrap();
    d[lane][i]
}

/// Where value `i` of lane `lane` of the A, B and C fragments of a dense `mma.sync` sits, as
/// (row, column) (PTX ISA, "Matrix Fragments for mma.m16n8k*"), for the kinds the vectors
/// below use.
struct Coords {
    a: Vec<Vec<(usize, usize)>>,
    b: Vec<Vec<(usize, usize)>>,
    c: Vec<Vec<(usize, usize)>>,
}

fn fragment_coords(kind: PreHopperMmaKind) -> Coords {
    use PreHopperMmaKind::*;
    let (na, nb, nc) = kind.fragment_sizes();
    let a = |lane: usize, i: usize| {
        let (g, t) = (lane >> 2, lane % 4);
        match kind {
            M16N8K16F32F16 | M16N8K16F16F16 | M16N8K16F32BF16 => {
                (g + 8 * ((i >> 1) & 1), 2 * t + (i & 1) + 8 * (i >> 2))
            }
            M16N8K8F32F16 | M16N8K8F32BF16 => (g + 8 * (i >> 1), 2 * t + (i & 1)),
            M16N8K8Tf32 => (g + 8 * (i & 1), t + 4 * (i >> 1)),
            M16N8K16F32E4M3 | M16N8K16F16E4M3 => (g + 8 * (i >> 2), 4 * t + (i & 3)),
            M16N8K32F32E4M3 | M16N8K32F16E5M2 => (g + 8 * ((i >> 2) & 1), 4 * t + (i & 3) + 16 * (i >> 3)),
            M8N8K4F64 => (g, t),
            _ => unimplemented!("{kind:?}"),
        }
    };
    let b = |lane: usize, i: usize| {
        let (g, t) = (lane >> 2, lane % 4);
        match kind {
            M16N8K16F32F16 | M16N8K16F16F16 | M16N8K16F32BF16 => (2 * t + (i & 1) + 8 * (i >> 1), g),
            M16N8K8F32F16 | M16N8K8F32BF16 => (2 * t + (i & 1), g),
            M16N8K8Tf32 => (t + 4 * i, g),
            M16N8K16F32E4M3 | M16N8K16F16E4M3 => (4 * t + i, g),
            M16N8K32F32E4M3 | M16N8K32F16E5M2 => (4 * t + (i & 3) + 16 * (i >> 2), g),
            M8N8K4F64 => (t, g),
            _ => unimplemented!("{kind:?}"),
        }
    };
    let c = |lane: usize, i: usize| {
        let (g, t) = (lane >> 2, lane % 4);
        if kind == M8N8K4F64 { (g, 2 * t + i) } else { (g + 8 * (i >> 1), 2 * t + (i & 1)) }
    };
    let table = |n: usize, f: &dyn Fn(usize, usize) -> (usize, usize)| -> Vec<Vec<(usize, usize)>> {
        (0..32).map(|lane| (0..n).map(|i| f(lane, i)).collect()).collect()
    };
    Coords { a: table(na, &a), b: table(nb, &b), c: table(nc, &c) }
}

/// An element of D each GPU gave, with A's row, B's column and C's element it came from, out
/// of the random kernels named (`kernel warp D[row][col]`). Each is one the other models get
/// wrong.
type Vector = (PreHopperMmaKind, &'static [u128], &'static [u128], u128, u128);

/// RTX 2000 Ada (SM89) results.
#[rustfmt::skip]
const ADA: [(&str, Vector); 7] = [
    // Products cut 24 bits below the largest exponent and the sum cut toward zero (the
    // sequential sum gives 0x49e47b80).
    ("rk_4_2667 0 D[9][6]", (PreHopperMmaKind::M16N8K8F32F16, &[0xcdc8, 0xfbff, 0x4100, 0xd7a6, 0x21ce, 0x5bf8, 0xd808, 0x9e14], &[0x8f89, 0xd59e, 0x5c00, 0x7800, 0xd808, 0x2d40, 0x51ee, 0xa28], 0x212b835c, 0x49e47b81)),
    ("rk_4_264 3 D[2][0]", (PreHopperMmaKind::M16N8K8F32BF16, &[0x3f00, 0xc2dd, 0xc301, 0x4300, 0x1, 0x80, 0x8000, 0x807f], &[0x4f00, 0xc2f5, 0x807f, 0x7e6, 0x80, 0xc301, 0x4380, 0xc020], 0x421f8000, 0x4e800069)),
    // TF32 in two blocks of four.
    ("rk_4_2673 0 D[8][2]", (PreHopperMmaKind::M16N8K8Tf32, &[0x43800000, 0x47600000, 0x5528aebd, 0xc0200000, 0x3f800000, 0x41ec0000, 0xc2ade000, 0xcf000001], &[0x43e80000, 0x40200000, 0x0, 0xcf000000, 0x42e8a000, 0xc7000100, 0xc2010000, 0xc26b4000], 0x4effffff, 0x51f93fa9)),
    // Float16 accumulation rounds to Float16 after each block of eight: the first block
    // overflows to +inf, which the second does not bring back.
    ("rk_4_2685 5 D[15][3]", (PreHopperMmaKind::M16N8K16F16F16, &[0x34a0, 0x4100, 0x1, 0xbc00, 0x5800, 0x51d0, 0x927a, 0x7800, 0x5800, 0x7800, 0xcefc, 0x7800, 0xd232, 0x515e, 0x50fc, 0x8000], &[0x7838, 0x83f, 0x526e, 0xd808, 0xd6a1, 0xd535, 0x40e0, 0x50b2, 0x5800, 0xd808, 0x2e66, 0xd21c, 0x5800, 0xd7ce, 0x91ec, 0x5bf8], 0x5648, 0x7c00)),
    // FP8 keeps 13 bits of fraction.
    ("rk_4_2821 0 D[10][0]", (PreHopperMmaKind::M16N8K16F32E4M3, &[0xca, 0x10, 0x0, 0x6d, 0x0, 0x12, 0xb8, 0x1d, 0x42, 0x7, 0xbc, 0x1, 0x9b, 0x47, 0x1, 0x7e], &[0x8, 0x1, 0x7, 0xa9, 0x8, 0x1, 0x38, 0x9f, 0x80, 0x7, 0x10, 0xd9, 0xb8, 0x25, 0xa3, 0xb8], 0xc2f36000, 0xc415d000)),
    // Float64: a NaN of C goes before one of A.
    ("rk_4 Float64 NaN", (PreHopperMmaKind::M8N8K4F64, &[0xc05d640000000000, 0x7ff4000000000001, 0x4c1b5d0a3a2be66a, 0x36a0000000000000], &[0xc060200000000000, 0x4048480000000000, 0xc055940000000000, 0x10000000000000], 0xfff8000000000000, 0xfff8000000000000)),
    // Float64: infinity times zero gives 0xfff8000000000000.
    ("rk_4 Float64 invalid", (PreHopperMmaKind::M8N8K4F64, &[0x405aec0000000000, 0x40effe0000000000, 0x7ff0000000000000, 0x47f0000000000000], &[0x40effffccccccccd, 0xdf4a29cad045d33, 0x8000000000000000, 0x43e0000000000000], 0x3916c883f33b78dc, 0xfff8000000000000)),
];

/// H100 (SM90) results, of kernels built for sm_89 (the first three) and sm_90a (seed 21).
#[rustfmt::skip]
const HOPPER: [(&str, Vector); 7] = [
    // One block of 16, cut 25 bits below the largest.
    ("rk_4_57 0 D[4][0]", (PreHopperMmaKind::M16N8K16F32F16, &[0x4100, 0x4d4e, 0x0, 0x5800, 0x5b6e, 0xcab8, 0x3e00, 0x3800, 0x3555, 0x3555, 0x46f0, 0xb02a, 0x2953, 0x83ff, 0xbf9, 0x3c00], &[0x4100, 0x5bf8, 0x5bf8, 0x8000, 0x5046, 0xbc00, 0x2e66, 0x50b0, 0x3c00, 0x3e00, 0xd808, 0x3555, 0x1, 0xd808, 0x4d10, 0x5021], 0xbf800000, 0x4646ad5f)),
    // TF32 in one block of eight: products past Float32's range sum to -inf, where blocks of
    // four (the Ada) give +inf and then NaN.
    ("rk_4_93 0 D[1][6]", (PreHopperMmaKind::M16N8K8Tf32, &[0x7f7fffff, 0x4245c000, 0x42374000, 0x3a83126f, 0xc0200000, 0x6b4f0845, 0x437f8000, 0xb9448004], &[0x42cf0000, 0xc0200000, 0x3dcccccd, 0x800000, 0xc3010000, 0x42f10000, 0x43e00000, 0x7f800000], 0x40920000, 0xff800000)),
    ("rk_4_416 0 D[0][7]", (PreHopperMmaKind::M16N8K16F32BF16, &[0x42d6, 0x80, 0x3f80, 0x43e0, 0xc297, 0x7f7f, 0x3fc0, 0x43e0, 0xc27f, 0x4780, 0x4380, 0x3fc0, 0xff80, 0x636d, 0x7f7f, 0x4f00], &[0x4123, 0x7f7f, 0x2455, 0x3fc0, 0x3fc0, 0x3fe6, 0xc2db, 0x3f80, 0x477f, 0xcb80, 0x6fb9, 0x4b86, 0x4380, 0x2fdf, 0xc28a, 0xc297], 0xc672851a, 0xff800000)),
    // FP8: two Float16 MMAs (k % 4 < 2, then k % 4 >= 2) from zero, then C added and rounded
    // to nearest. Here the products -128 * 256 and 0.203 * -0.0508 are summed apart, the
    // second cut 25 bits below the first, and 1 is added last.
    ("rk_21_110 0 D[14][6]", (PreHopperMmaKind::M16N8K16F32E4M3, &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x47, 0x0, 0x0, 0x1d, 0xe6, 0x25, 0x0, 0xf0, 0x0], &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x4d, 0x62, 0x0, 0x0, 0x95, 0xe1, 0x78, 0x0], 0x3f800000, 0xc6fffe04)),
    ("rk_21_702 0 D[1][6]", (PreHopperMmaKind::M16N8K32F32E4M3, &[0x0, 0x0, 0x0, 0x0, 0xce, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xc3, 0x0, 0x0, 0x0, 0x0, 0xf0, 0x0, 0x0, 0xa3, 0x0, 0x0, 0x37, 0x0, 0x19, 0x0, 0xc9, 0x0, 0x0, 0x0, 0x4e, 0x8c], &[0x0, 0x0, 0x0, 0x0, 0x0, 0xe6, 0xf5, 0x0, 0xa4, 0x0, 0x0, 0x0, 0x0, 0x0, 0xa8, 0xd1, 0x0, 0x0, 0x0, 0x0, 0x0, 0xc6, 0x1f, 0x0, 0x0, 0x0, 0x5, 0x0, 0x0, 0x0, 0x0, 0x0], 0x469df55f, 0x469df581)),
    // Float16: the MMAs' sum overflows to -inf, and C (65504) added to it gives -inf.
    ("rk_21_930 0 D[0][6]", (PreHopperMmaKind::M16N8K16F16E4M3, &[0x0, 0x0, 0x3b, 0x4b, 0x0, 0x0, 0x0, 0xf8, 0x0, 0x0, 0x0, 0x0, 0x0, 0x80, 0x0, 0x0], &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x79, 0x5d, 0xaa, 0xa2, 0xc, 0x0, 0x0, 0x97, 0x0], 0x7bff, 0xfc00)),
    // ... and -inf with C = +inf gives NaN.
    ("rk_21_42 0 D[0][3]", (PreHopperMmaKind::M16N8K32F16E5M2, &[0x0, 0x0, 0xe0, 0x72, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe8, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x96, 0x0, 0x0, 0x0, 0x0, 0x0, 0x87, 0x0, 0x3a, 0x0], &[0x0, 0x0, 0x0, 0xdb, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x47, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0], 0x7c00, 0x7fff)),
];

/// An element of D of a `wgmma` (types `ab` and `acc`, one instruction) from a row of A, a
/// column of B and an element of C, as [`mma_element`] for `mma.sync`.
pub fn wgmma_element(model: MmaModel, ab: (DType, DType), acc: DType, a: &[u128], b: &[u128], c: u128) -> u128 {
    let (kernel, cfg, k) = super::wgmma::one_instruction(ab, acc);
    assert_eq!((a.len(), b.len()), (k, k));
    let bytes = |ty: DType, n: usize, first: &[u128]| -> KernelArg {
        let mut data = vec![0u8; n * ty.bytes()];
        for (i, x) in first.iter().enumerate() {
            data[i * ty.bytes()..(i + 1) * ty.bytes()].copy_from_slice(&x.to_le_bytes()[..ty.bytes()]);
        }
        KernelArg::Bytes { elem: ty, data }
    };
    let mut args =
        vec![bytes(ab.0, 64 * k, a), bytes(ab.1, 8 * k, b), bytes(acc, 64 * 8, &[c]), bytes(acc, 64 * 8, &[])];
    let opts = SimOptions { mma_model: model, ..SimOptions::default() };
    kernel.simulate_with(cfg, &mut args, &opts).unwrap();
    let KernelArg::Bytes { data, .. } = &args[3] else { unreachable!() };
    let mut d = [0u8; 16];
    d[..acc.bytes()].copy_from_slice(&data[..acc.bytes()]);
    u128::from_le_bytes(d)
}

/// `wgmma` results of an H100 (seed 21, sm_90a): A's row, B's column, C's element and D's.
type WgmmaVector = ((DType, DType), DType, &'static [u128], &'static [u128], u128, u128);

#[rustfmt::skip]
const HOPPER_WGMMA: [(&str, WgmmaVector); 6] = [
    // Float16 and BFloat16: one block of 16 products, cut 25 bits below the largest, the sum
    // cut toward zero.
    ("rk_21_319 D[0][3]", ((DType::F16, DType::F16), DType::F32, &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x9fff, 0x0, 0x0, 0x8a4e], &[0x60fd, 0x0, 0x0, 0x5e54, 0x0, 0x0, 0x0, 0x0, 0x954e, 0xeb6a, 0x0, 0x0, 0x3372, 0x0, 0x0, 0x0], 0xc1c2e8fa, 0xc1c2ecb2)),
    ("rk_21_146 D[2][76]", ((DType::BF16, DType::BF16), DType::F32, &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x349b, 0x0, 0x0, 0x0, 0x0, 0xba53], &[0x0, 0x0, 0x0, 0x0, 0x0, 0xcef1, 0x0, 0x0, 0xc443, 0x0, 0xce6f, 0x0, 0x34c9, 0x470a, 0x0, 0x0], 0x4e811c52, 0x4e811c4f)),
    // A Float16 sum that rounds to zero is +0, here from a negative product and C = +0.
    ("rk_21_407 D[12][14]", ((DType::F16, DType::F16), DType::F16, &[0x0, 0x511f, 0x0, 0x0, 0x0, 0x0, 0x3d6e, 0x4, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0], &[0x0, 0x0, 0x0, 0x5fdb, 0x0, 0x0, 0x0, 0x8ebc, 0x0, 0x0, 0x0, 0x43f2, 0x0, 0x0, 0xf6a3, 0x0], 0x0, 0x0)),
    // FP8: one block of 32, cut 13 bits below the largest, a Float32 sum keeping 13 bits of
    // fraction: with every product zero, C itself loses its low bits.
    ("rk_21_192 D[0][15]", ((DType::F8E4M3FN, DType::F8E4M3FN), DType::F32, &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x57, 0x0, 0x0, 0x0, 0x8, 0x0, 0x89, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0], &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x3a, 0x0, 0x0, 0x64, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xbb, 0x0, 0x0, 0x0, 0x0, 0x0], 0x38030adf, 0x38030800)),
    ("rk_21_88 D[0][2]", ((DType::F8E4M3FN, DType::F8E5M2), DType::F16, &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xa7, 0x0, 0x0, 0x0, 0x0, 0x0, 0x12, 0x0, 0x0, 0x82, 0x0, 0x0, 0x0, 0x0, 0xfc, 0x0, 0x0, 0x0, 0x18, 0x0, 0x0], &[0x0, 0x0, 0x1f, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x3, 0xb1, 0x80, 0x0, 0x0, 0xf0, 0x68, 0x2, 0x95, 0x13, 0x0, 0x0, 0x4b, 0x0, 0xe0, 0x0, 0x0, 0x0], 0x2b7c, 0xc7f2)),
    ("rk_21_274 D[15][10]", ((DType::F8E5M2, DType::F8E5M2), DType::F16, &[0x0, 0x0, 0x0, 0x0, 0x86, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x1, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xe4], &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x90, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xd5, 0x0, 0x0], 0x0, 0x0)),
];

/// The Hopper model's `wgmma` gives what the H100 gave, and the simulator's own order (the
/// other models') does not.
pub fn check_wgmma_model() {
    for (name, (ab, acc, a, b, c, want)) in HOPPER_WGMMA {
        let got = wgmma_element(MmaModel::Hopper, ab, acc, a, b, c);
        assert_eq!(got, want, "H100 wgmma {name}: {got:#x}");
        assert_ne!(wgmma_element(MmaModel::Ada, ab, acc, a, b, c), want, "H100 wgmma {name}: the Ada model");
    }
}

/// An element of D of a `tcgen05.mma` (types `ab` and `acc`, one instruction, M = 128,
/// N = 16) from a row of A, a column of B and an element of C, under `model`.
pub fn tcgen05_element(model: MmaModel, ab: (DType, DType), acc: DType, a: &[u128], b: &[u128], c: u128) -> u128 {
    use super::tcgen05::mem_type;
    let (kernel, cfg, k) = super::tcgen05::one_instruction(ab, acc);
    assert_eq!((a.len(), b.len()), (k, k));
    let bytes = |ty: DType, n: usize, first: &[u128]| -> KernelArg {
        let mut data = vec![0u8; n * ty.bytes()];
        for (i, x) in first.iter().enumerate() {
            data[i * ty.bytes()..(i + 1) * ty.bytes()].copy_from_slice(&x.to_le_bytes()[..ty.bytes()]);
        }
        KernelArg::Bytes { elem: ty, data }
    };
    let (ta, tb) = (mem_type(ab.0), mem_type(ab.1));
    let mut args = vec![
        bytes(ta, 128 * k, a),
        bytes(tb, 16 * k, b),
        bytes(DType::U32, 128 * 16, &[c]),
        bytes(DType::U32, 128 * 16, &[]),
    ];
    let opts = SimOptions { mma_model: model, ..SimOptions::default() };
    kernel.simulate_with(cfg, &mut args, &opts).unwrap();
    let KernelArg::Bytes { data, .. } = &args[3] else { unreachable!() };
    u32::from_le_bytes(data[..4].try_into().unwrap()) as u128
}

/// `tcgen05.mma` results of a B200 (seed 4, sm_100a): A's row, B's column, C's element (a
/// Float16 one in the low half) and D's.
#[rustfmt::skip]
const BLACKWELL_TCGEN05: [(&str, WgmmaVector); 6] = [
    // One block of 16 Float16 products cut 25 bits below the largest, the sum cut toward zero.
    ("rk_4_117 D[0][8]", ((DType::F16, DType::F16), DType::F32, &[0x0, 0x0, 0x6edd, 0x4361, 0x0, 0x240a, 0x0, 0x3c7c, 0x0, 0x53b0, 0x0, 0x84bf, 0x0, 0x0, 0x27ad, 0x30b0], &[0x0, 0xee8b, 0x0, 0x3894, 0x824d, 0x0, 0x0, 0x0, 0x0, 0x4623, 0x0, 0x0, 0x0, 0x491a, 0xba1b, 0x0], 0xb1e12ced, 0x43bdbf92)),
    // A Float16 accumulator: rounded once, to nearest even.
    ("rk_4_155 D[5][82]", ((DType::F16, DType::F16), DType::F16, &[0x6138, 0x14fe, 0x4752, 0xac06, 0x8f2d, 0xe829, 0x3082, 0x48aa, 0x630a, 0xc2cc, 0x94f4, 0x53e6, 0x2d53, 0x7382, 0x8fe0, 0xe328], &[0xab49, 0x5dfb, 0x2c23, 0x7506, 0xbb80, 0x8008, 0x4e66, 0x689e, 0x345e, 0xb6a, 0x21fd, 0xaafe, 0xe1e1, 0x157c, 0x7ae, 0xb2bf], 0xc640, 0x7527)),
    // A nonzero Float16 sum that rounds to zero is +0.
    ("rk_4_166 D[2][95]", ((DType::F16, DType::F16), DType::F16, &[0x94be, 0x0, 0x3136, 0x8984, 0x0, 0x78c1, 0x0, 0x0, 0x0, 0xfaf7, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0], &[0x0, 0x0, 0x0, 0x1de, 0x0, 0x0, 0xc6b7, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xa2ba, 0x0], 0x0, 0x0)),
    // FP8: one block of 32, cut 25 bits below the largest (not the H100 wgmma's 13).
    ("rk_4_167 D[0][32]", ((DType::F8E4M3FN, DType::F8E5M2), DType::F32, &[0x0, 0x0, 0x0, 0x84, 0x0, 0xf0, 0x0, 0x0, 0xa8, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xc8, 0xdc, 0xc2, 0x0, 0x60, 0x3, 0x0, 0x0, 0x0, 0x60, 0xf9, 0x0, 0x0, 0x0, 0x0, 0x1c, 0x0], &[0x0, 0x0, 0x0, 0x9c, 0x0, 0xaa, 0x2, 0x20, 0x13, 0x0, 0x0, 0x0, 0x2d, 0x0, 0x0, 0x0, 0x9, 0x0, 0x81, 0x0, 0x75, 0x5, 0x0, 0x0, 0x0, 0x0, 0x0, 0x83, 0x0, 0x0, 0x0, 0xf], 0x369b1160, 0x42fbfe08)),
    ("rk_4_77 D[1][51]", ((DType::F8E4M3FN, DType::F8E4M3FN), DType::F32, &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xee, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x72, 0x0, 0x0, 0x0, 0x0, 0xb9, 0x0, 0x0, 0x0, 0x0], &[0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0xf5, 0x0, 0x0, 0x0, 0x0, 0x64, 0x0, 0x9c, 0x0, 0x8e, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x26, 0x0, 0x0, 0x5e], 0xbc7dffee, 0xc5a8001f)),
    // TF32: one block of 8 (operands cut to TF32 first).
    ("rk_4_79 D[1][61]", ((DType::TF32, DType::TF32), DType::F32, &[0x0, 0xc76ddf5b, 0x0, 0x0, 0x0, 0x4219ac10, 0x0, 0x0], &[0x0, 0x0, 0x0, 0x0, 0xc4de1f50, 0xba6fb17d, 0x0, 0x0], 0xb14ced48, 0xbd0fcc64)),
];

/// The Blackwell model's `tcgen05.mma` gives what the B200 gave, and the simulator's own order
/// (the other models') does not.
pub fn check_tcgen05_model() {
    for (name, (ab, acc, a, b, c, want)) in BLACKWELL_TCGEN05 {
        let got = tcgen05_element(MmaModel::Blackwell, ab, acc, a, b, c);
        assert_eq!(got, want, "B200 tcgen05.mma {name}: {got:#x}");
        assert_ne!(tcgen05_element(MmaModel::Ada, ab, acc, a, b, c), want, "B200 tcgen05.mma {name}: the Ada model");
    }
}

/// The tensor-core models give what each GPU gave, and the other models do not.
pub fn check_mma_models() {
    for (gpu, model, vectors) in [("Ada", MmaModel::Ada, &ADA[..]), ("H100", MmaModel::Hopper, &HOPPER[..])] {
        for (name, (kind, a, b, c, want)) in vectors {
            let got = mma_element(model, *kind, a, b, *c);
            assert_eq!(got, *want, "{gpu} {name} {kind:?}: {got:#x}");
            // Float64 is the same on both GPUs; the sequential model has the host's NaNs.
            if *kind != PreHopperMmaKind::M8N8K4F64 {
                let other = if model == MmaModel::Ada { MmaModel::Hopper } else { MmaModel::Ada };
                assert_ne!(mma_element(other, *kind, a, b, *c), *want, "{gpu} {name}: the other GPU's model");
                assert_ne!(mma_element(MmaModel::Sequential, *kind, a, b, *c), *want, "{gpu} {name}: sequential");
            }
        }
    }
}

/// An `if` whose lanes diverge, yielding 128-bit values: every lane gets the whole value of its
/// branch (the lanes of the `then` branch kept the high word of an older value).
pub fn check_if_128() {
    use cute_rs::ir::{BinaryOp, CmpPred, Literal, Region};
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
