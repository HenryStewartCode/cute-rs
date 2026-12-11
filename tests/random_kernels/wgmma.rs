// SPDX-License-Identifier: MIT OR Apache-2.0

//! Warpgroup MMA kernels for sm_90a: one warpgroup computes `D = C + A B^T` for a `(64, N)`
//! tile over one, two or four k-blocks, with every kind the builder offers (Float16 with a
//! Float32 or Float16 accumulator, BFloat16, each pair of FP8 formats with either
//! accumulator, each pair of 8-bit integers), A from shared memory or from registers, K- or
//! MN-major 16-bit operands, the shared-memory layout atoms the tile allows, and N from 8 to
//! 256. A `(64, K)`, B `(N, K)`, C and D `(64, N)` are row-major in global memory, so the
//! saved buffers of a run are the operands and results by row and column
//! ([`super::triage::wgmma_samples`]).

use cute_rs::prelude::*;
use cute_rs::utils::sm90::make_trivial_tiled_mma;
use cute_rs::warpgroup::{self, OperandSource, SmemLayoutAtomKind};

use super::rng::Rng;
use super::values;

/// The operand and accumulator types of each kind: `(A, B, accumulator)`.
pub const KINDS: [(DType, DType, DType); 15] = {
    use DType::*;
    [
        (F16, F16, F32),
        (F16, F16, F16),
        (BF16, BF16, F32),
        (F8E4M3FN, F8E4M3FN, F32),
        (F8E4M3FN, F8E5M2, F32),
        (F8E5M2, F8E4M3FN, F32),
        (F8E5M2, F8E5M2, F32),
        (F8E4M3FN, F8E4M3FN, F16),
        (F8E4M3FN, F8E5M2, F16),
        (F8E5M2, F8E4M3FN, F16),
        (F8E5M2, F8E5M2, F16),
        (I8, I8, I32),
        (I8, U8, I32),
        (U8, I8, I32),
        (U8, U8, I32),
    ]
};

/// What a warpgroup MMA kernel computes, for reading its saved buffers.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub a: DType,
    pub b: DType,
    pub acc: DType,
    pub n: usize,
    /// K of the whole tile (k-blocks times the instruction's K).
    pub k: usize,
    /// K of one instruction.
    pub k_inst: usize,
    /// Whether the first MMA adds C (`scale-d` 1); otherwise it starts from zero.
    pub accumulate: bool,
    pub a_regs: bool,
    /// How the operand values were drawn.
    pub values: &'static str,
}

/// The arguments: A, B, C, D.
pub const ARG_A: usize = 0;
pub const ARG_B: usize = 1;
pub const ARG_C: usize = 2;
pub const ARG_D: usize = 3;

/// A finite value of `ty` (or zero), with exponents spread over most of the type's range
/// (for Float32, the range of the products the operands give).
fn finite(ty: DType, rng: &mut Rng) -> u128 {
    let r = rng.next();
    match ty {
        DType::F32 => {
            let e = 127 + rng.range(0, 70) as i64 - 35;
            ((r & 0x8000_0000) | (e as u64) << 23 | (r >> 9) & 0x7f_ffff) as u128
        }
        DType::F16 => {
            let x = r & 0xffff;
            (if x & 0x7c00 == 0x7c00 { x & 0x83ff } else { x }) as u128
        }
        DType::BF16 => {
            let e = 127 + rng.range(0, 60) as i64 - 30;
            ((r & 0x8000) | (e as u64) << 7 | (r >> 20) & 0x7f) as u128
        }
        DType::F8E4M3FN => {
            let x = r & 0xff;
            (if x & 0x7f == 0x7f { x & 0xfe } else { x }) as u128
        }
        DType::F8E5M2 => {
            let x = r & 0xff;
            (if x & 0x7c == 0x7c { x & 0x83 } else { x }) as u128
        }
        t => values::input_bits(t, rng),
    }
}

/// A small integer `k` (from -3 to 3) as `ty`: exact sums whatever the rounding.
fn small(ty: DType, k: i32) -> u128 {
    let f = k as f32;
    match ty {
        _ if k == 0 => 0,
        DType::F32 => f.to_bits() as u128,
        DType::F16 => cute_rs::F16::from_f32(f).0 as u128,
        DType::BF16 => (f.to_bits() >> 16) as u128,
        DType::F8E4M3FN | DType::F8E5M2 => {
            let e4 = ty == DType::F8E4M3FN;
            let magnitude = match k.abs() {
                0 => 0,
                1 if e4 => 0x38,
                1 => 0x3c,
                2 => 0x40,
                _ if e4 => 0x44,
                _ => 0x42,
            };
            (if k < 0 { magnitude | 0x80 } else { magnitude }) as u128
        }
        DType::U8 => k.unsigned_abs() as u128,
        t => (k as i128 as u128) & ((1u128 << t.bits()) - 1),
    }
}

/// `count` elements of `ty` by `mode`, as little-endian bytes.
pub fn data(ty: DType, count: usize, mode: &str, density: u64, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * ty.bytes());
    for _ in 0..count {
        let bits = match mode {
            "small integers" => small(ty, rng.below(7) as i32 - 3),
            "edge values" => values::input_bits(ty, rng),
            _ if !rng.chance(density) => 0,
            _ => finite(ty, rng),
        };
        out.extend_from_slice(&bits.to_le_bytes()[..ty.bytes()]);
    }
    out
}

/// The shared-memory layout atoms an operand of `rows` rows and `k` elements of `ty` can be
/// tiled with, K-major (`mn_major` false) or MN-major.
fn atoms(ty: DType, rows: usize, k: usize, mn_major: bool) -> Vec<SmemLayoutAtomKind> {
    use SmemLayoutAtomKind::*;
    let bytes = ty.bytes();
    let list = if mn_major { [MN_INTER, MN_SW32, MN_SW64, MN_SW128] } else { [K_INTER, K_SW32, K_SW64, K_SW128] };
    // The atom's contiguous extent: 16, 32, 64 or 128 bytes; the other is 8.
    let (contiguous, other) = if mn_major { (rows, k) } else { (k, rows) };
    list.into_iter()
        .zip([16, 32, 64, 128])
        .filter(|&(_, w)| (contiguous * bytes).is_multiple_of(w) && other.is_multiple_of(8))
        .map(|(a, _)| a)
        .collect()
}

fn operand_layout(ty: DType, kind: SmemLayoutAtomKind, mn: usize, k: usize) -> ComposedLayout {
    let atom = warpgroup::make_smem_layout_atom_dtype(kind, ty);
    if kind.major_mode() == MN_Major_Or_K_Major::K_Major {
        tile_to_shape_swizzled(&atom, (mn, k))
    } else {
        tile_to_shape_swizzled_ordered(&atom, (mn, k), &[1, 0])
    }
}

/// Copy the row-major `(rows, k)` global tile `g` into the shared tile `s`, by 128 threads.
fn fill<T: Numeric>(s: &Tensor<T>, g: &Tensor<T>, rows: usize, k: usize) {
    let t = thread_idx().x;
    for_range(0, (rows * k / 128) as i32, 1, |j| {
        let idx = j * 128 + t;
        let (r, c) = (idx % rows as i32, idx / rows as i32);
        s.store((r, c), g.load((r, c)));
    });
}

struct Shape {
    n: usize,
    k: usize,
    accumulate: bool,
    a_regs: bool,
    a_atom: SmemLayoutAtomKind,
    b_atom: SmemLayoutAtomKind,
}

fn build<TA: Numeric, TB: Numeric, TC: Numeric>(name: &str, s: Shape) -> Kernel {
    let Shape { n, k, accumulate, a_regs, a_atom, b_atom } = s;
    Kernel::builder(name).block_dim([128, 1, 1]).build(move || {
        let a = param_tensor_aligned::<TA>("a", Layout::new((64, k), (k, 1)), 16);
        let b = param_tensor_aligned::<TB>("b", Layout::new((n, k), (k, 1)), 16);
        let c = global_parameter_tensor::<TC>("c", Layout::new((64, n), (n, 1)));
        let d = global_parameter_tensor::<TC>("d", Layout::new((64, n), (n, 1)));
        let source = if a_regs { OperandSource::RMEM } else { OperandSource::SMEM };
        let mut mma = make_trivial_tiled_mma(
            TA::DTYPE,
            TB::DTYPE,
            a_atom.major_mode(),
            b_atom.major_mode(),
            TC::DTYPE,
            (1, 1, 1),
            (64, n),
            source,
        );
        let kb_count = k / mma.atom().shape_mnk()[2];
        let sa = make_smem_tensor_aligned::<TA>(operand_layout(TA::DTYPE, a_atom, 64, k), 1024);
        let sb = make_smem_tensor_aligned::<TB>(operand_layout(TB::DTYPE, b_atom, n, k), 1024);
        if !a_regs {
            fill(&sa, &a, 64, k);
        }
        fill(&sb, &b, n, k);
        fence_view_async_shared();
        sync_threads();
        let thr = mma.create_mma_thread_view(thread_idx().x);
        let tcrb = mma.make_fragment_b(&thr.create_thread_view_b(&sb));
        let tcgc = thr.create_thread_view_c(&c);
        let tcgd = thr.create_thread_view_c(&d);
        let acc = mma.make_fragment_c::<TC>(&tcgc);
        for i in 0..acc.size() {
            acc.store(i, tcgc.load(i));
        }
        let fa = if a_regs {
            let fa = thr.create_fragment_tensor_for_a::<TA, _>(&a);
            let ga = thr.create_thread_view_a(&a);
            for i in 0..fa.size() {
                fa.store(i, ga.load(i));
            }
            fa
        } else {
            mma.make_fragment_a(&thr.create_thread_view_a(&sa))
        };
        mma.set(MmaField::ACCUMULATE, accumulate);
        warpgroup::fence();
        for kb in 0..kb_count {
            gemm(&mma, &acc, &fa.slice((.., .., kb)), &tcrb.slice((.., .., kb)), &acc);
            mma.set(MmaField::ACCUMULATE, true);
        }
        warpgroup::commit_group();
        warpgroup::wait_group(0);
        for i in 0..acc.size() {
            tcgd.store(i, acc.load(i));
        }
    })
}

/// A warpgroup MMA kernel named `name` from `rng`: the kernel, its launch, its arguments and
/// what it computes.
pub fn generate(name: &str, rng: &mut Rng) -> (Kernel, LaunchConfig, Vec<KernelArg>, Tile) {
    let (ta, tb, tc) = rng.pick(&KINDS);
    let k_inst = 256 / ta.bits();
    let k = k_inst * rng.pick(&[1, 1, 1, 2, 4]);
    // N: a multiple of 8 up to 256 (of 16 above 32 for 8-bit integers), mostly small.
    let n = match rng.below(10) {
        0..6 => 8 * rng.range(1, 4),
        6..9 => 16 * rng.range(3, 8),
        _ => rng.pick(&[192, 256]),
    };
    let n = if ta.is_int() && n > 32 { n / 16 * 16 } else { n };
    let a_regs = rng.chance(35);
    let sixteen = ta.bits() == 16;
    // Register A is K-major; 8-bit operands are K-major only.
    let a_mn = sixteen && !a_regs && rng.chance(30);
    let b_mn = sixteen && rng.chance(30);
    let pick_atom = |rng: &mut Rng, ty: DType, rows: usize, mn: bool| {
        let list = atoms(ty, rows, k, mn);
        if list.is_empty() { None } else { Some(rng.pick(&list)) }
    };
    let a_atom = pick_atom(rng, ta, 64, a_mn).or_else(|| pick_atom(rng, ta, 64, false)).unwrap();
    let b_atom = pick_atom(rng, tb, n, b_mn).or_else(|| pick_atom(rng, tb, n, false)).unwrap();
    let accumulate = !rng.chance(10);
    let mode = match rng.below(10) {
        0..2 => "small integers",
        2..4 => "edge values",
        4..7 => "finite values",
        _ => "sparse finite values",
    };
    let density = if mode == "sparse finite values" { rng.pick(&[5, 10, 20, 35]) } else { 100 };
    let shape = Shape { n, k, accumulate, a_regs, a_atom, b_atom };
    let kernel = kernel(name, (ta, tb, tc), shape);
    // C of the same scale as the products, or of the edge values.
    let c_mode = if mode == "sparse finite values" && rng.chance(50) { "sparse finite values" } else { mode };
    let args = vec![
        KernelArg::Bytes { elem: ta, data: data(ta, 64 * k, mode, density, rng) },
        KernelArg::Bytes { elem: tb, data: data(tb, n * k, mode, density, rng) },
        KernelArg::Bytes { elem: tc, data: data(tc, 64 * n, c_mode, density, rng) },
        KernelArg::Bytes { elem: tc, data: vec![0xa5; 64 * n * tc.bytes()] },
    ];
    let tile = Tile { a: ta, b: tb, acc: tc, n, k, k_inst, accumulate, a_regs, values: mode };
    (kernel, LaunchConfig::new([1, 1, 1], [128, 1, 1]), args, tile)
}

/// The kernel of `shape` for operand types `ab` and accumulator `acc`.
fn kernel(name: &str, (ta, tb, tc): (DType, DType, DType), shape: Shape) -> Kernel {
    macro_rules! dispatch {
        ($($a:ident, $b:ident, $c:ident => $ta:ty, $tb:ty, $tc:ty;)*) => {
            match (ta, tb, tc) {
                $((DType::$a, DType::$b, DType::$c) => build::<$ta, $tb, $tc>(name, shape),)*
                other => unreachable!("not a warpgroup MMA kind: {other:?}"),
            }
        };
    }
    dispatch! {
        F16, F16, F32 => F16, F16, f32;
        F16, F16, F16 => F16, F16, F16;
        BF16, BF16, F32 => BF16, BF16, f32;
        F8E4M3FN, F8E4M3FN, F32 => F8E4M3FN, F8E4M3FN, f32;
        F8E4M3FN, F8E5M2, F32 => F8E4M3FN, F8E5M2, f32;
        F8E5M2, F8E4M3FN, F32 => F8E5M2, F8E4M3FN, f32;
        F8E5M2, F8E5M2, F32 => F8E5M2, F8E5M2, f32;
        F8E4M3FN, F8E4M3FN, F16 => F8E4M3FN, F8E4M3FN, F16;
        F8E4M3FN, F8E5M2, F16 => F8E4M3FN, F8E5M2, F16;
        F8E5M2, F8E4M3FN, F16 => F8E5M2, F8E4M3FN, F16;
        F8E5M2, F8E5M2, F16 => F8E5M2, F8E5M2, F16;
        I8, I8, I32 => i8, i8, i32;
        I8, U8, I32 => i8, u8, i32;
        U8, I8, I32 => u8, i8, i32;
        U8, U8, I32 => u8, u8, i32;
    }
}

/// One `wgmma` of the kind `ab` and `acc` give (N = 8, one k-block, C added, A and B from
/// shared memory, K-major), with its launch: arguments A `(64, K)`, B `(8, K)`, C and D
/// `(64, 8)`, row-major.
pub fn one_instruction(ab: (DType, DType), acc: DType) -> (Kernel, LaunchConfig, usize) {
    let k = 256 / ab.0.bits();
    let atom = SmemLayoutAtomKind::K_INTER;
    let shape = Shape { n: 8, k, accumulate: true, a_regs: false, a_atom: atom, b_atom: atom };
    (kernel("recorded_wgmma", (ab.0, ab.1, acc), shape), LaunchConfig::new([1, 1, 1], [128, 1, 1]), k)
}
