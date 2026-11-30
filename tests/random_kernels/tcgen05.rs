// SPDX-License-Identifier: MIT OR Apache-2.0

//! tcgen05 MMA kernels for sm_100a: one CTA of four warps computes `D = C + A B^T` for an
//! `(M, N)` tile (M of 128 or 64) over one, two or four k-blocks, with the dense kinds the
//! builder offers (Float16 with a Float32 or Float16 accumulator, BFloat16, TF32, each pair of
//! FP8 formats with either accumulator through `.kind::f8f6f4`, Int8 and Uint8), A and B from
//! shared memory, K- or MN-major 16-bit operands, the shared-memory layout atoms the tile
//! allows, and N up to 256. C is stored into tensor memory with `tcgen05.st` before the first
//! MMA (which adds it or not), and D read back with `tcgen05.ld`. A `(M, K)`, B `(N, K)`, C
//! and D `(M, N)` are row-major in global memory; C and D hold each element in a 32-bit word
//! (a 16-bit accumulator in the low half, as in its TMEM column), so the saved buffers of a
//! run are the operands and results by row and column ([`super::triage::tcgen05_samples`]).

use cute::prelude::*;
use cute::tcgen05::{
    self, CtaGroup, Field, Ld32x32bOp, MmaF8F6F4Op, MmaF16BF16Op, MmaI8Op, MmaTF32Op, OperandSource, Repetition,
    SmemLayoutAtomKind, St32x32bOp,
};

use super::rng::Rng;
use super::wgmma::data;

/// The operand and accumulator types of each kind: `(A, B, accumulator)` (TF32 operands are
/// Float32 in memory).
pub const KINDS: [(DType, DType, DType); 14] = {
    use DType::*;
    [
        (F16, F16, F32),
        (F16, F16, F16),
        (BF16, BF16, F32),
        (TF32, TF32, F32),
        (F8E4M3FN, F8E4M3FN, F32),
        (F8E4M3FN, F8E5M2, F32),
        (F8E5M2, F8E4M3FN, F32),
        (F8E5M2, F8E5M2, F32),
        (F8E4M3FN, F8E4M3FN, F16),
        (F8E4M3FN, F8E5M2, F16),
        (F8E5M2, F8E4M3FN, F16),
        (F8E5M2, F8E5M2, F16),
        (I8, I8, I32),
        (U8, U8, I32),
    ]
};

/// What a tcgen05 MMA kernel computes, for reading its saved buffers.
#[derive(Clone, Copy, Debug)]
pub struct Tile {
    pub a: DType,
    pub b: DType,
    pub acc: DType,
    pub m: usize,
    pub n: usize,
    /// K of the whole tile (k-blocks times the instruction's K).
    pub k: usize,
    /// K of one instruction.
    pub k_inst: usize,
    /// Whether the first MMA adds C; otherwise it starts from zero.
    pub accumulate: bool,
    /// How the operand values were drawn.
    pub values: &'static str,
}

/// The arguments: A, B, C, D.
pub const ARG_A: usize = 0;
pub const ARG_B: usize = 1;
pub const ARG_C: usize = 2;
pub const ARG_D: usize = 3;

/// The element type operands of `ty` have in memory.
pub fn mem_type(ty: DType) -> DType {
    if ty == DType::TF32 { DType::F32 } else { ty }
}

fn atoms(ty: DType, rows: usize, k: usize, mn_major: bool) -> Vec<SmemLayoutAtomKind> {
    use SmemLayoutAtomKind::*;
    let bytes = ty.bytes();
    let list = if mn_major { [MN_INTER, MN_SW32, MN_SW64, MN_SW128] } else { [K_INTER, K_SW32, K_SW64, K_SW128] };
    let (contiguous, other) = if mn_major { (rows, k) } else { (k, rows) };
    list.into_iter()
        .zip([16, 32, 64, 128])
        .filter(|&(_, w)| (contiguous * bytes).is_multiple_of(w) && other.is_multiple_of(8))
        .map(|(a, _)| a)
        .collect()
}

fn operand_layout<T: Numeric>(kind: SmemLayoutAtomKind, mn: usize, k: usize) -> ComposedLayout {
    let atom = tcgen05::make_smem_layout_atom::<T>(kind);
    if kind.major_mode() == OperandMajorMode::K {
        tile_to_shape_swizzled(&atom, (mn, k))
    } else {
        tile_to_shape_swizzled_ordered(&atom, (mn, k), &[1, 0])
    }
}

fn fill<T: Numeric>(s: &Tensor<T>, g: &Tensor<T>, rows: usize, k: usize) {
    let t = thread_idx().x;
    for_range(0, (rows * k).div_ceil(128) as i32, 1, |j| {
        let idx = j * 128 + t;
        let (r, c) = (idx % rows as i32, idx / rows as i32);
        if_(idx.lt((rows * k) as i32), || s.store((r, c), g.load((r, c))));
    });
}

#[derive(Clone, Copy)]
struct Shape {
    m: usize,
    n: usize,
    k: usize,
    accumulate: bool,
    a_atom: SmemLayoutAtomKind,
    b_atom: SmemLayoutAtomKind,
}

const LANE: i32 = 1 << 16;

fn build<TA: Numeric, TB: Numeric, TC: Numeric>(name: &str, op: MmaAtom, s: Shape) -> Kernel {
    let Shape { m, n, k, accumulate, a_atom, b_atom } = s;
    let kb = op.shape_mnk()[2];
    let half = TC::DTYPE.bits() == 16;
    Kernel::builder(name).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let a = param_tensor_aligned::<TA>("a", Layout::new((m, k), (k, 1)), 16);
        let b = param_tensor_aligned::<TB>("b", Layout::new((n, k), (k, 1)), 16);
        let c = param_tensor::<u32>("c", Layout::new((m, n), (n, 1)));
        let d = param_tensor::<u32>("d", Layout::new((m, n), (n, 1)));
        let mma = make_tiled_mma(op.clone(), Layout::col_major((1, 1, 1)));
        let sa = make_smem_tensor_aligned::<TA>(operand_layout::<TA>(a_atom, m, k), 1024);
        let sb = make_smem_tensor_aligned::<TB>(operand_layout::<TB>(b_atom, n, k), 1024);
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        let cols = n.next_power_of_two().max(32) as i32;
        fill(&sa, &a, m, k);
        fill(&sb, &b, n, k);
        fence_view_async_shared();
        if_(warp_idx().eq(0), || alloc_tmem(cols, &slot, None, Arch::Sm100a));
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync_threads();
        // Each warp's 32 lanes: row 32 w + l for M = 128; for M = 64 (Layout F) row 16 w + l
        // in the first 16 lanes (the other 16 take zeros, which the MMA does not use).
        let w = warp_idx() % 4;
        let l = lane_idx();
        let row = if m == 128 { w * 32 + l } else { w * 16 + l % 16 };
        let words = retrieve_tmem_ptr::<u32>(16, &slot) + w * (32 * LANE);
        let chunk = |j: usize| {
            make_tensor(words.clone() + (8 * j) as i32, Layout::from_modes([Layout::new((8, 32), (1, LANE as usize))]))
        };
        for j in 0..n / 8 {
            let frag = make_fragment::<u32>(8);
            for e in 0..8 {
                let v = c.load((row, (8 * j + e) as i32));
                frag.store(e, if m == 128 { v } else { select(l.lt(16), v, Uint32::from(0u32)) });
            }
            copy(&make_copy_atom::<u32>(St32x32bOp::new(Repetition::X8)), &frag, &chunk(j));
        }
        fence_view_async_tmem_store();
        sync_threads();
        let thr = mma.get_slice(0);
        let (fa, fb) = (mma.make_fragment_a(&thr.partition_a(&sa)), mma.make_fragment_b(&thr.partition_b(&sb)));
        let tmem = retrieve_tmem_ptr::<TC>(16, &slot);
        let acc = make_tensor(tmem.clone(), mma.make_fragment_c::<TC>(&mma.partition_shape_c((m, n))).layout().clone());
        if_(warp_idx().eq(0), || {
            let mut mma = mma.clone();
            mma.set(Field::ACCUMULATE, accumulate);
            for j in 0..k / kb {
                gemm(&mma, &acc, &fa.slice((.., .., j)), &fb.slice((.., .., j)), &acc);
                mma.set(Field::ACCUMULATE, true);
            }
            if_(elect_one(), || tcgen05::commit(&mbar, None, CtaGroup::ONE));
        });
        mbarrier_wait(&mbar, 0);
        for j in 0..n / 8 {
            let frag = make_fragment::<u32>(8);
            copy(&make_copy_atom::<u32>(Ld32x32bOp::new(Repetition::X8)), &chunk(j), &frag);
            fence_view_async_tmem_load();
            let store = || {
                for e in 0..8 {
                    let v = frag.load(e);
                    let v = if half { v & Uint32::from(0xffffu32) } else { v };
                    d.store((row, (8 * j + e) as i32), v);
                }
            };
            if m == 128 { store() } else { if_(l.lt(16), store) }
        }
        sync_threads();
        if_(warp_idx().eq(0), || {
            relinquish_tmem_alloc_permit(None);
            dealloc_tmem(&tmem, cols, None, Arch::Sm100a)
        });
    })
}

/// The MMA atom of a kind, shape and major modes.
fn atom(ta: DType, tb: DType, tc: DType, m: usize, n: usize, am: OperandMajorMode, bm: OperandMajorMode) -> MmaAtom {
    let (one, s) = (CtaGroup::ONE, OperandSource::SMEM);
    match ta {
        DType::F16 | DType::BF16 => MmaF16BF16Op::new(ta, tc, (m, n), one, s, am, bm).into(),
        DType::TF32 => MmaTF32Op::new((m, n), one, s, am, bm).into(),
        DType::I8 | DType::U8 => MmaI8Op::new(ta, (m, n), one, s, am, bm).into(),
        _ => MmaF8F6F4Op::new(ta, tb, tc, (m, n), one, s, am, bm).into(),
    }
}

/// A tcgen05 MMA kernel named `name` from `rng`: the kernel, its launch, its arguments and
/// what it computes.
pub fn generate(name: &str, rng: &mut Rng) -> (Kernel, LaunchConfig, Vec<KernelArg>, Tile) {
    let (ta, tb, tc) = rng.pick(&KINDS);
    let k_inst = if ta == DType::TF32 { 8 } else { 256 / ta.bits() };
    let k = k_inst * rng.pick(&[1, 1, 1, 2, 4]);
    let m = if ta.is_int() || rng.chance(75) { 128 } else { 64 };
    // N: a multiple of 16 (of 8 for M = 64) up to 256, mostly small.
    let step = if m == 64 { 8 } else { 16 };
    let n = match rng.below(10) {
        0..6 => step * rng.range(1, 4),
        6..9 => 16 * rng.range(3, 8),
        _ => rng.pick(&[192, 256]),
    };
    let mt = mem_type(ta);
    let sixteen = ta.bits() == 16;
    let a_mn = sixteen && rng.chance(30);
    let b_mn = sixteen && rng.chance(30);
    let pick_atom = |rng: &mut Rng, ty: DType, rows: usize, mn: bool| {
        let list = atoms(ty, rows, k, mn);
        if list.is_empty() { None } else { Some(rng.pick(&list)) }
    };
    let a_atom = pick_atom(rng, mt, m, a_mn).or_else(|| pick_atom(rng, mt, m, false)).unwrap();
    let b_atom = pick_atom(rng, mem_type(tb), n, b_mn).or_else(|| pick_atom(rng, mem_type(tb), n, false)).unwrap();
    let accumulate = !rng.chance(10);
    let mode = match rng.below(10) {
        0..2 => "small integers",
        2..4 => "edge values",
        4..7 => "finite values",
        _ => "sparse finite values",
    };
    let density = if mode == "sparse finite values" { rng.pick(&[5, 10, 20, 35]) } else { 100 };
    let shape = Shape { m, n, k, accumulate, a_atom, b_atom };
    let kernel = kernel(name, (ta, tb, tc), shape);
    let c_mode = if mode == "sparse finite values" && rng.chance(50) { "sparse finite values" } else { mode };
    // C in 32-bit words, a 16-bit accumulator's bits in the low half.
    let w = tc.bytes();
    let c: Vec<u8> = data(tc, m * n, c_mode, density, rng)
        .chunks(w)
        .flat_map(|e| {
            let mut x = [0u8; 4];
            x[..w].copy_from_slice(e);
            x
        })
        .collect();
    let args = vec![
        KernelArg::Bytes { elem: mt, data: data(mt, m * k, mode, density, rng) },
        KernelArg::Bytes { elem: mem_type(tb), data: data(mem_type(tb), n * k, mode, density, rng) },
        KernelArg::Bytes { elem: DType::U32, data: c },
        KernelArg::Bytes { elem: DType::U32, data: vec![0xa5; m * n * 4] },
    ];
    let tile = Tile { a: ta, b: tb, acc: tc, m, n, k, k_inst, accumulate, values: mode };
    (kernel, LaunchConfig::new([1, 1, 1], [128, 1, 1]), args, tile)
}

fn kernel(name: &str, (ta, tb, tc): (DType, DType, DType), s: Shape) -> Kernel {
    let am = s.a_atom.major_mode();
    let bm = s.b_atom.major_mode();
    let op = atom(ta, tb, tc, s.m, s.n, am, bm);
    macro_rules! dispatch {
        ($($a:ident, $b:ident, $c:ident => $ta:ty, $tb:ty, $tc:ty;)*) => {
            match (ta, tb, tc) {
                $((DType::$a, DType::$b, DType::$c) => build::<$ta, $tb, $tc>(name, op, s),)*
                other => unreachable!("not a tcgen05 MMA kind of the generator: {other:?}"),
            }
        };
    }
    dispatch! {
        F16, F16, F32 => F16, F16, f32;
        F16, F16, F16 => F16, F16, F16;
        BF16, BF16, F32 => BF16, BF16, f32;
        TF32, TF32, F32 => f32, f32, f32;
        F8E4M3FN, F8E4M3FN, F32 => F8E4M3FN, F8E4M3FN, f32;
        F8E4M3FN, F8E5M2, F32 => F8E4M3FN, F8E5M2, f32;
        F8E5M2, F8E4M3FN, F32 => F8E5M2, F8E4M3FN, f32;
        F8E5M2, F8E5M2, F32 => F8E5M2, F8E5M2, f32;
        F8E4M3FN, F8E4M3FN, F16 => F8E4M3FN, F8E4M3FN, F16;
        F8E4M3FN, F8E5M2, F16 => F8E4M3FN, F8E5M2, F16;
        F8E5M2, F8E4M3FN, F16 => F8E5M2, F8E4M3FN, F16;
        F8E5M2, F8E5M2, F16 => F8E5M2, F8E5M2, F16;
        I8, I8, I32 => i8, i8, i32;
        U8, U8, I32 => u8, u8, i32;
    }
}

/// One tcgen05 MMA of the kind `ab` and `acc` give (M = 128, N = 16, one k-block, C added,
/// K-major, no swizzle), with its launch: arguments A `(128, K)`, B `(16, K)`, C and D
/// `(128, 16)` (32-bit words), row-major.
pub fn one_instruction(ab: (DType, DType), acc: DType) -> (Kernel, LaunchConfig, usize) {
    let k = if ab.0 == DType::TF32 { 8 } else { 256 / ab.0.bits() };
    let atom = SmemLayoutAtomKind::K_INTER;
    let shape = Shape { m: 128, n: 16, k, accumulate: true, a_atom: atom, b_atom: atom };
    (kernel("recorded_tcgen05", (ab.0, ab.1, acc), shape), LaunchConfig::new([1, 1, 1], [128, 1, 1]), k)
}
