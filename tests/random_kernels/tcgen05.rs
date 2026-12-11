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

//!
//! With `CUTE_RS_RANDOM_TCGEN05_FORMS=all`, [`generate_ext`] adds the forms above leaves out:
//! see its documentation.

use cute_rs::prelude::*;
use cute_rs::tcgen05::{
    self, BlackwellMmaF16BF16Op, Field, Ld32x32bOp, MmaF8F6F4Op, MmaI8Op, MmaMXF4NVF4Op, MmaMXF4Op, MmaMXF8F6F4Op,
    MmaNumberOfBlocksInvolved, MmaSharedMemoryLayoutPattern, MmaTF32Op, Repetition, St32x32bOp, TMEM_or_SMEM,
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
    /// For a kernel of the extended families ([`generate_ext`]), what they add; `None` for the
    /// dense kernels above.
    pub ext: Option<Ext>,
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

fn atoms(ty: DType, rows: usize, k: usize, mn_major: bool) -> Vec<MmaSharedMemoryLayoutPattern> {
    use MmaSharedMemoryLayoutPattern::*;
    let bytes = ty.bytes();
    let list = if mn_major {
        [MN_NO_SW_INTERLEAVED, MN_SW32, MN_SW64, MN_SW128]
    } else {
        [K_NO_SW_INTERLEAVED, K_SW32, K_SW64, K_SW128]
    };
    let (contiguous, other) = if mn_major { (rows, k) } else { (k, rows) };
    list.into_iter()
        .zip([16, 32, 64, 128])
        .filter(|&(_, w)| (contiguous * bytes).is_multiple_of(w) && other.is_multiple_of(8))
        .map(|(a, _)| a)
        .collect()
}

fn operand_layout<T: Numeric>(kind: MmaSharedMemoryLayoutPattern, mn: usize, k: usize) -> ComposedLayout {
    let atom = tcgen05::make_smem_layout_atom::<T>(kind);
    if kind.major_mode() == MN_Major_Or_K_Major::K_Major {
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
    a_atom: MmaSharedMemoryLayoutPattern,
    b_atom: MmaSharedMemoryLayoutPattern,
}

const LANE: i32 = 1 << 16;

fn build<TA: Numeric, TB: Numeric, TC: Numeric>(name: &str, op: MmaAtom, s: Shape) -> Kernel {
    let Shape { m, n, k, accumulate, a_atom, b_atom } = s;
    let kb = op.shape_mnk()[2];
    let half = TC::DTYPE.bits() == 16;
    Kernel::builder(name).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let a = param_tensor_aligned::<TA>("a", Layout::new((m, k), (k, 1)), 16);
        let b = param_tensor_aligned::<TB>("b", Layout::new((n, k), (k, 1)), 16);
        let c = global_parameter_tensor::<u32>("c", Layout::new((m, n), (n, 1)));
        let d = global_parameter_tensor::<u32>("d", Layout::new((m, n), (n, 1)));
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
        let thr = mma.create_mma_thread_view(0);
        let (fa, fb) =
            (mma.make_fragment_a(&thr.create_thread_view_a(&sa)), mma.make_fragment_b(&thr.create_thread_view_b(&sb)));
        let tmem = retrieve_tmem_ptr::<TC>(16, &slot);
        let acc = make_tensor(tmem.clone(), mma.make_fragment_c::<TC>(&mma.partition_shape_c((m, n))).layout().clone());
        if_(warp_idx().eq(0), || {
            let mut mma = mma.clone();
            mma.set(Field::ACCUMULATE, accumulate);
            for j in 0..k / kb {
                gemm(&mma, &acc, &fa.slice((.., .., j)), &fb.slice((.., .., j)), &acc);
                mma.set(Field::ACCUMULATE, true);
            }
            if_(elect_one(), || tcgen05::commit(&mbar, None, MmaNumberOfBlocksInvolved::ONE));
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
fn atom(
    ta: DType,
    tb: DType,
    tc: DType,
    m: usize,
    n: usize,
    am: MN_Major_Or_K_Major,
    bm: MN_Major_Or_K_Major,
) -> MmaAtom {
    let (one, s) = (MmaNumberOfBlocksInvolved::ONE, TMEM_or_SMEM::SMEM);
    match ta {
        DType::F16 | DType::BF16 => BlackwellMmaF16BF16Op::new(ta, tc, (m, n), one, s, am, bm).into(),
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
    let tile = Tile { a: ta, b: tb, acc: tc, m, n, k, k_inst, accumulate, values: mode, ext: None };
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
    let atom = MmaSharedMemoryLayoutPattern::K_NO_SW_INTERLEAVED;
    let shape = Shape { m: 128, n: 16, k, accumulate: true, a_atom: atom, b_atom: atom };
    (kernel("recorded_tcgen05", (ab.0, ab.1, acc), shape), LaunchConfig::new([1, 1, 1], [128, 1, 1]), k)
}

// ---------------------------------------------------------------------------------------
// The extended families (`CUTE_RS_RANDOM_TCGEN05_FORMS=all`).
// ---------------------------------------------------------------------------------------

/// What a kernel of the extended families adds to a [`Tile`].
#[derive(Clone, Copy, Debug)]
pub struct Ext {
    /// The instruction's `.kind`: `f16`, `tf32`, `f8f6f4`, `i8`, `mxf8f6f4`, `mxf4` or
    /// `mxf4nvf4`.
    pub kind: &'static str,
    /// A in tensor memory (staged there with `tcgen05.st`) rather than shared memory.
    pub a_tmem: bool,
    /// A CTA pair (`cta_group::2`, a cluster of two).
    pub pair: bool,
    pub a_mn: bool,
    pub b_mn: bool,
    /// The scale factors' type and vector size (K elements per factor) of a block-scaled kind.
    pub scale: Option<(DType, usize)>,
}

impl Ext {
    /// Whether FP4 operands are packed two per byte (`.kind::mxf4`, `mxf4nvf4`) rather than
    /// in the padded image of `.kind::f8f6f4` and `mxf8f6f4`.
    pub fn packed(&self) -> bool {
        matches!(self.kind, "mxf4" | "mxf4nvf4")
    }
}

/// The scale factors of a block-scaled kernel: SFA `(M, S)` and SFB `(N, S)` bytes, row-major,
/// `S` the factors of a row over the whole K (k-block `j` uses factors `j nsf` to
/// `j nsf + nsf - 1`, `nsf` = the instruction's K over the vector size).
pub const ARG_SFA: usize = 4;
pub const ARG_SFB: usize = 5;

/// The TMEM column of A (in tensor memory) and of the scale factors: D takes columns 0 to
/// 255 at most.
const A_COL: usize = 256;
const SFA_COL: usize = 256;
const SFB_COL: usize = 272;

/// How an operand is held in its global buffer, row by row (K contiguous): `Plain` one
/// element of `bytes` bytes after another, `Padded` the padded image of FP6 and FP4 under
/// `.kind::f8f6f4` and `mxf8f6f4` (each 16 values packed, low bits first, into the start of a
/// 16-byte slot: one byte of address per element), `Packed` FP4 two per byte, low nibble
/// first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Enc {
    Plain(usize),
    Padded(usize),
    Packed,
}

pub fn encoding(ty: DType, packed: bool) -> Enc {
    match ty.bits() {
        4 if packed => Enc::Packed,
        4 | 6 => Enc::Padded(ty.bits()),
        _ => Enc::Plain(mem_type(ty).bytes()),
    }
}

/// The codes of `count` elements from their global bytes.
pub fn codes(enc: Enc, bytes: &[u8], count: usize) -> Vec<u64> {
    (0..count)
        .map(|i| match enc {
            Enc::Plain(b) => {
                let mut x = [0u8; 8];
                x[..b].copy_from_slice(&bytes[i * b..(i + 1) * b]);
                u64::from_le_bytes(x)
            }
            Enc::Padded(w) => {
                let (slot, j) = (i / 16 * 16, i % 16);
                (0..w).fold(0u64, |acc, bit| {
                    let at = w * j + bit;
                    acc | u64::from(bytes[slot + at / 8] >> (at % 8) & 1) << bit
                })
            }
            Enc::Packed => u64::from(bytes[i / 2] >> (4 * (i % 2)) & 0xf),
        })
        .collect()
}

/// The global bytes of the element codes `c`.
fn image(enc: Enc, c: &[u64]) -> Vec<u8> {
    match enc {
        Enc::Plain(b) => c.iter().flat_map(|&x| x.to_le_bytes()[..b].to_vec()).collect(),
        Enc::Padded(w) => c
            .chunks(16)
            .flat_map(|g| {
                let mut slot = [0u8; 16];
                for (i, &x) in g.iter().enumerate() {
                    for bit in 0..w {
                        let at = w * i + bit;
                        slot[at / 8] |= ((x >> bit) as u8 & 1) << (at % 8);
                    }
                }
                slot
            })
            .collect(),
        Enc::Packed => c.chunks(2).map(|p| (p[0] | p[1] << 4) as u8).collect(),
    }
}

/// `count` FP6 or FP4 codes of `ty` by `mode` (every code is a finite value).
fn narrow_codes(ty: DType, count: usize, mode: &str, density: u64, rng: &mut Rng) -> Vec<u64> {
    let mask = (1u64 << ty.bits()) - 1;
    let small = |k: i32| -> u64 {
        let f = k as f32;
        u64::from(match ty {
            DType::F6E2M3FN => F6E2M3FN::from_f32(f).0,
            DType::F6E3M2FN => F6E3M2FN::from_f32(f).0,
            _ => F4E2M1FN::from_f32(f).0,
        })
    };
    (0..count)
        .map(|_| match mode {
            "small integers" => small(rng.below(7) as i32 - 3),
            // The largest and smallest magnitudes and the zeros, or any code.
            "edge values" if rng.chance(50) => {
                let top = mask >> 1;
                rng.pick(&[0, 1, top, top - 1, mask, (mask >> 1) + 1, (mask >> 1) + 2])
            }
            "edge values" => rng.next() & mask,
            _ if !rng.chance(density) => 0,
            _ => rng.next() & mask,
        })
        .collect()
}

/// `count` operand codes of `ty`.
fn operand(ty: DType, count: usize, mode: &str, density: u64, rng: &mut Rng) -> Vec<u64> {
    if ty.bits() < 8 {
        return narrow_codes(ty, count, mode, density, rng);
    }
    codes(Enc::Plain(mem_type(ty).bytes()), &data(mem_type(ty), count, mode, density, rng), count)
}

/// `count` scale-factor codes of `sf` (UE8M0, or UE4M3 without its sign bit): powers of two
/// near 1 for small integers (so that the sums stay exact), any finite code for finite values,
/// and among the edge values the extremes and NaN (UE8M0 0xff, UE4M3 0x7f).
fn scale_codes(sf: DType, count: usize, mode: &str, rng: &mut Rng) -> Vec<u8> {
    let e8 = sf == DType::F8E8M0FNU;
    (0..count)
        .map(|_| match mode {
            "small integers" => {
                let e = rng.below(5) as i32 - 2;
                if e8 { (127 + e) as u8 } else { (0x38 + 8 * e) as u8 }
            }
            "edge values" if rng.chance(40) => {
                if e8 {
                    rng.pick(&[0x00, 0x01, 0x7f, 0x80, 0xfe, 0xff])
                } else {
                    rng.pick(&[0x00, 0x01, 0x07, 0x08, 0x38, 0x7e, 0x7f])
                }
            }
            _ if e8 => (127 + rng.below(41) as i32 - 20) as u8,
            _ => (rng.next() % 0x7f) as u8,
        })
        .collect()
}

#[derive(Clone, Copy)]
struct ExtShape {
    m: usize,
    n: usize,
    k: usize,
    accumulate: bool,
    a_atom: MmaSharedMemoryLayoutPattern,
    b_atom: MmaSharedMemoryLayoutPattern,
    ext: Ext,
}

/// The shared-memory layout atoms of an operand of `rows` rows and `k` elements of `bits`
/// bits each in memory (the padded image: 8).
fn atoms_bits(bits: usize, rows: usize, k: usize, mn_major: bool) -> Vec<MmaSharedMemoryLayoutPattern> {
    use MmaSharedMemoryLayoutPattern::*;
    let list = if mn_major {
        [MN_NO_SW_INTERLEAVED, MN_SW32, MN_SW64, MN_SW128]
    } else {
        [K_NO_SW_INTERLEAVED, K_SW32, K_SW64, K_SW128]
    };
    let (contiguous, other) = if mn_major { (rows, k) } else { (k, rows) };
    list.into_iter()
        .zip([16, 32, 64, 128])
        .filter(|&(_, w)| (contiguous * bits).is_multiple_of(8 * w) && other.is_multiple_of(8))
        .map(|(a, _)| a)
        .collect()
}

/// Copy rows `row0..row0 + rows` of the row-major global `g` into the shared `(rows, k)`
/// tile `s`, by 128 threads.
fn fill_rows<T: Numeric>(s: &Tensor<T>, g: &Tensor<T>, row0: Int32, rows: usize, k: usize) {
    let t = thread_idx().x;
    for_range(0, (rows * k).div_ceil(128) as i32, 1, |j| {
        let idx = j * 128 + t;
        let (r, c) = (idx % rows as i32, idx / rows as i32);
        if_(idx.lt((rows * k) as i32), || s.store((r, c), g.load((row0 + r, c))));
    });
}

fn sync(pair: bool) {
    if pair {
        cluster_arrive();
        cluster_wait();
    } else {
        sync_threads();
    }
}

/// An extended-family kernel: as [`build`], with A in tensor memory, a CTA pair, the padded
/// FP6/FP4 image, packed FP4 and scale factors. `TA` and `TB` are the shared-memory element
/// types (Uint8 for the padded image; with A in tensor memory, `TA` is A's type), `S` the
/// scale factors' (Uint8 when there are none).
fn build_ext<TA: Numeric, TB: Numeric, TC: Numeric, S: Numeric>(
    name: &str,
    op: MmaAtom,
    ta: DType,
    tb: DType,
    s: ExtShape,
) -> Kernel {
    let ExtShape { m, n, k, accumulate, a_atom, b_atom, ext } = s;
    let kb = op.shape_mnk()[2];
    let half = TC::DTYPE.bits() == 16;
    let pair = ext.pair;
    let v = if pair { 2 } else { 1 };
    let (ma, nb) = (m / v, n / v);
    let group = if pair { MmaNumberOfBlocksInvolved::TWO } else { MmaNumberOfBlocksInvolved::ONE };
    let packed = ext.packed();
    let (ea, eb) = (encoding(ta, packed), encoding(tb, packed));
    let nsf = ext.scale.map_or(0, |(_, vec)| kb / vec);
    let s_row = nsf * (k / kb);
    let a_words = k * ta.bits() / 32;
    Kernel::builder(name).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        // The arguments: A, B, C, D, then SFA and SFB.
        let ga_words = ext.a_tmem.then(|| global_parameter_tensor::<u32>("a", Layout::new((m, a_words), (a_words, 1))));
        let ga_packed = (!ext.a_tmem && ea == Enc::Packed)
            .then(|| param_tensor_aligned::<u8>("a", Layout::new((m, k / 2), (k / 2, 1)), 16));
        let ga = (!ext.a_tmem && ea != Enc::Packed)
            .then(|| param_tensor_aligned::<TA>("a", Layout::new((m, k), (k, 1)), 16));
        let gb_packed =
            (eb == Enc::Packed).then(|| param_tensor_aligned::<u8>("b", Layout::new((n, k / 2), (k / 2, 1)), 16));
        let gb = (eb != Enc::Packed).then(|| param_tensor_aligned::<TB>("b", Layout::new((n, k), (k, 1)), 16));
        let c = global_parameter_tensor::<u32>("c", Layout::new((m, n), (n, 1)));
        let d = global_parameter_tensor::<u32>("d", Layout::new((m, n), (n, 1)));
        let sf = ext.scale.map(|_| {
            (
                global_parameter_tensor::<u8>("sfa", Layout::new((m, s_row), (s_row, 1))),
                global_parameter_tensor::<u8>("sfb", Layout::new((n, s_row), (s_row, 1))),
            )
        });
        let mut mma = make_tiled_mma(op.clone(), Layout::col_major((1, 1, 1)));
        let sa = (!ext.a_tmem).then(|| make_smem_tensor_aligned::<TA>(operand_layout::<TA>(a_atom, ma, k), 1024));
        let sb = make_smem_tensor_aligned::<TB>(operand_layout::<TB>(b_atom, nb, k), 1024);
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        let warp = make_warp_uniform(warp_idx());
        let rank = if pair { block_idx_in_cluster() } else { Int32::from(0) };
        // This CTA's rows of A and B.
        if let (Some(sa), Some(g)) = (&sa, &ga) {
            fill_rows(sa, g, rank * ma as i32, ma, k);
        }
        if let (Some(sa), Some(g)) = (&sa, &ga_packed) {
            fill_rows(&sa.recast::<u8>(), g, rank * ma as i32, ma, k / 2);
        }
        if let Some(g) = &gb {
            fill_rows(&sb, g, rank * nb as i32, nb, k);
        }
        if let Some(g) = &gb_packed {
            fill_rows(&sb.recast::<u8>(), g, rank * nb as i32, nb, k / 2);
        }
        fence_view_async_shared();
        if_(warp.eq(0), || alloc_tmem(512, &slot, pair.then_some(true), Arch::Sm100a));
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync(pair);
        // The row of D each lane holds, its first column and the columns (the data-path
        // layouts: D for M = 128, F for M = 64 at lane 0, A for a pair's M = 256 and B for its
        // M = 128); with M = 64 lanes 16 to 31 of each warp hold nothing.
        let w = warp % 4;
        let l = lane_idx();
        let lane = w * 32 + l;
        let (row, col0, ncols) = match (pair, m) {
            (false, 64) => (w * 16 + l % 16, Int32::from(0), n),
            (false, _) => (lane, Int32::from(0), n),
            (true, 256) => (rank * 128 + lane, Int32::from(0), n),
            (true, _) => (rank * 64 + lane % 64, (lane / 64) * (n / 2) as i32, n / 2),
        };
        let live = |f: &dyn Fn()| if !pair && m == 64 { if_(l.lt(16), f) } else { f() };
        let words = retrieve_tmem_ptr::<u32>(16, &slot) + w * (32 * LANE);
        let at = |col: usize, cols: usize| {
            make_tensor(words.clone() + col as i32, Layout::from_modes([Layout::new((cols, 32), (1, LANE as usize))]))
        };
        let zero = Uint32::from(0u32);
        let masked = |x: Uint32| if !pair && m == 64 { select(l.lt(16), x, zero) } else { x };
        for j in 0..ncols / 8 {
            let frag = make_fragment::<u32>(8);
            for e in 0..8 {
                frag.store(e, masked(c.load((row, col0 + (8 * j + e) as i32))));
            }
            copy(&make_copy_atom::<u32>(St32x32bOp::new(Repetition::X8)), &frag, &at(8 * j, 8));
        }
        // A in tensor memory: row r in D's lane of row r, its K elements packed into 32-bit
        // columns, the first in the low bits; k-block j in the 8 columns from A_COL + 8 j.
        if let Some(g) = &ga_words {
            for j in 0..k / kb {
                let frag = make_fragment::<u32>(8);
                for e in 0..8 {
                    frag.store(e, masked(g.load((row, (8 * j + e) as i32))));
                }
                copy(&make_copy_atom::<u32>(St32x32bOp::new(Repetition::X8)), &frag, &at(A_COL + 8 * j, 8));
            }
        }
        // The scale factors, where a B200 reads them (`sf_used` in src/sim/exec/umma.rs): each
        // 32-lane sub-partition holds the factors of the rows of A (in the CTA) and the
        // columns of B (for a pair's M = 128, of its half of N) that the lanes of D in it
        // need, index `i` at lane `i % 32` and column `i / 32`. Written in every
        // sub-partition, factor `b` of k-block `j` in byte `b`, the k-blocks in regions of 4
        // (SFA) and `gb` (SFB) columns.
        if let Some((gsfa, gsfb)) = &sf {
            let rows_b = if pair && m == 128 { n / 2 } else { n };
            let gb = (rows_b.div_ceil(32)).max(4);
            let b_off = if pair && m == 128 { select(w.ge(2), (n / 2) as i32, 0) } else { Int32::from(0) };
            let word = |g: &Tensor<u8>, rows: usize, base: Int32, i: Int32, j: usize| -> Uint32 {
                let ok = i.lt(rows as i32);
                let r = base + select(ok, i, 0);
                let mut x = zero;
                for b in 0..nsf {
                    let byte = g.load((r, (j * nsf + b) as i32)).to::<u32>();
                    x = x | (byte << Uint32::from((8 * b) as u32));
                }
                select(ok, x, zero)
            };
            for j in 0..k / kb {
                let frag = make_fragment::<u32>(4);
                for col in 0..4usize {
                    frag.store(col, word(gsfa, ma, rank * ma as i32, Int32::from(32 * col as i32) + l, j));
                }
                copy(&make_copy_atom::<u32>(St32x32bOp::new(Repetition::X4)), &frag, &at(SFA_COL + 4 * j, 4));
                // A column at a time: `gb` need not be a power of two.
                for col in 0..gb {
                    let frag = make_fragment::<u32>(1);
                    frag.store(0, word(gsfb, rows_b, b_off, Int32::from(32 * col as i32) + l, j));
                    copy(
                        &make_copy_atom::<u32>(St32x32bOp::new(Repetition::X1)),
                        &frag,
                        &at(SFB_COL + gb * j + col, 1),
                    );
                }
            }
        }
        fence_view_async_tmem_store();
        sync(pair);
        let tmem = retrieve_tmem_ptr::<TC>(16, &slot);
        let acc = make_tensor(tmem.clone(), mma.make_fragment_c::<TC>(&mma.partition_shape_c((m, n))).layout().clone());
        let fa = sa.as_ref().map(|sa| mma.make_fragment_a(&tiled_divide(sa, (ma, kb))));
        let fb = mma.make_fragment_b(&tiled_divide(&sb, (nb, kb)));
        let ta_layout =
            ext.a_tmem.then(|| mma.make_tmem_fragment_a::<TA>(&mma.partition_shape_a((m, kb))).layout().clone());
        let tmem_a = retrieve_tmem_ptr::<TA>(16, &slot);
        let tmem_sf = retrieve_tmem_ptr::<S>(16, &slot);
        let gb_cols = (if pair && m == 128 { n / 2 } else { n }).div_ceil(32).max(4);
        if_(warp.eq(0) & rank.eq(0), || {
            mma.set(Field::ACCUMULATE, accumulate);
            for j in 0..k / kb {
                let bj = fb.slice((.., .., j));
                match (&fa, &ta_layout) {
                    (_, Some(layout)) => {
                        let per_col = 32 / TA::DTYPE.bits();
                        let aj = make_tensor(tmem_a.clone() + ((A_COL + 8 * j) * per_col) as i32, layout.clone());
                        gemm(&mma, &acc, &aj.slice((.., .., 0)), &bj, &acc);
                    }
                    (Some(fa), None) if ext.scale.is_some() => {
                        let sfa = make_tensor(tmem_sf.clone() + (4 * (SFA_COL + 4 * j)) as i32, Layout::col_major(1));
                        let sfb =
                            make_tensor(tmem_sf.clone() + (4 * (SFB_COL + gb_cols * j)) as i32, Layout::col_major(1));
                        gemm(&mma, &acc, (&fa.slice((.., .., j)), &sfa), (&bj, &sfb), &acc);
                    }
                    (Some(fa), None) => gemm(&mma, &acc, &fa.slice((.., .., j)), &bj, &acc),
                    (None, None) => unreachable!(),
                }
                mma.set(Field::ACCUMULATE, true);
            }
            let mask = pair.then(|| Int16::from(0b11i16));
            if_(elect_one(), || tcgen05::commit(&mbar, mask, group));
        });
        mbarrier_wait(&mbar, 0);
        for j in 0..ncols / 8 {
            let frag = make_fragment::<u32>(8);
            copy(&make_copy_atom::<u32>(Ld32x32bOp::new(Repetition::X8)), &at(8 * j, 8), &frag);
            fence_view_async_tmem_load();
            live(&|| {
                for e in 0..8 {
                    let x = frag.load(e);
                    let x = if half { x & Uint32::from(0xffffu32) } else { x };
                    d.store((row, col0 + (8 * j + e) as i32), x);
                }
            });
        }
        sync(pair);
        if_(warp.eq(0), || {
            relinquish_tmem_alloc_permit(pair.then_some(true));
            dealloc_tmem(&tmem, 512, pair.then_some(true), Arch::Sm100a)
        });
    })
}

/// The MMA atom of an extended-family kernel.
fn ext_atom(ta: DType, tb: DType, tc: DType, s: &ExtShape) -> MmaAtom {
    let ext = s.ext;
    let group = if ext.pair { MmaNumberOfBlocksInvolved::TWO } else { MmaNumberOfBlocksInvolved::ONE };
    let src = if ext.a_tmem { TMEM_or_SMEM::TMEM } else { TMEM_or_SMEM::SMEM };
    let (am, bm) = (s.a_atom.major_mode(), s.b_atom.major_mode());
    let am = if ext.a_tmem { MN_Major_Or_K_Major::K_Major } else { am };
    let mn = (s.m, s.n);
    match ext.kind {
        "f16" => BlackwellMmaF16BF16Op::new(ta, tc, mn, group, src, am, bm).into(),
        "tf32" => MmaTF32Op::new(mn, group, src, am, bm).into(),
        "i8" => MmaI8Op::new(ta, mn, group, src, am, bm).into(),
        "f8f6f4" => MmaF8F6F4Op::new(ta, tb, tc, mn, group, src, am, bm).into(),
        "mxf8f6f4" => MmaMXF8F6F4Op::new(ta, tb, mn, group, src, am, bm).into(),
        "mxf4" => MmaMXF4Op::new(mn, group, src).into(),
        "mxf4nvf4" => MmaMXF4NVF4Op::new(ext.scale.unwrap().0, mn, group, src).into(),
        other => unreachable!("no tcgen05 kind {other}"),
    }
}

/// The Rust type an operand takes in shared memory (or, in tensor memory, A's own).
fn rust_type(ty: DType, enc: Enc) -> &'static str {
    match (enc, ty) {
        (Enc::Padded(_), _) => "u8",
        (Enc::Packed, _) => "F4",
        (_, DType::F16) => "F16",
        (_, DType::BF16) => "BF16",
        (_, DType::TF32) => "f32",
        (_, DType::F8E4M3FN) => "E4M3",
        (_, DType::F8E5M2) => "E5M2",
        (_, DType::I8) => "i8",
        (_, DType::U8) => "u8",
        (_, other) => unreachable!("no tcgen05 operand type {other:?}"),
    }
}

fn kernel_ext(name: &str, (ta, tb, tc): (DType, DType, DType), s: ExtShape) -> Kernel {
    let op = ext_atom(ta, tb, tc, &s);
    let packed = s.ext.packed();
    let key = (rust_type(ta, encoding(ta, packed)), rust_type(tb, encoding(tb, packed)), tc, s.ext.scale.map(|x| x.0));
    macro_rules! dispatch {
        ($($a:literal, $b:literal, $c:ident, $s:pat => $ta:ty, $tb:ty, $tc:ty, $ts:ty;)*) => {
            match key {
                $(($a, $b, DType::$c, $s) => build_ext::<$ta, $tb, $tc, $ts>(name, op, ta, tb, s),)*
                other => unreachable!("not a combination of the extended generator: {other:?}"),
            }
        };
    }
    dispatch! {
        // Dense: A in tensor memory, CTA pairs, and (with "u8") FP6 and FP4 in the padded image.
        "F16", "F16", F32, None => F16, F16, f32, u8;
        "F16", "F16", F16, None => F16, F16, F16, u8;
        "BF16", "BF16", F32, None => BF16, BF16, f32, u8;
        "f32", "f32", F32, None => f32, f32, f32, u8;
        "i8", "i8", I32, None => i8, i8, i32, u8;
        "u8", "u8", I32, None => u8, u8, i32, u8;
        "E4M3", "E4M3", F32, None => F8E4M3FN, F8E4M3FN, f32, u8;
        "E4M3", "E5M2", F32, None => F8E4M3FN, F8E5M2, f32, u8;
        "E4M3", "u8", F32, None => F8E4M3FN, u8, f32, u8;
        "E5M2", "E4M3", F32, None => F8E5M2, F8E4M3FN, f32, u8;
        "E5M2", "E5M2", F32, None => F8E5M2, F8E5M2, f32, u8;
        "E5M2", "u8", F32, None => F8E5M2, u8, f32, u8;
        "u8", "E4M3", F32, None => u8, F8E4M3FN, f32, u8;
        "u8", "E5M2", F32, None => u8, F8E5M2, f32, u8;
        "u8", "u8", F32, None => u8, u8, f32, u8;
        "E4M3", "E4M3", F16, None => F8E4M3FN, F8E4M3FN, F16, u8;
        "E4M3", "E5M2", F16, None => F8E4M3FN, F8E5M2, F16, u8;
        "E4M3", "u8", F16, None => F8E4M3FN, u8, F16, u8;
        "E5M2", "E4M3", F16, None => F8E5M2, F8E4M3FN, F16, u8;
        "E5M2", "E5M2", F16, None => F8E5M2, F8E5M2, F16, u8;
        "E5M2", "u8", F16, None => F8E5M2, u8, F16, u8;
        "u8", "E4M3", F16, None => u8, F8E4M3FN, F16, u8;
        "u8", "E5M2", F16, None => u8, F8E5M2, F16, u8;
        "u8", "u8", F16, None => u8, u8, F16, u8;
        // Block-scaled.
        "E4M3", "E4M3", F32, Some(DType::F8E8M0FNU) => F8E4M3FN, F8E4M3FN, f32, F8E8M0FNU;
        "E4M3", "E5M2", F32, Some(DType::F8E8M0FNU) => F8E4M3FN, F8E5M2, f32, F8E8M0FNU;
        "E4M3", "u8", F32, Some(DType::F8E8M0FNU) => F8E4M3FN, u8, f32, F8E8M0FNU;
        "E5M2", "E4M3", F32, Some(DType::F8E8M0FNU) => F8E5M2, F8E4M3FN, f32, F8E8M0FNU;
        "E5M2", "E5M2", F32, Some(DType::F8E8M0FNU) => F8E5M2, F8E5M2, f32, F8E8M0FNU;
        "E5M2", "u8", F32, Some(DType::F8E8M0FNU) => F8E5M2, u8, f32, F8E8M0FNU;
        "u8", "E4M3", F32, Some(DType::F8E8M0FNU) => u8, F8E4M3FN, f32, F8E8M0FNU;
        "u8", "E5M2", F32, Some(DType::F8E8M0FNU) => u8, F8E5M2, f32, F8E8M0FNU;
        "u8", "u8", F32, Some(DType::F8E8M0FNU) => u8, u8, f32, F8E8M0FNU;
        "F4", "F4", F32, Some(DType::F8E8M0FNU) => F4E2M1FN, F4E2M1FN, f32, F8E8M0FNU;
        "F4", "F4", F32, Some(DType::F8E4M3FN) => F4E2M1FN, F4E2M1FN, f32, F8E4M3FN;
    }
}

/// The operand formats of `.kind::f8f6f4` and `mxf8f6f4`.
const F8F6F4: [DType; 5] = [DType::F8E4M3FN, DType::F8E5M2, DType::F6E2M3FN, DType::F6E3M2FN, DType::F4E2M1FN];

/// A kernel of the extended families, from `rng` (`CUTE_RS_RANDOM_TCGEN05_FORMS=all`), with
/// its launch, arguments (A, B, C, D, then SFA and SFB for a block-scaled kind) and what it
/// computes. Four families, each `D = C + A B^T` as [`generate`] with the same value modes:
///
/// * block-scaled (35 in 100): `.kind::mxf8f6f4` (any pair of the five formats, FP6 and FP4
///   from the padded image, 8-bit operands K- or MN-major), `mxf4` (UE8M0 factors) and
///   `mxf4nvf4` (UE4M3 or UE8M0, 16 K elements per factor), M = 128 on one CTA or (one in
///   four) M = 128 or 256 on a CTA pair, the factors staged with `tcgen05.st` where a B200
///   reads them;
/// * `.kind::f8f6f4` with an FP6 or FP4 operand (20 in 100), M = 64 or 128;
/// * A in tensor memory (25 in 100), the dense kinds of [`KINDS`], M = 64 or 128;
/// * a CTA pair (20 in 100), the dense kinds of [`KINDS`], M = 128 or 256.
///
/// The simulator has no fitted B200 rule for these forms: its block-scaled D is a Float32 sum
/// in order of K under every model, and the dense ones take the `Blackwell` rule fitted to the
/// dense kernels (FP6, FP4 and A in tensor memory untested against it). Their runs are there to
/// collect the operands, factors and results a fit needs ([`super::triage::tcgen05_samples`]).
/// Under `CUTE_RS_SIM_MMA=blackwell` the simulator panics on the FP6/FP4 `.kind::f8f6f4`
/// kernels (its tensor-core rule, `tensor_core_dot` in src/sim/float.rs, has no FP6 or FP4
/// format): run these families under the default model, as the first sm_100a run was; the
/// random-kernel test counts such a panic as one failure and goes on with the others.
///
/// N is a multiple of 16 (of 8 for M = 64, but 16 for an 8-bit MN-major B or Int8) and of 32
/// for a pair: the steps C++ CuTe and CuTe DSL both accept, so that no kernel depends on a
/// disputed step (`tests/gpu_tcgen05_n_steps.rs` probes those). Not generated: FP6 or FP4 A
/// in tensor memory and the sparse kinds (not modelled with A in tensor memory), a block-scaled
/// A in tensor memory, and an M = 64 D or A at lane 16.
pub fn generate_ext(name: &str, rng: &mut Rng) -> (Kernel, LaunchConfig, Vec<KernelArg>, Tile) {
    let family = rng.below(100);
    let (scaled, narrow, a_tmem, pair) =
        (family < 35, (35..55).contains(&family), (55..80).contains(&family), family >= 80);
    let pair = pair || (scaled && rng.chance(25));
    let (kind, ta, tb, tc, scale) = if scaled {
        match rng.below(10) {
            0..5 => ("mxf8f6f4", rng.pick(&F8F6F4), rng.pick(&F8F6F4), DType::F32, Some((DType::F8E8M0FNU, 32))),
            5..7 => ("mxf4", DType::F4E2M1FN, DType::F4E2M1FN, DType::F32, Some((DType::F8E8M0FNU, 32))),
            _ => {
                let sf = if rng.chance(70) { DType::F8E4M3FN } else { DType::F8E8M0FNU };
                ("mxf4nvf4", DType::F4E2M1FN, DType::F4E2M1FN, DType::F32, Some((sf, 16)))
            }
        }
    } else if narrow {
        let narrow = [DType::F6E2M3FN, DType::F6E3M2FN, DType::F4E2M1FN];
        let (a, b) = match rng.below(3) {
            0 => (rng.pick(&narrow), rng.pick(&F8F6F4)),
            1 => (rng.pick(&F8F6F4), rng.pick(&narrow)),
            _ => (rng.pick(&narrow), rng.pick(&narrow)),
        };
        ("f8f6f4", a, b, rng.pick(&[DType::F32, DType::F16]), None)
    } else {
        let (a, b, c) = rng.pick(&KINDS);
        let kind = match a {
            DType::F16 | DType::BF16 => "f16",
            DType::TF32 => "tf32",
            DType::I8 | DType::U8 => "i8",
            _ => "f8f6f4",
        };
        (kind, a, b, c, None)
    };
    let k_inst = match kind {
        "mxf4" | "mxf4nvf4" => 64,
        _ if ta == DType::TF32 => 8,
        _ if ta.bits() <= 8 => 32,
        _ => 16,
    };
    let k = k_inst * rng.pick(&[1, 1, 1, 2, 4]);
    let m = match (pair, scaled) {
        (true, _) => rng.pick(&[128, 256]),
        (false, true) => 128,
        (false, false) if ta.is_int() || rng.chance(70) => 128,
        _ => 64,
    };
    let eight = |t: DType| t.bits() == 8;
    // MN-major for 16-bit operands (as `generate`) and 8-bit ones of `.kind::mxf8f6f4`.
    let may_mn = |t: DType| t.bits() == 16 || (kind == "mxf8f6f4" && eight(t));
    let a_mn = !a_tmem && may_mn(ta) && rng.chance(30);
    let b_mn = may_mn(tb) && rng.chance(30);
    let step = match (pair, m) {
        (true, _) => 32,
        (false, 64) if ta.is_int() || (b_mn && eight(tb)) => 16,
        (false, 64) => 8,
        _ => 16,
    };
    let n = match rng.below(10) {
        0..6 => step * rng.range(1, 4),
        6..9 => (16 * rng.range(3, 8)).next_multiple_of(step),
        _ => rng.pick(&[192, 256]),
    };
    let packed = matches!(kind, "mxf4" | "mxf4nvf4");
    let v = if pair { 2 } else { 1 };
    let pick_atom = |rng: &mut Rng, ty: DType, rows: usize, mn: bool| {
        let bits = if ty.bits() < 8 && !packed { 8 } else { mem_type(ty).bits() };
        let list = atoms_bits(bits, rows, k, mn);
        if list.is_empty() { None } else { Some(rng.pick(&list)) }
    };
    let a_atom = if a_tmem {
        MmaSharedMemoryLayoutPattern::K_NO_SW_INTERLEAVED
    } else {
        pick_atom(rng, ta, m / v, a_mn).or_else(|| pick_atom(rng, ta, m / v, false)).unwrap()
    };
    let b_atom = pick_atom(rng, tb, n / v, b_mn).or_else(|| pick_atom(rng, tb, n / v, false)).unwrap();
    let accumulate = !rng.chance(10);
    let mode = match rng.below(10) {
        0..2 => "small integers",
        2..4 => "edge values",
        4..7 => "finite values",
        _ => "sparse finite values",
    };
    let density = if mode == "sparse finite values" { rng.pick(&[5, 10, 20, 35]) } else { 100 };
    let ext = Ext {
        kind,
        a_tmem,
        pair,
        a_mn: a_atom.major_mode() == MN_Major_Or_K_Major::MN_Major,
        b_mn: b_atom.major_mode() == MN_Major_Or_K_Major::MN_Major,
        scale,
    };
    let shape = ExtShape { m, n, k, accumulate, a_atom, b_atom, ext };
    let kernel = kernel_ext(name, (ta, tb, tc), shape);
    let c_mode = if mode == "sparse finite values" && rng.chance(50) { "sparse finite values" } else { mode };
    let w = tc.bytes();
    let c: Vec<u8> = data(tc, m * n, c_mode, density, rng)
        .chunks(w)
        .flat_map(|e| {
            let mut x = [0u8; 4];
            x[..w].copy_from_slice(e);
            x
        })
        .collect();
    let (ea, eb) = (encoding(ta, packed), encoding(tb, packed));
    let a = image(ea, &operand(ta, m * k, mode, density, rng));
    let b = image(eb, &operand(tb, n * k, mode, density, rng));
    // The argument types the kernel declares: A's words in tensor memory, the bytes of an
    // image, or the operand type.
    let elem = |ty: DType, enc: Enc| match enc {
        Enc::Plain(_) => mem_type(ty),
        _ => DType::U8,
    };
    let mut args = vec![
        KernelArg::Bytes { elem: if a_tmem { DType::U32 } else { elem(ta, ea) }, data: a },
        KernelArg::Bytes { elem: elem(tb, eb), data: b },
        KernelArg::Bytes { elem: DType::U32, data: c },
        KernelArg::Bytes { elem: DType::U32, data: vec![0xa5; m * n * 4] },
    ];
    if let Some((sf, vec)) = scale {
        let s_row = k / vec;
        args.push(KernelArg::Bytes { elem: DType::U8, data: scale_codes(sf, m * s_row, mode, rng) });
        args.push(KernelArg::Bytes { elem: DType::U8, data: scale_codes(sf, n * s_row, mode, rng) });
    }
    let tile = Tile { a: ta, b: tb, acc: tc, m, n, k, k_inst, accumulate, values: mode, ext: Some(ext) };
    let cfg = if pair {
        LaunchConfig::new([2, 1, 1], [128, 1, 1]).with_cluster([2, 1, 1])
    } else {
        LaunchConfig::new([1, 1, 1], [128, 1, 1])
    };
    (kernel, cfg, args, tile)
}
