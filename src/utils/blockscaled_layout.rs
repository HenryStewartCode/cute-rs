// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause
//
// Portions of this file are ported from NVIDIA CUTLASS 4.8.1:
//   include/cutlass/detail/sm100_blockscaled_layout.hpp
//   (Sm1xxBlockScaledBasicChunk, Sm1xxBlockScaledConfig::tile_atom_to_shape_SFA/B) and
//   include/cutlass/detail/sm103_blockscaled_layout.hpp (Sm103BlockScaledBasicChunk),
//   include/cute/atom/mma_traits_sm100_frag.hpp (the atoms, 4x1 and 2x2, and tiling of
//   UMMA::tmem_sf_frg, in make_tmem_layout_sfa/sfb),
//     Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//   examples/python/CuTeDSL/cute/blackwell/kernel/blockscaled_gemm/
//   sm103_dense_blockscaled_gemm_persistent.py (sm103_make_smem_layout_sfa/sfb),
//     Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Those portions are under the BSD-3-Clause licence, and the rest of the file
// is cute-rs's own, under MIT OR Apache-2.0. THIRD-PARTY-NOTICES.md has the
// licence text and lists what each part ports.

//! The global-memory layout of block-scaled MMA scale factors (CuTe DSL's
//! `cutlass.utils.BlockScaledBasicChunk`, `Sm103BlockScaledBasicChunk` and
//! `tile_atom_to_shape_SF`).
//!
//! A scale-factor atom covers 128 rows (M of A, N of B) by 4 scale factors
//! along K, each shared by `sf_vec_size` consecutive K elements: 512 bytes
//! of 8-bit scale factors, the 4 of a row adjacent (one 32-bit TMEM word).

use crate::layout::{Layout, Shape, tile_to_shape_ordered};
use crate::nvgpu::MN_Major_Or_K_Major;

/// The SM100 scale-factor atom (CuTe DSL's
/// `cutlass.utils.BlockScaledBasicChunk(sf_vec_size, major_mode)`, CuTe
/// C++'s `Sm1xxBlockScaledBasicChunk`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockScaledBasicChunk {
    pub sf_vec_size: usize,
    pub major_mode: MN_Major_Or_K_Major,
    layout: Layout,
}

impl BlockScaledBasicChunk {
    /// The atom for scale-factor vectors of `sf_vec_size` elements: K-major
    /// `((32,4),(sf_vec_size,4)):((16,4),(0,1))`, MN-major the two modes
    /// swapped.
    pub fn new(sf_vec_size: usize, major_mode: MN_Major_Or_K_Major) -> BlockScaledBasicChunk {
        let mn = Layout::new((32, 4), (16, 4));
        let k = Layout::new((sf_vec_size, 4), (0, 1));
        let layout = match major_mode {
            MN_Major_Or_K_Major::K_Major => Layout::from_modes([mn, k]),
            MN_Major_Or_K_Major::MN_Major => Layout::from_modes([k, mn]),
        };
        BlockScaledBasicChunk { sf_vec_size, major_mode, layout }
    }

    /// The atom's layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

/// The SM103 scale-factor atom (CuTe DSL's
/// `cutlass.utils.Sm103BlockScaledBasicChunk`, CuTe C++'s
/// `Sm103BlockScaledBasicChunk`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sm103BlockScaledBasicChunk {
    pub sf_vec_size: usize,
    pub major_mode: MN_Major_Or_K_Major,
    layout: Layout,
}

impl Sm103BlockScaledBasicChunk {
    /// K-major `((8,4,4),(sf_vec_size,4)):((16,128,4),(0,1))`, MN-major the
    /// two modes swapped.
    pub fn new(sf_vec_size: usize, major_mode: MN_Major_Or_K_Major) -> Sm103BlockScaledBasicChunk {
        let mn = Layout::new((8, 4, 4), (16, 128, 4));
        let k = Layout::new((sf_vec_size, 4), (0, 1));
        let layout = match major_mode {
            MN_Major_Or_K_Major::K_Major => Layout::from_modes([mn, k]),
            MN_Major_Or_K_Major::MN_Major => Layout::from_modes([k, mn]),
        };
        Sm103BlockScaledBasicChunk { sf_vec_size, major_mode, layout }
    }

    /// The atom's layout.
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

/// The scale-factor layout of an A or B operand of shape `(MN, K)` or `(MN,
/// K, L)` (CuTe DSL's `cutlass.utils.tile_atom_to_shape_SF`, CuTe C++'s
/// `tile_atom_to_shape_SFA/SFB`): the K-major [`BlockScaledBasicChunk`]
/// tiled over the shape along K first, then MN, then L. The result is
/// `((Atom_MN, Rest_MN), (Atom_K, Rest_K), L)` and maps an operand
/// element's coordinate to its scale factor's offset. MN must be a
/// multiple of 128 and K of `4 * sf_vec_size` for the layout to be exact
/// (the tiling rounds up otherwise).
#[track_caller]
pub fn tile_atom_to_shape_sf(shape: impl Into<Shape>, sf_vec_size: usize) -> Layout {
    let shape = shape.into();
    let order: &[usize] = match shape.rank() {
        2 => &[1, 0],
        3 => &[1, 0, 2],
        r => panic!("tile_atom_to_shape_SF: the shape {shape} has rank {r}; it must be (MN, K) or (MN, K, L)"),
    };
    let atom = BlockScaledBasicChunk::new(sf_vec_size, MN_Major_Or_K_Major::K_Major);
    tile_to_shape_ordered(atom.layout(), shape, order)
}

// The SM120 shared-memory scale-factor layouts.

/// CuTe DSL's `blockscaled_layout.sm120_make_smem_layout_sfa(tiled_mma,
/// tile_shape_mnk, sf_vec_size, num_stages)`: the shared-memory layout of
/// one CTA tile's A scale factors, `(((32, 4), M / 128), ((sf_vec_size,
/// nsf), 4 / nsf, K / sf_vec_size / 4), STAGE)` with strides `(((16, 4),
/// 512), ((0, 1), nsf, M / 128 * 512), stage)`, where `nsf` is the scale
/// factors per instruction (K of the tiled MMA's atom over `sf_vec_size`):
/// [`BlockScaledBasicChunk`]s of 128 rows by 4 scale factors, the K-blocks
/// of one instruction adjacent. M must be a multiple of 128 and K of `4 *
/// sf_vec_size`.
#[track_caller]
pub fn sm120_make_smem_layout_sfa(
    tiled_mma: &crate::TiledMma,
    tile_shape_mnk: (usize, usize, usize),
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    sm120_smem_layout_sf(
        "sm120_make_smem_layout_sfa",
        tiled_mma,
        tile_shape_mnk.0,
        tile_shape_mnk.2,
        sf_vec_size,
        num_stages,
    )
}

/// CuTe DSL's `blockscaled_layout.sm120_make_smem_layout_sfb`: as
/// [`sm120_make_smem_layout_sfa`] over N.
#[track_caller]
pub fn sm120_make_smem_layout_sfb(
    tiled_mma: &crate::TiledMma,
    tile_shape_mnk: (usize, usize, usize),
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    sm120_smem_layout_sf(
        "sm120_make_smem_layout_sfb",
        tiled_mma,
        tile_shape_mnk.1,
        tile_shape_mnk.2,
        sf_vec_size,
        num_stages,
    )
}

#[track_caller]
fn sm120_smem_layout_sf(
    what: &str,
    tiled_mma: &crate::TiledMma,
    mn: usize,
    k: usize,
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    assert!(sf_vec_size == 16 || sf_vec_size == 32, "cute: {what}: 'sf_vec_size' is {sf_vec_size}, not 16 or 32");
    let nsf = tiled_mma.atom().shape_mnk()[2] / sf_vec_size;
    assert!(nsf >= 1 && 4 % nsf == 0, "cute: {what}: the atom's K is not 1, 2 or 4 scale-factor vectors");
    assert!(mn.is_multiple_of(128), "cute: {what}: the tile's M or N extent {mn} is not a multiple of 128");
    assert!(
        k.is_multiple_of(4 * sf_vec_size),
        "cute: {what}: the tile's K extent {k} is not a multiple of 4 scale-factor vectors ({})",
        4 * sf_vec_size
    );
    let blocks = mn / 128;
    let m_mode = Layout::new(((32, 4), blocks), ((16, 4), 512));
    let k_mode = Layout::new(((sf_vec_size, nsf), 4 / nsf, k / sf_vec_size / 4), ((0, 1), nsf, blocks * 512));
    let tile = Layout::from_modes([m_mode.clone(), k_mode.clone()]);
    let stage = tile.filter_zeros().cosize();
    Layout::from_modes([m_mode, k_mode, Layout::new(num_stages, stage)])
}

// The SM100 shared-memory and tensor-memory scale-factor layouts of
// a tcgen05 block-scaled MMA (CuTe DSL's `blockscaled_layout.make_smem_layout_sf`,
// `make_smem_layout_sfa/sfb`, `make_tmem_layout_sfa/sfb` and
// `sm103_make_smem_layout_sfa/sfb`).
//
// The shared-memory layouts are BlockScaledBasicChunks (512 bytes: 128 rows of 4 scale
// factors) tiled over the CTA's tile K-chunk first, divided into one MMA instruction's
// tile, `(((128, MN_inst / 128), (sf_vec_size, nsf)), MMA_MN, MMA_K)`, plus a stage
// mode. A Cp4x32x128bOp copy moves one chunk into TMEM (32 lanes of 16 bytes, written to
// all four 32-lane sub-partitions).
//
// The tensor-memory layout. CuTe DSL computes it in a closed-source MLIR op, so it is
// rederived here from CuTe C++'s `UMMA::tmem_sf_frg` (include/cute/atom/
// mma_traits_sm100_frag.hpp) and the PTX ISA's tcgen05 scale-factor layouts (9.7.16.10.7):
// - tmem_sf_frg's atom is `((((32, MN/32), 4), (VS, NSF))` with logical strides
//   `((((1, 512), 32), (0, 128)))`, composed with `(128, 16384):(DP, 1)` (data path lane,
//   then 8-bit column element). Row `32 c + l` thus lands in lane `l` (and its replicas
//   `l + 32 p` of the four sub-partitions, the `4` mode), byte `4 c + s` for factor `s`:
//   32-bit column `c`, byte `s`, the four factors of a row in one column (the PTX
//   ISA's "scale factor A/B" figures for `.scale_vec::4X`, and CUTLASS's
//   `sm100_blockscaled_layout`'s 128 x 4 chunk).
// - The MMA_MN and MMA_K modes are tmem_sf_frg's `tiled_product` of the atom: each tile
//   starts one atom cosize later, `4 MN/32 + NSF - 4` bytes in the composed space (16
//   bytes, four columns, for MN = 128 and NSF = 4); MMA_MN before MMA_K.
// cute-rs element offsets of an 8-bit TMEM tensor put a lane at `1 << 18` (65536
// columns of 4 bytes). The derivation is checked by simulation: the block-scaled MMA of
// the simulator reads each factor where `nvgpu::tcgen05::mma_blockscaled::sf_place`
// (written independently from the PTX ISA) says, and `examples/blackwell_nvfp4_gemm.rs`
// gives exact results only when these layouts agree with it.

use crate::layout::Tiler;

/// The TMEM lane stride of an 8-bit element offset.
const SF_TMEM_LANE: usize = 1 << 18;

/// CuTe DSL's `blockscaled_layout.make_smem_layout_sf(tile_shape, sf_vec_size,
/// num_stages)`: the [`BlockScaledBasicChunk`] tiled over the `(MN, K)` tile shape, along
/// K first, with a stage mode whose stride is the tile's cosize without its zero-stride
/// (vector) modes.
#[track_caller]
pub fn make_smem_layout_sf(tile_shape: impl Into<Shape>, sf_vec_size: usize, num_stages: usize) -> Layout {
    let chunk = BlockScaledBasicChunk::new(sf_vec_size, MN_Major_Or_K_Major::K_Major);
    let tile = tile_to_shape_ordered(chunk.layout(), tile_shape, &[1, 0]);
    let stage = tile.filter_zeros().cosize();
    tile.append(Layout::new(num_stages, stage))
}

/// The SM100 shared-memory SF layout of a `(mn, k)` CTA tile read by `(inst_mn, inst_k)`
/// MMA tiles.
#[track_caller]
fn smem_layout_sf_mma(
    what: &str,
    (mn, k): (usize, usize),
    (inst_mn, inst_k): (usize, usize),
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    assert!(sf_vec_size == 16 || sf_vec_size == 32, "cute: {what}: 'sf_vec_size' is {sf_vec_size}, not 16 or 32");
    assert!(
        inst_mn > 0 && inst_mn.is_multiple_of(128) && mn.is_multiple_of(inst_mn),
        "cute: {what}: one MMA's M or N extent {inst_mn} (of a {mn}-row tile) is not a multiple of 128 rows of \
         scale factors"
    );
    assert!(
        inst_k > 0 && inst_k.is_multiple_of(sf_vec_size) && k.is_multiple_of(inst_k),
        "cute: {what}: one MMA's K extent {inst_k} is not a multiple of the scale-factor vector ({sf_vec_size}) \
         dividing the tile's K extent {k}"
    );
    assert!(
        k.is_multiple_of(4 * sf_vec_size),
        "cute: {what}: the tile's K extent {k} is not a multiple of 4 scale-factor vectors ({})",
        4 * sf_vec_size
    );
    let chunk = BlockScaledBasicChunk::new(sf_vec_size, MN_Major_Or_K_Major::K_Major);
    // ((Atom_MN, Rest_MN), (Atom_K, Rest_K))
    let tile = tile_to_shape_ordered(chunk.layout(), (mn, k), &[1, 0]);
    // ((Inst_MN, Inst_K), MMA_MN, MMA_K)
    let inst: Tiler = (inst_mn, inst_k).into();
    let tile = tile.tiled_divide(&inst);
    // (((128, Inst_MN / 128), (sf_vec_size, NSF)), MMA_MN, MMA_K)
    let per_row: Tiler = ((128, sf_vec_size),).into();
    let tile = tile.logical_divide(&per_row);
    let stage = tile.filter_zeros().cosize();
    tile.append(Layout::new(num_stages, stage))
}

/// CuTe DSL's `blockscaled_layout.make_smem_layout_sfa(tiled_mma, mma_tiler_mnk,
/// sf_vec_size, num_stages)`: the shared-memory layout of one CTA's A scale factors for a
/// tcgen05 block-scaled MMA, `(((128, M_inst / 128), (sf_vec_size, nsf)), MMA_M, MMA_K,
/// STAGE)` of 8-bit elements (`nsf` scale factors per row per instruction): the
/// [`BlockScaledBasicChunk`]s of the CTA's `(M / CTAs, K)` tile, K-chunks first, divided
/// into the MMA's tiles as [`TiledMma::partition_shape_a`](crate::TiledMma::partition_shape_a)
/// does A. The stage stride is the tile's compact size. The CTA's M is rounded up to a
/// multiple of 128 (a CTA pair's M = 128 MMA gives each CTA 64 rows, which take the first
/// two columns of a 128-row block), and the tile's K must be a multiple of `4 * sf_vec_size`.
#[track_caller]
pub fn make_smem_layout_sfa(
    tiled_mma: &crate::TiledMma,
    mma_tiler_mnk: (usize, usize, usize),
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    let ctas = tiled_mma.thr_id().size();
    let [im, _, ik] = tiled_mma.atom().shape_mnk();
    let (m, _, k) = mma_tiler_mnk;
    // A CTA pair's M = 128 gives each CTA 64 rows: padded to a 128-row block, as B's N is.
    let tile = ((m / ctas).div_ceil(128) * 128, k);
    let inst = (tile.0 / (m / im).max(1), tile.1 / (k / ik).max(1));
    smem_layout_sf_mma("make_smem_layout_sfa", tile, inst, sf_vec_size, num_stages)
}

/// CuTe DSL's `blockscaled_layout.make_smem_layout_sfb`: [`make_smem_layout_sfa`] for B's
/// scale factors over N, rounded up to 128 rows (an MMA with N below 128 still reads a
/// whole 128-row block), each CTA holding the whole N of the tile.
///
/// A CTA pair's M = 128 MMA (the 2x2 data path) is laid out as the shared-memory source of
/// a [`Cp2x64x128b0123Op`](crate::nvgpu::tcgen05::Cp2x64x128b0123Op) copy into
/// [`make_tmem_layout_sfb`]'s layout instead: each 16-byte row `l` of a 1024-byte block
/// holds the bytes of TMEM lane `l` for four columns, the first 512 bytes for lanes 0 to 31
/// (B's columns `0..N/2`) and the next 512 for lanes 64 to 95 (columns `N/2..N`). For N =
/// 256 that is two [`BlockScaledBasicChunk`]s per four factors, one per half of N; for N =
/// 64 and 128 the next k-blocks fill the rest of each row (TMEM column `i / 32` of the
/// k-block's columns, packed as CuTe C++ packs them). For N = 64 the rows are padded to 128
/// (as for one CTA), rows 64 to 127 taking the column after the real ones: a B200 faults
/// with a misaligned address when the MMA's SFB address is at an odd TMEM column
/// (2026-12-01), which a k-block at every column would need. N must be 64, 128 or 256, K a
/// multiple of four factor vectors, and the tile's
/// factors must fill whole groups of four TMEM columns (a multiple of 4 factors per row
/// for N = 256, 8 for 64 and 128; otherwise the layouts panic).
#[track_caller]
pub fn make_smem_layout_sfb(
    tiled_mma: &crate::TiledMma,
    mma_tiler_mnk: (usize, usize, usize),
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    let [_, inn, ik] = tiled_mma.atom().shape_mnk();
    let (_, n, k) = mma_tiler_mnk;
    if is_sfb_2x2(tiled_mma) {
        let s = Sfb2x2::new("make_smem_layout_sfb", (inn, ik), (n, k), sf_vec_size);
        let tile = s.smem();
        let stage = tile.filter_zeros().cosize();
        return tile.append(Layout::new(num_stages, stage));
    }
    let tile = (n.div_ceil(128) * 128, k);
    let inst = (tile.0 / (n / inn).max(1), tile.1 / (k / ik).max(1));
    smem_layout_sf_mma("make_smem_layout_sfb", tile, inst, sf_vec_size, num_stages)
}

/// The TMEM layout of the scale factors whose one-stage shared-memory layout is
/// `smem_layout` (`(((128, MN_inst / 128), (VS, NSF)), MMA_MN, MMA_K)`).
#[track_caller]
fn tmem_layout_sf(what: &str, sf_vec_size: usize, smem_layout: &Layout) -> Layout {
    assert!(
        smem_layout.rank() >= 3 && smem_layout.mode(0).rank() == 2,
        "cute: {what}: the shared-memory layout {smem_layout} is not one stage of ((MN, K), MMA_MN, MMA_K)"
    );
    let mma = smem_layout.mode(0);
    let (mn, inst_k) = (mma.mode(0).size(), mma.mode(1).size());
    assert!(
        mn.is_multiple_of(128) && inst_k.is_multiple_of(sf_vec_size),
        "cute: {what}: the MMA mode {mma} is not whole 128-row blocks of {sf_vec_size}-element vectors"
    );
    let nsf = inst_k / sf_vec_size;
    assert!((1..=4).contains(&nsf), "cute: {what}: {nsf} scale factors per row per MMA; a TMEM column holds 4");
    let (rest_mn, rest_k) = (smem_layout.mode(1).size(), smem_layout.mode(2).size());
    // tmem_sf_frg's atom, (((32, MN/32), 4 replicas), (VS, NSF)), in its logical
    // (128 lanes, byte) space, where index `lane + 128 * byte`: a 32-row group four bytes
    // (one column) on, the four replicas in the four sub-partitions, factor `j` in byte `j`.
    let atom = Layout::new((((32, mn / 32), 4), (sf_vec_size, nsf)), (((1, 512), 32), (0, 128)));
    tmem_restride(&sf_tiled(&atom, &atom, rest_mn, rest_k))
}

/// `atom` (in tmem_sf_frg's logical `lane + 128 * byte` space) and the `(rest_mn,
/// rest_k)` tiles of tmem_sf_frg's `tiled_product` of `full` (the atom with its replica
/// modes): the tiles fill the atom's complement, so with fewer than four factors per row
/// the next tiles take the column's free bytes before moving past the atom's columns.
fn sf_tiled(atom: &Layout, full: &Layout, rest_mn: usize, rest_k: usize) -> Layout {
    let tiles = Layout::new((rest_mn, rest_k), (1, rest_mn));
    let rest = crate::layout::composition(&crate::layout::complement(full, full.size() * tiles.cosize()), &tiles);
    Layout::from_modes([atom.clone(), rest.mode(0), rest.mode(1)])
}

/// The logical `lane + 128 * byte` space into TMEM 8-bit element offsets: lane at
/// `SF_TMEM_LANE`, byte at 1.
fn tmem_restride(logical: &Layout) -> Layout {
    crate::layout::composition(&Layout::new((128, 1 << 14), (SF_TMEM_LANE, 1)), logical)
}

/// Whether `tiled_mma` is a CTA pair's M = 128 block-scaled MMA, whose B scale factors take
/// the 2x2 data path (the PTX ISA's Layout B).
fn is_sfb_2x2(tiled_mma: &crate::TiledMma) -> bool {
    matches!(
        tiled_mma.atom().op(),
        crate::atom::mma::MmaOp::Sm100_Blackwell(k @ crate::ir::UmmaKind { scale: Some(_), two_cta: true, m: 128, .. })
            if !k.prims.ws
    )
}

/// B's scale factors for a CTA pair's M = 128 MMA (CuTe C++'s `UMMA::tmem_sf_frg` with
/// `TmemAllocMode::ScaleFactorDuplicated2by2`).
///
/// Each 32-lane sub-partition's data path reads the factors of the columns of D it
/// computes: sub-partitions 0 and 1 those of B's columns `0..N/2`, 2 and 3 those of
/// `N/2..N`, column `i` of its half at lane `i % 32` and TMEM column `i / 32`. A B200 read
/// them there (2026-11-30, `tests/gpu_tcgen05_probe.rs`); C++'s 2x2 atom,
/// `(((32, N/64), 2, 2), (VS, NSF))` with logical strides `(((1, 512), 64, 32), (0, 128))`,
/// says the same (the first `2` is the half of N, 64 lanes on; the second the copy in the
/// neighbouring sub-partition).
struct Sfb2x2 {
    n_inst: usize,
    sf_vec_size: usize,
    nsf: usize,
    rest_n: usize,
    rest_k: usize,
}

impl Sfb2x2 {
    #[track_caller]
    fn new(what: &str, (n_inst, k_inst): (usize, usize), (n, k): (usize, usize), sf_vec_size: usize) -> Sfb2x2 {
        assert!(sf_vec_size == 16 || sf_vec_size == 32, "cute: {what}: 'sf_vec_size' is {sf_vec_size}, not 16 or 32");
        assert!(
            matches!(n_inst, 64 | 128 | 256) && n.is_multiple_of(n_inst),
            "cute: {what}: a CTA pair's M = 128 MMA (the 2x2 data path) has N = {n_inst} (of a tile of {n}); its B \
             scale factors are laid out for N = 64, 128 or 256 (a half of N of 32, 64 or 128 rows) dividing the tile"
        );
        let nsf = k_inst / sf_vec_size;
        assert!(
            k_inst.is_multiple_of(sf_vec_size) && matches!(nsf, 1 | 2 | 4) && k.is_multiple_of(4 * sf_vec_size),
            "cute: {what}: one MMA's K of {k_inst} is not 1, 2 or 4 scale-factor vectors of {sf_vec_size}, or the \
             tile's K of {k} is not a multiple of four of them"
        );
        let (rest_n, rest_k) = (n / n_inst, k / k_inst);
        // The factors fill each column's four bytes, k-blocks first, then the next N / 64
        // columns (two for N = 64, padded to 128 rows); the copy writes four columns at a time.
        let cols = (n_inst / 64).max(2) * rest_n * rest_k * nsf / 4;
        assert!(
            cols.is_multiple_of(4),
            "cute: {what}: a CTA pair's M = 128 MMA (the 2x2 data path) with N = {n_inst}: the B scale factors of \
             the ({n}, {k}) tile take {cols} TMEM columns, but the .64x128b.warpx2::01_23 copy that stages them writes \
             4 columns at a time; use a tile with a multiple of {} factors per row",
            16 / (n_inst / 64).max(2)
        );
        Sfb2x2 { n_inst, sf_vec_size, nsf, rest_n, rest_k }
    }

    /// The atom in the logical `lane + 128 * byte` space, with the replica mode or without.
    ///
    /// For N = 64 the 64 rows are padded to 128, as B's scale factors are for one CTA: rows 64
    /// to 127 take the column after the real ones (`((32, 2), 2)` with the half of N 64 lanes
    /// on and the padding a column on), so each group of k-blocks starts at an even column. A
    /// B200 faults with a misaligned address when the MMA's SFB address is at an odd TMEM
    /// column (2026-12-01), which one column per group would need.
    fn atom(&self, replica: bool) -> Layout {
        let (vs, nsf) = (self.sf_vec_size, self.nsf);
        if self.n_inst == 64 {
            return if replica {
                Layout::new((((32, 2), 2, 2), (vs, nsf)), (((1, 64), 512, 32), (0, 128)))
            } else {
                Layout::new((((32, 2), 2), (vs, nsf)), (((1, 64), 512), (0, 128)))
            };
        }
        let h = self.n_inst / 64;
        if replica {
            Layout::new((((32, h), 2, 2), (vs, nsf)), (((1, 512), 64, 32), (0, 128)))
        } else {
            Layout::new((((32, h), 2), (vs, nsf)), (((1, 512), 64), (0, 128)))
        }
    }

    /// `((N, (VS, NSF)), MMA_N, MMA_K)` in the logical space, with or without the replica.
    fn logical(&self, replica: bool) -> Layout {
        sf_tiled(&self.atom(replica), &self.atom(true), self.rest_n, self.rest_k)
    }

    /// The TMEM layout (8-bit element offsets).
    fn tmem(&self) -> Layout {
        tmem_restride(&self.logical(true))
    }

    /// The shared-memory layout that a `.64x128b.warpx2::01_23` copy moves into
    /// [`tmem`](Self::tmem): logical lane `l` (of 0 to 31) at byte `16 l` and lane `64 + l`
    /// 512 bytes on (lanes 32 to 63 and 96 to 127 are the copies), byte `s` of TMEM column
    /// `c` at `4 (c % 4) + s`, each four columns in the next 1024 bytes.
    fn smem(&self) -> Layout {
        let logical = self.logical(false);
        let blocks = logical.cosize().div_ceil(128 * 16) + 1;
        let to_smem = Layout::new((32, 2, 2, 4, 4, blocks), (16, 0, 512, 1, 4, 1024));
        crate::layout::composition(&to_smem, &logical)
    }
}

/// CuTe DSL's `blockscaled_layout.make_tmem_layout_sfa(tiled_mma, mma_tiler_mnk,
/// sf_vec_size, smem_layout)`: the tensor-memory layout `(MMA, MMA_M, MMA_K)` of A's
/// scale factors (8-bit element offsets from the scale factors' first column) for the
/// one-stage shared-memory layout `smem_layout` of [`make_smem_layout_sfa`], as CuTe
/// C++'s `UMMA::tmem_sf_frg` lays it out (the derivation is above this function in the
/// source). Mode 0 is `((((32, MN/32), 4), (VS, NSF)))`: row `32 c + l` in lane `l` of each
/// sub-partition (the replica mode `4`, which a `Cp4x32x128bOp` copy writes at once) and
/// column `c`, its `NSF` factors in consecutive bytes. Slice it at `(.., .., k_block)` for
/// the MMA's `Field::SFA`.
#[track_caller]
pub fn make_tmem_layout_sfa(
    tiled_mma: &crate::TiledMma,
    mma_tiler_mnk: (usize, usize, usize),
    sf_vec_size: usize,
    smem_layout: &Layout,
) -> Layout {
    let _ = mma_tiler_mnk;
    check_tmem_sf_mma("make_tmem_layout_sfa", tiled_mma);
    tmem_layout_sf("make_tmem_layout_sfa", sf_vec_size, smem_layout)
}

/// CuTe DSL's `blockscaled_layout.make_tmem_layout_sfb`: [`make_tmem_layout_sfa`] for B's
/// scale factors (`(MMA, MMA_N, MMA_K)`, an N of 256 taking eight columns per k-block).
/// Each CTA of a pair holds the factors of all N in its own TMEM. For a pair's M = 256 MMA
/// they are laid out as for one CTA; a pair's M = 128 MMA (the 2x2 data path, the PTX
/// ISA's Layout B) reads the factors of B's columns `N/2..N` from sub-partitions 2 and 3
/// at the places of `0..N/2`, so its mode 0 is CuTe C++'s 2x2 atom `(((32, N/64), 2, 2),
/// (VS, NSF))`: column `i` of half `h` of N in lane `i % 32 + 64 h` (and `+ 32`, its
/// copy), TMEM column `i / 32`. Copy it from [`make_smem_layout_sfb`]'s layout with
/// [`Cp2x64x128b0123Op`](crate::nvgpu::tcgen05::Cp2x64x128b0123Op) (and
/// [`append_s2t_broadcast_mode`](crate::nvgpu::tcgen05::append_s2t_broadcast_mode)) rather
/// than `Cp4x32x128bOp`. A B200 read a pair's M = 128 factors from these places
/// (2026-11-30); a GEMM staged with these layouts has run only on the simulator.
#[track_caller]
pub fn make_tmem_layout_sfb(
    tiled_mma: &crate::TiledMma,
    mma_tiler_mnk: (usize, usize, usize),
    sf_vec_size: usize,
    smem_layout: &Layout,
) -> Layout {
    check_tmem_sf_mma("make_tmem_layout_sfb", tiled_mma);
    if is_sfb_2x2(tiled_mma) {
        let [_, inn, ik] = tiled_mma.atom().shape_mnk();
        let (_, n, k) = mma_tiler_mnk;
        let s = Sfb2x2::new("make_tmem_layout_sfb", (inn, ik), (n, k), sf_vec_size);
        assert!(
            smem_layout.rank() >= 3 && smem_layout.mode(0).size() == s.smem().mode(0).size(),
            "cute: make_tmem_layout_sfb: the shared-memory layout {smem_layout} is not one stage of \
             make_smem_layout_sfb's for this CTA pair's M = 128 MMA and tile"
        );
        return s.tmem();
    }
    tmem_layout_sf("make_tmem_layout_sfb", sf_vec_size, smem_layout)
}

#[track_caller]
fn check_tmem_sf_mma(what: &str, tiled_mma: &crate::TiledMma) {
    let atom = tiled_mma.atom();
    assert!(
        matches!(atom.op(), crate::atom::mma::MmaOp::Sm100_Blackwell(crate::ir::UmmaKind { scale: Some(_), .. })),
        "cute: {what}: the tiled MMA's atom {:?} is not a tcgen05 block-scaled MMA",
        atom.op()
    );
}

/// `sm103_dense_blockscaled_gemm_persistent.py`'s `sm103_make_smem_layout_sfa(tiled_mma,
/// mma_tiler, sf_vec_size, num_stages)`: the [`Sm103BlockScaledBasicChunk`] tiled
/// over `(MMA_M * M_atom, MMA_K * K_atom / k_divisor)` (`k_divisor` 4 for 16-element
/// vectors, else 2), plus a stage mode of the tile's compact size.
#[track_caller]
pub fn sm103_make_smem_layout_sfa(
    tiled_mma: &crate::TiledMma,
    mma_tiler: (usize, usize, usize),
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    let shape = tiled_mma.partition_shape_a((mma_tiler.0, mma_tiler.2));
    let ext = |s: &Shape| s.product().as_static().expect("cute: sm103_make_smem_layout_sfa: a static MMA tile");
    let (atom_m, atom_k) = (ext(shape.mode(0).mode(0)), ext(shape.mode(0).mode(1)));
    let (rest_m, rest_k) = (ext(shape.mode(1)), ext(shape.mode(2)));
    let atom = Sm103BlockScaledBasicChunk::new(sf_vec_size, a_major_mode(tiled_mma));
    let k_divisor = if sf_vec_size == 16 { 4 } else { 2 };
    let tiler = (atom_m * rest_m, atom_k * rest_k / k_divisor);
    sm103_staged(atom.layout(), tiler, num_stages)
}

/// `sm103_make_smem_layout_sfb`: the chunk tiled over `(N, K / k_divisor)`, with a
/// 256-row atom (its second 128 rows one K extent of chunks on) when N is not 128.
#[track_caller]
pub fn sm103_make_smem_layout_sfb(
    tiled_mma: &crate::TiledMma,
    mma_tiler: (usize, usize, usize),
    sf_vec_size: usize,
    num_stages: usize,
) -> Layout {
    let atom = Sm103BlockScaledBasicChunk::new(sf_vec_size, a_major_mode(tiled_mma));
    let k_divisor = if sf_vec_size == 16 { 4 } else { 2 };
    let tiler = (mma_tiler.1, mma_tiler.2 / k_divisor);
    if tiler.0 == 128 {
        sm103_staged(atom.layout(), tiler, num_stages)
    } else {
        let atom256 = Layout::new(((32, 4, 2), (sf_vec_size, 4)), ((16, 4, tiler.1 / sf_vec_size / 4 * 512), (0, 1)));
        sm103_staged(&atom256, tiler, num_stages)
    }
}

#[track_caller]
fn sm103_staged(atom: &Layout, tiler: (usize, usize), num_stages: usize) -> Layout {
    let ashape = atom.shape().product_each();
    let ext = |i: usize| ashape.mode(i).product().as_static().expect("a static atom");
    let reps = Layout::col_major((tiler.0 / ext(0), tiler.1 / ext(1)));
    let tile = crate::layout::tiled_product(atom, &reps);
    let stage = tile.filter_zeros().size();
    tile.append(Layout::new(num_stages, stage))
}

/// The A operand's major mode of a tcgen05 tiled MMA (`tiled_mma.op.a_major_mode`).
fn a_major_mode(tiled_mma: &crate::TiledMma) -> MN_Major_Or_K_Major {
    match tiled_mma.atom().op() {
        crate::atom::mma::MmaOp::Sm100_Blackwell(crate::ir::UmmaKind { trans_a: true, .. }) => {
            MN_Major_Or_K_Major::MN_Major
        }
        _ => MN_Major_Or_K_Major::K_Major,
    }
}
