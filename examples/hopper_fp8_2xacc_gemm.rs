// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause
//
// Portions of this file are ported from NVIDIA CUTLASS 4.8.1:
//   examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_fp8_2xacc.py
//   (`HopperFP8WarpSpecialized2xAccGemmKernel`: its configuration,
//   `_setup_attributes`, `__call__`, `kernel`, `_compute_stages`,
//   `_compute_grid` and the comments),
//     Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Those portions are under the BSD-3-Clause licence, and the rest of the file
// is cute-rs's own, under MIT OR Apache-2.0. THIRD-PARTY-NOTICES.md has the
// licence text and lists what each part ports.

//! A batched FP8 GEMM, `D = scale_a * scale_b * (A * B)`, for NVIDIA Hopper
//! (SM90) with the 2xAcc (double accumulation) technique, ported from the
//! CuTe DSL example `hopper/kernel/dense_gemm/dense_gemm_fp8_2xacc.py`.
//!
//! The kernel is [`hopper_persistent_gemm`]'s: a DMA warpgroup that loads A and
//! B with multicast TMA, one or two MMA warpgroups, a persistent grid over
//! [`StaticPersistentTileScheduler`] tiles, `PipelineTmaAsync` for the A/B
//! stages and `PipelineTmaStore` for the epilogue. The configuration, the
//! schedule, the launch, the shared-memory layouts and the host data are that
//! port's and the dense port's. What is new is the mainloop and the
//! epilogue's scaling:
//!
//! * **Two accumulators.** The WGMMAs write into `accum_temp`; every
//!   `mma_promotion_interval` MMA instructions (a multiple of the 4 MMAs of
//!   a k-tile) the warpgroup waits for them (`wait_group(0)`), adds
//!   `accum_temp` into `accumulators` element by element and has the next MMA
//!   overwrite `accum_temp` (`ACCUMULATE` false); a residue of MMAs at the end
//!   of the tile is added too. The sum then does not lose the low bits of FP8
//!   products added to a large running total.
//! * **Scales.** `scale_a` and `scale_b` are one-element Float32 tensors;
//!   every thread of the MMA warpgroups multiplies its accumulators by their
//!   product before the conversion to D's type.
//! * A and B are E4M3, K-major; D is Float16, Float32 or E4M3; the
//!   accumulator is Float32; the example's tile shapes are 128x128, 128x256,
//!   128x64 and 64x64, its clusters 1x1, 2x1, 1x2 and 2x2, its defaults a
//!   cluster of 1x2, swizzle 1, rastering along M and a promotion interval
//!   of 4.
//!
//! The tests check it in the simulator against a plain Rust GEMM and assemble
//! its PTX with `ptxas -arch=sm_90a`; `tests/gpu_hopper.rs` runs it on an H100
//! (every output type, tile and cluster shape, grids with fewer clusters than
//! tiles, 100 launches of one configuration), and on the same inputs its D is
//! bit-identical to that of CuTe DSL's build of the example in all 10 cases of
//! `cutedsl-check outputs`.
//!
//! Differences from the example:
//!
//! * One MMA warpgroup (256 threads) increases its registers to 248, the
//!   budget its launch bound already gives, not to 232: the simulator refuses
//!   an `setmaxnreg.inc` below the current budget. Two MMA warpgroups use
//!   the example's 40 and 232 (as `hopper_persistent_gemm` does).
//! * A `wgmma.fence` follows every promotion's reads of `accum_temp`, before
//!   the next MMA overwrites it: the PTX ISA asks for one between such
//!   accesses and an MMA, the simulator checks it, and the example fences
//!   once per tile only.
//! * For D of Float32 or E4M3, the register-to-shared copy is `hopper_gemm`'s
//!   (a 128-bit universal atom stands in for `stmatrix`, which cute-rs's atom
//!   takes for 16-bit elements only).
//! * `max_active_clusters` is a launch argument, so that the simulator can
//!   run a grid with fewer clusters than tiles.
//! * The inputs come from `hopper_gemm`'s generator, and the reference
//!   scales its f64 GEMM by the Float32 product of the scales.
//! * The multicast mask of an operand that is not multicast is not passed.
//!
//! A peer CTA's stage is released at CTA scope, as in the example; the simulator holds
//! that to the PTX memory model, so some schedules report a race once stages are reused,
//! with a note on why (docs/limitations.md). `peer_release_cluster_scope` releases at
//! cluster scope instead.
//!
//! Run with `cargo run --release --example hopper_fp8_2xacc_gemm` (on the
//! simulator).

// The Hopper ports are included as modules: their `main`s and the helpers this example does not call are unused here.
#![allow(dead_code)]

#[path = "hopper_persistent_gemm.rs"]
mod hopper_persistent_gemm;

use cute_rs::cpasync;
use cute_rs::pipeline::{
    Agent, CooperativeGroup, NamedBarrier, Pipeline, PipelineBarriers, PipelineState, PipelineTmaAsync,
    PipelineTmaAsyncOptions, PipelineTmaStore, PipelineUserType, make_pipeline_state, pipeline_init_arrive,
    pipeline_init_wait,
};
use cute_rs::prelude::*;
use cute_rs::utils::StaticPersistentTileScheduler;
use cute_rs::utils::sm90;
use cute_rs::warpgroup::{self};

// Re-exported for the tests.
#[allow(unused_imports)]
pub use hopper_persistent_gemm::Problem;
#[allow(unused_imports)]
pub use hopper_persistent_gemm::hopper_gemm::Data;
use hopper_persistent_gemm::hopper_gemm::{self, SharedStorage};
use hopper_persistent_gemm::{
    HopperWgmmaGemmKernel, HopperWgmmaGemmPersistentKernel, Majors, smem_extent, static_usize,
};

/// The FP8 GEMM with 2xAcc (`HopperFP8WarpSpecialized2xAccGemmKernel`): the
/// persistent kernel's configuration (A and B E4M3, K-major, Float32
/// accumulator) and the promotion interval.
#[derive(Clone, Debug)]
pub struct HopperFP8WarpSpecialized2xAccGemmKernel {
    pub gemm: HopperWgmmaGemmPersistentKernel,
    /// MMA instructions between promotions of `accum_temp` into the
    /// accumulators.
    pub mma_promotion_interval: usize,
}

/// The k-blocks (MMA instructions) of one k-tile: the tile's K is four of the
/// MMA's.
const MMA_INST_TILE_K: usize = 4;

impl HopperFP8WarpSpecialized2xAccGemmKernel {
    /// The configuration (`__init__`).
    pub fn new(
        tile_shape_mn: (usize, usize),
        cluster_shape_mn: (usize, usize),
        swizzle_size: usize,
        raster_along_m: bool,
        mma_promotion_interval: usize,
    ) -> Self {
        HopperFP8WarpSpecialized2xAccGemmKernel {
            gemm: HopperWgmmaGemmPersistentKernel::new(
                DType::F32,
                tile_shape_mn,
                cluster_shape_mn,
                swizzle_size,
                raster_along_m,
            ),
            mma_promotion_interval,
        }
    }

    /// The configuration for an output of `c_dtype` (`__call__` takes the
    /// types from the tensors, then `_setup_attributes`): A and B are E4M3 and
    /// K-major, D is Float16, Float32 or E4M3.
    pub fn setup(mut self, c_dtype: DType) -> Self {
        assert!(
            matches!(c_dtype, DType::F16 | DType::F32 | DType::F8E4M3FN),
            "TypeError: D dtype {c_dtype}: Float16, Float32 or Float8E4M3FN"
        );
        self.gemm = self.gemm.setup(DType::F8E4M3FN, DType::F8E4M3FN, c_dtype, Majors::KKN);
        // Validate that mma_promotion_interval is a multiple of num_k_blocks
        // so the counter hits the interval exactly (promotion uses == not >=)
        assert!(
            self.mma_promotion_interval.is_multiple_of(MMA_INST_TILE_K),
            "ValueError: mma_promotion_interval ({}) must be a multiple of num_k_blocks ({MMA_INST_TILE_K})",
            self.mma_promotion_interval
        );
        self
    }

    /// The kernel's name for its configuration.
    pub fn name(&self) -> String {
        let b = &self.gemm.base;
        let (tm, tn, _) = b.tile_shape_mnk;
        let (cm, cn) = b.cluster_shape_mn;
        format!(
            "hopper_fp8_2xacc_gemm_{}_t{tm}x{tn}_c{cm}x{cn}_s{}{}_i{}",
            b.c_dtype,
            self.gemm.swizzle_size,
            if self.gemm.raster_along_m { "m" } else { "n" },
            self.mma_promotion_interval,
        )
    }

    /// The kernel: its parameters are `m`, `n`, `k`, `l`, the tensors `a`, `b`
    /// and `d` (as in the dense port), the one-element Float32 tensors
    /// `scale_a` and `scale_b`, then the schedule's.
    pub fn build(&self) -> Kernel {
        type E4 = F8E4M3FN;
        match self.gemm.base.c_dtype {
            DType::F16 => self.build_typed::<F16>(),
            DType::F32 => self.build_typed::<f32>(),
            DType::F8E4M3FN => self.build_typed::<E4>(),
            other => panic!("hopper_fp8_2xacc_gemm: D {other} is not among the types this example instantiates"),
        }
    }

    fn build_typed<C: Numeric>(&self) -> Kernel {
        let this = self.clone();
        // `min_blocks_per_mp=1`, as the example launches it.
        Kernel::builder(self.name())
            .block_dim([self.gemm.threads_per_cta as u32, 1, 1])
            .min_blocks_per_sm(1)
            .target(Arch::Sm90a)
            .build(move || {
                let g = &this.gemm;
                // The contiguous extents are whole 16-byte vectors, which TMA needs.
                let vec = |d: DType| 128 / d.bits();
                let m = param_extent("m", 1);
                let n = param_extent("n", vec(C::DTYPE));
                let k = param_extent("k", vec(F8E4M3FN::DTYPE));
                let l = param_extent("l", 1);
                let (mi, ni, ki) = (IndexExpr::from(m), IndexExpr::from(n), IndexExpr::from(k));
                // (mode0, mode1, l), mode 1 contiguous, batches packed.
                let tensor_layout = |s0: &IndexExpr, s1: &IndexExpr| {
                    let batch = s0.clone() * s1.clone();
                    Layout::new((s0.clone(), s1.clone(), IndexExpr::from(l)), (s1.clone(), IndexExpr::from(1), batch))
                };
                let a = param_tensor_aligned::<F8E4M3FN>("a", tensor_layout(&mi, &ki), 16);
                let b = param_tensor_aligned::<F8E4M3FN>("b", tensor_layout(&ni, &ki), 16);
                let d = param_tensor_aligned::<C>("d", tensor_layout(&mi, &ni), 16);
                let scale_a = param_tensor_aligned::<f32>("scale_a", Layout::col_major(1usize), 16);
                let scale_b = param_tensor_aligned::<f32>("scale_b", Layout::col_major(1usize), 16);
                let sched = cute_rs::utils::PersistentTileSchedulerParams::param(
                    "sched",
                    [g.base.cluster_shape_mn.0, g.base.cluster_shape_mn.1, 1],
                    cute_rs::utils::PersistentTileSchedulerOptions {
                        swizzle_size: g.swizzle_size,
                        raster_along_m: g.raster_along_m,
                    },
                );
                this.call::<C>(&a, &b, &d, &scale_a, &scale_b, &sched);
            })
    }

    /// `__call__`: the TMA atoms and tensors, the shared-memory layouts, then
    /// the kernel.
    fn call<C: Numeric>(
        &self,
        a: &Tensor<F8E4M3FN>,
        b: &Tensor<F8E4M3FN>,
        d: &Tensor<C>,
        scale_a: &Tensor<f32>,
        scale_b: &Tensor<f32>,
        sched: &cute_rs::utils::PersistentTileSchedulerParams,
    ) {
        let g = &self.gemm.base;
        let (a_smem_layout_staged, b_smem_layout_staged, epi_smem_layout_staged) =
            HopperWgmmaGemmKernel::make_smem_layouts(
                g.tile_shape_mnk,
                g.epi_tile,
                g.a_dtype,
                g.a_layout,
                g.b_dtype,
                g.b_layout,
                g.ab_stage,
                g.c_dtype,
                g.c_layout,
                g.epi_stage,
            );
        let (tma_atom_a, tma_tensor_a) = HopperWgmmaGemmKernel::make_tma_atoms_and_tensors(
            a,
            &a_smem_layout_staged,
            (g.tile_shape_mnk.0, g.tile_shape_mnk.2),
            g.cluster_shape_mn.1,
        );
        let (tma_atom_b, tma_tensor_b) = HopperWgmmaGemmKernel::make_tma_atoms_and_tensors(
            b,
            &b_smem_layout_staged,
            (g.tile_shape_mnk.1, g.tile_shape_mnk.2),
            g.cluster_shape_mn.0,
        );
        let (tma_atom_d, tma_tensor_d) =
            HopperWgmmaGemmKernel::make_tma_store_atoms_and_tensors(d, &epi_smem_layout_staged, g.epi_tile);
        self.kernel::<C>(
            &tma_atom_a,
            &tma_tensor_a,
            &tma_atom_b,
            &tma_tensor_b,
            &tma_atom_d,
            &tma_tensor_d,
            scale_a,
            scale_b,
            g.tiled_mma(),
            &g.cta_layout_mnk(),
            &a_smem_layout_staged,
            &b_smem_layout_staged,
            &epi_smem_layout_staged,
            sched,
        );
    }

    /// GPU device kernel performing FP8 GEMM with 2xAcc (`kernel`).
    ///
    /// The mainloop uses two accumulators: `accum_temp`, which WGMMA writes
    /// into, and `accumulators`, which collects the promoted partial results.
    /// Every `mma_promotion_interval` MMA instructions `accum_temp` is
    /// promoted (added element-wise) into `accumulators`, then WGMMA is told
    /// to zero `accum_temp` on its next instruction.
    fn kernel<C: Numeric>(
        &self,
        tma_atom_a: &CopyAtom<F8E4M3FN>,
        m_a_mkl: &Tensor<Ident>,
        tma_atom_b: &CopyAtom<F8E4M3FN>,
        m_b_nkl: &Tensor<Ident>,
        tma_atom_d: &CopyAtom<C>,
        m_d_mnl: &Tensor<Ident>,
        scale_a: &Tensor<f32>,
        scale_b: &Tensor<f32>,
        tiled_mma: TiledMma,
        cta_layout_mnk: &Layout,
        a_smem_layout_staged: &ComposedLayout,
        b_smem_layout_staged: &ComposedLayout,
        epi_smem_layout_staged: &ComposedLayout,
        tile_sched_params: &cute_rs::utils::PersistentTileSchedulerParams,
    ) {
        type A = F8E4M3FN;
        type B = F8E4M3FN;
        type Acc = f32;
        let this = &self.gemm;
        let g = &this.base;
        let tidx = thread_idx().x;
        let warp_idx = make_warp_uniform(warp_idx());

        // Prefetch Tma desc
        if_(warp_idx.eq(0), || {
            cpasync::prefetch_descriptor(tma_atom_a);
            cpasync::prefetch_descriptor(tma_atom_b);
            cpasync::prefetch_descriptor(tma_atom_d);
        });

        let cta_rank_in_cluster = make_warp_uniform(block_idx_in_cluster());
        let cluster_coord_mnk = cta_layout_mnk.get_flat_coord(cta_rank_in_cluster);

        // Get mcast mask (a multicast-less atom takes none)
        let a_mcast_mask = make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk.clone(), 1);
        let b_mcast_mask = make_layout_image_mask(cta_layout_mnk, cluster_coord_mnk.clone(), 0);
        let a_mcast_mask = g.is_a_mcast.then_some(a_mcast_mask);
        let b_mcast_mask = g.is_b_mcast.then_some(b_mcast_mask);
        let a_smem_layout = a_smem_layout_staged.slice((.., .., 0));
        let b_smem_layout = b_smem_layout_staged.slice((.., .., 0));
        let tma_copy_bytes = static_usize(size_in_bytes::<A>(&a_smem_layout) + size_in_bytes::<B>(&b_smem_layout));

        // Alloc and init AB full/empty + ACC full mbar (pipeline)
        let storage = SharedStorage::<A, B, C>::allocate_aligned(
            g.buffer_align_bytes,
            g.ab_stage,
            smem_extent(a_smem_layout_staged),
            smem_extent(b_smem_layout_staged),
            smem_extent(epi_smem_layout_staged),
        );

        // Each warp will contribute to the arrive count with the number of mcast size
        let mcast_size = g.num_mcast_ctas_a + g.num_mcast_ctas_b - 1;
        let consumer_arrive_cnt = mcast_size * this.num_mma_warp_groups * this.num_warps_per_warp_group;
        let mainloop_pipeline = PipelineTmaAsync::create(
            g.ab_stage,
            CooperativeGroup::new(Agent::Thread, 1),
            CooperativeGroup::new(Agent::Thread, consumer_arrive_cnt),
            tma_copy_bytes,
            PipelineTmaAsyncOptions {
                barrier_storage: Some(storage.mainloop_pipeline_array_ptr.data_ptr().cast::<u64>()),
                cta_layout_vmnk: Some(Layout::col_major((1, g.cluster_shape_mn.0, g.cluster_shape_mn.1, 1))),
                tidx: Some(tidx),
                defer_sync: true,
                // A peer CTA's stage is released at CTA scope, as the example does.
                peer_release_cta_scope: !g.peer_release_cluster_scope,
                ..Default::default()
            },
        );

        // Cluster arrive after barrier init
        let cluster_shape = Layout::col_major((g.cluster_shape_mn.0, g.cluster_shape_mn.1)).shape().clone();
        pipeline_init_arrive(Some(cluster_shape.clone()), true);

        // Generate smem tensor A/B/D
        let s_a = storage.s_a.get_tensor_composed(a_smem_layout_staged.clone());
        let s_b = storage.s_b.get_tensor_composed(b_smem_layout_staged.clone());
        let s_d = storage.s_c.get_tensor_composed(epi_smem_layout_staged.clone());

        // Local_tile partition global tensors: (bM, bK, RestM, RestK, RestL) and so on
        let (bm, bn, bk) = g.tile_shape_mnk;
        let g_a_mkl = local_tile(m_a_mkl, (bm, bk), (.., .., ..));
        let g_b_nkl = local_tile(m_b_nkl, (bn, bk), (.., .., ..));
        let g_d_mnl = local_tile(m_d_mnl, (bm, bn), (.., .., ..));

        // TMA load A partition_S/D
        let a_cta_layout = make_layout(g.cluster_shape_mn.1, 1);
        let a_cta_crd = cluster_coord_mnk.mode(1).clone();
        let (t_as_a, t_ag_a) = cpasync::tma_partition(
            tma_atom_a,
            a_cta_crd,
            &a_cta_layout,
            &s_a.group_modes(0, 2),
            &g_a_mkl.group_modes(0, 2),
        );
        // TMA load B partition_S/D
        let b_cta_layout = make_layout(g.cluster_shape_mn.0, 1);
        let b_cta_crd = cluster_coord_mnk.mode(0).clone();
        let (t_bs_b, t_bg_b) = cpasync::tma_partition(
            tma_atom_b,
            b_cta_crd,
            &b_cta_layout,
            &s_b.group_modes(0, 2),
            &g_b_nkl.group_modes(0, 2),
        );

        let k_tile_cnt = Int32::from(size(&g_a_mkl, &[3]));

        // Cluster wait for barrier init
        pipeline_init_wait(Some(cluster_shape));

        let warp_group_idx = make_warp_uniform(tidx / this.num_threads_per_warp_group as i32);
        let is_dma_warp_group = warp_group_idx.lt(this.num_dma_warp_groups as i32);
        if_(is_dma_warp_group, || setmaxregister_decrease(this.load_register_requirement));

        // /////////////////////////////////////////////////////////////////////
        //  DMA warp group: TMA loads (identical to dense_gemm_persistent.py)
        // /////////////////////////////////////////////////////////////////////
        if_(warp_idx.eq(this.load_warp_id as i32), || {
            let tile_sched = StaticPersistentTileScheduler::create(tile_sched_params, block_idx(), grid_dim());
            let work_tile = tile_sched.initial_work_tile_info();
            let producer_state = make_pipeline_state(PipelineUserType::Producer, g.ab_stage);
            let (_, _, mut producer_state) = while_carry(
                (work_tile, tile_sched, producer_state),
                |(work_tile, _, _)| work_tile.is_valid_tile(),
                |(work_tile, mut tile_sched, producer_state)| {
                    let [tile_m, tile_n, tile_l] = work_tile.tile_idx();
                    let t_ag_a_mkl = t_ag_a.slice((.., tile_m, .., tile_l));
                    let t_bg_b_nkl = t_bg_b.slice((.., tile_n, .., tile_l));
                    let mut producer_state = producer_state;
                    producer_state.reset_count();
                    let producer_state = for_range_carry(0, k_tile_cnt, 1, producer_state, |_k_tile, mut state| {
                        // Conditionally wait for AB buffer empty
                        mainloop_pipeline.producer_acquire(&state, None);
                        // Slice to global/shared memref to current k_tile
                        let t_ag_a_k = t_ag_a_mkl.slice((.., state.count()));
                        let t_as_a_pipe = t_as_a.slice((.., state.index()));
                        let t_bg_b_k = t_bg_b_nkl.slice((.., state.count()));
                        let t_bs_b_pipe = t_bs_b.slice((.., state.index()));
                        // TMA load A/B
                        let bar = mainloop_pipeline.producer_get_barrier(&state);
                        let args = |mask: Option<Int16>| {
                            let args = CopyArgs::new().tma_bar_ptr(&bar);
                            match mask {
                                Some(mask) => args.mcast_mask(mask),
                                None => args,
                            }
                        };
                        copy_with(tma_atom_a, &t_ag_a_k, &t_as_a_pipe, args(a_mcast_mask));
                        copy_with(tma_atom_b, &t_bg_b_k, &t_bs_b_pipe, args(b_mcast_mask));
                        // Mainloop pipeline's producer commit is a NOP
                        mainloop_pipeline.producer_commit(&state);
                        state.advance();
                        state
                    });
                    tile_sched.advance_to_next_work();
                    (tile_sched.get_current_work(), tile_sched, producer_state)
                },
            );
            mainloop_pipeline.producer_tail(&mut producer_state);
        });

        // /////////////////////////////////////////////////////////////////////
        //  MMA warp group: 2xAcc mainloop + epilogue
        // /////////////////////////////////////////////////////////////////////
        if_(!is_dma_warp_group, || {
            setmaxregister_increase(this.mma_register_requirement);
            let tile_sched = StaticPersistentTileScheduler::create(tile_sched_params, block_idx(), grid_dim());
            let work_tile = tile_sched.initial_work_tile_info();
            let read_state = make_pipeline_state(PipelineUserType::Consumer, g.ab_stage);
            let release_state = make_pipeline_state(PipelineUserType::Consumer, g.ab_stage);

            // Partition shared tensor for the TiledMMA's A/B/C
            let mma_warp_group_thread_layout = make_layout(this.num_mma_warp_groups, this.num_threads_per_warp_group);
            let mma_warp_group = warp_group_idx - this.num_dma_warp_groups as i32;
            let thr_mma = tiled_mma.create_mma_thread_view(crd2idx(mma_warp_group, &mma_warp_group_thread_layout));
            let t_cs_a = thr_mma.create_thread_view_a(&s_a);
            let t_cs_b = thr_mma.create_thread_view_b(&s_b);
            let t_cr_a = tiled_mma.make_fragment_a(&t_cs_a);
            let t_cr_b = tiled_mma.make_fragment_b(&t_cs_b);
            let num_k_blocks = static_usize(size(&t_cr_a, &[2]));
            // One CTA's D tile, for the accumulators' shape
            let g_d_tile0 = local_tile(m_d_mnl, (bm, bn), (Int32::from(0), Int32::from(0), Int32::from(0)));
            let acc_shape = thr_mma.create_thread_view_c(&g_d_tile0).shape().clone();
            let accumulators = tiled_mma.make_fragment_c::<Acc>(&acc_shape);
            // 2xAcc: create temporary accumulator
            let accum_temp = tiled_mma.make_fragment_c::<Acc>(&acc_shape);
            let acc_size = accumulators.size();

            // Partition for epilogue (`hopper_gemm`'s, once for all tiles)
            let copy_atom_r2s = sm90::get_smem_store_op::<C>(g.c_layout, g.acc_dtype);
            let c16 = C::DTYPE.bits() == 16;
            let stmatrix = CopyOp::StMatrix { num: 4, trans: g.c_layout.is_m_major_c() };
            let copy_atom_c = make_copy_atom::<C>(if c16 { stmatrix } else { CopyOp::Universal { bits: 128 } });
            let tiled_copy_c_atom = make_tiled_copy_c_atom(&copy_atom_c, &tiled_mma);
            let tiled_copy_r2s = make_tiled_copy_s(&copy_atom_r2s, &tiled_copy_c_atom);
            // The destination, with the staging buffer as its last mode
            let thr_copy_r2s = tiled_copy_r2s
                .copy_thread_view(tidx - (this.num_dma_warp_groups * this.num_threads_per_warp_group) as i32);
            let t_rs_sd = thr_copy_r2s.create_destination_view_for_thread(&s_d);
            let rd_shape = thr_copy_r2s.create_source_view_for_thread(&s_d).shape().clone();
            let t_rs_rd_shape: Shape = Tree::Branch((0..3).map(|i| rd_shape.mode(i).clone()).collect());
            let size_t_rs_rd = make_fragment::<Acc>(t_rs_rd_shape.clone()).size();
            let epi_buffers = static_usize(size(&t_rs_sd, &[3]));
            let sepi_for_tma_partition = s_d.group_modes(0, 2);

            let k_pipe_mmas: usize = 1;
            let prologue_mma_cnt = Int32::from(k_pipe_mmas as i32).min(k_tile_cnt);
            let epilog_sync_barrier = NamedBarrier::new(1, this.num_mma_threads);
            // Initialize tma store pipeline
            let tma_store_pipeline =
                PipelineTmaStore::create(g.epi_stage, CooperativeGroup::new(Agent::Thread, this.num_mma_threads));

            // Load scalar scale factors (all threads load the same values)
            let scale_val = scale_a.load(0) * scale_b.load(0);

            // WGMMA into `accum_temp` for the k-blocks of one pipeline stage;
            // `ACCUMULATE` is true from the second MMA on.
            let mmas = |tiled_mma: &mut TiledMma, accum_temp: &Tensor<Acc>, state: &PipelineState| {
                for k_block_idx in 0..num_k_blocks {
                    let k_block_coord = (.., .., k_block_idx, state.index());
                    let t_cr_a_1phase = t_cr_a.slice(k_block_coord);
                    let t_cr_b_1phase = t_cr_b.slice(k_block_coord);
                    gemm(tiled_mma, accum_temp, &t_cr_a_1phase, &t_cr_b_1phase, accum_temp);
                    tiled_mma.set(MmaField::ACCUMULATE, true);
                }
            };
            // The two accumulators live in Vars: the promotion's wait is inside an `if`, and a
            // register fragment from outside the branch is not rebound there.
            let acc = Var::new(accumulators);
            let tmp = Var::new(accum_temp);
            // 2xAcc: promote_if_needed. Counts the k-tile's MMAs and, at the
            // promotion interval, waits for all outstanding WGMMA writes to
            // `accum_temp` (as the C++ `warpgroup_wait<0>`), adds it into
            // `accumulators` and tells WGMMA to zero it on its next instruction.
            let promote_if_needed = |tiled_mma: &TiledMma, mma_count: Int32| {
                let mma_count = mma_count + num_k_blocks as i32;
                if_else_yield(
                    mma_count.eq(self.mma_promotion_interval as i32),
                    || {
                        let (a, t) = (acc.get(), tmp.get());
                        warpgroup::wait_group(0);
                        // Element-wise promotion: accumulators += accum_temp
                        for i in 0..acc_size {
                            a.store(i, a.load(i) + t.load(i));
                        }
                        // The next MMA overwrites `accum_temp`, which these instructions have read:
                        // the PTX ISA wants a `wgmma.fence` between them (see the module docs).
                        warpgroup::fence();
                        acc.set(a);
                        tmp.set(t);
                        let mut next = tiled_mma.clone();
                        // Signal WGMMA to zero accum_temp on next instruction
                        next.set(MmaField::ACCUMULATE, false);
                        (next, Int32::from(0))
                    },
                    || (tiled_mma.clone(), mma_count),
                )
            };

            while_carry(
                (work_tile, tile_sched, read_state, release_state),
                |(work_tile, _, _, _)| work_tile.is_valid_tile(),
                |(work_tile, mut tile_sched, mut read_state, mut release_state)| {
                    let [tile_m, tile_n, tile_l] = work_tile.tile_idx();
                    let g_d_tile = g_d_mnl.slice((.., .., tile_m, tile_n, tile_l));

                    // 2xAcc MAINLOOP
                    read_state.reset_count();
                    release_state.reset_count();
                    let (a, t) = (acc.get(), tmp.get());
                    a.fill(0.0);

                    // Start with ACCUMULATE=False so first GMMA zeros accum_temp
                    let mut tiled_mma = tiled_mma.clone();
                    tiled_mma.set(MmaField::ACCUMULATE, false);
                    let mma_count = Int32::from(0);

                    warpgroup::fence();
                    acc.set(a);
                    tmp.set(t);

                    // Prologue: first k_pipe_mmas k_tiles (no release)
                    let (tiled_mma, mma_count, read_state) = for_range_carry(
                        0,
                        prologue_mma_cnt,
                        1,
                        (tiled_mma, mma_count, read_state),
                        |_k_tile, (mut tiled_mma, mma_count, mut read_state)| {
                            // Wait for TMA copies to complete
                            mainloop_pipeline.consumer_wait(&read_state, None);
                            // WGMMA into accum_temp
                            tmp.update(|t| {
                                mmas(&mut tiled_mma, &t, &read_state);
                                t
                            });
                            warpgroup::commit_group();
                            // 2xAcc: promote_if_needed
                            let (tiled_mma, mma_count) = promote_if_needed(&tiled_mma, mma_count);
                            read_state.advance();
                            (tiled_mma, mma_count, read_state)
                        },
                    );

                    // Main loop: remaining k_tiles (with release)
                    let (_, mma_count, read_state, release_state) = for_range_carry_with(
                        prologue_mma_cnt,
                        k_tile_cnt,
                        1,
                        LoopOptions::unroll(1),
                        (tiled_mma, mma_count, read_state, release_state),
                        |_k_tile, (mut tiled_mma, mma_count, mut read_state, mut release_state)| {
                            // Wait for TMA copies to complete
                            mainloop_pipeline.consumer_wait(&read_state, None);
                            // WGMMA into accum_temp
                            tmp.update(|t| {
                                mmas(&mut tiled_mma, &t, &read_state);
                                t
                            });
                            warpgroup::commit_group();
                            // Wait on the wgmma barrier for WGMMA to complete
                            let (a, t) = (acc.get(), tmp.get());
                            warpgroup::wait_group(k_pipe_mmas as u32);
                            acc.set(a);
                            tmp.set(t);
                            // 2xAcc: promote_if_needed
                            let (tiled_mma, mma_count) = promote_if_needed(&tiled_mma, mma_count);
                            mainloop_pipeline.consumer_release(&release_state);
                            release_state.advance();
                            read_state.advance();
                            (tiled_mma, mma_count, read_state, release_state)
                        },
                    );
                    let (a, t) = (acc.get(), tmp.get());
                    warpgroup::wait_group(0);
                    acc.set(a);
                    tmp.set(t);

                    // 2xAcc: promote_residue - promote any remaining partial results
                    if_(mma_count.gt(0), || {
                        let (a, t) = (acc.get(), tmp.get());
                        for i in 0..acc_size {
                            a.store(i, a.load(i) + t.load(i));
                        }
                        acc.set(a);
                    });
                    let accumulators = acc.get();

                    // Release remaining pipeline stages from prologue
                    let release_state = for_range_carry(0, prologue_mma_cnt, 1, release_state, |_k_tile, mut state| {
                        mainloop_pipeline.consumer_release(&state);
                        state.advance();
                        state
                    });

                    // Epilogue: apply scaling, then R2S -> S2G
                    // Apply scale_a * scale_b to accumulators
                    for i in 0..acc_size {
                        accumulators.store(i, accumulators.load(i) * scale_val);
                    }

                    let t_rs_racc = tiled_copy_r2s.retile(&accumulators);
                    let t_cg_d_for_tma_partition = zipped_divide(&g_d_tile, g.epi_tile);
                    // thread(b)lock-partition for (s)mem to (g)mem copy (bSG_)
                    let (bsg_sd, bsg_gd) = cpasync::tma_partition(
                        tma_atom_d,
                        0,
                        &make_layout(1, 1),
                        &sepi_for_tma_partition,
                        &t_cg_d_for_tma_partition,
                    );
                    let epi_tile_shape = t_cg_d_for_tma_partition.shape().mode(1).clone();
                    let epi_tile_num = static_usize(size(&t_cg_d_for_tma_partition, &[1]));
                    let epi_tile_n = epi_tile_shape.mode(1).size();
                    let epi_tile_layout = make_layout(epi_tile_shape, (epi_tile_n, 1));
                    let num_prev_epi_tiles = tile_sched.num_tiles_executed() * epi_tile_num as i32;
                    for epi_idx in 0..epi_tile_num {
                        // Copy from accumulators to D registers
                        let t_rs_rd = make_fragment::<Acc>(t_rs_rd_shape.clone());
                        for epi_v in 0..size_t_rs_rd {
                            t_rs_rd.store(epi_v, t_rs_racc.load(epi_idx * size_t_rs_rd + epi_v));
                        }
                        // Type conversion (acc_dtype -> c_dtype)
                        let t_rs_rd_out = make_fragment::<C>(t_rs_rd_shape.clone());
                        let acc_vec = t_rs_rd.load_ssa();
                        t_rs_rd_out.store_ssa(&acc_vec.to::<C>());

                        // Copy from D registers to shared memory
                        let epi_buffer = (num_prev_epi_tiles + epi_idx as i32) % epi_buffers as i32;
                        copy(&tiled_copy_r2s, &t_rs_rd_out, &t_rs_sd.slice((.., .., .., epi_buffer)));
                        fence_proxy_with(
                            FenceProxyKind::AsyncShared,
                            FenceProxyOptions { space: Some(SharedSpace::Cta), ..Default::default() },
                        );
                        epilog_sync_barrier.arrive_and_wait();

                        let gmem_coord = epi_tile_layout.get_hier_coord(epi_idx);
                        // Copy from shared memory to global memory
                        if_(warp_idx.eq(this.epi_store_warp_id as i32), || {
                            copy(tma_atom_d, &bsg_sd.slice((.., epi_buffer)), &bsg_gd.slice((.., gmem_coord.clone())));
                            tma_store_pipeline.producer_commit();
                            tma_store_pipeline.producer_acquire();
                        });
                        epilog_sync_barrier.arrive_and_wait();
                    }
                    tile_sched.advance_to_next_work();
                    (tile_sched.get_current_work(), tile_sched, read_state, release_state)
                },
            );
            tma_store_pipeline.producer_tail();
        });
    }

    /// The tensors' kernel arguments for `problem`: `m`, `n`, `k`, `l`, A, B
    /// and D (the dense port's), the scales, then the schedule's.
    pub fn inputs(&self, problem: &Problem, scale_a: f32, scale_b: f32) -> Vec<KernelArg> {
        let (m, n, _, l) = problem.mnkl;
        let mut args = hopper_gemm::inputs(&self.gemm.base, problem);
        args.push(KernelArg::f32(vec![scale_a]));
        args.push(KernelArg::f32(vec![scale_b]));
        args.extend(self.gemm.tile_sched_params(m, n, l).kernel_args());
        args
    }

    /// Simulate `kernel` (built from `self`) on `problem` with at most
    /// `max_active_clusters` clusters, under `opts`, and check D against the
    /// plain Rust reference.
    pub fn run_with(
        &self,
        kernel: &Kernel,
        problem: &Problem,
        (scale_a, scale_b): (f32, f32),
        max_active_clusters: u32,
        opts: &SimOptions,
    ) -> SimReport {
        let (m, n, k, l) = problem.mnkl;
        let b = &self.gemm.base;
        let majors = hopper_gemm::gemm_majors(b);
        assert!(
            HopperWgmmaGemmKernel::is_valid_tensor_alignment(m, n, k, l, b.a_dtype, b.c_dtype, majors),
            "the contiguous dimension of A/B/D tensors is not 16 bytes aligned"
        );
        assert!(k.is_multiple_of(16), "ValueError: K dimension ({k}) must be aligned to 16 elements for FP8");
        let mut args = self.inputs(problem, scale_a, scale_b);
        let report = kernel
            .simulate_with(self.gemm.launch(m, n, l, max_active_clusters), &mut args, opts)
            .unwrap_or_else(|e| panic!("{} {:?}: {e}", kernel.name(), problem.mnkl));
        self.check(problem, (scale_a, scale_b), &args);
        report
    }

    /// [`run_with`](Self::run_with) with the default simulator options.
    pub fn run(&self, kernel: &Kernel, problem: &Problem, scales: (f32, f32), max_active_clusters: u32) -> SimReport {
        self.run_with(kernel, problem, scales, max_active_clusters, &SimOptions::default())
    }

    /// `HardwareInfo().get_max_active_clusters(cluster size)` on device 0.
    #[cfg(feature = "cuda")]
    pub fn max_active_clusters_on_device(&self) -> Result<u32, cute_rs::cuda::CudaError> {
        self.gemm.max_active_clusters_on_device()
    }

    /// Check D in `args` against `scale_a * scale_b * (A B)`: on integers, bit
    /// for bit after rounding the exact scaled sum to D's type (the scales'
    /// Float32 product is what the kernel multiplies by); on fractions within
    /// `|got - want| <= 0.02 + 0.01 |want|` (0.13 |want| for E4M3 D).
    pub fn check(&self, problem: &Problem, (scale_a, scale_b): (f32, f32), args: &[KernelArg]) {
        let b = &self.gemm.base;
        let scale = f64::from(scale_a * scale_b);
        let want: Vec<f64> = hopper_gemm::reference(b, problem).into_iter().map(|w| w * scale).collect();
        let got: Vec<f64> = args[6].to_f32().into_iter().map(f64::from).collect();
        let name = self.name();
        let mut zeros = 0;
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            match problem.data {
                hopper_gemm::Data::Integers => {
                    let rounded = f64::from(hopper_gemm::buffer(b.c_dtype, &[w as f32]).to_f32()[0]);
                    assert_eq!(g, rounded, "{name} {:?}: D element {i}: got {g}, want {w}", problem.mnkl);
                }
                hopper_gemm::Data::Fractions => {
                    let tol = if b.c_dtype.bits() == 8 { 0.02 + 0.13 * w.abs() } else { 0.02 + 0.01 * w.abs() };
                    assert!((g - w).abs() <= tol, "{name} {:?}: D element {i}: got {g}, want {w}", problem.mnkl);
                }
            }
            zeros += usize::from(w == 0.0);
        }
        // D starts out 0: inputs that leave most of it 0 would test little.
        assert!(zeros * 4 < want.len(), "{name}: {zeros} of the {} elements of D are 0", want.len());
    }
}

fn main() {
    println!("Running Hopper FP8 Dense GEMM with 2xAcc (in the simulator) with:");
    let (m, n, k, l) = (256, 256, 512, 1);
    let tile_shape_mn = (128, 128);
    let cluster_shape_mn = (1, 2);
    let (scale_a, scale_b) = (1.0, 1.0);
    println!("mnkl: ({m}, {n}, {k}, {l})");
    println!("A dtype: Float8E4M3FN, B dtype: Float8E4M3FN, D dtype: Float16, Acc dtype: Float32");
    println!("Tile Shape: {tile_shape_mn:?}, Cluster Shape: {cluster_shape_mn:?}");
    println!("MMA promotion interval: 4");
    println!("scale_a: {scale_a}, scale_b: {scale_b}");
    let gemm =
        HopperFP8WarpSpecialized2xAccGemmKernel::new(tile_shape_mn, cluster_shape_mn, 1, true, 4).setup(DType::F16);
    let kernel = gemm.build();
    // A GPU asks the driver (`max_active_clusters_on_device`); two clusters
    // here, so that each runs several of the 4 tiles.
    let report = gemm.run(&kernel, &Problem::new(m, n, k, l), (scale_a, scale_b), 2);
    println!("{}: correct\n{report}\n", kernel.name());

    match Toolchain::discover() {
        Some(tc) => match kernel.compile_ptx(&tc, Arch::Sm90a) {
            Ok(ptx) => {
                let count = |pat: &str| ptx.lines().filter(|l| l.contains(pat)).count();
                println!(
                    "PTX (sm_90a): {} lines; {} setmaxnreg, {} wgmma.mma_async, {} multicast TMA loads, {} TMA stores",
                    ptx.lines().count(),
                    count("setmaxnreg"),
                    count("wgmma.mma_async"),
                    count(".multicast::cluster"),
                    count("cp.async.bulk.tensor.3d.global.shared"),
                );
            }
            Err(e) => eprintln!("PTX compilation failed: {e}"),
        },
        None => println!("(no mlir-opt found; set CUTE_MLIR_OPT to compile to PTX)"),
    }
}
