// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause
//
// Portions of this file are ported from NVIDIA CUTLASS 4.8.1:
//   examples/python/CuTeDSL/cute/hopper/kernel/grouped_gemm/grouped_gemm.py
//   (`HopperGroupedGemmPersistentKernel`: its configuration, `_setup_attributes`,
//   `__call__`, `kernel`, `make_tensor_for_tensormap_update`, `_compute_stages`,
//   `_compute_grid`, `is_valid_dtypes`, `compute_total_num_clusters`, the
//   `_FixedTensorMapManager.update_tensormap` sequence, the host tables of
//   `run` and the comments),
//     Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Those portions are under the BSD-3-Clause licence, and the rest of the file
// is cute-rs's own, under MIT OR Apache-2.0. THIRD-PARTY-NOTICES.md has the
// licence text and lists what each part ports.

//! A grouped GEMM (`C_g = A_g * B_g` for each group `g`) for NVIDIA Hopper
//! (SM90), ported from the CuTe DSL example
//! `hopper/kernel/grouped_gemm/grouped_gemm.py`.
//!
//! It extends [`hopper_persistent_gemm`]'s warp-specialised persistent kernel
//! (a DMA warpgroup that loads with multicast TMA, one or two MMA warpgroups,
//! `PipelineTmaAsync` and `PipelineTmaStore`, the configuration, shared-memory
//! layouts and TMA atoms) with:
//!
//! * **Per-group TMA descriptors.** The TMA atoms are made once, from small
//!   tensors that carry only the data type and the major mode. Each CTA keeps
//!   three descriptors (A, B, C) in a workspace in global memory, a slot of
//!   128 bytes each, initialised from the atoms'. When a tile belongs to a
//!   group other than the previous tile's, the DMA warp rewrites the A and B
//!   descriptors (address, extents, strides, `tensormap.replace`) for that
//!   group's tensors, made from tables of the group's shape, strides and
//!   address, and the epilogue's store warp rewrites C's; the writers
//!   release the descriptor, and the threads that issue copies through it
//!   acquire it. TMA loads and stores take the descriptor's generic address
//!   (`tma_desc_ptr`).
//! * **Two update modes** (`TensorMapUpdateMode`): `GMEM` and `SMEM` (the
//!   default). With the example's defaults both rewrite the global
//!   descriptor in place (the example's `_FixedTensorMapManager` routes the
//!   `SMEM` mode through the global update unless its debug switch
//!   `GROUPED_GEMM_ENABLE_TRUE_SMEM_TMAP` is set; those switches are the
//!   fields `enable_true_smem_tmap`, `…_preupdate` and `…_publish`). In `SMEM`
//!   mode the MMA warpgroup also initialises the A and B descriptors and
//!   releases the DMA warp through a named barrier (`tensormap_ab_init_barrier`,
//!   32 DMA threads and all MMA threads).
//! * **A group-aware scheduler.** [`StaticPersistentGroupTileScheduler`]
//!   (the example defines its own wrapper of the helper): the linear cluster
//!   tile index over all the groups' cluster tiles is searched for its group, and
//!   gives the group, the tile's coordinates in it and its problem shape.
//!   Groups with no k-tiles have their C tile stored as zeros.
//!
//! The groups have `l = 1`, and every group has the same data types and
//! majors (A `k` or `m`, B `k` or `n`, C `n` or `m`; 8-bit inputs are K-major).
//!
//! The tests check it in the simulator against a plain Rust GEMM per group,
//! and assemble its PTX with `ptxas -arch=sm_90a`; `tests/gpu_hopper.rs` runs
//! it on an H100 (both update modes, every cluster shape, two MMA warpgroups,
//! FP8 and Int8 inputs, other majors, 40 groups, 100 launches of one
//! configuration), and on the same inputs its C is bit-identical to that of
//! CuTe DSL's build of the example in all 16 cases of `cutedsl-check outputs`.
//!
//! Differences from the example:
//!
//! * The groups' A, B and C lie one after another in three concatenated
//!   buffers (as `grouped_gemm`, the SM80 example, has them) and the address
//!   table `tensor_address_abc` holds each tensor's element offset into its
//!   buffer, where the example's holds device addresses (the simulator's
//!   buffers have no host-visible address); the strides table is the example's
//!   `(group_count, 3, 2)`.
//! * Every load, multicast or not, is a `copy` through the descriptor's
//!   generic address. The example issues the non-multicast load with the
//!   NVVM `cp.async.bulk.tensor` op, its coordinates computed outside the
//!   elected lane's predicate (its comment: to keep `ptxas` from sinking an
//!   `R2UR` into the predicated block); its `GROUPED_GEMM_FORCE_CUTE_COPY`
//!   path is this one.
//! * One MMA warpgroup (256 threads) increases its registers to 248, the
//!   budget its launch bound already gives, not to 232: the simulator refuses
//!   an `setmaxnreg.inc` below the current budget. Two MMA warpgroups use
//!   the example's 40 and 232.
//! * In `SMEM` mode the MMA warp releases its initialisation of the A and B
//!   descriptors (`fence.proxy.tensormap::generic.release`) before the named
//!   barrier that lets the DMA warp go on. The example has no release there
//!   (`fence_tensormap_initialization` does nothing in `SMEM` mode), and the
//!   simulator, which holds descriptors to the PTX tensor-map proxy rules,
//!   asks for one between the initialising writes and the DMA warp's acquire.
//! * With the debug switch `enable_true_smem_tmap` the shared copies of the
//!   descriptors start as the atoms' (the DMA warp and the store warp copy
//!   them), where the example rewrites copies it never initialised.
//! * The scheduler is the library's, which stops at the last group where the
//!   example's wrapper clamps the tile of an invalid work tile so that the
//!   helper's search ends.
//! * The small tensors the TMA atoms are made from have a runtime extent
//!   (`initial_extent`, a launch argument) where the example's are 16 bytes a
//!   side: a mode of one tile has no stride in cute-rs, and the groups' tile
//!   coordinates, which the atoms' TMA tensors give, need theirs.
//! * `total_num_clusters` is a launch argument, where the example's is a
//!   compile-time constant; `group_count` is a build-time one, as the
//!   example's is. The tensor-map workspace has one slot of three descriptors
//!   for each CTA of the launch.
//! * For C that is not 16 bits wide, the register-to-shared copy is as in
//!   `hopper_gemm` (a 128-bit universal atom stands in for `stmatrix`).
//! * The example's `_compute_stages` takes C's staging tiles from their own
//!   buffer, as `hopper_persistent_gemm` does.
//!
//! A peer CTA's stage is released at CTA scope, as in the example; the simulator holds
//! that to the PTX memory model, so some schedules report a race once stages are reused,
//! with a note on why (docs/limitations.md). `peer_release_cluster_scope` releases at
//! cluster scope instead.
//!
//! Run with `cargo run --release --example hopper_grouped_gemm` (on the
//! simulator).

// The Hopper ports are included as modules: their `main`s and the helpers this example does not call are unused here.
#![allow(dead_code)]

#[path = "hopper_persistent_gemm.rs"]
mod hopper_persistent_gemm;

use cute_rs::cpasync;
use cute_rs::cute_struct;
use cute_rs::pipeline::{
    Agent, CooperativeGroup, NamedBarrier, Pipeline, PipelineBarriers, PipelineState, PipelineTmaAsync,
    PipelineTmaAsyncOptions, PipelineTmaStore, PipelineUserType, make_pipeline_state, pipeline_init_arrive,
    pipeline_init_wait,
};
use cute_rs::prelude::*;
use cute_rs::utils::sm90;
use cute_rs::utils::{
    PersistentTileSchedulerParams, StaticPersistentGroupTileScheduler, TensorMapManager, TensorMapUpdateMode,
    create_initial_search_state,
};
use cute_rs::warpgroup::{self};

// Re-exported for the tests.
#[allow(unused_imports)]
pub use hopper_persistent_gemm::Majors;
use hopper_persistent_gemm::hopper_gemm;
#[allow(unused_imports)]
pub use hopper_persistent_gemm::hopper_gemm::Data;
use hopper_persistent_gemm::{HopperWgmmaGemmKernel, HopperWgmmaGemmPersistentKernel, smem_extent, static_usize};

cute_struct! {
    /// The kernel's shared memory (`SharedStorage`): the tensor-map buffer (the
    /// three descriptors' 128 bytes each; empty in `GMEM` mode), the
    /// mainloop's full and empty mbarriers, then A's and B's staged tiles and C's
    /// staging tiles, each aligned to 1024 bytes.
    pub struct SharedStorage<A, B, C>(tm_words: usize, ab_stage: usize, a_elems: usize, b_elems: usize, c_elems: usize) {
        #[align(128)]
        tensormap_buffer: MemRange<u64>[tm_words],
        mainloop_pipeline_array_ptr: MemRange<u64>[2 * ab_stage],
        #[align(1024)]
        s_a: MemRange<A>[a_elems],
        #[align(1024)]
        s_b: MemRange<B>[b_elems],
        #[align(1024)]
        s_c: MemRange<C>[c_elems],
    }
}

/// The bytes of one tensor map's slot, and the tensor maps a CTA keeps (A, B, C).
pub const BYTES_PER_TENSORMAP: usize = 128;
pub const NUM_TENSORMAPS: usize = 3;

/// The grouped GEMM (`HopperGroupedGemmPersistentKernel`): the persistent
/// kernel's configuration, the tensor-map update mode and the group count.
#[derive(Clone, Debug)]
pub struct HopperGroupedGemmPersistentKernel {
    pub gemm: HopperWgmmaGemmPersistentKernel,
    pub group_count: usize,
    pub tensormap_update_mode: TensorMapUpdateMode,
    /// Delegate the A/B tensor-map initialisation to the MMA warp for better
    /// latency hiding (`SMEM` mode).
    pub delegate_tensormap_ab_init: bool,
    /// The example's debug switches (its environment variables
    /// `GROUPED_GEMM_ENABLE_TRUE_SMEM_TMAP`, `…_PREUPDATE`, `…_PUBLISH`): the true
    /// shared-memory update and publish path of the tensor-map manager, which is
    /// off by default.
    pub enable_true_smem_tmap: bool,
    pub enable_true_smem_tmap_preupdate: bool,
    pub enable_true_smem_tmap_publish: bool,
    /// The cluster tile the group scheduler searches in: the CTA tile times the cluster.
    pub cluster_tile_shape_mnk: [usize; 3],
}

impl HopperGroupedGemmPersistentKernel {
    /// The configuration (`__init__`); the swizzle size is 1 and the raster
    /// order along M, as the example's `run` takes them.
    pub fn new(
        acc_dtype: DType,
        tile_shape_mn: (usize, usize),
        cluster_shape_mn: (usize, usize),
        group_count: usize,
        tensormap_update_mode: TensorMapUpdateMode,
    ) -> Self {
        HopperGroupedGemmPersistentKernel {
            gemm: HopperWgmmaGemmPersistentKernel::new(acc_dtype, tile_shape_mn, cluster_shape_mn, 1, true),
            group_count,
            tensormap_update_mode,
            delegate_tensormap_ab_init: tensormap_update_mode == TensorMapUpdateMode::SMEM,
            enable_true_smem_tmap: false,
            enable_true_smem_tmap_preupdate: true,
            enable_true_smem_tmap_publish: true,
            cluster_tile_shape_mnk: [0, 0, 0],
        }
    }

    /// The configuration for operands of these types and majors (the type
    /// checks of `__call__`, then `_setup_attributes`).
    pub fn setup(mut self, a_dtype: DType, b_dtype: DType, c_dtype: DType, majors: Majors) -> Self {
        self.gemm = self.gemm.setup(a_dtype, b_dtype, c_dtype, majors);
        let b = &self.gemm.base;
        // Cluster tile shape used by group tile scheduler
        self.cluster_tile_shape_mnk =
            [b.tile_shape_mnk.0 * b.cluster_shape_mn.0, b.tile_shape_mnk.1 * b.cluster_shape_mn.1, b.tile_shape_mnk.2];
        self
    }

    /// The words of the shared-memory tensor-map buffer (0 in `GMEM` mode).
    pub fn size_tensormap_in_i64(&self) -> usize {
        match self.tensormap_update_mode {
            TensorMapUpdateMode::GMEM => 0,
            TensorMapUpdateMode::SMEM => NUM_TENSORMAPS * BYTES_PER_TENSORMAP / 8,
        }
    }

    /// The kernel's name for its configuration.
    pub fn name(&self) -> String {
        let b = &self.gemm.base;
        let (tm, tn, _) = b.tile_shape_mnk;
        let (cm, cn) = b.cluster_shape_mn;
        let majors = hopper_gemm::gemm_majors(b);
        format!(
            "hopper_grouped_gemm_{}_{}_{}_{}_{}{}{}_t{tm}x{tn}_c{cm}x{cn}_g{}_{:?}",
            b.a_dtype,
            b.b_dtype,
            b.c_dtype,
            b.acc_dtype,
            majors.a,
            majors.b,
            majors.c,
            self.group_count,
            self.tensormap_update_mode,
        )
    }

    /// Check if the dtypes are valid (`is_valid_dtypes`).
    pub fn is_valid_dtypes(
        a_dtype: DType,
        b_dtype: DType,
        acc_dtype: DType,
        c_dtype: DType,
        a_major: char,
        b_major: char,
    ) -> bool {
        use DType::*;
        let mut is_valid = true;
        let valid_ab_dtypes = [F16, F8E4M3FN, F8E5M2, U8, I8];
        if !valid_ab_dtypes.contains(&a_dtype) || !valid_ab_dtypes.contains(&b_dtype) {
            return false;
        }
        // make sure a_dtype == b_dtype for Float16
        if a_dtype.bits() == 16 && a_dtype != b_dtype {
            is_valid = false;
        }
        if a_dtype.bits() != b_dtype.bits() {
            is_valid = false;
        }
        let is_int = |d: DType| matches!(d, U8 | I8);
        if is_int(a_dtype) != is_int(b_dtype) {
            is_valid = false;
        }
        // for 8-bit types, this implementation only supports k-major layout
        if (a_dtype.bits() == 8 && a_major != 'k') || (b_dtype.bits() == 8 && b_major != 'k') {
            is_valid = false;
        }
        // Define compatibility mapping between accumulator type and AB type
        let acc_ab_compatibility: &[DType] = match acc_dtype {
            F32 | F16 => &[F16, F8E4M3FN, F8E5M2],
            I32 => &[U8, I8],
            _ => return false,
        };
        if !acc_ab_compatibility.contains(&a_dtype) {
            is_valid = false;
        }
        // Define compatibility mapping between accumulator type and C type
        let acc_c_compatibility: &[DType] = match acc_dtype {
            F32 | F16 => &[F32, F16, F8E4M3FN, F8E5M2],
            _ => &[F32, F16, I32, I8, U8],
        };
        if !acc_c_compatibility.contains(&c_dtype) {
            is_valid = false;
        }
        is_valid
    }

    /// The kernel: its parameters are the concatenated buffers `a`, `b` and
    /// `c` of all the groups, the tables `problem_shape_mnkl` (`(group_count,
    /// 4)`, Int32), `strides_abc` (`(group_count, 3, 2)`, Int32) and
    /// `tensor_address_abc` (`(group_count, 3)`, Int32 element offsets into `a`,
    /// `b`, `c`), the tensor-map workspace `tensormaps` (Int64: `CTAs x 3 x 16`
    /// words, 128-byte aligned), `total_num_clusters` and `initial_extent` (the extent of
    /// the small tensors the atoms are made from, a multiple of 128).
    pub fn build(&self) -> Kernel {
        use DType as D;
        type E4 = F8E4M3FN;
        type E5 = F8E5M2;
        let b = &self.gemm.base;
        match (b.a_dtype, b.b_dtype, b.c_dtype, b.acc_dtype) {
            (D::F16, D::F16, D::F16, D::F32) => self.build_typed::<F16, F16, F16, f32>(),
            (D::F16, D::F16, D::F16, D::F16) => self.build_typed::<F16, F16, F16, F16>(),
            (D::F16, D::F16, D::F32, D::F32) => self.build_typed::<F16, F16, f32, f32>(),
            (D::F8E4M3FN, D::F8E4M3FN, D::F16, D::F32) => self.build_typed::<E4, E4, F16, f32>(),
            (D::F8E4M3FN, D::F8E5M2, D::F32, D::F32) => self.build_typed::<E4, E5, f32, f32>(),
            (D::F8E5M2, D::F8E4M3FN, D::F16, D::F16) => self.build_typed::<E5, E4, F16, F16>(),
            (D::F8E5M2, D::F8E5M2, D::F8E5M2, D::F32) => self.build_typed::<E5, E5, E5, f32>(),
            (D::I8, D::I8, D::I32, D::I32) => self.build_typed::<i8, i8, i32, i32>(),
            (D::U8, D::I8, D::F16, D::I32) => self.build_typed::<u8, i8, F16, i32>(),
            (a, b, c, acc) => panic!(
                "hopper_grouped_gemm: A {a}, B {b}, C {c}, Acc {acc} is not among the combinations this example \
                 instantiates"
            ),
        }
    }

    fn build_typed<A: Numeric, B: Numeric, C: Numeric, Acc: Numeric>(&self) -> Kernel {
        let this = self.clone();
        // `min_blocks_per_mp=1`, as the example launches it.
        Kernel::builder(self.name())
            .block_dim([self.gemm.threads_per_cta as u32, 1, 1])
            .min_blocks_per_sm(1)
            .target(Arch::Sm90a)
            .build(move || {
                let groups = this.group_count;
                let a = param_ptr_aligned::<A>("a", 16);
                let b = param_ptr_aligned::<B>("b", 16);
                let c = param_ptr_aligned::<C>("c", 16);
                let problem_shape_mnkl =
                    global_parameter_tensor::<i32>("problem_shape_mnkl", Layout::row_major((groups, 4)));
                let strides_abc = global_parameter_tensor::<i32>("strides_abc", Layout::row_major((groups, 3, 2)));
                let tensor_address_abc =
                    global_parameter_tensor::<i32>("tensor_address_abc", Layout::row_major((groups, 3)));
                let tensormaps = param_ptr_aligned::<u64>("tensormaps", BYTES_PER_TENSORMAP);
                let total_num_clusters = param_scalar::<i32>("total_num_clusters");
                let initial_extent = param_extent("initial_extent", GROUP_ALIGN);
                this.call::<A, B, C, Acc>(
                    &a,
                    &b,
                    &c,
                    &problem_shape_mnkl,
                    &strides_abc,
                    &tensor_address_abc,
                    &tensormaps,
                    total_num_clusters,
                    initial_extent,
                );
            })
    }

    /// The tile scheduler's parameters for `total_num_clusters` cluster tiles
    /// (`_compute_grid`): one problem of `cluster_m x cluster_n x total` tiles.
    pub fn tile_sched_params(&self, total_num_clusters: impl Into<IndexExpr>) -> PersistentTileSchedulerParams {
        let (cm, cn) = self.gemm.base.cluster_shape_mn;
        PersistentTileSchedulerParams::new(
            Shape::from((cm, cn, total_num_clusters.into())),
            [cm, cn, 1],
            Default::default(),
        )
    }

    /// The launch for `total_num_clusters` cluster tiles with at most
    /// `max_active_clusters` clusters resident (`_compute_grid`'s grid and the
    /// `launch` of `__call__`).
    pub fn launch(&self, total_num_clusters: usize, max_active_clusters: u32) -> LaunchConfig {
        let grid = StaticPersistentGroupTileScheduler::get_grid_shape(
            &self.tile_sched_params(total_num_clusters.max(1)),
            max_active_clusters,
        );
        let (cm, cn) = self.gemm.base.cluster_shape_mn;
        LaunchConfig::new(grid, [self.gemm.threads_per_cta as u32, 1, 1]).with_cluster([cm as u32, cn as u32, 1])
    }

    /// `__call__`: the TMA atoms and tensors (made from small tensors that
    /// carry only the data type and the major mode), the shared-memory layouts,
    /// then the kernel.
    #[allow(clippy::too_many_arguments)]
    fn call<A: Numeric, B: Numeric, C: Numeric, Acc: Numeric>(
        &self,
        a: &Ptr<A>,
        b: &Ptr<B>,
        c: &Ptr<C>,
        problem_shape_mnkl: &Tensor<i32>,
        strides_abc: &Tensor<i32>,
        tensor_address_abc: &Tensor<i32>,
        tensormaps: &Ptr<u64>,
        total_num_clusters: Int32,
        initial_extent: Int32,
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
        // Small tensors that carry only the dtype and the majorness. Their extents are the
        // runtime `initial_extent` (the example's are 16 bytes a side, static, with a
        // dynamic batch mode): a mode of one tile has no stride in cute-rs, and the tiles'
        // coordinates of the groups, which these tensors' TMA tensors give, must keep theirs.
        let initial = |mode0_major: bool| {
            let e = IndexExpr::from(initial_extent);
            let area = e.clone() * e.clone();
            if mode0_major {
                Layout::new((e.clone(), e.clone(), e.clone()), (1usize, e, area))
            } else {
                Layout::new((e.clone(), e.clone(), e.clone()), (e, 1usize, area))
            }
        };
        let initial_a = make_tensor(a, initial(!g.a_layout.is_k_major_a()));
        let initial_b = make_tensor(b, initial(!g.b_layout.is_k_major_b()));
        let initial_c = make_tensor(c, initial(!g.c_layout.is_n_major_c()));
        let (tma_atom_a, tma_tensor_a) = HopperWgmmaGemmKernel::make_tma_atoms_and_tensors(
            &initial_a,
            &a_smem_layout_staged,
            (g.tile_shape_mnk.0, g.tile_shape_mnk.2),
            g.cluster_shape_mn.1,
        );
        let (tma_atom_b, tma_tensor_b) = HopperWgmmaGemmKernel::make_tma_atoms_and_tensors(
            &initial_b,
            &b_smem_layout_staged,
            (g.tile_shape_mnk.1, g.tile_shape_mnk.2),
            g.cluster_shape_mn.0,
        );
        let (tma_atom_c, tma_tensor_c) =
            HopperWgmmaGemmKernel::make_tma_store_atoms_and_tensors(&initial_c, &epi_smem_layout_staged, g.epi_tile);
        let tile_sched_params = self.tile_sched_params(IndexExpr::from(total_num_clusters));
        self.kernel::<A, B, C, Acc>(
            &tma_atom_a,
            &tma_tensor_a,
            &tma_atom_b,
            &tma_tensor_b,
            &tma_atom_c,
            &tma_tensor_c,
            g.tiled_mma(),
            &g.cta_layout_mnk(),
            &a_smem_layout_staged,
            &b_smem_layout_staged,
            &epi_smem_layout_staged,
            &tile_sched_params,
            (a, b, c),
            problem_shape_mnkl,
            strides_abc,
            tensor_address_abc,
            tensormaps,
        );
    }

    /// The tensor of one group's A (`tensor_index` 0), B (1) or C (2) for a
    /// tensor-map update (`make_tensor_for_tensormap_update`): its base from
    /// the table of offsets, its extents from the group's problem shape and
    /// its strides from the table of strides; `l` is the group's, 1 (stride 0).
    fn make_tensor_for_tensormap_update<T: Numeric>(
        base: &Ptr<T>,
        group_idx: Int32,
        problem_shape_mnk: (Int32, Int32, Int32),
        problem_sizes_mnkl: &Tensor<i32>,
        strides_abc: &Tensor<i32>,
        tensor_address_abc: &Tensor<i32>,
        tensor_index: i32,
    ) -> Tensor<T> {
        let offset = tensor_address_abc.load((group_idx, tensor_index));
        let ptr = base.offset(offset);
        let stride_mn = strides_abc.load((group_idx, tensor_index, 0));
        let stride_k = strides_abc.load((group_idx, tensor_index, 1));
        let (m, n, k) = problem_shape_mnk;
        let l = problem_sizes_mnkl.load((group_idx, 3));
        let (d0, d1) = match tensor_index {
            // tensor A
            0 => (m, k),
            // tensor B
            1 => (n, k),
            // tensor C
            _ => (m, n),
        };
        make_tensor(
            &ptr,
            Layout::new(
                (IndexExpr::from(d0), IndexExpr::from(d1), IndexExpr::from(l)),
                (IndexExpr::from(stride_mn), IndexExpr::from(stride_k), IndexExpr::from(0)),
            ),
        )
    }

    /// The example's `_FixedTensorMapManager.update_tensormap`: point the
    /// descriptors at the groups' tensors, on warp `warp_id`. Each item is the
    /// call of `update_tma_descriptor` for one tensor (the atoms of A and B
    /// have types of their own), the descriptor's global pointer and its
    /// shared-memory copy's. Unlike [`TensorMapManager::update_tensormap`] it
    /// edits the descriptor in global memory in `SMEM` mode as well, unless the
    /// debug switch `enable_true_smem_tmap` is set.
    fn update_tensormap(&self, warp_id: i32, items: &[(&dyn Fn(&Ptr<u64>), Ptr<u64>, Option<Ptr<u64>>)]) {
        let smem_mode = self.tensormap_update_mode == TensorMapUpdateMode::SMEM;
        let true_smem = smem_mode && self.enable_true_smem_tmap;
        let warp = make_warp_uniform(warp_idx());
        // Hoist the shared pointers' uniformization outside predicated blocks.
        let uniform: Vec<Option<Ptr<u64>>> = items
            .iter()
            .map(|(_, _, smem)| {
                smem.as_ref().map(|p| {
                    make_ptr::<u64>(make_warp_uniform(p.toint_i32()), AddressSpace::Smem, Some(p.alignment().max(8)))
                })
            })
            .collect();
        if_(warp.eq(warp_id), || {
            if true_smem && self.enable_true_smem_tmap_preupdate {
                for ((update, _, _), sptr) in items.iter().zip(&uniform) {
                    update(sptr.as_ref().expect("a shared descriptor copy"));
                }
            }
            if_(elect_one(), || {
                cp_async_bulk_commit_group();
                cp_async_bulk_wait_group(0, true);
            });
            sync_warp();
            if true_smem && self.enable_true_smem_tmap_publish {
                for ((_, gptr, _), sptr) in items.iter().zip(&uniform) {
                    cpasync::cp_fence_tma_desc_release(gptr, sptr.as_ref().expect("a shared descriptor copy"));
                }
            } else {
                for (update, gptr, _) in items {
                    update(gptr);
                }
                sync_warp();
                cpasync::fence_tma_desc_release();
            }
        });
    }

    /// GPU device kernel performing the grouped GEMM computation (`kernel`).
    #[allow(clippy::too_many_arguments)]
    fn kernel<A: Numeric, B: Numeric, C: Numeric, Acc: Numeric>(
        &self,
        tma_atom_a: &CopyAtom<A>,
        m_a_mkl: &Tensor<Ident>,
        tma_atom_b: &CopyAtom<B>,
        m_b_nkl: &Tensor<Ident>,
        tma_atom_c: &CopyAtom<C>,
        m_c_mnl: &Tensor<Ident>,
        tiled_mma: TiledMma,
        cta_layout_mnk: &Layout,
        a_smem_layout_staged: &ComposedLayout,
        b_smem_layout_staged: &ComposedLayout,
        epi_smem_layout_staged: &ComposedLayout,
        tile_sched_params: &PersistentTileSchedulerParams,
        (a_base, b_base, c_base): (&Ptr<A>, &Ptr<B>, &Ptr<C>),
        problem_sizes_mnkl: &Tensor<i32>,
        strides_abc: &Tensor<i32>,
        ptrs_abc: &Tensor<i32>,
        tensormaps: &Ptr<u64>,
    ) {
        let this = &self.gemm;
        let g = &this.base;
        let group_count = self.group_count;
        let tidx = thread_idx().x;
        let warp_idx = make_warp_uniform(warp_idx());

        // Prefetch Tma desc
        if_(warp_idx.eq(0), || {
            cpasync::prefetch_descriptor(tma_atom_a);
            cpasync::prefetch_descriptor(tma_atom_b);
            cpasync::prefetch_descriptor(tma_atom_c);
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
            self.size_tensormap_in_i64(),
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

        // Generate smem tensor A/B/C
        let s_a = storage.s_a.get_tensor_composed(a_smem_layout_staged.clone());
        let s_b = storage.s_b.get_tensor_composed(b_smem_layout_staged.clone());
        let s_c = storage.s_c.get_tensor_composed(epi_smem_layout_staged.clone());

        // Local_tile partition global tensors: (bM, bK, RestM, RestK, RestL) and so on
        let (bm, bn, bk) = g.tile_shape_mnk;
        let g_a_mkl = local_tile(m_a_mkl, (bm, bk), (.., .., ..));
        let g_b_nkl = local_tile(m_b_nkl, (bn, bk), (.., .., ..));
        let g_c_mnl = local_tile(m_c_mnl, (bm, bn), (.., .., ..));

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

        // Cluster wait for barrier init
        pipeline_init_wait(Some(cluster_shape));

        // Setup per-SM tensor map pointers (shared by DMA and MMA warps)
        let (bid, grid) = (block_idx(), grid_dim());
        let sm_idx = bid.z * grid.y * grid.x + bid.y * grid.x + bid.x;
        let tensormap_manager = TensorMapManager::new(self.tensormap_update_mode, BYTES_PER_TENSORMAP);
        let slot_words = (BYTES_PER_TENSORMAP / 8) as i32;
        let tensormap_ptr = |i: i32| {
            tensormap_manager.get_tensormap_ptr(
                &tensormaps.offset((sm_idx * NUM_TENSORMAPS as i32 + i) * slot_words),
                AddressSpace::Gmem,
            )
        };
        let tensormap_a_ptr = tensormap_ptr(0);
        let tensormap_b_ptr = tensormap_ptr(1);
        let tensormap_c_ptr = tensormap_ptr(2);

        // SMEM buffer pointers for tensor maps (only in SMEM mode)
        let smem_ptrs: Vec<Ptr<u64>> = if self.tensormap_update_mode == TensorMapUpdateMode::SMEM {
            let base = storage.tensormap_buffer.data_ptr();
            (0..NUM_TENSORMAPS as i32).map(|i| base.offset(i * slot_words)).collect()
        } else {
            Vec::new()
        };

        // barrier_id=2 (barrier_id=1 is already used by epilog_sync_barrier). Only the load warp
        // (32 threads) + all MMA threads participate: DMA warps 1-3 are idle and never reach it.
        let tensormap_ab_init_barrier = NamedBarrier::new(2, this.num_mma_threads + 32);

        let warp_group_idx = make_warp_uniform(tidx / this.num_threads_per_warp_group as i32);
        let is_dma_warp_group = warp_group_idx.lt(this.num_dma_warp_groups as i32);
        if_(is_dma_warp_group, || setmaxregister_decrease(this.load_register_requirement));

        // /////////////////////////////////////////////////////////////////////
        //  DMA warp group (load A/B with TMA, update tensor maps A/B per group)
        // /////////////////////////////////////////////////////////////////////
        if_(warp_idx.eq(this.load_warp_id as i32), || {
            // Initialize tensor maps A/B (either here or delegated to MMA warp)
            if !self.delegate_tensormap_ab_init {
                tensormap_manager.init_tensormap_from_atom(tma_atom_a, &tensormap_a_ptr, this.load_warp_id as i32);
                tensormap_manager.init_tensormap_from_atom(tma_atom_b, &tensormap_b_ptr, this.load_warp_id as i32);
                tensormap_manager.fence_tensormap_initialization();
            } else {
                // Delegate path: wait for MMA warp to finish A/B tensor map init.
                // Must be unconditional (before the tile loop) so every CTA
                // participates even when it processes zero tiles.
                tensormap_ab_init_barrier.arrive_and_wait();
            }

            // (The example's true shared-memory path rewrites copies it never initialised.)
            if self.enable_true_smem_tmap && self.tensormap_update_mode == TensorMapUpdateMode::SMEM {
                tensormap_manager.init_tensormap_from_atom(tma_atom_a, &smem_ptrs[0], this.load_warp_id as i32);
                tensormap_manager.init_tensormap_from_atom(tma_atom_b, &smem_ptrs[1], this.load_warp_id as i32);
            }

            let last_group_idx = Int32::from(-1);

            // Create a per-warp scheduler (same state - each warp runs its own instance)
            let tile_sched = StaticPersistentGroupTileScheduler::create(
                tile_sched_params,
                bid,
                grid,
                self.cluster_tile_shape_mnk,
                create_initial_search_state(),
                group_count,
                problem_sizes_mnkl,
                false,
            );
            let mut tile_sched = tile_sched;
            let work_tile = tile_sched.initial_work_tile_info();
            let producer_state = make_pipeline_state(PipelineUserType::Producer, g.ab_stage);

            let (_, _, mut producer_state, _) = while_carry(
                (work_tile, tile_sched, producer_state, last_group_idx),
                |(work_tile, _, _, _)| work_tile.is_valid_tile(),
                |(work_tile, mut tile_sched, producer_state, last_group_idx)| {
                    let grouped_info = work_tile.group_search_result();
                    let cur_group_idx = grouped_info.group_idx;
                    let cur_k_tile_cnt = grouped_info.cta_tile_count_k;

                    let producer_state = if_else_yield(
                        cur_k_tile_cnt.ne(0),
                        || {
                            let is_group_changed = cur_group_idx.ne(last_group_idx);
                            if_(is_group_changed, || {
                                let shape = (
                                    grouped_info.problem_shape_m,
                                    grouped_info.problem_shape_n,
                                    grouped_info.problem_shape_k,
                                );
                                let real_a = Self::make_tensor_for_tensormap_update(
                                    a_base,
                                    cur_group_idx,
                                    shape,
                                    problem_sizes_mnkl,
                                    strides_abc,
                                    ptrs_abc,
                                    0,
                                );
                                let real_b = Self::make_tensor_for_tensormap_update(
                                    b_base,
                                    cur_group_idx,
                                    shape,
                                    problem_sizes_mnkl,
                                    strides_abc,
                                    ptrs_abc,
                                    1,
                                );
                                self.update_tensormap(
                                    this.load_warp_id as i32,
                                    &[
                                        (
                                            &|p| cpasync::update_tma_descriptor(tma_atom_a, &real_a, p),
                                            tensormap_a_ptr.clone(),
                                            smem_ptrs.first().cloned(),
                                        ),
                                        (
                                            &|p| cpasync::update_tma_descriptor(tma_atom_b, &real_b, p),
                                            tensormap_b_ptr.clone(),
                                            smem_ptrs.get(1).cloned(),
                                        ),
                                    ],
                                );
                                tensormap_manager.fence_tensormap_update(&tensormap_a_ptr);
                                tensormap_manager.fence_tensormap_update(&tensormap_b_ptr);
                            });

                            let mma_tile_coord_mnl =
                                (grouped_info.cta_tile_idx_m, grouped_info.cta_tile_idx_n, Int32::from(0));
                            let t_ag_a_slice = t_ag_a.slice((.., mma_tile_coord_mnl.0, .., mma_tile_coord_mnl.2));
                            let t_bg_b_slice = t_bg_b.slice((.., mma_tile_coord_mnl.1, .., mma_tile_coord_mnl.2));

                            // Cache the loop-invariant TMA descriptor addresses before the K-loop.
                            let tma_a_desc_ptr = tensormap_manager
                                .get_tensormap_ptr(&tensormap_a_ptr, AddressSpace::Generic)
                                .toint_i64();
                            let tma_b_desc_ptr = tensormap_manager
                                .get_tensormap_ptr(&tensormap_b_ptr, AddressSpace::Generic)
                                .toint_i64();
                            let mut producer_state = producer_state;
                            producer_state.reset_count();
                            for_range_carry_with(
                                0,
                                cur_k_tile_cnt,
                                1,
                                LoopOptions::unroll(1),
                                producer_state,
                                |_k_tile, mut state| {
                                    mainloop_pipeline.producer_acquire(&state, None);
                                    let bar = mainloop_pipeline.producer_get_barrier(&state);
                                    let args = |mask: Option<Int16>, desc: Int64| {
                                        let args = CopyArgs::new().tma_bar_ptr(&bar).tma_desc_ptr(desc);
                                        match mask {
                                            Some(mask) => args.mcast_mask(mask),
                                            None => args,
                                        }
                                    };
                                    // Multicast loads and plain ones alike go through the group's descriptor.
                                    copy_with(
                                        tma_atom_a,
                                        &t_ag_a_slice.slice((.., state.count())),
                                        &t_as_a.slice((.., state.index())),
                                        args(a_mcast_mask, tma_a_desc_ptr),
                                    );
                                    copy_with(
                                        tma_atom_b,
                                        &t_bg_b_slice.slice((.., state.count())),
                                        &t_bs_b.slice((.., state.index())),
                                        args(b_mcast_mask, tma_b_desc_ptr),
                                    );
                                    mainloop_pipeline.producer_commit(&state);
                                    state.advance();
                                    state
                                },
                            )
                        },
                        // k_tile_cnt == 0: tensor map init already done before loop
                        || producer_state,
                    );

                    tile_sched.advance_to_next_work();
                    (tile_sched.get_current_work(), tile_sched, producer_state, cur_group_idx)
                },
            );
            mainloop_pipeline.producer_tail(&mut producer_state);
        });

        // /////////////////////////////////////////////////////////////////////
        //  MMA warp group (WGMMA + epilogue, update tensor map C per group)
        // /////////////////////////////////////////////////////////////////////
        if_(!is_dma_warp_group, || {
            setmaxregister_increase(this.mma_register_requirement);

            // MMA warp always initializes tensor map C
            tensormap_manager.init_tensormap_from_atom(tma_atom_c, &tensormap_c_ptr, this.epi_store_warp_id as i32);
            // When delegating, MMA warp also initializes A/B and signals DMA warp
            if self.delegate_tensormap_ab_init {
                tensormap_manager.init_tensormap_from_atom(tma_atom_a, &tensormap_a_ptr, this.epi_store_warp_id as i32);
                tensormap_manager.init_tensormap_from_atom(tma_atom_b, &tensormap_b_ptr, this.epi_store_warp_id as i32);
                // Release the initialising writes to the tensormap proxy before the DMA warp, which
                // acquires the descriptors after the barrier, goes on (see the module docs).
                cpasync::fence_tma_desc_release();
                tensormap_ab_init_barrier.arrive_and_wait();
            }

            if self.enable_true_smem_tmap && self.tensormap_update_mode == TensorMapUpdateMode::SMEM {
                tensormap_manager.init_tensormap_from_atom(tma_atom_c, &smem_ptrs[2], this.epi_store_warp_id as i32);
            }
            tensormap_manager.fence_tensormap_initialization();

            let tile_sched = StaticPersistentGroupTileScheduler::create(
                tile_sched_params,
                bid,
                grid,
                self.cluster_tile_shape_mnk,
                create_initial_search_state(),
                group_count,
                problem_sizes_mnkl,
                false,
            );
            let mut tile_sched = tile_sched;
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
            // One CTA's C tile, for the accumulators' shape
            let g_c_tile0 = local_tile(m_c_mnl, (bm, bn), (Int32::from(0), Int32::from(0), Int32::from(0)));
            let acc_shape = thr_mma.create_thread_view_c(&g_c_tile0).shape().clone();
            let accumulators = tiled_mma.make_fragment_c::<Acc>(&acc_shape);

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
            let t_rs_sd = thr_copy_r2s.create_destination_view_for_thread(&s_c);
            let rd_shape = thr_copy_r2s.create_source_view_for_thread(&s_c).shape().clone();
            let t_rs_rd_shape: Shape = Tree::Branch((0..3).map(|i| rd_shape.mode(i).clone()).collect());
            let size_t_rs_rd = make_fragment::<Acc>(t_rs_rd_shape.clone()).size();
            let epi_buffers = static_usize(size(&t_rs_sd, &[3]));
            let sepi_for_tma_partition = s_c.group_modes(0, 2);

            let k_pipe_mmas: usize = 1;
            let epilog_sync_barrier = NamedBarrier::new(1, this.num_mma_threads);
            // Initialize tma store pipeline
            let tma_store_pipeline =
                PipelineTmaStore::create(g.epi_stage, CooperativeGroup::new(Agent::Thread, this.num_mma_threads));

            // The k-blocks of one pipeline stage.
            let mmas = |tiled_mma: &mut TiledMma, accumulators: &Tensor<Acc>, state: &PipelineState| {
                for k_block_idx in 0..num_k_blocks {
                    let k_block_coord = (.., .., k_block_idx, state.index());
                    let t_cr_a_1phase = t_cr_a.slice(k_block_coord);
                    let t_cr_b_1phase = t_cr_b.slice(k_block_coord);
                    gemm(tiled_mma, accumulators, &t_cr_a_1phase, &t_cr_b_1phase, accumulators);
                }
            };

            let last_group_idx_mma = Int32::from(-1);
            while_carry(
                (work_tile, tile_sched, read_state, release_state, accumulators, last_group_idx_mma),
                |(work_tile, _, _, _, _, _)| work_tile.is_valid_tile(),
                |(work_tile, mut tile_sched, mut read_state, mut release_state, accumulators, last_group_idx_mma)| {
                    let grouped_info = work_tile.group_search_result();
                    let cur_group_idx = grouped_info.group_idx;
                    let cur_k_tile_cnt = grouped_info.cta_tile_count_k;

                    // Per-group tensor map C update (only the epi_store warp issues it)
                    let is_group_changed = cur_group_idx.ne(last_group_idx_mma);
                    if_(is_group_changed & warp_idx.eq(this.epi_store_warp_id as i32), || {
                        let real_c = Self::make_tensor_for_tensormap_update(
                            c_base,
                            cur_group_idx,
                            (grouped_info.problem_shape_m, grouped_info.problem_shape_n, grouped_info.problem_shape_k),
                            problem_sizes_mnkl,
                            strides_abc,
                            ptrs_abc,
                            2,
                        );
                        self.update_tensormap(
                            this.epi_store_warp_id as i32,
                            &[(
                                &|p| cpasync::update_tma_descriptor(tma_atom_c, &real_c, p),
                                tensormap_c_ptr.clone(),
                                smem_ptrs.get(2).cloned(),
                            )],
                        );
                        tensormap_manager.fence_tensormap_update(&tensormap_c_ptr);
                    });

                    let mma_tile_coord_mnl = (grouped_info.cta_tile_idx_m, grouped_info.cta_tile_idx_n, Int32::from(0));
                    let g_c_tile =
                        g_c_mnl.slice((.., .., mma_tile_coord_mnl.0, mma_tile_coord_mnl.1, mma_tile_coord_mnl.2));

                    // MAINLOOP
                    read_state.reset_count();
                    release_state.reset_count();
                    accumulators.fill(Acc::from_bits(0));
                    let mut tiled_mma = tiled_mma.clone();
                    tiled_mma.set(MmaField::ACCUMULATE, true);
                    warpgroup::fence();

                    let prologue_mma_cnt = Int32::from(k_pipe_mmas as i32).min(cur_k_tile_cnt);

                    let (accumulators, read_state) = for_range_carry_with(
                        0,
                        prologue_mma_cnt,
                        1,
                        LoopOptions::unroll(1),
                        (accumulators, read_state),
                        |_k_tile, (accumulators, mut read_state)| {
                            // Wait for TMA copies to complete
                            mainloop_pipeline.consumer_wait(&read_state, None);
                            // WGMMA
                            mmas(&mut tiled_mma, &accumulators, &read_state);
                            warpgroup::commit_group();
                            read_state.advance();
                            (accumulators, read_state)
                        },
                    );
                    let (accumulators, read_state, release_state) = for_range_carry_with(
                        prologue_mma_cnt,
                        cur_k_tile_cnt,
                        1,
                        LoopOptions::unroll(1),
                        (accumulators, read_state, release_state),
                        |_k_tile, (accumulators, mut read_state, mut release_state)| {
                            // Wait for TMA copies to complete
                            mainloop_pipeline.consumer_wait(&read_state, None);
                            // WGMMA
                            mmas(&mut tiled_mma, &accumulators, &read_state);
                            warpgroup::commit_group();
                            // Wait on the wgmma barrier for WGMMA to complete
                            warpgroup::wait_group(k_pipe_mmas as u32);
                            mainloop_pipeline.consumer_release(&release_state);
                            release_state.advance();
                            read_state.advance();
                            (accumulators, read_state, release_state)
                        },
                    );
                    warpgroup::wait_group(0);
                    let release_state = for_range_carry_with(
                        0,
                        prologue_mma_cnt,
                        1,
                        LoopOptions::unroll(1),
                        release_state,
                        |_k_tile, mut state| {
                            mainloop_pipeline.consumer_release(&state);
                            state.advance();
                            state
                        },
                    );

                    // Epilogue
                    let t_rs_racc = tiled_copy_r2s.retile(&accumulators);
                    let t_cg_c_for_tma_partition = zipped_divide(&g_c_tile, g.epi_tile);
                    // thread(b)lock-partition for (s)mem to (g)mem copy (bSG_)
                    let (bsg_sd, bsg_gd) = cpasync::tma_partition(
                        tma_atom_c,
                        0,
                        &make_layout(1, 1),
                        &sepi_for_tma_partition,
                        &t_cg_c_for_tma_partition,
                    );
                    let epi_tile_shape = t_cg_c_for_tma_partition.shape().mode(1).clone();
                    let epi_tile_num = static_usize(size(&t_cg_c_for_tma_partition, &[1]));
                    let epi_tile_n = epi_tile_shape.mode(1).size();
                    let epi_tile_layout = make_layout(epi_tile_shape, (epi_tile_n, 1));
                    let tma_c_desc_ptr =
                        tensormap_manager.get_tensormap_ptr(&tensormap_c_ptr, AddressSpace::Generic).toint_i64();
                    let num_prev_epi_tiles = tile_sched.num_tiles_executed() * epi_tile_num as i32;
                    for epi_idx in 0..epi_tile_num {
                        // Copy from accumulators to D registers
                        let t_rs_rd = make_fragment::<Acc>(t_rs_rd_shape.clone());
                        for epi_v in 0..size_t_rs_rd {
                            t_rs_rd.store(epi_v, t_rs_racc.load(epi_idx * size_t_rs_rd + epi_v));
                        }
                        // Type conversion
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
                        // Copy from shared memory to global memory (TMA store with updated desc)
                        if_(warp_idx.eq(this.epi_store_warp_id as i32), || {
                            copy_with(
                                tma_atom_c,
                                &bsg_sd.slice((.., epi_buffer)),
                                &bsg_gd.slice((.., gmem_coord.clone())),
                                CopyArgs::new().tma_desc_ptr(tma_c_desc_ptr),
                            );
                            tma_store_pipeline.producer_commit();
                            tma_store_pipeline.producer_acquire();
                        });
                        epilog_sync_barrier.arrive_and_wait();
                    }

                    tile_sched.advance_to_next_work();
                    (tile_sched.get_current_work(), tile_sched, read_state, release_state, accumulators, cur_group_idx)
                },
            );
            tma_store_pipeline.producer_tail();
        });
    }
}

// /////////////////////////////////////////////////////////////////////////////
//  Host data, reference and run
// /////////////////////////////////////////////////////////////////////////////

/// The groups of a grouped GEMM and their data: each group's `(m, n, k)`
/// (`l` is 1), the inputs (`Data`) and a seed.
#[derive(Clone, Debug)]
pub struct Groups {
    pub mnk: Vec<(usize, usize, usize)>,
    pub data: Data,
    pub seed: u64,
}

impl Groups {
    pub fn new(mnk: &[(usize, usize, usize)]) -> Groups {
        Groups { mnk: mnk.to_vec(), data: Data::Integers, seed: 2025 }
    }

    /// The total cluster tiles over all groups (`compute_total_num_clusters`), in
    /// cluster tiles of `cluster_tile_shape_mn` (the CTA tile times the cluster).
    pub fn total_num_clusters(&self, cluster_tile_shape_mn: (usize, usize)) -> usize {
        self.mnk
            .iter()
            .map(|&(m, n, _)| m.div_ceil(cluster_tile_shape_mn.0) * n.div_ceil(cluster_tile_shape_mn.1))
            .sum()
    }
}

/// The element offset of `(i, j)` in a `(s0, s1)` tensor, mode 0 or 1 contiguous.
fn offset(i: usize, j: usize, s0: usize, s1: usize, mode0_major: bool) -> usize {
    if mode0_major { i + j * s0 } else { i * s1 + j }
}

/// The strides of a `(mode0, mode1)` tensor (`create_group_metadata`'s `get_stride`).
fn get_stride(mode0: usize, mode1: usize, mode0_major: bool) -> (usize, usize) {
    if mode0_major { (1, mode0) } else { (mode1, 1) }
}

/// A group's tensor starts at a multiple of this many elements in the concatenated
/// buffer (16 bytes for every element type, and more).
const GROUP_ALIGN: usize = 128;

/// Deterministic values for a tensor of `dtype` (`create_and_permute_tensor`'s random initialisation, as
/// `hopper_gemm` draws them).
fn values(len: usize, dtype: DType, data: Data, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let unsigned = dtype == DType::U8;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            match data {
                Data::Integers if unsigned => (state >> 33) as f32 % 5.0,
                Data::Integers => ((state >> 33) % 5) as f32 - 2.0,
                Data::Fractions => ((state >> 33) % 128) as f32 / 64.0 - 1.0,
            }
        })
        .collect()
}

/// The values of a buffer of `dtype` as f64.
fn read(dtype: DType, arg: &KernelArg) -> Vec<f64> {
    match dtype {
        DType::I32 => arg.to_vec::<i32>().into_iter().map(f64::from).collect(),
        DType::I8 => arg.to_vec::<i8>().into_iter().map(f64::from).collect(),
        DType::U8 => arg.to_vec::<u8>().into_iter().map(f64::from).collect(),
        _ => arg.to_f32().into_iter().map(f64::from).collect(),
    }
}

/// What C holds before the kernel runs: not 0, so that a tile the kernel misses (or
/// writes outside its group) shows.
const C_SENTINEL: f32 = 5.0;

/// The host side of a grouped problem for the configured kernel: the
/// concatenated buffers and tables, and where each group is in them.
pub struct HostProblem {
    /// A, B and C of each group as the example's `torch` tensors lay them out (in
    /// the configured majors), as the values the device holds (fractions rounded to the type).
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub c_len: usize,
    /// Each group's element offsets into A, B and C.
    pub offsets: Vec<[usize; 3]>,
}

impl HopperGroupedGemmPersistentKernel {
    fn majors(&self) -> Majors {
        hopper_gemm::gemm_majors(&self.gemm.base)
    }

    /// The groups' operands (`create_tensors_for_all_groups`): A and B of
    /// every group with values from [`values`], each starting [`GROUP_ALIGN`]-aligned.
    pub fn host_problem(&self, groups: &Groups) -> HostProblem {
        let b = &self.gemm.base;
        let (mut a, mut bb) = (Vec::new(), Vec::new());
        let mut c_len = 0;
        let mut offsets = Vec::new();
        let held = |d: DType, v: Vec<f32>| -> Vec<f32> {
            read(d, &hopper_gemm::buffer(d, &v)).into_iter().map(|x| x as f32).collect()
        };
        for (g, &(m, n, k)) in groups.mnk.iter().enumerate() {
            offsets.push([a.len(), bb.len(), c_len]);
            let seed = groups.seed + 7 * g as u64;
            a.extend(held(b.a_dtype, values(m * k, b.a_dtype, groups.data, seed)));
            bb.extend(held(b.b_dtype, values(n * k, b.b_dtype, groups.data, seed + 1)));
            c_len += m * n;
            a.resize(a.len().next_multiple_of(GROUP_ALIGN), 0.0);
            bb.resize(bb.len().next_multiple_of(GROUP_ALIGN), 0.0);
            c_len = c_len.next_multiple_of(GROUP_ALIGN);
        }
        HostProblem { a, b: bb, c_len, offsets }
    }

    /// The kernel arguments for `groups` and a workspace of tensor maps for `ctas` CTAs: the
    /// buffers (C filled with [`C_SENTINEL`]), the tables, the workspace and `total_num_clusters`.
    pub fn inputs(&self, groups: &Groups, host: &HostProblem, ctas: usize) -> Vec<KernelArg> {
        let b = &self.gemm.base;
        let majors = self.majors();
        let mut shapes = Vec::new();
        let mut strides = Vec::new();
        let mut addresses = Vec::new();
        for (&(m, n, k), o) in groups.mnk.iter().zip(&host.offsets) {
            shapes.extend([m as i32, n as i32, k as i32, 1]);
            let (sa, sb, sc) = (
                get_stride(m, k, majors.a == 'm'),
                get_stride(n, k, majors.b == 'n'),
                get_stride(m, n, majors.c == 'm'),
            );
            for (x, y) in [sa, sb, sc] {
                strides.extend([x as i32, y as i32]);
            }
            addresses.extend(o.map(|x| x as i32));
        }
        let cluster_tile = (b.tile_shape_mnk.0 * b.cluster_shape_mn.0, b.tile_shape_mnk.1 * b.cluster_shape_mn.1);
        vec![
            hopper_gemm::buffer(b.a_dtype, &host.a),
            hopper_gemm::buffer(b.b_dtype, &host.b),
            hopper_gemm::buffer(b.c_dtype, &vec![C_SENTINEL; host.c_len.max(1)]),
            KernelArg::buffer(&shapes),
            KernelArg::buffer(&strides),
            KernelArg::buffer(&addresses),
            KernelArg::buffer(&vec![0u64; (ctas * NUM_TENSORMAPS * BYTES_PER_TENSORMAP / 8).max(16)]),
            KernelArg::ScalarI32(groups.total_num_clusters(cluster_tile) as i32),
            KernelArg::ScalarI32(GROUP_ALIGN as i32),
        ]
    }

    /// The reference of group `g`: `einsum("mkl,nkl->mnl", a, b)` in f64, in C's memory order.
    pub fn reference_group(&self, groups: &Groups, host: &HostProblem, g: usize) -> Vec<f64> {
        let majors = self.majors();
        let (m, n, k) = groups.mnk[g];
        let o = host.offsets[g];
        let (a_m, b_n, c_m) = (majors.a == 'm', majors.b == 'n', majors.c == 'm');
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let sum: f64 = (0..k)
                    .map(|kk| {
                        f64::from(host.a[o[0] + offset(i, kk, m, k, a_m)])
                            * f64::from(host.b[o[1] + offset(j, kk, n, k, b_n)])
                    })
                    .sum();
                c[offset(i, j, m, n, c_m)] = sum;
            }
        }
        c
    }

    /// Check C in `args` against [`reference_group`](Self::reference_group) for every group: on
    /// integers, bit for bit after rounding the exact sum to C's type; on fractions within
    /// `|got - want| <= 0.02 + 0.01 |want|` (the example's atol 0.1 and rtol 1e-3 are
    /// looser at these sizes); and the elements between the groups still
    /// [`C_SENTINEL`].
    pub fn check(&self, groups: &Groups, host: &HostProblem, args: &[KernelArg]) {
        let b = &self.gemm.base;
        let got = read(b.c_dtype, &args[2]);
        let name = self.name();
        let mut covered = vec![false; got.len()];
        for g in 0..groups.mnk.len() {
            let (m, n, _) = groups.mnk[g];
            let want = self.reference_group(groups, host, g);
            let at = host.offsets[g][2];
            let mut zeros = 0;
            for (i, &w) in want.iter().enumerate() {
                covered[at + i] = true;
                let g_val = got[at + i];
                match groups.data {
                    Data::Integers => {
                        let rounded = read(b.c_dtype, &hopper_gemm::buffer(b.c_dtype, &[w as f32]))[0];
                        assert_eq!(
                            g_val, rounded,
                            "{name}: group {g} ({:?}): C element {i}: got {g_val}, want {w}",
                            groups.mnk[g]
                        );
                    }
                    Data::Fractions => {
                        let tol = if b.c_dtype.bits() == 8 { 0.02 + 0.13 * w.abs() } else { 0.02 + 0.01 * w.abs() };
                        assert!(
                            (g_val - w).abs() <= tol,
                            "{name}: group {g} ({:?}): C element {i}: got {g_val}, want {w}",
                            groups.mnk[g]
                        );
                    }
                }
                zeros += usize::from(w == 0.0);
            }
            // C starts out as the sentinel: a group that leaves most of C 0 tests little (empty K aside).
            if groups.mnk[g].2 > 0 {
                assert!(zeros * 4 < want.len().max(1), "{name}: group {g}: {zeros} of {} elements of C are 0", m * n);
            }
        }
        for (i, (&c, &cov)) in got.iter().zip(&covered).enumerate() {
            if !cov {
                assert_eq!(c, f64::from(C_SENTINEL), "{name}: C element {i}, between the groups, was written");
            }
        }
    }

    /// Simulate `kernel` (built from `self`) on `groups` with at most
    /// `max_active_clusters` clusters, under `opts`, and check every group's C.
    pub fn run_with(&self, kernel: &Kernel, groups: &Groups, max_active_clusters: u32, opts: &SimOptions) -> SimReport {
        assert_eq!(groups.mnk.len(), self.group_count, "the kernel was built for {} groups", self.group_count);
        let b = &self.gemm.base;
        let majors = self.majors();
        assert!(
            Self::is_valid_dtypes(b.a_dtype, b.b_dtype, b.acc_dtype, b.c_dtype, majors.a, majors.b),
            "TypeError: unsupported dtype combination"
        );
        for &(m, n, k) in &groups.mnk {
            assert!(
                HopperWgmmaGemmKernel::is_valid_tensor_alignment(m, n, k, 1, b.a_dtype, b.c_dtype, majors),
                "TypeError: Group {m}x{n}x{k}x1: contiguous dimension not 16-byte aligned"
            );
        }
        let host = self.host_problem(groups);
        let cluster_tile = (b.tile_shape_mnk.0 * b.cluster_shape_mn.0, b.tile_shape_mnk.1 * b.cluster_shape_mn.1);
        let total = groups.total_num_clusters(cluster_tile);
        let launch = self.launch(total, max_active_clusters);
        let ctas = launch.grid.iter().map(|&x| x as usize).product::<usize>();
        let mut args = self.inputs(groups, &host, ctas);
        let report = kernel
            .simulate_with(launch, &mut args, opts)
            .unwrap_or_else(|e| panic!("{} {:?}: {e}", kernel.name(), groups.mnk));
        self.check(groups, &host, &args);
        report
    }

    /// [`run_with`](Self::run_with) with the default simulator options.
    pub fn run(&self, kernel: &Kernel, groups: &Groups, max_active_clusters: u32) -> SimReport {
        self.run_with(kernel, groups, max_active_clusters, &SimOptions::default())
    }

    /// `HardwareInfo().get_max_active_clusters(cluster size)` on device 0.
    #[cfg(feature = "cuda")]
    pub fn max_active_clusters_on_device(&self) -> Result<u32, cute_rs::cuda::CudaError> {
        self.gemm.max_active_clusters_on_device()
    }
}

fn main() {
    println!("Running Hopper Grouped GEMM (in the simulator) with:");
    let groups = Groups::new(&[(256, 192, 64), (48, 128, 192), (130, 72, 64), (64, 64, 0)]);
    println!("{} groups", groups.mnk.len());
    for (i, (m, n, k)) in groups.mnk.iter().enumerate() {
        println!("Group {i}: {m}x{n}x{k}x1");
    }
    println!("A dtype: Float16, B dtype: Float16, C dtype: Float16, Acc dtype: Float32");
    println!("Matrix majors - A: k, B: k, C: n");
    let (tile_shape_mn, cluster_shape_mn) = ((128, 128), (1, 1));
    println!("Tile Shape: {tile_shape_mn:?}, Cluster Shape: {cluster_shape_mn:?}");
    println!("Tensor map update mode: SMEM");
    let gemm = HopperGroupedGemmPersistentKernel::new(
        DType::F32,
        tile_shape_mn,
        cluster_shape_mn,
        groups.mnk.len(),
        TensorMapUpdateMode::SMEM,
    )
    .setup(DType::F16, DType::F16, DType::F16, Majors::KKN);
    println!(
        "tile {:?}, {} A/B stages, epilogue tile {:?} x {} stages, {} threads",
        gemm.gemm.base.tile_shape_mnk,
        gemm.gemm.base.ab_stage,
        gemm.gemm.base.epi_tile,
        gemm.gemm.base.epi_stage,
        gemm.gemm.threads_per_cta
    );
    let kernel = gemm.build();
    // A GPU asks the driver (`max_active_clusters_on_device`); two clusters here, so that each runs several tiles.
    let report = gemm.run(&kernel, &groups, 2);
    println!("{}: correct\n{report}\n", kernel.name());

    match Toolchain::discover() {
        Some(tc) => match kernel.compile_ptx(&tc, Arch::Sm90a) {
            Ok(ptx) => {
                let count = |pat: &str| ptx.lines().filter(|l| l.contains(pat)).count();
                println!(
                    "PTX (sm_90a): {} lines; {} setmaxnreg, {} wgmma.mma_async, {} tensormap.replace, {} TMA loads, {} TMA stores",
                    ptx.lines().count(),
                    count("setmaxnreg"),
                    count("wgmma.mma_async"),
                    count("tensormap.replace"),
                    count("cp.async.bulk.tensor.3d.shared::cluster.global"),
                    count("cp.async.bulk.tensor.3d.global.shared"),
                );
            }
            Err(e) => eprintln!("PTX compilation failed: {e}"),
        },
        None => println!("(no mlir-opt found; set CUTE_MLIR_OPT to compile to PTX)"),
    }
}
