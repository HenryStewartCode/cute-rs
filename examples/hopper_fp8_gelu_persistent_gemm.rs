// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause
//
// Portions of this file are ported from NVIDIA CUTLASS 4.8.1:
//   examples/python/CuTeDSL/cute/hopper/kernel/dense_gemm/dense_gemm_fp8_gelu_persistent.py
//   (`HopperFP8GeluPersistentGemmKernel`: its configuration, `_setup_attributes`,
//   `__call__`, `kernel`, `_compute_stages`, `_compute_grid`, `is_valid_dtypes`,
//   `erf_gelu`, `poly11_gelu`, `resolve_validation_rtol` and the comments),
//     Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Those portions are under the BSD-3-Clause licence, and the rest of the file
// is cute-rs's own, under MIT OR Apache-2.0. THIRD-PARTY-NOTICES.md has the
// licence text and lists what each part ports.

//! A batched FP8 dense GEMM with a fused GELU epilogue,
//! `C = GELU(scale_a * scale_b * (A * B))`, for NVIDIA Hopper (SM90), ported
//! from the CuTe DSL example
//! `hopper/kernel/dense_gemm/dense_gemm_fp8_gelu_persistent.py`.
//!
//! The kernel is [`hopper_persistent_gemm`]'s: a DMA warpgroup that loads A
//! and B with multicast TMA, one or two MMA warpgroups, a persistent grid over
//! [`StaticPersistentTileScheduler`] tiles, `PipelineTmaAsync` for the A/B
//! stages and `PipelineTmaStore` for the epilogue. The configuration, the
//! schedule, the launch, the shared-memory layouts and the host data are that
//! port's and the dense port's. What is new is the epilogue:
//!
//! * The accumulators are scaled by the Float32 product `scale_ab` (only when
//!   `apply_scale`, the example's compile-time flag for a product other than
//!   1), then an elementwise operation is applied to each epilogue fragment in
//!   the accumulator type, and one conversion to C's type follows.
//! * The operation is [`GeluKind`]: `Erf`, `0.5 * x * (1 + erf(x / sqrt(2)))`,
//!   or `Poly11`, `x * CDF(x)` with the CDF a clipped degree-11 polynomial.
//! * The mainloop fills the accumulators with zero and sets `ACCUMULATE`
//!   true, as the example does; its prologue takes `min(k_pipe_mmas, k-tiles)`
//!   k-tiles.
//!
//! A and B are FP8 (E4M3 or E5M2, K-major) or Float16 (either major), the
//! accumulator Float32 and C Float16, BFloat16 or Float32 (and the example's
//! other output types of 8 bits; the example validates FP8 inputs and Float16
//! or BFloat16 output). Its defaults are tile 128x128, cluster 1x1, swizzle 1,
//! rastering along M and the erf GELU.
//!
//! The tests check it in the simulator against a plain Rust GEMM followed by
//! an f64 GELU, with the example's tolerances, and assemble its PTX with
//! `ptxas -arch=sm_90a`; `tests/gpu_hopper.rs` runs it on an H100. On the same
//! inputs as CuTe DSL's build of the example (`cutedsl-check outputs`), C is
//! bit-identical with the polynomial GELU; with the erf GELU some elements
//! differ in their last bits, because CuTe DSL's `cute.erf` is CUDA's `erff`
//! and cute-rs's `math::erf` is its own (on Float32 two polynomials and one
//! exponential, about 35 PTX instructions and no division, within 1.15 ulp).
//! With the msun-derived `math::erf` cute-rs had before, 0.5 to 2% of the
//! elements differed: a Float16 C of magnitude 10^-3 or more by one unit in
//! the last place, and by more only where 1 + erf(x) cancels (x below about
//! -3) and the result is small; against float64 neither side was the worse. On the device the FP8 tensor cores sum products
//! with fewer bits than Float32, so fractional FP8 inputs over a few hundred
//! k miss the example's tolerance on either build.
//!
//! Differences from the example:
//!
//! * One MMA warpgroup (256 threads) increases its registers to 248, the
//!   budget its launch bound already gives, not to 232: the simulator refuses
//!   an `setmaxnreg.inc` below the current budget. Two MMA warpgroups use
//!   the example's 40 and 232 (as `hopper_persistent_gemm` does).
//! * The epilogue copies each fragment's registers out of the accumulators
//!   (build-time register copies, no instructions) where the example views
//!   them through a pointer.
//! * For C that is not 16 bits wide, the register-to-shared copy is as in
//!   `hopper_gemm` (a 128-bit universal atom stands in for `stmatrix`).
//! * The accumulator is Float32 only: the example's GELUs are defined in the
//!   accumulator type, and its constants are Float32 here.
//! * `max_active_clusters` is a launch argument, so that the simulator can
//!   run a grid with fewer clusters than tiles; `scale_ab` and `apply_scale`
//!   are a launch argument and a build argument.
//! * The inputs come from `hopper_gemm`'s generator.
//!
//! A peer CTA's stage is released at CTA scope, as in the example; the simulator holds
//! that to the PTX memory model, so some schedules report a race once stages are reused,
//! with a note on why (docs/limitations.md). `peer_release_cluster_scope` releases at
//! cluster scope instead.
//!
//! Run with `cargo run --release --example hopper_fp8_gelu_persistent_gemm` (on
//! the simulator).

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
use cute_rs::utils::sm90;
use cute_rs::utils::{PersistentTileSchedulerOptions, PersistentTileSchedulerParams, StaticPersistentTileScheduler};
use cute_rs::warpgroup::{self};

// Re-exported for the tests.
#[allow(unused_imports)]
pub use hopper_persistent_gemm::hopper_gemm::Data;
use hopper_persistent_gemm::hopper_gemm::{self, SharedStorage};
use hopper_persistent_gemm::{HopperWgmmaGemmKernel, HopperWgmmaGemmPersistentKernel, smem_extent, static_usize};
// Re-exported for the tests.
#[allow(unused_imports)]
pub use hopper_persistent_gemm::{Majors, Problem};

/// The example's compile-time elementwise epilogue operation (`epilogue_op`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeluKind {
    /// `erf_gelu`: `0.5 * x * (1 + erf(x / sqrt(2)))`.
    Erf,
    /// `poly11_gelu`: `x * CDF(x)` with the standard-normal CDF approximated
    /// by a degree-11 polynomial on `[-3.5, 3.5]`, clipped to `[0, 1]`.
    Poly11,
}

impl GeluKind {
    /// The operation on one epilogue fragment.
    pub fn apply(self, acc_vec: &TensorSsa<f32>) -> TensorSsa<f32> {
        match self {
            GeluKind::Erf => erf_gelu(acc_vec),
            GeluKind::Poly11 => poly11_gelu(acc_vec),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GeluKind::Erf => "erf",
            GeluKind::Poly11 => "poly11",
        }
    }
}

/// Evaluate erf-form GELU in the accumulator type.
pub fn erf_gelu(acc_vec: &TensorSsa<f32>) -> TensorSsa<f32> {
    let half = full_like::<f32>(acc_vec, 0.5);
    let one = full_like::<f32>(acc_vec, 1.0);
    let inv_sqrt2 = full_like::<f32>(acc_vec, std::f32::consts::FRAC_1_SQRT_2);
    &(&half * acc_vec) * &(&one + &(acc_vec * &inv_sqrt2).erf(false))
}

/// Evaluate the clipped degree-11 CDF approximation to erf-GELU.
pub fn poly11_gelu(acc_vec: &TensorSsa<f32>) -> TensorSsa<f32> {
    let lower = full_like::<f32>(acc_vec, -3.5);
    let upper = full_like::<f32>(acc_vec, 3.5);
    let clipped = where_(&acc_vec.lt(&lower), &lower, acc_vec);
    let clipped = where_(&clipped.gt(&upper), &upper, &clipped);

    let half = full_like::<f32>(acc_vec, 0.5);
    let zero = full_like::<f32>(acc_vec, 0.0);
    let one = full_like::<f32>(acc_vec, 1.0);
    // Phi(z) ~= 0.5 + z * (c1 + z^2 * (c3 + ... + z^8*c11)).
    let c1 = full_like::<f32>(acc_vec, 0.396_391_001_840_105_06);
    let c3 = full_like::<f32>(acc_vec, -0.062_475_436_707_469_15);
    let c5 = full_like::<f32>(acc_vec, 0.007_796_013_944_076_923_5);
    let c7 = full_like::<f32>(acc_vec, -0.000_606_554_913_963_472);
    let c9 = full_like::<f32>(acc_vec, 2.587_103_115_770_018_2e-5);
    let c11 = full_like::<f32>(acc_vec, -4.555_783_230_135_155_3e-7);
    let clipped_sq = &clipped * &clipped;
    let inner = &c9 + &(&clipped_sq * &c11);
    let inner = &c7 + &(&clipped_sq * &inner);
    let inner = &c5 + &(&clipped_sq * &inner);
    let inner = &c3 + &(&clipped_sq * &inner);
    let inner = &c1 + &(&clipped_sq * &inner);
    let cdf = &half + &(&clipped * &inner);
    // Guard against small polynomial overshoot before forming GELU.
    let cdf = where_(&cdf.lt(&zero), &zero, &cdf);
    let cdf = where_(&cdf.gt(&one), &one, &cdf);
    acc_vec * &cdf
}

/// The mixed-criterion `rtol` for the output type (`resolve_validation_rtol`):
/// BFloat16 needs a larger one because one BFloat16 ULP is about 2^-7 of the value.
pub fn resolve_validation_rtol(c_dtype: DType, rtol: Option<f64>) -> f64 {
    let resolved = match rtol {
        Some(r) => r,
        None if c_dtype == DType::BF16 => BF16_VALIDATION_RTOL,
        None => DEFAULT_VALIDATION_RTOL,
    };
    assert!(resolved >= 0.0, "ValueError: validation rtol must be non-negative");
    resolved
}

pub const DEFAULT_VALIDATION_ATOL: f64 = 2.0e-3;
pub const DEFAULT_VALIDATION_RTOL: f64 = 1.0e-3;
pub const BF16_VALIDATION_RTOL: f64 = 1.6e-2;

/// The persistent FP8 GEMM + GELU (`HopperFP8GeluPersistentGemmKernel`): the
/// persistent kernel's configuration (Float32 accumulator), and the
/// epilogue's operation.
#[derive(Clone, Debug)]
pub struct HopperFP8GeluPersistentGemmKernel {
    pub gemm: HopperWgmmaGemmPersistentKernel,
    /// The elementwise epilogue operation (`epilogue_op`).
    pub epilogue_op: GeluKind,
}

impl HopperFP8GeluPersistentGemmKernel {
    /// The configuration (`__init__`).
    pub fn new(
        tile_shape_mn: (usize, usize),
        cluster_shape_mn: (usize, usize),
        swizzle_size: usize,
        raster_along_m: bool,
        epilogue_op: GeluKind,
    ) -> Self {
        HopperFP8GeluPersistentGemmKernel {
            gemm: HopperWgmmaGemmPersistentKernel::new(
                DType::F32,
                tile_shape_mn,
                cluster_shape_mn,
                swizzle_size,
                raster_along_m,
            ),
            epilogue_op,
        }
    }

    /// The configuration for operands of these types and majors (the type
    /// checks of `__call__`, then `_setup_attributes`).
    pub fn setup(mut self, a_dtype: DType, b_dtype: DType, c_dtype: DType, majors: Majors) -> Self {
        assert!(
            Self::is_valid_dtypes(a_dtype, b_dtype, DType::F32, c_dtype, majors.a, majors.b),
            "TypeError: unsupported combination of types and majors: A {a_dtype}, B {b_dtype}, Acc Float32, C \
             {c_dtype}, a_major={}, b_major={}",
            majors.a,
            majors.b
        );
        self.gemm = self.gemm.setup(a_dtype, b_dtype, c_dtype, majors);
        self
    }

    /// The kernel's name for its configuration.
    pub fn name(&self, apply_scale: bool) -> String {
        let b = &self.gemm.base;
        let (tm, tn, _) = b.tile_shape_mnk;
        let (cm, cn) = b.cluster_shape_mn;
        let majors = hopper_gemm::gemm_majors(b);
        format!(
            "hopper_fp8_gelu_persistent_gemm_{}_{}_{}_{}{}{}_t{tm}x{tn}_c{cm}x{cn}_s{}{}_{}{}",
            b.a_dtype,
            b.b_dtype,
            b.c_dtype,
            majors.a,
            majors.b,
            majors.c,
            self.gemm.swizzle_size,
            if self.gemm.raster_along_m { "m" } else { "n" },
            self.epilogue_op.name(),
            if apply_scale { "_scaled" } else { "" },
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
            F32 | F16 => &[F32, F16, BF16, F8E4M3FN, F8E5M2],
            _ => &[F32, F16, I32, I8, U8],
        };
        if !acc_c_compatibility.contains(&c_dtype) {
            is_valid = false;
        }
        is_valid
    }

    /// The kernel: its parameters are `m`, `n`, `k`, `l`, the tensors `a`, `b`
    /// and `c` (as in the dense port), the Float32 `scale_ab`, then the
    /// schedule's. `apply_scale` is the example's compile-time flag for a
    /// scale other than 1.
    pub fn build(&self, apply_scale: bool) -> Kernel {
        use DType as D;
        type E4 = F8E4M3FN;
        type E5 = F8E5M2;
        let b = &self.gemm.base;
        match (b.a_dtype, b.b_dtype, b.c_dtype) {
            (D::F16, D::F16, D::F16) => self.build_typed::<F16, F16, F16>(apply_scale),
            (D::F16, D::F16, D::BF16) => self.build_typed::<F16, F16, BF16>(apply_scale),
            (D::F16, D::F16, D::F32) => self.build_typed::<F16, F16, f32>(apply_scale),
            (D::F8E4M3FN, D::F8E4M3FN, D::F16) => self.build_typed::<E4, E4, F16>(apply_scale),
            (D::F8E4M3FN, D::F8E4M3FN, D::BF16) => self.build_typed::<E4, E4, BF16>(apply_scale),
            (D::F8E4M3FN, D::F8E4M3FN, D::F32) => self.build_typed::<E4, E4, f32>(apply_scale),
            (D::F8E4M3FN, D::F8E5M2, D::F16) => self.build_typed::<E4, E5, F16>(apply_scale),
            (D::F8E4M3FN, D::F8E5M2, D::BF16) => self.build_typed::<E4, E5, BF16>(apply_scale),
            (D::F8E5M2, D::F8E4M3FN, D::F16) => self.build_typed::<E5, E4, F16>(apply_scale),
            (D::F8E5M2, D::F8E4M3FN, D::BF16) => self.build_typed::<E5, E4, BF16>(apply_scale),
            (D::F8E5M2, D::F8E5M2, D::F16) => self.build_typed::<E5, E5, F16>(apply_scale),
            (D::F8E5M2, D::F8E5M2, D::BF16) => self.build_typed::<E5, E5, BF16>(apply_scale),
            (a, b, c) => panic!(
                "hopper_fp8_gelu_persistent_gemm: A {a}, B {b}, C {c} is not among the combinations this example \
                 instantiates"
            ),
        }
    }

    fn build_typed<A: Numeric, B: Numeric, C: Numeric>(&self, apply_scale: bool) -> Kernel {
        let this = self.clone();
        // `min_blocks_per_mp=1`, as the example launches it.
        Kernel::builder(self.name(apply_scale))
            .block_dim([self.gemm.threads_per_cta as u32, 1, 1])
            .min_blocks_per_sm(1)
            .target(Arch::Sm90a)
            .build(move || {
                let g = &this.gemm.base;
                let (a_major_k, b_major_k, c_major_n) =
                    (g.a_layout.is_k_major_a(), g.b_layout.is_k_major_b(), g.c_layout.is_n_major_c());
                // The contiguous extents are whole 16-byte vectors, which TMA needs.
                let vec = |d: DType| 128 / d.bits();
                let mut align = (1, 1, 1);
                if a_major_k {
                    align.2 = align.2.max(vec(A::DTYPE))
                } else {
                    align.0 = align.0.max(vec(A::DTYPE))
                }
                if b_major_k {
                    align.2 = align.2.max(vec(B::DTYPE))
                } else {
                    align.1 = align.1.max(vec(B::DTYPE))
                }
                if c_major_n {
                    align.1 = align.1.max(vec(C::DTYPE))
                } else {
                    align.0 = align.0.max(vec(C::DTYPE))
                }
                let m = param_extent("m", align.0);
                let n = param_extent("n", align.1);
                let k = param_extent("k", align.2);
                let l = param_extent("l", 1);
                let (mi, ni, ki) = (IndexExpr::from(m), IndexExpr::from(n), IndexExpr::from(k));
                let tensor_layout = |s0: &IndexExpr, s1: &IndexExpr, mode0_major: bool| {
                    let batch = s0.clone() * s1.clone();
                    let shape = (s0.clone(), s1.clone(), IndexExpr::from(l));
                    if mode0_major {
                        Layout::new(shape, (IndexExpr::from(1), s0.clone(), batch))
                    } else {
                        Layout::new(shape, (s1.clone(), IndexExpr::from(1), batch))
                    }
                };
                let a = param_tensor_aligned::<A>("a", tensor_layout(&mi, &ki, !a_major_k), 16);
                let b = param_tensor_aligned::<B>("b", tensor_layout(&ni, &ki, !b_major_k), 16);
                let c = param_tensor_aligned::<C>("c", tensor_layout(&mi, &ni, !c_major_n), 16);
                let scale_ab = param_scalar::<f32>("scale_ab");
                let sched = PersistentTileSchedulerParams::param(
                    "sched",
                    [g.cluster_shape_mn.0, g.cluster_shape_mn.1, 1],
                    PersistentTileSchedulerOptions {
                        swizzle_size: this.gemm.swizzle_size,
                        raster_along_m: this.gemm.raster_along_m,
                    },
                );
                this.call::<A, B, C>(&a, &b, &c, scale_ab, apply_scale, &sched);
            })
    }

    /// `__call__`: the TMA atoms and tensors, the shared-memory layouts, then
    /// the kernel.
    fn call<A: Numeric, B: Numeric, C: Numeric>(
        &self,
        a: &Tensor<A>,
        b: &Tensor<B>,
        c: &Tensor<C>,
        scale_ab: Float32,
        apply_scale: bool,
        sched: &PersistentTileSchedulerParams,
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
        let (tma_atom_c, tma_tensor_c) =
            HopperWgmmaGemmKernel::make_tma_store_atoms_and_tensors(c, &epi_smem_layout_staged, g.epi_tile);
        self.kernel::<A, B, C>(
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
            sched,
            scale_ab,
            apply_scale,
        );
    }

    /// GPU device kernel performing the batched GEMM computation (`kernel`).
    fn kernel<A: Numeric, B: Numeric, C: Numeric>(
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
        scale_ab: Float32,
        apply_scale: bool,
    ) {
        type Acc = f32;
        let this = &self.gemm;
        let g = &this.base;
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
            g.ab_stage,
            smem_extent(a_smem_layout_staged),
            smem_extent(b_smem_layout_staged),
            smem_extent(epi_smem_layout_staged),
        );

        // Each warp contributes to the arrive count for every multicast peer.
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

        let k_tile_cnt = Int32::from(size(&g_a_mkl, &[3]));

        // Cluster wait for barrier init
        pipeline_init_wait(Some(cluster_shape));

        let warp_group_idx = make_warp_uniform(tidx / this.num_threads_per_warp_group as i32);
        let is_dma_warp_group = warp_group_idx.lt(this.num_dma_warp_groups as i32);
        if_(is_dma_warp_group, || setmaxregister_decrease(this.load_register_requirement));

        // /////////////////////////////////////////////////////////////////////
        //  DMA warp: the TMA loads, a tile at a time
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
        //  MMA warpgroups: the WGMMAs and the epilogue, a tile at a time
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
            let prologue_mma_cnt = Int32::from(k_pipe_mmas as i32).min(k_tile_cnt);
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

            while_carry(
                (work_tile, tile_sched, read_state, release_state, accumulators),
                |(work_tile, _, _, _, _)| work_tile.is_valid_tile(),
                |(work_tile, mut tile_sched, mut read_state, mut release_state, accumulators)| {
                    let [tile_m, tile_n, tile_l] = work_tile.tile_idx();
                    let g_c_tile = g_c_mnl.slice((.., .., tile_m, tile_n, tile_l));

                    // MAINLOOP
                    read_state.reset_count();
                    release_state.reset_count();
                    accumulators.fill(0.0);
                    let mut tiled_mma = tiled_mma.clone();
                    tiled_mma.set(MmaField::ACCUMULATE, true);
                    warpgroup::fence();

                    // The prologue's MMAs (no release)
                    let (accumulators, read_state) = for_range_carry(
                        0,
                        prologue_mma_cnt,
                        1,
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
                        k_tile_cnt,
                        1,
                        LoopOptions::unroll(1),
                        (accumulators, read_state, release_state),
                        |_k_tile, (accumulators, mut read_state, mut release_state)| {
                            // Wait for TMA copies to complete
                            mainloop_pipeline.consumer_wait(&read_state, None);
                            // WGMMA
                            mmas(&mut tiled_mma, &accumulators, &read_state);
                            warpgroup::commit_group();
                            // Wait on the wgmma barrier for the earlier k_pipe_mmas MMAs to complete
                            warpgroup::wait_group(k_pipe_mmas as u32);
                            mainloop_pipeline.consumer_release(&release_state);
                            read_state.advance();
                            release_state.advance();
                            (accumulators, read_state, release_state)
                        },
                    );
                    warpgroup::wait_group(0);
                    let release_state = for_range_carry(0, prologue_mma_cnt, 1, release_state, |_k_tile, mut state| {
                        mainloop_pipeline.consumer_release(&state);
                        state.advance();
                        state
                    });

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
                    let num_prev_epi_tiles = tile_sched.num_tiles_executed() * epi_tile_num as i32;
                    for epi_idx in 0..epi_tile_num {
                        // View this epilogue tile's accumulator fragment
                        let t_rs_racc_epi = make_fragment::<Acc>(t_rs_rd_shape.clone());
                        for epi_v in 0..size_t_rs_rd {
                            t_rs_racc_epi.store(epi_v, t_rs_racc.load(epi_idx * size_t_rs_rd + epi_v));
                        }
                        let mut acc_vec = t_rs_racc_epi.load_ssa();
                        if apply_scale {
                            acc_vec = acc_vec.clone() * scale_ab;
                        }

                        let activation = self.epilogue_op.apply(&acc_vec);
                        let t_rs_rd_out = make_fragment::<C>(t_rs_rd_shape.clone());
                        t_rs_rd_out.store_ssa(&activation.to::<C>());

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
                            copy(tma_atom_c, &bsg_sd.slice((.., epi_buffer)), &bsg_gd.slice((.., gmem_coord.clone())));
                            tma_store_pipeline.producer_commit();
                            tma_store_pipeline.producer_acquire();
                        });
                        epilog_sync_barrier.arrive_and_wait();
                    }
                    tile_sched.advance_to_next_work();
                    (tile_sched.get_current_work(), tile_sched, read_state, release_state, accumulators)
                },
            );
            tma_store_pipeline.producer_tail();
        });
    }

    /// The tensors' kernel arguments for `problem`: `m`, `n`, `k`, `l`, A, B
    /// and C (the dense port's), `scale_ab`, then the schedule's.
    pub fn inputs(&self, problem: &Problem, scale_ab: f32) -> Vec<KernelArg> {
        let (m, n, _, l) = problem.mnkl;
        let mut args = hopper_gemm::inputs(&self.gemm.base, problem);
        args.push(KernelArg::ScalarF32(scale_ab));
        args.extend(self.gemm.tile_sched_params(m, n, l).kernel_args());
        args
    }

    /// The Float32 product of the two scales, rounded once as the example's
    /// host does, and whether the kernel applies it (`apply_scale`).
    pub fn combined_scale(scale_a: f32, scale_b: f32) -> (f32, bool) {
        let scale_ab = scale_a * scale_b;
        (scale_ab, scale_ab != 1.0)
    }

    /// Simulate `kernel` (built from `self` for the scales' `apply_scale`) on
    /// `problem` with at most `max_active_clusters` clusters, under `opts`, and
    /// check C against the plain Rust reference with the example's tolerances.
    pub fn run_with(
        &self,
        kernel: &Kernel,
        problem: &Problem,
        scale_ab: f32,
        max_active_clusters: u32,
        opts: &SimOptions,
    ) -> SimReport {
        let (m, n, k, l) = problem.mnkl;
        let b = &self.gemm.base;
        let majors = hopper_gemm::gemm_majors(b);
        assert!(
            Self::is_valid_dtypes(b.a_dtype, b.b_dtype, b.acc_dtype, b.c_dtype, majors.a, majors.b),
            "unsupported combination of types and majors"
        );
        assert!(
            HopperWgmmaGemmKernel::is_valid_tensor_alignment(m, n, k, l, b.a_dtype, b.c_dtype, majors),
            "the contiguous dimension of A/B/C tensors is not 16 bytes aligned"
        );
        let mut args = self.inputs(problem, scale_ab);
        let report = kernel
            .simulate_with(self.gemm.launch(m, n, l, max_active_clusters), &mut args, opts)
            .unwrap_or_else(|e| panic!("{} {:?}: {e}", kernel.name(), problem.mnkl));
        self.check(problem, scale_ab, &args, DEFAULT_VALIDATION_ATOL, None);
        report
    }

    /// [`run_with`](Self::run_with) with the default simulator options.
    pub fn run(&self, kernel: &Kernel, problem: &Problem, scale_ab: f32, max_active_clusters: u32) -> SimReport {
        self.run_with(kernel, problem, scale_ab, max_active_clusters, &SimOptions::default())
    }

    /// `HardwareInfo().get_max_active_clusters(cluster size)` on device 0.
    #[cfg(feature = "cuda")]
    pub fn max_active_clusters_on_device(&self) -> Result<u32, cute_rs::cuda::CudaError> {
        self.gemm.max_active_clusters_on_device()
    }

    /// The reference: `GELU(scale_ab * (A B))` in f64 (the erf form, whichever
    /// operation the kernel applies, as the example's reference is).
    pub fn reference(&self, problem: &Problem, scale_ab: f32) -> Vec<f64> {
        let scale = f64::from(scale_ab);
        hopper_gemm::reference(&self.gemm.base, problem)
            .into_iter()
            .map(|w| {
                let x = w * scale;
                0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))
            })
            .collect()
    }

    /// Check C in `args` against [`reference`](Self::reference): every element
    /// within `atol + rtol * |reference|` (`assert_reference_close`), with
    /// the reference rounded to C's type as the example's is.
    pub fn check(&self, problem: &Problem, scale_ab: f32, args: &[KernelArg], atol: f64, rtol: Option<f64>) {
        let b = &self.gemm.base;
        let rtol = resolve_validation_rtol(b.c_dtype, rtol);
        let want = self.reference(problem, scale_ab);
        let got: Vec<f64> = args[6].to_f32().into_iter().map(f64::from).collect();
        let name = self.name(scale_ab != 1.0);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            // The reference in C's type.
            let w = f64::from(hopper_gemm::buffer(b.c_dtype, &[w as f32]).to_f32()[0]);
            assert!(
                (g - w).abs() <= atol + rtol * w.abs(),
                "{name} {:?}: C element {i}: got {g}, want {w} (atol {atol}, rtol {rtol})",
                problem.mnkl
            );
        }
    }
}

/// The error function in f64, to about 1e-15 (a Taylor series for small
/// arguments, a continued fraction of erfc for large ones).
pub fn erf(x: f64) -> f64 {
    let ax = x.abs();
    let y = if ax < 2.5 {
        // erf(x) = 2/sqrt(pi) * sum_n (-1)^n x^(2n+1) / (n! (2n+1))
        let mut term = ax;
        let mut sum = ax;
        let mut n = 0.0;
        while term.abs() > 1e-17 * sum.abs() {
            n += 1.0;
            term *= -ax * ax / n;
            sum += term / (2.0 * n + 1.0);
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        // erfc(x) = exp(-x^2) / (x sqrt(pi)) * 1 / (1 + 1/(2x^2) / (1 + 2/(2x^2) / (1 + ...)))
        let mut f = 0.0;
        for k in (1..=60).rev() {
            f = (f64::from(k) / 2.0) / (ax + f);
        }
        1.0 - (-ax * ax).exp() / ((ax + f) * std::f64::consts::PI.sqrt())
    };
    y.copysign(x)
}

fn main() {
    println!("Running Hopper FP8 Persistent Dense GEMM + GELU (in the simulator) with:");
    let (m, n, k, l) = (256, 256, 256, 1);
    let tile_shape_mn = (128, 128);
    let cluster_shape_mn = (1, 1);
    let (scale_a, scale_b) = (0.75, 1.25);
    println!("mnkl: ({m}, {n}, {k}, {l})");
    println!("A dtype: Float8E4M3FN, B dtype: Float8E4M3FN, C dtype: Float16, Acc dtype: Float32");
    println!("Matrix majors - A: k, B: k, C: n");
    println!("Tile Shape: {tile_shape_mn:?}, Cluster Shape: {cluster_shape_mn:?}");
    println!("Swizzle size: 1, Raster order: along_m");
    println!("scale_a: {scale_a}, scale_b: {scale_b}");
    let gemm = HopperFP8GeluPersistentGemmKernel::new(tile_shape_mn, cluster_shape_mn, 1, true, GeluKind::Erf).setup(
        DType::F8E4M3FN,
        DType::F8E4M3FN,
        DType::F16,
        Majors::KKN,
    );
    let (scale_ab, apply_scale) = HopperFP8GeluPersistentGemmKernel::combined_scale(scale_a, scale_b);
    let kernel = gemm.build(apply_scale);
    // A GPU asks the driver (`max_active_clusters_on_device`); two clusters
    // here, so that each runs several of the 4 tiles.
    let mut problem = Problem::new(m, n, k, l);
    problem.data = hopper_gemm::Data::Fractions;
    let report = gemm.run(&kernel, &problem, scale_ab, 2);
    println!("{}: correct\n{report}\n", kernel.name());

    match Toolchain::discover() {
        Some(tc) => match kernel.compile_ptx(&tc, Arch::Sm90a) {
            Ok(ptx) => {
                let count = |pat: &str| ptx.lines().filter(|l| l.contains(pat)).count();
                println!(
                    "PTX (sm_90a): {} lines; {} setmaxnreg, {} wgmma.mma_async, {} TMA loads, {} TMA stores",
                    ptx.lines().count(),
                    count("setmaxnreg"),
                    count("wgmma.mma_async"),
                    count("cp.async.bulk.tensor.3d.shared::cluster.global"),
                    count("cp.async.bulk.tensor.3d.global.shared"),
                );
            }
            Err(e) => eprintln!("PTX compilation failed: {e}"),
        },
        None => println!("(no mlir-opt found; set CUTE_MLIR_OPT to compile to PTX)"),
    }
}
