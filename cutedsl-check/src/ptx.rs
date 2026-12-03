// SPDX-License-Identifier: MIT OR Apache-2.0

//! The cute-rs side of the PTX comparison: each example kernel that ports a CuTe DSL
//! example, built with the configuration under which `reference/gen_ptx.py` runs the DSL
//! example, and compiled to PTX for the same architecture.
//!
//! ```text
//! cutedsl-check ptx OUT_DIR [NAME...]
//! ```
//!
//! writes `OUT_DIR/NAME.rs.ptx` for every pair (or the named ones), and `NAME.rs.err` for a
//! kernel that does not build or compile. `reference/cmp_ptx.py` compares the two sides.
//! The names here and in `gen_ptx.py`'s `PAIRS` are the same.

// The examples are included as modules: their `main`s and most of their helpers are unused here.
#![allow(dead_code, unexpected_cfgs, clippy::duplicate_mod, clippy::too_many_arguments, clippy::type_complexity)]

use std::panic::{self, AssertUnwindSafe};
use std::path::Path;

use cute_rs::prelude::*;

#[path = "../../examples/activation_custom_epilogue_dense_gemm.rs"]
mod activation_epilogue;
#[path = "../../examples/ampere_sgemm.rs"]
mod ampere_sgemm;
#[path = "../../examples/async_pipeline.rs"]
mod async_pipeline;
#[path = "../../examples/blackwell_dense_gemm.rs"]
mod blackwell_dense_gemm;
#[path = "../../examples/blackwell_fp16_gemm.rs"]
mod blackwell_fp16_gemm;
#[path = "../../examples/blackwell_mixed_input_gemm.rs"]
mod blackwell_mixed_input_gemm;
#[path = "../../examples/blackwell_nvfp4_gemm.rs"]
mod blackwell_nvfp4_gemm;
#[path = "../../examples/block_reduce.rs"]
mod block_reduce;
#[path = "../../examples/call_bypass_dlpack.rs"]
mod call_bypass_dlpack;
#[path = "../../examples/cooperative_launch.rs"]
mod cooperative_launch;
#[path = "../../examples/cp_async_mbarrier_arrive.rs"]
mod cp_async_mbarrier_arrive;
#[path = "../../examples/cta_norm.rs"]
mod cta_norm;
#[path = "../../examples/custom_epilogue_dense_gemm.rs"]
mod custom_epilogue;
#[path = "../../examples/cute_ext_dense_gemm_persistent.rs"]
mod cute_ext_dense_gemm_persistent;
#[path = "../../examples/cute_ext_memcpy.rs"]
mod cute_ext_memcpy;
#[path = "../../examples/cute_ext_sgemm.rs"]
mod cute_ext_sgemm;
#[path = "../../examples/elementwise_add.rs"]
mod elementwise_add;
#[path = "../../examples/elementwise_add_autotune.rs"]
mod elementwise_add_autotune;
#[path = "../../examples/elementwise_apply.rs"]
mod elementwise_apply;
#[path = "../../examples/export_to_c.rs"]
mod export_to_c;
#[path = "../../examples/fp4_x2_tensor.rs"]
mod fp4_x2_tensor;
#[path = "../../examples/hopper_fmha.rs"]
mod hopper_fmha;
#[path = "../../examples/hopper_fp8_2xacc_gemm.rs"]
mod hopper_fp8_2xacc_gemm;
#[path = "../../examples/hopper_fp8_gelu_persistent_gemm.rs"]
mod hopper_fp8_gelu_persistent_gemm;
#[path = "../../examples/hopper_gemm.rs"]
mod hopper_gemm;
#[path = "../../examples/hopper_grouped_gemm.rs"]
mod hopper_grouped_gemm;
#[path = "../../examples/hopper_persistent_gemm.rs"]
mod hopper_persistent_gemm;
#[path = "../../examples/pipeline_software_fill.rs"]
mod pipeline_software_fill;
#[path = "../../examples/programmatic_dependent_launch.rs"]
mod programmatic_dependent_launch;
#[path = "../../examples/red.rs"]
mod red;
#[path = "../../examples/redux_sync.rs"]
mod redux_sync;
#[path = "../../examples/rmsnorm_cluster.rs"]
mod rmsnorm_cluster;
#[path = "../../examples/runtime_gemm.rs"]
mod runtime_gemm;
#[path = "../../examples/synthetic_custom_epilogue_dense_gemm.rs"]
mod synthetic_epilogue;
#[path = "../../examples/tensorop_gemm.rs"]
mod tensorop_gemm;
#[path = "../../examples/tma_copy.rs"]
mod tma_copy;
#[path = "../../examples/tma_transpose.rs"]
mod tma_transpose;
#[path = "../../examples/ts_copy_grid_stride.rs"]
mod ts_copy_grid_stride;
#[path = "../../examples/ts_copy_persistent_skip_tile.rs"]
mod ts_copy_persistent_skip_tile;
#[path = "../../examples/ts_copy_tma.rs"]
mod ts_copy_tma;
#[path = "../../examples/ts_gemm_simple.rs"]
mod ts_gemm_simple;
#[path = "../../examples/ts_merge_copy.rs"]
mod ts_merge_copy;
#[path = "../../examples/warp_named_barrier.rs"]
mod warp_named_barrier;

/// One kernel to compare: its name (shared with `gen_ptx.py`), the architecture, and how to
/// build it.
pub(crate) struct Pair {
    name: &'static str,
    arch: Arch,
    build: fn() -> Kernel,
}

pub(crate) const fn pair(name: &'static str, arch: Arch, build: fn() -> Kernel) -> Pair {
    Pair { name, arch, build }
}

/// The pairs, with the configuration each DSL example is run with in `gen_ptx.py`.
fn pairs() -> Vec<Pair> {
    use cute_rs::utils::LayoutEnum;
    vec![
        // sm_80
        pair("elementwise_add", Arch::Sm80, || elementwise_add::dynamic().kernel().clone()),
        pair("elementwise_apply", Arch::Sm80, || elementwise_apply::f32_kernel(elementwise_apply::ApplyOp::Add).kernel),
        pair("elementwise_add_autotune", Arch::Sm80, || {
            elementwise_add_autotune::kernel(elementwise_add_autotune::CANDIDATES[3]).kernel().clone()
        }),
        pair("tensorop_gemm", Arch::Sm80, || tensorop_gemm::build(tensorop_gemm::GemmConfig::new(256, 256, 256))),
        pair("runtime_gemm", Arch::Sm80, runtime_gemm::build_dynamic),
        pair("call_bypass_dlpack", Arch::Sm80, || call_bypass_dlpack::build().kernel().clone()),
        pair("ampere_sgemm", Arch::Sm80, || {
            ampere_sgemm::build_for(ampere_sgemm::Majors::new('m', 'n', 'n', 16)).kernel().clone()
        }),
        pair("block_reduce", Arch::Sm80, || block_reduce::build::<i32>(4, 4, block_reduce::ReduceOp::Add)),
        pair("redux_sync.integer", Arch::Sm80, redux_sync::integer_reductions),
        pair("red", Arch::Sm80, || red::build::<i32>(red::DEFAULT_N, red::DEFAULT_THREADS)),
        pair("cooperative_launch", Arch::Sm80, cooperative_launch::build),
        pair("export_to_c.print_tensor", Arch::Sm80, export_to_c::print_tensor_kernel),
        pair("export_to_c.add_one", Arch::Sm80, export_to_c::add_one_kernel),
        pair("fp4_x2_tensor", Arch::Sm80, || fp4_x2_tensor::build(fp4_x2_tensor::Decode::Integer)),
        pair("cute_ext_memcpy", Arch::Sm80, || cute_ext_memcpy::kernel().kernel().clone()),
        pair("cute_ext_sgemm", Arch::Sm80, || cute_ext_sgemm::build(cute_ext_sgemm::DEFAULT_MNKL)),
        // sm_89
        pair("ts_copy_grid_stride", Arch::Sm89, || {
            ts_copy_grid_stride::build(ts_copy_grid_stride::NUM_ENTRIES, 8, 1, None)
        }),
        pair("ts_copy_persistent_skip_tile", Arch::Sm89, || {
            use ts_copy_persistent_skip_tile as t;
            t::build(t::ROWS, t::LOGICAL_TILES, t::OVERLAUNCH_TILES)
        }),
        // sm_90
        pair("warp_named_barrier", Arch::Sm90, || warp_named_barrier::build(2, Arch::Sm90)),
        pair("pipeline_software_fill", Arch::Sm90, || pipeline_software_fill::build(2, Arch::Sm90)),
        pair("cp_async_mbarrier_arrive.cta", Arch::Sm90, || cp_async_mbarrier_arrive::cta(Arch::Sm90)),
        pair("cp_async_mbarrier_arrive.cluster", Arch::Sm90, cp_async_mbarrier_arrive::cluster),
        pair("programmatic_dependent_launch.first", Arch::Sm90, || {
            programmatic_dependent_launch::build(true).kernel().clone()
        }),
        pair("programmatic_dependent_launch.second", Arch::Sm90, || {
            programmatic_dependent_launch::build(false).kernel().clone()
        }),
        pair("async_pipeline.synced", Arch::Sm90, || {
            async_pipeline::build(async_pipeline::Variant::Synced, Arch::Sm90)
        }),
        pair("async_pipeline.one_stage", Arch::Sm90, || {
            async_pipeline::build(async_pipeline::Variant::OneStage, Arch::Sm90)
        }),
        pair("async_pipeline.staged", Arch::Sm90, || {
            async_pipeline::build(async_pipeline::Variant::Staged, Arch::Sm90)
        }),
        pair("tma_copy", Arch::Sm90, || tma_copy::Sm100SimpleCopyKernel::new().build()),
        pair("tma_transpose", Arch::Sm90, || tma_transpose::Sm100MatrixTransposeKernelV1::new().build()),
        // sm_90a
        pair("cta_norm", Arch::Sm90a, || cta_norm::cta_norm::<F16>(cta_norm::CONFIGS[0])),
        pair("hopper_gemm", Arch::Sm90a, || {
            hopper_gemm::HopperWgmmaGemmKernel::new(DType::F32, (128, 128), (2, 1))
                .setup(DType::F16, DType::F16, DType::F16, hopper_gemm::Majors::KKN)
                .build()
        }),
        pair("hopper_persistent_gemm", Arch::Sm90a, || {
            hopper_persistent_gemm::HopperWgmmaGemmPersistentKernel::new(DType::F32, (128, 128), (2, 1), 1, true)
                .setup(DType::F16, DType::F16, DType::F16, hopper_persistent_gemm::Majors::KKN)
                .build()
        }),
        pair("hopper_fp8_2xacc_gemm", Arch::Sm90a, || {
            hopper_fp8_2xacc_gemm::HopperFP8WarpSpecialized2xAccGemmKernel::new((128, 128), (1, 2), 1, true, 4)
                .setup(DType::F16)
                .build()
        }),
        pair("hopper_fp8_gelu_persistent_gemm", Arch::Sm90a, || {
            use hopper_fp8_gelu_persistent_gemm as g;
            g::HopperFP8GeluPersistentGemmKernel::new((128, 128), (1, 1), 1, true, g::GeluKind::Erf)
                .setup(DType::F8E4M3FN, DType::F8E4M3FN, DType::F16, g::Majors::KKN)
                .build(true)
        }),
        pair("hopper_grouped_gemm.1x1", Arch::Sm90a, || {
            use hopper_grouped_gemm as g;
            g::HopperGroupedGemmPersistentKernel::new(
                DType::F32,
                (128, 128),
                (1, 1),
                2,
                cute_rs::utils::TensorMapUpdateMode::SMEM,
            )
            .setup(DType::F16, DType::F16, DType::F16, g::Majors::KKN)
            .build()
        }),
        pair("hopper_grouped_gemm.2x1", Arch::Sm90a, || {
            use hopper_grouped_gemm as g;
            g::HopperGroupedGemmPersistentKernel::new(
                DType::F32,
                (128, 128),
                (2, 1),
                2,
                cute_rs::utils::TensorMapUpdateMode::SMEM,
            )
            .setup(DType::F16, DType::F16, DType::F16, g::Majors::KKN)
            .build()
        }),
        pair("hopper_fmha", Arch::Sm90a, || {
            let p = hopper_fmha::Problem::new(1, 128, 128, 16, 16, 128);
            hopper_fmha::fmha_for(&p, (64, 128), DType::F16, DType::F16, false).build()
        }),
        pair("ts_copy_tma", Arch::Sm90a, || ts_copy_tma::build(256, 512, false)),
        pair("ts_merge_copy", Arch::Sm90a, || ts_merge_copy::build(ts_merge_copy::N_ELEMENTS, true)),
        // sm_100a
        pair("blackwell_dense_gemm.1cta", Arch::Sm100a, || blackwell_dense_gemm::DENSE_GEMM_1CTA.build::<F16>()),
        pair("blackwell_dense_gemm.2cta", Arch::Sm100a, || blackwell_dense_gemm::DENSE_GEMM_2CTA.build::<F16>()),
        pair("blackwell_fp16_gemm.0", Arch::Sm100a, || blackwell_fp16_gemm::FP16_GEMM_0.build()),
        pair("blackwell_fp16_gemm.1", Arch::Sm100a, || blackwell_fp16_gemm::FP16_GEMM_1.build()),
        pair("blackwell_fp16_gemm.2", Arch::Sm100a, || blackwell_fp16_gemm::FP16_GEMM_2.build()),
        pair("blackwell_fp16_gemm.3", Arch::Sm100a, || blackwell_fp16_gemm::FP16_GEMM_3.build()),
        pair("blackwell_fp16_gemm.3_1", Arch::Sm100a, || blackwell_fp16_gemm::FP16_GEMM_3_1.build()),
        pair("blackwell_fp16_gemm.4", Arch::Sm100a, || blackwell_fp16_gemm::FP16_GEMM_4.build()),
        pair("blackwell_nvfp4_gemm", Arch::Sm100a, || blackwell_nvfp4_gemm::NVFP4_GEMM_0.build()),
        pair("synthetic_custom_epilogue_dense_gemm", Arch::Sm100a, || {
            use synthetic_epilogue::efc::dense_gemm::{DenseGemmEfc, EFC_GEMM_1CTA};
            DenseGemmEfc::new(EFC_GEMM_1CTA, synthetic_epilogue::meta_epilogue(1, 1, DType::F32).unwrap()).build()
        }),
        pair("activation_custom_epilogue_dense_gemm", Arch::Sm100a, || {
            use activation_epilogue::efc::dense_gemm::{DenseGemmEfc, EFC_GEMM_1CTA};
            let efc = activation_epilogue::create_epilogue_function("relu", DType::F32, DType::F32, DType::F32);
            DenseGemmEfc::new(EFC_GEMM_1CTA, efc.unwrap()).build()
        }),
        pair("custom_epilogue_dense_gemm", Arch::Sm100a, || {
            use custom_epilogue::efc::dense_gemm::{DenseGemmEfc, EFC_GEMM_1CTA};
            let efc = custom_epilogue::epilogue(custom_epilogue::FLOAT32, LayoutEnum::ROW_MAJOR);
            DenseGemmEfc::new(EFC_GEMM_1CTA, efc.unwrap()).build()
        }),
        pair("rmsnorm_cluster", Arch::Sm100a, || {
            let cfg = rmsnorm_cluster::RMSNormConfig::new(DType::BF16, 4096, true, 100);
            rmsnorm_cluster::rmsnorm::<BF16>(cfg)
        }),
        pair("ts_gemm_simple", Arch::Sm100a, || ts_gemm_simple::build::<F16>(512, 512, 512, None)),
        pair("cute_ext_dense_gemm_persistent.1sm", Arch::Sm100a, || cute_ext_dense_gemm_persistent::ONE_SM.build()),
        pair("cute_ext_dense_gemm_persistent.2sm", Arch::Sm100a, || cute_ext_dense_gemm_persistent::TWO_SM.build()),
        pair("blackwell_mixed_input_gemm.m_scale", Arch::Sm100a, || {
            blackwell_mixed_input_gemm::MIXED_M_MAJOR_SCALE.build((128, 64, 256))
        }),
        pair("blackwell_mixed_input_gemm.k_scale", Arch::Sm100a, || {
            blackwell_mixed_input_gemm::MIXED_K_MAJOR_SCALE.build((128, 64, 256))
        }),
        pair("redux_sync.float", Arch::Sm100a, redux_sync::float_reductions),
        pair("redux_sync.shuffle", Arch::Sm100a, || redux_sync::redux_vs_shuffle(true)),
        pair("redux_sync.absmax", Arch::Sm100a, || redux_sync::absmax_quantize(redux_sync::DEFAULT_NUM_ROWS, true)),
    ]
}

/// Writes the PTX of every pair (or of those named in `only`) to `out`. Returns the number of
/// pairs that failed to build or compile.
pub fn run(out: &Path, only: &[String]) -> Result<usize, String> {
    write(out, only, pairs())
}

/// Writes the PTX of every pair of `all` (or of those named in `only`) to `out`. Returns the
/// number of pairs that failed to build or compile.
pub(crate) fn write(out: &Path, only: &[String], all: Vec<Pair>) -> Result<usize, String> {
    let toolchain = Toolchain::discover().ok_or("no mlir-opt found (set CUTE_MLIR_OPT)")?;
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    for name in only {
        if !all.iter().any(|p| p.name == name) {
            return Err(format!("no pair named `{name}`"));
        }
    }
    let mut failed = 0;
    for p in all.iter().filter(|p| only.is_empty() || only.iter().any(|n| n == p.name)) {
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            let kernel = (p.build)();
            // Like tests/ptxas.rs: an LLVM older than a kernel needs gets the MMAs as inline PTX.
            let old = kernel.min_llvm_version().is_some_and(|need| toolchain.llvm_version().is_some_and(|v| v < need));
            let options = CompileOptions::new().gpu_arch(p.arch).mma_inline_ptx(old);
            kernel.compile_with(&toolchain, &options).map(|c| c.ptx().to_string()).map_err(|e| e.to_string())
        }))
        .unwrap_or_else(|e| {
            Err(e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default())
        });
        let (ptx_path, err_path) = (out.join(format!("{}.rs.ptx", p.name)), out.join(format!("{}.rs.err", p.name)));
        let _ = std::fs::remove_file(&err_path);
        match result {
            Ok(ptx) => {
                std::fs::write(&ptx_path, ptx).map_err(|e| format!("{}: {e}", ptx_path.display()))?;
                println!("{:<45} {}  ok", p.name, p.arch.chip());
            }
            Err(e) => {
                failed += 1;
                let _ = std::fs::remove_file(&ptx_path);
                std::fs::write(&err_path, &e).map_err(|e| format!("{}: {e}", err_path.display()))?;
                println!("{:<45} {}  FAILED: {}", p.name, p.arch.chip(), e.lines().next().unwrap_or(""));
            }
        }
    }
    Ok(failed)
}
