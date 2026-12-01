#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record the PTX that NVIDIA's CuTe DSL emits for the examples cute-rs ports.

    python gen_ptx.py --examples CUTEDSL_EXAMPLES OUT_DIR [--jobs N] [RUN...]

CUTEDSL_EXAMPLES is `examples/python/CuTeDSL` of a CUTLASS checkout (v4.8.1 was
used). Each run starts one example script (or the code cells of a notebook) with
`CUTE_DSL_ARCH`, `CUTE_DSL_KEEP_PTX` and `CUTE_DSL_DUMP_DIR` set, so that every
kernel it compiles leaves its PTX in OUT_DIR/RUN.dsl/. An architecture the GPU
lacks makes the launch fail after the PTX is written; that is expected, and a
run counts as recorded when it leaves PTX. Its output is in OUT_DIR/RUN.dsl.log.

`cute.experimental.compile` and `cute.experimental.jit` (the `cute_ext`
examples) do not read those variables: they build for the GPU present and keep
no PTX. They, and `cute.compile`, take the options `--gpu-arch ARCH` and
`--keep-ptx` instead, which leave the PTX in the compiled function's
`artifacts.PTX`. In a run with `compile` set, each of those three calls on a
function or class whose name matches `compile` gets the two options, and the
PTX is written to OUT_DIR/RUN.dsl/. `CUTE_DSL_ARCH` is still set (the tcgen05
operations check it while the kernel is traced), but for a run with
`env_arch=False`, so that every other kernel is built for the GPU present and
runs: the mixed-input GEMM launches a conversion kernel before it compiles the
GEMM, which built for the target would fail first.

Needs the `nvidia-cutlass-dsl` package, PyTorch and a CUDA GPU (any: the
examples allocate their tensors on it before compiling). Scripts that ask for
TVM FFI are run from a copy with it turned off (it changes the host calling
convention, not the kernel), and notebooks from a script made of their code
cells; both copies are written next to the original, in the examples tree given.
Each script is started through PRELUDE (below), which makes it see the target
architecture as the GPU's.

`cutedsl-check ptx OUT_DIR` writes the cute-rs side, and `cmp_ptx.py OUT_DIR`
compares the two. PAIRS below says which DSL kernel each cute-rs kernel is
compared with; the cute-rs configurations are in `cutedsl-check/src/ptx.rs`.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
from collections import namedtuple

# A run: the architecture, the script (relative to the examples tree), its
# arguments, for a script with no main the call to make after loading it, and
# for a run that passes the architecture as compile options (see above) the
# regular expression that picks the functions or classes compiled for it, and
# whether `CUTE_DSL_ARCH` is set in such a run.
Run = namedtuple("Run", "arch script args call compile env_arch", defaults=((), None, None, True))

# A comparison: the cute-rs kernel NAME (cutedsl-check's name), the run that
# makes the DSL kernel, a regular expression that picks the kernel among the
# run's `.entry` names (or, if it has a colon, in "FILE:ENTRY", FILE the PTX
# file's name), and which match to take when several do.
Pair = namedtuple("Pair", "name run entry nth", defaults=(0,))

TUT = "experimental/task_scheduling/blackwell/tutorial"
BW_TUT = "cute/blackwell/tutorial/tutorial_gemm"

RUNS = {
    # sm_80
    "elementwise_add": Run("sm_80", "cute/ampere/kernel/elementwise/elementwise_add.py",
                           ("--M", "1024", "--N", "1024", "--iterations", "1", "--warmup_iterations", "0")),
    "elementwise_apply": Run("sm_80", "cute/ampere/kernel/elementwise/elementwise_apply.py",
                             ("--M", "256", "--N", "512", "--iterations", "1", "--warmup_iterations", "0")),
    "elementwise_add_autotune": Run("sm_80", "cute/ampere/tutorial/elementwise_add_autotune.py",
                                    ("--M", "1024", "--N", "1024", "--iterations", "1", "--warmup_iterations", "0",
                                     "--skip_ref_check")),
    "tensorop_gemm": Run("sm_80", "cute/ampere/kernel/dense_gemm/tensorop_gemm.py",
                         ("--mnkl", "256,256,256,1", "--a_major", "k", "--b_major", "k", "--c_major", "n",
                          "--c_dtype", "Float32", "--iterations", "1", "--warmup_iterations", "0",
                          "--skip_ref_check")),
    "call_bypass_dlpack": Run("sm_80", "dsl_tutorials/call_bypass_dlpack.py"),
    "ampere_sgemm": Run("sm_80", "cute/ampere/kernel/dense_gemm/sgemm.py",
                        ("--mnk", "256,256,64", "--a_major", "m", "--b_major", "n", "--c_major", "n",
                         "--iterations", "1", "--warmup_iterations", "0", "--skip_ref_check")),
    "block_reduce": Run("sm_80", "experimental/primitives/reduction/block_smem_reduce.py"),
    "redux_sync.integer": Run("sm_80", "experimental/primitives/redux_sync.py", ("--kernel", "1")),
    "red": Run("sm_80", "experimental/primitives/red.py"),
    "cooperative_launch": Run("sm_80", "dsl_tutorials/cooperative_launch.py"),
    "export_to_c": Run("sm_80", "dsl_tutorials/export/export_to_c.py"),
    "fp4_x2_tensor": Run("sm_80", "cute/tvm_ffi/fp4_x2_tensor.py"),
    "cute_ext_memcpy": Run("sm_80", "cute_ext/ampere/memcpy_simt_universal_copy.py", ("--mnl", "136", "7", "9"),
                           compile=r"^memcpy_simt_universal_copy$"),
    "cute_ext_sgemm": Run("sm_80", "cute_ext/ampere/sgemm.py", call="run_sgemm(64, 32, 32, 2)", compile=r"^sgemm$"),
    # sm_89
    "ts_copy_grid_stride": Run("sm_89", f"{TUT}/01_copy_basics_ts/01_copy_grid_stride.py",
                               ("--num-entries", "1000", "--num-blocks", "3", "--num-warps", "8")),
    "ts_copy_persistent_skip_tile": Run(
        "sm_89", f"{TUT}/03_persistent_scheduling_dynamic_domain_ts/01_copy_persistent_skip_tile.py",
        ("--rows_cols", "256,512", "--overlaunch-tiles", "4")),
    # sm_90
    "warp_named_barrier": Run("sm_90", "experimental/primitives/warp_named_barrier.py", ("--num_tiles", "8")),
    "pipeline_software_fill": Run("sm_90", "experimental/primitives/pipeline_software_fill.py",
                                  ("--num_tiles", "16")),
    "cp_async_mbarrier_arrive.cta": Run("sm_90", "experimental/primitives/cp_async_mbarrier_arrive_cta.py"),
    "cp_async_mbarrier_arrive.cluster": Run("sm_90", "experimental/primitives/cp_async_mbarrier_arrive_cluster.py"),
    "programmatic_dependent_launch": Run("sm_90", "dsl_tutorials/programmatic_dependent_launch.py",
                                         ("--use_pdl", "--skip_ref_check", "--iterations", "1",
                                          "--warmup_iterations", "0")),
    "async_pipeline": Run("sm_90", "cute/notebooks/async_pipeline.ipynb"),
    "tma_copy": Run("sm_90", "cute/blackwell/tutorial/tutorial_tma/tma_v0.py",
                    ("--M", "512", "--N", "128", "--num_warmup", "0", "--num_iters", "1")),
    "tma_transpose": Run("sm_90", "cute/blackwell/tutorial/tutorial_tma/tma_v1.py",
                         ("--M", "128", "--N", "128", "--num_warmup", "0", "--num_iters", "1")),
    # sm_90a
    "cta_norm": Run("sm_90a", "cute/hopper/kernel/cta_norm/cta_norm.py",
                    ("--M", "8", "--N", "1024", "--threads", "128", "--dtype", "fp16", "--norm_type", "layer",
                     "--iterations", "1", "--warmup_iterations", "0")),
    "hopper_gemm": Run("sm_90a", "cute/hopper/kernel/dense_gemm/dense_gemm.py",
                       ("--mnkl", "256,256,256,1", "--tile_shape_mn", "128,128", "--cluster_shape_mn", "2,1",
                        "--a_dtype", "Float16", "--b_dtype", "Float16", "--c_dtype", "Float16",
                        "--acc_dtype", "Float32", "--skip_ref_check")),
    "hopper_persistent_gemm": Run("sm_90a", "cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py",
                                  ("--mnkl", "384,256,128,1", "--tile_shape_mn", "128,128",
                                   "--cluster_shape_mn", "2,1", "--a_dtype", "Float16", "--b_dtype", "Float16",
                                   "--c_dtype", "Float16", "--acc_dtype", "Float32", "--skip_ref_check")),
    # The FP8 inputs of these two are made on the GPU by a kernel compiled for the target
    # architecture, so they compile the GEMM from tensors made here (the PTX does not depend on values).
    "hopper_fp8_2xacc_gemm": Run(
        "sm_90a", "cute/hopper/kernel/dense_gemm/dense_gemm_fp8_2xacc.py",
        call="cute.compile(HopperFP8WarpSpecialized2xAccGemmKernel((128, 128), (1, 2), 1, True, 4),"
             " ptxcheck_tensor((256, 512), cutlass.Float8E4M3FN), ptxcheck_tensor((256, 512), cutlass.Float8E4M3FN),"
             " ptxcheck_tensor((256, 256), cutlass.Float16), ptxcheck_scale(1.0), ptxcheck_scale(1.0), 1,"
             " ptxcheck_stream())"),
    "hopper_fp8_gelu_persistent_gemm": Run(
        "sm_90a", "cute/hopper/kernel/dense_gemm/dense_gemm_fp8_gelu_persistent.py",
        call="cute.compile(HopperFP8GeluPersistentGemmKernel(cutlass.Float32, (128, 128), (1, 1), 1, True),"
             " ptxcheck_tensor((256, 256), cutlass.Float8E4M3FN), ptxcheck_tensor((256, 256), cutlass.Float8E4M3FN),"
             " ptxcheck_tensor((256, 256), cutlass.Float16), 0.9375, True, 1, ptxcheck_stream(), erf_gelu)"),
    # compile only (--skip_ref_check with no iterations): the default SMEM tensor-map mode
    "hopper_grouped_gemm.1x1": Run("sm_90a", "cute/hopper/kernel/grouped_gemm/grouped_gemm.py",
                                   ("--num_groups", "2", "--problem_sizes_mnkl", "(256,256,64,1),(128,128,128,1)",
                                    "--tile_shape_mn", "128,128", "--cluster_shape_mn", "1,1",
                                    "--skip_ref_check", "--iterations", "0")),
    "hopper_grouped_gemm.2x1": Run("sm_90a", "cute/hopper/kernel/grouped_gemm/grouped_gemm.py",
                                   ("--num_groups", "2", "--problem_sizes_mnkl", "(256,256,64,1),(128,128,128,1)",
                                    "--tile_shape_mn", "128,128", "--cluster_shape_mn", "2,1",
                                    "--skip_ref_check", "--iterations", "0")),
    "hopper_fmha": Run("sm_90a", "cute/hopper/kernel/attention/fmha.py",
                       ("--q_shape", "1,128,16,128", "--k_shape", "1,128,16,128", "--mma_tile_shape_mn", "64,128",
                        "--skip_ref_check")),
    "ts_copy_tma": Run("sm_90a", f"{TUT}/01_copy_basics_ts/02_copy_tma.py", ("--rows_cols", "256,512")),
    "ts_merge_copy": Run("sm_90a", f"{TUT}/07_group_pipeline_ts/01_merge_copy.py"),
    # sm_100a
    "blackwell_dense_gemm.1cta": Run("sm_100a", "cute/blackwell/kernel/dense_gemm/dense_gemm.py",
                                     ("--mnkl", "256,256,256,1", "--mma_tiler_mn", "128,128", "--cluster_shape_mn",
                                      "1,1", "--ab_dtype", "Float16", "--c_dtype", "Float16", "--acc_dtype",
                                      "Float32", "--use_tma_store", "--skip_ref_check")),
    "blackwell_dense_gemm.2cta": Run("sm_100a", "cute/blackwell/kernel/dense_gemm/dense_gemm.py",
                                     ("--mnkl", "256,256,256,1", "--mma_tiler_mn", "256,128", "--cluster_shape_mn",
                                      "2,1", "--ab_dtype", "Float16", "--c_dtype", "Float16", "--acc_dtype",
                                      "Float32", "--use_tma_store", "--use_2cta_instrs", "--skip_ref_check")),
    "blackwell_fp16_gemm.0": Run("sm_100a", f"{BW_TUT}/fp16_gemm_0.py", ("--mnk", "512,512,256")),
    "blackwell_fp16_gemm.1": Run("sm_100a", f"{BW_TUT}/fp16_gemm_1.py", ("--mnk", "512,512,256")),
    "blackwell_fp16_gemm.2": Run("sm_100a", f"{BW_TUT}/fp16_gemm_2.py", ("--mnk", "512,512,256")),
    "blackwell_fp16_gemm.3": Run("sm_100a", f"{BW_TUT}/fp16_gemm_3.py", ("--mnk", "512,512,256")),
    "blackwell_fp16_gemm.3_1": Run("sm_100a", f"{BW_TUT}/fp16_gemm_3_1.py", ("--mnk", "512,512,256")),
    "blackwell_fp16_gemm.4": Run("sm_100a", f"{BW_TUT}/fp16_gemm_4.py", ("--mnk", "512,512,256")),
    "blackwell_nvfp4_gemm": Run("sm_100a", f"{BW_TUT}/nvfp4_gemm_0.py", ("--mnkl", "256,512,512,1")),
    "synthetic_custom_epilogue_dense_gemm": Run(
        "sm_100a", "cute/blackwell/efc/synthetic_custom_epilogue_dense_gemm.py",
        ("--mnkl", "256,256,512,1", "--mma_tiler_mn", "128,128", "--cluster_shape_mn", "1,1", "--ab_dtype",
         "Float16", "--read_tensors", "1", "--written_tensors", "1", "--skip_ref_check")),
    "activation_custom_epilogue_dense_gemm": Run(
        "sm_100a", "cute/blackwell/efc/activation_custom_epilogue_dense_gemm.py",
        ("--mnkl", "256,256,512,1", "--mma_tiler_mn", "128,128", "--cluster_shape_mn", "1,1", "--ab_dtype",
         "Float16", "--activation", "relu", "--skip_ref_check")),
    "custom_epilogue_dense_gemm": Run(
        "sm_100a", "cute/blackwell/efc/custom_epilogue_dense_gemm.py",
        ("--mnkl", "256,256,512,1", "--mma_tiler_mn", "128,128", "--cluster_shape_mn", "1,1", "--ab_dtype",
         "Float16", "--skip_ref_check")),
    "rmsnorm_cluster": Run("sm_100a", "cute/blackwell/kernel/rmsnorm/rmsnorm.py",
                           ("--M", "2048", "--N", "4096", "--dtype", "BFloat16", "--iterations", "1",
                            "--warmup_iterations", "0", "--skip_ref_check")),
    "ts_gemm_simple": Run("sm_100a", f"{TUT}/02_gemm_simple_ts/01_fp16_bf16_gemm_3.py",
                          ("--mnk", "512,512,512", "--dtype", "fp16")),
    "cute_ext_dense_gemm_persistent.1sm": Run(
        "sm_100a", "cute_ext/blackwell/dense_gemm/dense_gemm_persistent.py",
        ("--mnkl", "256,128,128,1", "--mma_tiler_mn", "128,64", "--cluster_shape_mn", "1,1", "--ab_dtype",
         "Float16", "--c_dtype", "Float32", "--skip_ref_check"), compile=r"^PersistentDenseGemmKernel$"),
    "cute_ext_dense_gemm_persistent.2sm": Run(
        "sm_100a", "cute_ext/blackwell/dense_gemm/dense_gemm_persistent.py",
        ("--mnkl", "256,128,128,1", "--mma_tiler_mn", "256,64", "--cluster_shape_mn", "2,1", "--ab_dtype",
         "Float16", "--c_dtype", "Float32", "--use_2cta_instrs", "--skip_ref_check"),
        compile=r"^PersistentDenseGemmKernel$"),
    "blackwell_mixed_input_gemm.m_scale": Run(
        "sm_100a", "cute/blackwell/kernel/mixed_input_gemm/mixed_input_gemm.py",
        ("--mnkl", "128,64,256,1", "--mma_tiler_mnk", "128,64,64", "--a_major", "m", "--c_dtype", "Float32",
         "--scale_granularity_m", "1", "--scale_granularity_k", "128", "--use_tma_store", "--skip_ref_check",
         "--iterations", "0"), compile=r"^MixedInputGemmKernel$", env_arch=False),
    "blackwell_mixed_input_gemm.k_scale": Run(
        "sm_100a", "cute/blackwell/kernel/mixed_input_gemm/mixed_input_gemm.py",
        ("--mnkl", "128,64,256,1", "--mma_tiler_mnk", "128,64,64", "--a_major", "k", "--c_dtype", "Float32",
         "--scale_granularity_m", "1", "--scale_granularity_k", "128", "--use_tma_store", "--skip_ref_check",
         "--iterations", "0"), compile=r"^MixedInputGemmKernel$", env_arch=False),
    "redux_sync.float": Run("sm_100a", "experimental/primitives/redux_sync.py", ("--kernel", "2")),
    "redux_sync.shuffle": Run("sm_100a", "experimental/primitives/redux_sync.py", ("--kernel", "3")),
    "redux_sync.absmax": Run("sm_100a", "experimental/primitives/redux_sync.py", ("--kernel", "4")),
}

PAIRS = [
    Pair("elementwise_add", "elementwise_add", r"elementwise_add_kernel"),
    Pair("elementwise_apply", "elementwise_apply", r"elementwise_apply_kernel"),
    Pair("elementwise_add_autotune", "elementwise_add_autotune", r"elementwise_add_kernel"),
    Pair("tensorop_gemm", "tensorop_gemm", r"TensorOpGemm"),
    # The same DSL kernel: cute-rs's runtime_gemm repeats tensorop_gemm with runtime extents.
    Pair("runtime_gemm", "tensorop_gemm", r"TensorOpGemm"),
    Pair("call_bypass_dlpack", "call_bypass_dlpack", r"TensorOpGemm"),
    Pair("ampere_sgemm", "ampere_sgemm", r"SGemm"),
    Pair("block_reduce", "block_reduce", r"_kernel"),
    Pair("redux_sync.integer", "redux_sync.integer", r"integer_reductions"),
    Pair("red", "red", r"kernel"),
    Pair("cooperative_launch", "cooperative_launch", r"cooperative_kernel"),
    Pair("export_to_c.print_tensor", "export_to_c", r"print_tensor_kernel"),
    Pair("export_to_c.add_one", "export_to_c", r"add_one_kernel"),
    Pair("fp4_x2_tensor", "fp4_x2_tensor", r"kernel"),
    Pair("cute_ext_memcpy", "cute_ext_memcpy", r"memcpy_simt_universal_copy_kernel"),
    Pair("cute_ext_sgemm", "cute_ext_sgemm", r"sgemm_kernel"),
    Pair("ts_copy_grid_stride", "ts_copy_grid_stride", r"gmem_copy_kernel"),
    Pair("ts_copy_persistent_skip_tile", "ts_copy_persistent_skip_tile", r"persistent_skip"),
    Pair("warp_named_barrier", "warp_named_barrier", r"kernel"),
    Pair("pipeline_software_fill", "pipeline_software_fill", r"kernel"),
    Pair("cp_async_mbarrier_arrive.cta", "cp_async_mbarrier_arrive.cta", r"kernel"),
    Pair("cp_async_mbarrier_arrive.cluster", "cp_async_mbarrier_arrive.cluster", r"kernel"),
    # The file names end in (use_pdl, is_first_kernel).
    Pair("programmatic_dependent_launch.first", "programmatic_dependent_launch", r"_True_True\.sm_90\.ptx:"),
    Pair("programmatic_dependent_launch.second", "programmatic_dependent_launch", r"_True_False\.sm_90\.ptx:"),
    Pair("async_pipeline.synced", "async_pipeline", r"synced_producer_consumer"),
    Pair("async_pipeline.one_stage", "async_pipeline", r"async_pipeline_kernel"),
    Pair("async_pipeline.staged", "async_pipeline", r"async_pipeline_staged_kernel"),
    Pair("tma_copy", "tma_copy", r"Sm100SimpleCopyKernel|kernel"),
    Pair("tma_transpose", "tma_transpose", r"Sm100MatrixTransposeKernelV1|kernel"),
    Pair("cta_norm", "cta_norm", r"CtaNorm"),
    Pair("hopper_gemm", "hopper_gemm", r"HopperWgmmaGemmKernel"),
    Pair("hopper_persistent_gemm", "hopper_persistent_gemm", r"HopperWgmmaGemmPersistentKernel"),
    Pair("hopper_fp8_2xacc_gemm", "hopper_fp8_2xacc_gemm", r"HopperFP8WarpSpecialized2xAccGemmKernel"),
    Pair("hopper_fp8_gelu_persistent_gemm", "hopper_fp8_gelu_persistent_gemm", r"HopperFP8GeluPersistentGemmKernel"),
    Pair("hopper_grouped_gemm.1x1", "hopper_grouped_gemm.1x1", r"HopperGroupedGemmPersistentKernel"),
    Pair("hopper_grouped_gemm.2x1", "hopper_grouped_gemm.2x1", r"HopperGroupedGemmPersistentKernel"),
    Pair("hopper_fmha", "hopper_fmha", r"HopperFusedMultiHeadAttentionForward"),
    Pair("ts_copy_tma", "ts_copy_tma", r"tma_copy_kernel"),
    Pair("ts_merge_copy", "ts_merge_copy", r"merge_copy_kernel"),
    Pair("blackwell_dense_gemm.1cta", "blackwell_dense_gemm.1cta", r"DenseGemmKernel"),
    Pair("blackwell_dense_gemm.2cta", "blackwell_dense_gemm.2cta", r"DenseGemmKernel"),
    Pair("blackwell_fp16_gemm.0", "blackwell_fp16_gemm.0", r"kernel"),
    Pair("blackwell_fp16_gemm.1", "blackwell_fp16_gemm.1", r"kernel"),
    Pair("blackwell_fp16_gemm.2", "blackwell_fp16_gemm.2", r"kernel"),
    Pair("blackwell_fp16_gemm.3", "blackwell_fp16_gemm.3", r"kernel"),
    Pair("blackwell_fp16_gemm.3_1", "blackwell_fp16_gemm.3_1", r"kernel"),
    Pair("blackwell_fp16_gemm.4", "blackwell_fp16_gemm.4", r"kernel"),
    Pair("blackwell_nvfp4_gemm", "blackwell_nvfp4_gemm", r"kernel"),
    Pair("synthetic_custom_epilogue_dense_gemm", "synthetic_custom_epilogue_dense_gemm", r"kernel"),
    Pair("activation_custom_epilogue_dense_gemm", "activation_custom_epilogue_dense_gemm", r"kernel"),
    Pair("custom_epilogue_dense_gemm", "custom_epilogue_dense_gemm", r"kernel"),
    Pair("rmsnorm_cluster", "rmsnorm_cluster", r"kernel"),
    Pair("ts_gemm_simple", "ts_gemm_simple", r"kernel"),
    Pair("cute_ext_dense_gemm_persistent.1sm", "cute_ext_dense_gemm_persistent.1sm", r"PersistentDenseGemmKernel"),
    Pair("cute_ext_dense_gemm_persistent.2sm", "cute_ext_dense_gemm_persistent.2sm", r"PersistentDenseGemmKernel"),
    Pair("blackwell_mixed_input_gemm.m_scale", "blackwell_mixed_input_gemm.m_scale", r"MixedInputGemmKernel"),
    Pair("blackwell_mixed_input_gemm.k_scale", "blackwell_mixed_input_gemm.k_scale", r"MixedInputGemmKernel"),
    Pair("redux_sync.float", "redux_sync.float", r"float_reductions"),
    Pair("redux_sync.shuffle", "redux_sync.shuffle", r"redux_vs_shuffle"),
    Pair("redux_sync.absmax", "redux_sync.absmax", r"absmax"),
]

# Examples that cute-rs ports but that are not compared, and why.
NOT_COMPARED = {
    "cuda_graphs": "a one-thread printf kernel; the example is about host-side graphs (no special instructions)",
    "load_exported": "loads export_to_c's kernels; nothing new on the device",
    "tvm_ffi_add": "host-side TVM FFI wrapper of a one-line kernel",
    "persistent_gemm": "cute-rs's own persistent variant of tensorop_gemm; no DSL example builds it",
    "all_reduce_two_shot_multimem": "the DSL example needs the cuda.core package and several GPUs to trace",
    "split_kv_decode": "ports only the host flow (two launches) of mla_decode_fp16.py, not its tcgen05 kernels",
    "grouped_gemm": "no DSL counterpart",
    "single_warp_pipeline": "no DSL counterpart",
    "sgemm": "ports a C++ tutorial (sgemm_2.cu), not a DSL example",
}


def notebook_script(path):
    """The code cells of a notebook as one script, without IPython magics. Each cell runs
    under `try`, so that a launch failing on this GPU does not stop the later cells."""
    cells = json.load(open(path))["cells"]
    out = []
    for c in cells:
        if c.get("cell_type") != "code":
            continue
        src = "".join(c.get("source", []))
        lines = [l for l in src.splitlines() if not l.lstrip().startswith(("%", "!"))]
        if any(l.strip() for l in lines):
            body = "\n".join("    " + l for l in lines)
            out.append(f"try:\n{body}\nexcept Exception as e:\n    print('cell failed:', type(e).__name__, e)")
    return "\n\n".join(out) + "\n"


def prepared(text):
    """The script with TVM FFI turned off and pytest (imported only for its tests) not needed."""
    text = text.replace("enable_tvm_ffi=True", "enable_tvm_ffi=False")
    text = re.sub(r'options\s*=\s*"--enable-tvm-ffi"\s*,?\s*', "", text)
    text = text.replace('"--enable-tvm-ffi"', '""').replace(" --enable-tvm-ffi", "").replace("--enable-tvm-ffi ", "")
    return re.sub(r"^import pytest$", "pytest = None", text, flags=re.M)


# Run before the example: the device it asks about is the target architecture, and the
# occupancy query that would load a kernel built for that architecture answers 1 cluster.
# With PTXCHECK_COMPILE set, the compile calls on what it matches get the target and
# `--keep-ptx` as options, and their PTX is written to PTXCHECK_DUMP.
PRELUDE = """
import os, re, runpy, sys
arch = os.environ.get("CUTE_DSL_ARCH") or os.environ["PTXCHECK_ARCH"]
if os.environ.get("PTXCHECK_COMPILE"):
    import functools
    import cutlass.cute as cute
    _match, _dump, _n = re.compile(os.environ["PTXCHECK_COMPILE"]), os.environ["PTXCHECK_DUMP"], [0]

    def _name(fn):
        return getattr(fn, "__name__", None) or type(fn).__name__

    def _keeping(compile_fn):
        def compile_(fn, *args, **kwargs):
            name = _name(fn)
            if not _match.search(name):
                return compile_fn(fn, *args, **kwargs)
            kwargs["options"] = (kwargs.get("options") or "") + f" --gpu-arch {arch} --keep-ptx"
            compiled = compile_fn(fn, *args, **kwargs)
            _n[0] += 1
            with open(os.path.join(_dump, f"{name}_{_n[0]}.{arch}.ptx"), "w") as f:
                f.write(compiled.artifacts.PTX)
            print(f"ptxcheck: wrote the PTX of {name} for {arch}", flush=True)
            return compiled
        return compile_

    cute.compile = _keeping(cute.compile)
    _ext = cute.experimental
    _ext_jit, _ext.compile = _ext.jit, _keeping(_ext.compile)

    def _jit(fn=None, **kw):
        if fn is None:
            return lambda f: _jit(f, **kw)
        jitted = _ext_jit(fn, **kw)
        if not _match.search(_name(fn)):
            return jitted

        @functools.wraps(fn)
        def call(*args, **kwargs):
            kwargs.pop("no_cache", None)
            return _ext.compile(jitted, *args, **kwargs)(*args)
        call.__name__ = _name(fn)
        return call

    _ext.jit = _jit
cc = (int(arch[3:-1]) // 10, int(arch[3:-1]) % 10) if arch.endswith("a") else (int(arch[3:]) // 10, int(arch[3:]) % 10)
import torch
torch.cuda.get_device_capability = lambda *a, **k: cc
_props = torch.cuda.get_device_properties
class _Props:
    def __init__(self, p):
        self._p = p
    major, minor = cc
    def __getattr__(self, name):
        return getattr(self._p, name)
torch.cuda.get_device_properties = lambda *a, **k: _Props(_props(*a, **k))
try:
    import cutlass.utils
    cutlass.utils.HardwareInfo.get_max_active_clusters = lambda self, *a, **k: 1
except (ImportError, AttributeError):
    pass

def ptxcheck_tensor(shape, ty):
    # An (m, k, 1) tensor of K-major `ty` made without the example's converting kernel (which is
    # compiled for the target architecture and cannot run on a GPU that lacks it): bytes of zeros
    # for an 8-bit float type, a torch tensor otherwise.
    import cutlass, torch
    from cutlass.cute.runtime import from_dlpack
    eight = ty in (cutlass.Float8E4M3FN, cutlass.Float8E5M2)
    dev = torch.zeros((1,) + tuple(shape), dtype=torch.uint8 if eight else torch.float16, device="cuda")
    t = from_dlpack(dev.permute(1, 2, 0), assumed_align=16)
    if eight:
        t.element_type = ty
    return t.mark_layout_dynamic(leading_dim=1)


def ptxcheck_scale(value):
    import torch
    from cutlass.cute.runtime import from_dlpack
    return from_dlpack(torch.tensor([value], dtype=torch.float32, device="cuda"), assumed_align=16).mark_layout_dynamic()


def ptxcheck_stream():
    import torch
    import cuda.bindings.driver as cuda
    return cuda.CUstream(torch.cuda.Stream().cuda_stream)


script, call = sys.argv[1], sys.argv[2]
sys.argv = [script] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
g = runpy.run_path(script, run_name="__main__" if not call else "__ptxcheck__")
if call:
    g.update({k: v for k, v in globals().items() if k.startswith("ptxcheck_")})
    eval(call, g)
"""


def record(name, run, examples, out, python, timeout):
    src = os.path.join(examples, run.script)
    folder, base = os.path.split(src)
    script = base
    text = notebook_script(src) if base.endswith(".ipynb") else open(src).read()
    if base.endswith(".ipynb") or prepared(text) != text:
        text = prepared(text)
        script = "_ptxcheck_" + os.path.splitext(base)[0] + ".py"
        with open(os.path.join(folder, script), "w") as f:
            f.write(text)
    dump = os.path.join(out, name + ".dsl")
    shutil.rmtree(dump, ignore_errors=True)
    os.makedirs(dump)
    if run.compile:
        env = dict(os.environ, PTXCHECK_ARCH=run.arch, PTXCHECK_COMPILE=run.compile, PTXCHECK_DUMP=dump,
                   CUTE_DSL_DISABLE_FILE_CACHING="1")
        env.pop("CUTE_DSL_ARCH", None)
        if run.env_arch:
            env["CUTE_DSL_ARCH"] = run.arch
    else:
        # The file cache can hand back another case's compiled function (the kept PTX would then
        # belong to the wrong case): it is off. Each run has a process and a dump directory of its own.
        env = dict(os.environ, CUTE_DSL_ARCH=run.arch, CUTE_DSL_KEEP_PTX="1", CUTE_DSL_DUMP_DIR=dump,
                   CUTE_DSL_DISABLE_FILE_CACHING="1")
    with open(os.path.join(out, name + ".dsl.log"), "w") as log:
        log.write(f"# {run.arch} {run.script} {' '.join(run.args)}\n")
        log.flush()
        try:
            rc = subprocess.run([python, "-c", PRELUDE, script, run.call or "", *run.args], cwd=folder, env=env, stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    ptx = sorted(f for f in os.listdir(dump) if f.endswith(".ptx"))
    return name, rc, len(ptx)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", required=True, help="examples/python/CuTeDSL of a CUTLASS checkout")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("out")
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    for r in a.runs:
        if r not in RUNS:
            sys.exit(f"no run named {r!r}")
    names = a.runs or list(RUNS)
    os.makedirs(a.out, exist_ok=True)
    out, examples = os.path.abspath(a.out), os.path.abspath(a.examples)
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        jobs = [pool.submit(record, n, RUNS[n], examples, out, sys.executable, a.timeout) for n in names]
        for j in concurrent.futures.as_completed(jobs):
            name, rc, n = j.result()
            print(f"{name:<45} exit {rc!s:<8} {n} PTX file(s)", flush=True)


if __name__ == "__main__":
    main()
