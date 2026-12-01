#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Device time of NVIDIA's CuTe DSL GEMM examples and of torch.matmul, for `gemm_speed`.

    python time_gemms.py --examples CUTEDSL_EXAMPLES [--warmup N] [--reps N] [--torch-only] CASE...

CUTEDSL_EXAMPLES is `examples/python/CuTeDSL` of a CUTLASS checkout (v4.8.1 was used). A case
is named as `gemm_speed` names it: `tensorop.TYPE.MxNxK` (TYPE f16, bf16, e4m3 or e5m2, Float32
C) runs tensorop_gemm.py's kernel, compiled as `gen_outputs.py` compiles it
(`mark_dynamic_layout`, `compile_bmm`, atom layout 2x2x1); `sgemm.MAJORS.MxNxK` runs
sgemm.py's `SGemm` with A static and B and C dynamic, as its `run` marks them. Each kernel is
compiled once and then launched `--warmup` times and `--reps` times more, each launch between
its own pair of CUDA events, all queued before the host waits. The same shapes and types are
then timed through cuBLAS: `torch.matmul` (Float16 or BFloat16 C, and Float32 C through
`torch.mm(..., out_dtype=)` where this PyTorch has it), `torch._scaled_mm` for E4M3, and Float32
`torch.matmul` with TF32 off for sgemm. Inputs are uniform in [-1, 1), rounded to the type.

The Hopper cases: `hopper.f16[+tMxN][+cMxN].MxNxK` runs dense_gemm.py's
`HopperWgmmaGemmKernel` and `hpersist.f16[+tMxN][+cMxN][+swS][+rn].MxNxK`
dense_gemm_persistent.py's `HopperWgmmaGemmPersistentKernel` (swizzle S, rastering along N
with `rn`; `max_active_clusters` from `HardwareInfo`), Float16 A, B and C (K-major A and B,
N-major C), a Float32 accumulator, tile and cluster as given (default 128x256 and 2x1), the
tensors marked dynamic as the examples' `run` marks them; then `torch.matmul`.
`fp8x2.D[+tMxN][+cMxN][+swS][+rn][+iN].MxNxK` runs dense_gemm_fp8_2xacc.py's
`HopperFP8WarpSpecialized2xAccGemmKernel` (E4M3 A and B, D `f16`, `f32` or `e4m3`, scales 1,
promotion interval N, default 4; tile and cluster default 128x128 and 1x2, the example's), then
`torch._scaled_mm` to the same D type. `fp8gelu.AB[+tMxN][+cMxN][+swS][+rn][+poly][+scaled].MxNxK`
runs dense_gemm_fp8_gelu_persistent.py's `HopperFP8GeluPersistentGemmKernel` (A and B both of
type AB, Float16 C, `erf_gelu` or with `poly` `poly11_gelu`, a scale of 1 or with `scaled` 0.5;
default 128x128 and 1x1), then `torch._scaled_mm` (or `torch.matmul` for Float16) followed by
PyTorch's GELU. `grouped.TYPE[+tMxN][+cMxN][+gmem].GxMxNxK` runs grouped_gemm.py's
`HopperGroupedGemmPersistentKernel` on G groups of M x N x K (TYPE `f16` or `e4m3`, Float16 C,
the tensor maps updated in shared memory or with `gmem` in global memory; default 128x128 and
1x1), built as its `run` builds them, then `torch.bmm` (Float16) or one `torch._scaled_mm` per
group. These are K-major with an N-major output and the device's `max_active_clusters`.
`fmha.f16[+causal][+nN][+static].BxHxSxD` runs fmha.py's `HopperFusedMultiHeadAttentionForward`
(MMA tile 64xN, default 128; persistent unless `static`; the window mask with a right window
of 0 for `causal`, `1/sqrt(D)` as the softmax scale), H query and key heads, then PyTorch's
`scaled_dot_product_attention` on the same (B, S, H, D) buffers seen as (B, H, S, D).

`CUTE_DSL_KEEP_PTX`, `CUTE_DSL_KEEP_CUBIN` and `CUTE_DSL_DUMP_DIR` in the environment keep
NVIDIA's PTX and cubin. The example files are only read.
"""

import argparse
import importlib.util
import os
import sys
import types

import torch

# CuTe DSL's file cache can hand back another case's compiled function, so it is off.
os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"

TORCH_TYPES = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}
EXAMPLES = None


def load(path):
    full = os.path.join(EXAMPLES, path)
    folder = os.path.dirname(full)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    name = "speed_" + path.replace("/", "_").replace(".py", "")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, full)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Stub(types.ModuleType):
    """A stand-in for a test-only import (`pytest`)."""

    def __getattr__(self, name):
        return _Stub(name)

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return self


def stream():
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def uniform(gen, shape, ty):
    return (torch.rand(shape, generator=gen, dtype=torch.float32) * 2 - 1).to(TORCH_TYPES[ty])


def time_it(fn, warmup, reps):
    """Median and minimum device time of `fn()` in ms."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for start, end in events:
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    ms = sorted(s.elapsed_time(e) for s, e in events)
    n = len(ms)
    median = ms[n // 2] if n % 2 else (ms[n // 2 - 1] + ms[n // 2]) / 2
    return median, ms[0]


def report(name, mnk, times, note=""):
    m, n, k = mnk
    median, low = times
    tflops = 2 * m * n * k / (median * 1e-3) / 1e12
    print(f"{name:<44} {median:>10.4f} {low:>10.4f} {tflops:>8.2f}  {note}", flush=True)


def rel_err(c, ref):
    return ((c.double() - ref).abs().max() / ref.abs().max()).item()


def tensorop(gen, ty, mnk, a_arg, torch_only):
    import cutlass

    m, n, k = mnk
    types_ = {"f16": cutlass.Float16, "bf16": cutlass.BFloat16, "e4m3": cutlass.Float8E4M3FN,
              "e5m2": cutlass.Float8E5M2}
    a = uniform(gen, (m, k), ty).cuda()
    b = uniform(gen, (n, k), ty).cuda()
    ref = None
    if not torch_only:
        mod = load("cute/ampere/kernel/dense_gemm/tensorop_gemm.py")
        fp8 = ty in ("e4m3", "e5m2")
        a_dev = a.reshape(1, m, k)
        b_dev = b.reshape(1, n, k).permute(0, 2, 1)
        c_dev = torch.zeros((1, m, n), dtype=torch.float32, device="cuda")
        if fp8:
            a_st, b_st = a_dev.view(torch.uint8), b_dev.view(torch.uint8)
            a32, b32 = a_dev.to(torch.float32), b_dev.to(torch.float32)
        else:
            a_st, b_st, a32, b32 = a_dev, b_dev, None, None
        a_, b_, c_ = mod.mark_dynamic_layout(a_st, b_st, c_dev, 2, 1, 2, types_[ty], cutlass.Float32, a32, b32, None)
        fn = mod.compile_bmm((m, n, k, 1), a_, b_, c_, types_[ty], cutlass.Float32, cutlass.Float32, (2, 2, 1))
        s = stream()
        times = time_it(lambda: fn(a_, b_, c_, s), a_arg.warmup, a_arg.reps)
        ref = a.double() @ b.double().t()
        report(f"cutedsl tensorop.{ty}.{m}x{n}x{k}", mnk, times, f"rel_err {rel_err(c_dev.reshape(m, n), ref):.1e}")
    if ref is None:
        ref = a.double() @ b.double().t()
    if ty in ("f16", "bf16"):
        bt = b.t()
        c = torch.matmul(a, bt)
        report(f"torch.matmul {ty}->{ty} {m}x{n}x{k}", mnk, time_it(lambda: torch.matmul(a, bt), a_arg.warmup,
               a_arg.reps), f"rel_err {rel_err(c, ref):.1e}")
        try:
            c = torch.mm(a, bt, out_dtype=torch.float32)
            report(f"torch.mm {ty}->f32 {m}x{n}x{k}", mnk,
                   time_it(lambda: torch.mm(a, bt, out_dtype=torch.float32), a_arg.warmup, a_arg.reps),
                   f"rel_err {rel_err(c, ref):.1e}")
        except (TypeError, RuntimeError) as e:
            print(f"torch.mm {ty}->f32: not available ({type(e).__name__}: {str(e).splitlines()[0]})")
    else:
        one = torch.ones((), dtype=torch.float32, device="cuda")
        bt = b.t()
        try:
            c = torch._scaled_mm(a, bt, one, one, out_dtype=torch.float32)
            report(f"torch._scaled_mm {ty}->f32 {m}x{n}x{k}", mnk,
                   time_it(lambda: torch._scaled_mm(a, bt, one, one, out_dtype=torch.float32), a_arg.warmup,
                           a_arg.reps), f"rel_err {rel_err(c, ref):.1e}")
        except RuntimeError as e:
            print(f"torch._scaled_mm {ty}: not available ({str(e).splitlines()[0]})")


def sgemm(gen, majors, mnk, a_arg, torch_only):
    from cutlass.cute.runtime import from_dlpack
    import cutlass.cute as cute

    m, n, k = mnk
    a_major, b_major, c_major = majors
    a = uniform(gen, (m, k), "f32")
    b = uniform(gen, (n, k), "f32")

    def place(t, mode0_major):
        return t.t().contiguous().t().cuda() if mode0_major else t.contiguous().cuda()

    a_dev, b_dev = place(a, a_major == "m"), place(b, b_major == "n")
    ref = a_dev.double() @ b_dev.double().t()
    if not torch_only:
        mod = load("cute/ampere/kernel/dense_gemm/sgemm.py")
        c_dev = place(torch.zeros((m, n)), c_major == "m")
        a_t = from_dlpack(a_dev, assumed_align=16)
        b_t = (from_dlpack(b_dev, assumed_align=16).mark_layout_dynamic(leading_dim=(1 if b_major == "k" else 0))
               .mark_compact_shape_dynamic(mode=(1 if b_major == "k" else 0),
                                           divisibility=b_dev.shape[1] if b_major == "k" else b_dev.shape[0]))
        c_t = (from_dlpack(c_dev, assumed_align=16).mark_layout_dynamic(leading_dim=(1 if c_major == "n" else 0))
               .mark_compact_shape_dynamic(mode=(1 if c_major == "n" else 0),
                                           divisibility=c_dev.shape[1] if c_major == "n" else c_dev.shape[0]))
        s = stream()
        fn = cute.compile(mod.SGemm(), a_t, b_t, c_t, stream=s)
        times = time_it(lambda: fn(a_t, b_t, c_t, s), a_arg.warmup, a_arg.reps)
        report(f"cutedsl sgemm.{majors}.{m}x{n}x{k}", mnk, times, f"rel_err {rel_err(c_dev, ref):.1e}")
    torch.backends.cuda.matmul.allow_tf32 = False
    bt = b_dev.t()
    c = torch.matmul(a_dev, bt)
    report(f"torch.matmul f32 (no TF32) {majors} {m}x{n}x{k}", mnk,
           time_it(lambda: torch.matmul(a_dev, bt), a_arg.warmup, a_arg.reps), f"rel_err {rel_err(c, ref):.1e}")


def options(variant, defaults):
    """`TYPE+opt+...`: the type, then `tMxN`, `cMxN`, `swS`, `nN` and flags, over `defaults`."""
    ty, *opts = variant.split("+")
    o = dict(defaults)
    for opt in opts:
        if opt[0] in "tc" and "x" in opt:
            o[opt[0]] = tuple(int(x) for x in opt[1:].split("x"))
        elif opt.startswith("sw"):
            o["sw"] = int(opt[2:])
        elif opt[0] in "ni" and opt[1:].isdigit():
            o[opt[0]] = int(opt[1:])
        else:
            o[opt] = True
    return ty, o


def mkl(gen, l, rows, cols, ty):
    """A (rows, cols, l) tensor with `cols` contiguous, as the examples' `create_and_permute_tensor`."""
    from cutlass.cute.runtime import from_dlpack

    t = uniform(gen, (l, rows, cols), ty).cuda().permute(1, 2, 0)
    return t, from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=1)


def hopper(gen, family, variant, mnk, a_arg, torch_only):
    import cutlass
    import cutlass.utils as utils

    m, n, k = mnk
    ty, o = options(variant, {"t": (128, 256), "c": (2, 1), "sw": 1})
    a, a_t = mkl(gen, 1, m, k, ty)
    b, b_t = mkl(gen, 1, n, k, ty)
    a2, b2 = a[:, :, 0], b[:, :, 0]
    ref = a2.float() @ b2.float().t()
    if not torch_only:
        c, c_t = mkl(gen, 1, m, n, ty)
        s = stream()
        import cutlass.cute as cute

        if family == "hopper":
            mod = load("cute/hopper/kernel/dense_gemm/dense_gemm.py")
            gemm = mod.HopperWgmmaGemmKernel(cutlass.Float32, o["t"], o["c"])
            fn = cute.compile(gemm, a_t, b_t, c_t, s)
        else:
            mod = load("cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py")
            gemm = mod.HopperWgmmaGemmPersistentKernel(cutlass.Float32, o["t"], o["c"], o["sw"], not o.get("rn"))
            clusters = utils.HardwareInfo().get_max_active_clusters(o["c"][0] * o["c"][1])
            fn = cute.compile(gemm, a_t, b_t, c_t, clusters, s)
        times = time_it(lambda: fn(a_t, b_t, c_t, s), a_arg.warmup, a_arg.reps)
        err = ((c[:, :, 0].float() - ref).abs().max() / ref.abs().max()).item()
        report(f"cutedsl {family}.{variant}.{m}x{n}x{k}", mnk, times, f"rel_err {err:.1e}")
    bt = b2.t()
    c = torch.matmul(a2, bt)
    err = ((c.float() - ref).abs().max() / ref.abs().max()).item()
    report(f"torch.matmul {ty}->{ty} {m}x{n}x{k}", mnk, time_it(lambda: torch.matmul(a2, bt), a_arg.warmup,
           a_arg.reps), f"rel_err {err:.1e}")


def max_active_clusters(size):
    import cutlass.utils as utils

    torch.zeros(1, device="cuda")
    return utils.HardwareInfo().get_max_active_clusters(size)


def blackwell(gen, family, variant, mnk, a_arg, torch_only):
    """The Blackwell GEMMs, named as `gemm_speed` names them; K-major Float16 A and B, row-major C."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    m, n, k = mnk
    a, a_t = mkl(gen, 1, m, k, "f16")
    b, b_t = mkl(gen, 1, n, k, "f16")
    a2, b2 = a[:, :, 0], b[:, :, 0]
    ref = a2.float() @ b2.float().t()
    if not torch_only:
        s = stream()
        if family == "bwtut":
            mod = load(f"cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_{variant}.py")
            c = torch.zeros((m, n), dtype=torch.float16, device="cuda")
            if variant in ("0", "1"):
                ts = [from_dlpack(t, assumed_align=32).mark_layout_dynamic(leading_dim=1)
                      .mark_compact_shape_dynamic(mode=1, divisibility=d) for t, d in ((a2, k), (b2, k), (c, n))]
            else:
                ts = [from_dlpack(t).mark_layout_dynamic() for t in (a2, b2, c)]
            extra = {"3": [max_active_clusters(2)], "3_1": [max_active_clusters(2)],
                     "4": [max_active_clusters(8), max_active_clusters(2)]}.get(variant, [])
            # The cluster counts are compile-time values: the compiled kernel takes the tensors.
            fn = cute.compile(mod.host_function, *ts, *extra)
            run = lambda: fn(*ts)  # noqa: E731
            out = c
        elif family == "bwdense":
            mod = load("cute/blackwell/kernel/dense_gemm/dense_gemm.py")
            v, *opts = variant.split("+")  # `V[+tMxN]`: the MMA tile
            tile, cluster, two = {"1cta": ((128, 128), (1, 1), False), "2cta": ((256, 128), (2, 1), True),
                                  "mc": ((256, 128), (2, 2), True)}[v]
            for opt in opts:
                tile = tuple(int(x) for x in opt[1:].split("x"))
            c, c_t = mkl(gen, 1, m, n, "f16")
            gemm = mod.DenseGemmKernel(cutlass.Float32, two, tile, cluster, True)
            fn = cute.compile(gemm, a_t, b_t, c_t, s)
            run = lambda: fn(a_t, b_t, c_t, s)  # noqa: E731
            out = c[:, :, 0]
        elif family == "bwext":
            sys.path.insert(0, EXAMPLES)
            mod = load("cute_ext/blackwell/dense_gemm/dense_gemm_persistent.py")
            # `V[+sN][+tMxN]`: the mainloop stages and the MMA tile.
            v, *opts = variant.split("+")
            tile, two, cluster, fallback, swizzle, raster_m = {
                "1sm": ((128, 64), False, (1, 1), None, 1, True),
                "2sm": ((256, 64), True, (2, 1), None, 1, True),
                "mc": ((256, 64), True, (2, 2), None, 1, True),
                "fb": ((128, 64), False, (1, 2), (1, 1), 2, False)}[v]
            stages = 4
            for opt in opts:
                if opt[0] == "s":
                    stages = int(opt[1:])
                elif opt[0] == "t":
                    tile = tuple(int(x) for x in opt[1:].split("x"))
            d, d_t = mkl(gen, 1, m, n, "f32")
            gemm = mod.PersistentDenseGemmKernel(
                mn_tiler=tile, mma_dtype=(cutlass.Float16, cutlass.Float32), tmem_output_dtype=cutlass.Float32,
                max_active_clusters=max_active_clusters(cluster[0] * cluster[1]), use_2cta_instrs=two,
                cluster_shape_mn=cluster, fallback_cluster_shape_mn=fallback,
                max_active_fallback_clusters=max_active_clusters(fallback[0] * fallback[1]) if fallback else None,
                swizzle_size=swizzle, raster_along_m=raster_m, mainloop_stage=stages)
            fn = mod.cute_ext.compile(gemm, a_t, b_t, d_t)
            fn.engine.initialize()
            run = lambda: fn(a_t, b_t, d_t)  # noqa: E731
            out = d[:, :, 0]
        else:
            sys.exit(f"no family {family}")
        times = time_it(run, a_arg.warmup, a_arg.reps)
        report(f"cutedsl {family}.{variant}.{m}x{n}x{k}", mnk, times, f"rel_err {rel_err(out, ref.double()):.1e}")
    bt = b2.t()
    c = torch.matmul(a2, bt)
    report(f"torch.matmul f16->f16 {m}x{n}x{k}", mnk, time_it(lambda: torch.matmul(a2, bt), a_arg.warmup,
           a_arg.reps), f"rel_err {rel_err(c, ref.double()):.1e}")


def scaled_mm(a, b, out_dtype):
    """`a @ b.T` through cuBLAS for FP8 (`torch._scaled_mm`, scales 1) or Float16 (`torch.matmul`)."""
    if a.dtype in (torch.float16, torch.bfloat16):
        return torch.matmul(a, b.t()).to(out_dtype)
    one = torch.ones((), dtype=torch.float32, device="cuda")
    return torch._scaled_mm(a, b.t(), one, one, out_dtype=out_dtype)


def fp8(gen, family, variant, mnk, a_arg, torch_only):
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils

    m, n, k = mnk
    is_2x = family == "fp8x2"
    ty, o = options(variant, {"t": (128, 128), "c": (1, 2) if is_2x else (1, 1), "sw": 1})
    out_ty = ty if is_2x else "f16"
    ab_ty = "e4m3" if is_2x else ty
    a = uniform(gen, (1, m, k), ab_ty).cuda().permute(1, 2, 0)
    b = uniform(gen, (1, n, k), ab_ty).cuda().permute(1, 2, 0)
    a2, b2 = a[:, :, 0], b[:, :, 0]
    scale = 0.5 if o.get("scaled") else 1.0
    ref = (a2.double() @ b2.double().t()) * scale
    if not is_2x:
        ref = torch.nn.functional.gelu(ref)
    if not torch_only:
        c = torch.zeros((1, m, n), dtype=TORCH_TYPES[out_ty], device="cuda").permute(1, 2, 0)
        c_t = from_dlpack_dyn(c, out_ty)
        a_t, b_t = from_dlpack_dyn(a, ab_ty), from_dlpack_dyn(b, ab_ty)
        clusters = utils.HardwareInfo().get_max_active_clusters(o["c"][0] * o["c"][1])
        s = stream()
        if is_2x:
            mod = load("cute/hopper/kernel/dense_gemm/dense_gemm_fp8_2xacc.py")
            gemm = mod.HopperFP8WarpSpecialized2xAccGemmKernel(o["t"], o["c"], o["sw"], not o.get("rn"), o.get("i", 4))
            from cutlass.cute.runtime import from_dlpack

            one = torch.ones((1,), dtype=torch.float32, device="cuda")
            sa = sb = from_dlpack(one, assumed_align=16)
            fn = cute.compile(gemm, a_t, b_t, c_t, sa, sb, clusters, s)
            times = time_it(lambda: fn(a_t, b_t, c_t, sa, sb, s), a_arg.warmup, a_arg.reps)
        else:
            mod = load("cute/hopper/kernel/dense_gemm/dense_gemm_fp8_gelu_persistent.py")
            gemm = mod.HopperFP8GeluPersistentGemmKernel(cutlass.Float32, o["t"], o["c"], o["sw"], not o.get("rn"))
            op = mod.poly11_gelu if o.get("poly") else mod.erf_gelu
            fn = cute.compile(gemm, a_t, b_t, c_t, scale, scale != 1.0, clusters, s, op)
            times = time_it(lambda: fn(a_t, b_t, c_t, scale, s), a_arg.warmup, a_arg.reps)
        err = ((c[:, :, 0].double() - ref).abs().max() / ref.abs().max()).item()
        report(f"cutedsl {family}.{variant}.{m}x{n}x{k}", mnk, times, f"rel_err {err:.1e}")
    out = TORCH_TYPES[out_ty]
    if is_2x:
        name, fn_t = f"torch._scaled_mm e4m3->{out_ty}", lambda: scaled_mm(a2, b2, out)
    else:
        name = f"torch {'_scaled_mm' if ab_ty != 'f16' else 'matmul'} {ab_ty}->f16 + gelu"
        fn_t = lambda: torch.nn.functional.gelu(scaled_mm(a2, b2, out) * scale)
    try:
        c = fn_t()
        err = ((c.double() - ref).abs().max() / ref.abs().max()).item()
        report(f"{name} {m}x{n}x{k}", mnk, time_it(fn_t, a_arg.warmup, a_arg.reps), f"rel_err {err:.1e}")
    except RuntimeError as e:
        print(f"{name}: not available ({str(e).splitlines()[0]})")


def from_dlpack_dyn(t, ty):
    """A (rows, cols, L) tensor with `cols` contiguous as a CuTe tensor of type `ty` with a
    dynamic layout (FP8 through its bytes)."""
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    storage = t.view(torch.uint8) if ty in ("e4m3", "e5m2") else t
    x = from_dlpack(storage, assumed_align=16)
    x.element_type = {"f16": cutlass.Float16, "f32": cutlass.Float32, "e4m3": cutlass.Float8E4M3FN,
                      "e5m2": cutlass.Float8E5M2}[ty]
    return x.mark_layout_dynamic(leading_dim=1)


def grouped(gen, variant, dims, a_arg, torch_only):
    import cutlass
    import cutlass.cute as cute
    import cutlass.torch as cutlass_torch
    import cutlass.utils as utils

    groups, m, n, k = dims
    ty, o = options(variant, {"t": (128, 128), "c": (1, 1)})
    flops = 2 * groups * m * n * k
    a = uniform(gen, (groups, m, k), ty).cuda()
    b = uniform(gen, (groups, n, k), ty).cuda()

    def rep(name, times, note):
        median, low = times
        print(f"{name:<44} {median:>10.4f} {low:>10.4f} {flops / (median * 1e-3) / 1e12:>8.2f}  {note}", flush=True)

    ref = a.double() @ b.double().transpose(1, 2)
    if not torch_only:
        mod = load("cute/hopper/kernel/grouped_gemm/grouped_gemm.py")
        c = torch.zeros((groups, m, n), dtype=torch.float16, device="cuda")
        dt = {"f16": cutlass.Float16, "e4m3": cutlass.Float8E4M3FN}[ty]
        hw = utils.HardwareInfo()
        clusters = hw.get_max_active_clusters(o["c"][0] * o["c"][1])
        K = mod.HopperGroupedGemmPersistentKernel
        ab_size = 16 * 8 // dt.width
        c_size = 16 * 8 // cutlass.Float16.width
        initial = [
            mod.create_tensor_and_stride(1, ab_size, ab_size, False, dt)[2],
            mod.create_tensor_and_stride(1, ab_size, ab_size, False, dt)[2],
            mod.create_tensor_and_stride(1, c_size, c_size, False, cutlass.Float16)[2],
        ]
        tensormaps, _ = cutlass_torch.cute_tensor_like(
            torch.empty((hw.get_max_active_clusters(1), K.num_tensormaps, K.bytes_per_tensormap // 8),
                        dtype=torch.int64), cutlass.Int64, is_dynamic_layout=False)

        def table(values, t, ct):
            return cutlass_torch.cute_tensor_like(torch.tensor(values, dtype=t), ct, is_dynamic_layout=False,
                                                  assumed_align=16)[0]

        shapes = table([[m, n, k, 1]] * groups, torch.int32, cutlass.Int32)
        strides = table([[(k, 1), (k, 1), (n, 1)]] * groups, torch.int32, cutlass.Int32)
        ptrs = table([[a[g].data_ptr(), b[g].data_ptr(), c[g].data_ptr()] for g in range(groups)], torch.int64,
                     cutlass.Int64)
        total = groups * -(-m // (o["t"][0] * o["c"][0])) * -(-n // (o["t"][1] * o["c"][1]))
        mode = utils.TensorMapUpdateMode.GMEM if o.get("gmem") else utils.TensorMapUpdateMode.SMEM
        gemm = K(cutlass.Float32, o["t"], o["c"], swizzle_size=1, raster_along_m=True, tensormap_update_mode=mode)
        s = stream()
        fn = cute.compile(gemm, *initial, groups, shapes, strides, ptrs, total, tensormaps, clusters, s)
        times = time_it(lambda: fn(*initial, shapes, strides, ptrs, tensormaps, s), a_arg.warmup, a_arg.reps)
        err = ((c.double() - ref).abs().max() / ref.abs().max()).item()
        rep(f"cutedsl grouped.{variant}.{groups}x{m}x{n}x{k}", times, f"rel_err {err:.1e}")
    if ty == "f16":
        bt = b.transpose(1, 2)
        fn_t, name = (lambda: torch.bmm(a, bt)), "torch.bmm f16->f16"
    else:
        fn_t, name = (lambda: [scaled_mm(a[g], b[g], torch.float16) for g in range(groups)]), "torch._scaled_mm x G"
    try:
        fn_t()
        rep(f"{name} {groups}x{m}x{n}x{k}", time_it(fn_t, a_arg.warmup, a_arg.reps), "")
    except RuntimeError as e:
        print(f"{name}: not available ({str(e).splitlines()[0]})")


def fmha(gen, variant, dims, a_arg, torch_only):
    import math

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    bsz, h, s_len, d = dims
    ty, o = options(variant, {"n": 128})
    causal = bool(o.get("causal"))
    full = 4 * bsz * h * s_len * s_len * d
    flops = full / 2 if causal else full
    # (B, S, H, D) buffers.
    q, k, v = (uniform(gen, (bsz, s_len, h, d), ty).cuda() for _ in range(3))
    sdpa = torch.nn.functional.scaled_dot_product_attention
    qt, kt, vt = (x.transpose(1, 2) for x in (q, k, v))
    ref = sdpa(qt, kt, vt, is_causal=causal).transpose(1, 2).float()

    def rep(name, times, note):
        median, low = times
        print(f"{name:<44} {median:>10.4f} {low:>10.4f} {flops / (median * 1e-3) / 1e12:>8.2f}  {note}", flush=True)

    if not torch_only:
        mod = load("cute/hopper/kernel/attention/fmha.py")
        from helpers import fmha_helpers

        out = torch.zeros_like(q)
        lse = torch.zeros((bsz, s_len, h, 1, 1), dtype=torch.float32, device="cuda")

        def view(t):
            # (B, S, H_k, H_r, D) -> (S, D, H_r, H_k, B), as fmha.py's create_and_permute_tensor.
            t5 = t.reshape(t.shape[0], t.shape[1], t.shape[2], 1, t.shape[3]).permute(1, 4, 3, 2, 0)
            return from_dlpack(t5, assumed_align=16).mark_layout_dynamic(leading_dim=1)

        tensors = [view(x) for x in (q, k, v, out)] + [view(lse.reshape(bsz, s_len, h, 1))]
        kernel = mod.HopperFusedMultiHeadAttentionForward(
            cutlass.Float32, cutlass.Float32, (64, o["n"], d), not o.get("static"), fmha_helpers.MaskEnum.WINDOW_MASK
        )
        scale = 1.0 / math.sqrt(d)
        scales = (scale * 1.4426950408889634074, scale, 1.0)
        window = (None, cutlass.Int32(0) if causal else None)
        s = stream()
        fn = cute.compile(kernel, *tensors, *scales, *window, s)
        times = time_it(lambda: fn(*tensors, *scales, *window, s), a_arg.warmup, a_arg.reps)
        rep(f"cutedsl fmha.{variant}.{bsz}x{h}x{s_len}x{d}", times,
            f"max |O - SDPA| {(out.float() - ref).abs().max().item():.1e}")
    rep(f"torch SDPA {ty}{' causal' if causal else ''} {bsz}x{h}x{s_len}x{d}",
        time_it(lambda: sdpa(qt, kt, vt, is_causal=causal), a_arg.warmup, a_arg.reps), "")


def main():
    global EXAMPLES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", required=True)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--torch-only", action="store_true", help="time only torch.matmul")
    ap.add_argument("cases", nargs="+")
    a = ap.parse_args()
    EXAMPLES = os.path.abspath(a.examples)
    # fmha.py imports `helpers.fmha_helpers` from the examples' root.
    sys.path.insert(0, EXAMPLES)
    sys.modules.setdefault("pytest", _Stub("pytest"))
    print(f"# {torch.cuda.get_device_name()}, torch {torch.__version__}, {a.warmup} warmup, {a.reps} timed")
    print(f"# {'case':<42} {'median_ms':>10} {'min_ms':>10} {'TFLOP/s':>8}")
    for case in a.cases:
        family, variant, dims = case.split(".")
        mnk = tuple(int(x) for x in dims.split("x"))
        gen = torch.Generator().manual_seed(20261129)
        if family == "tensorop":
            tensorop(gen, variant, mnk, a, a.torch_only)
        elif family == "sgemm":
            sgemm(gen, variant, mnk, a, a.torch_only)
        elif family in ("hopper", "hpersist"):
            hopper(gen, family, variant, mnk, a, a.torch_only)
        elif family in ("fp8x2", "fp8gelu"):
            fp8(gen, family, variant, mnk, a, a.torch_only)
        elif family == "grouped":
            grouped(gen, variant, mnk, a, a.torch_only)
        elif family == "fmha":
            fmha(gen, variant, mnk, a, a.torch_only)
        elif family in ("bwtut", "bwdense", "bwext"):
            blackwell(gen, family, variant, mnk, a, a.torch_only)
        else:
            sys.exit(f"no family {family}")


if __name__ == "__main__":
    main()
