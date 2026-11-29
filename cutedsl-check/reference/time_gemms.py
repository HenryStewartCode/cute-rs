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
`CUTE_DSL_KEEP_PTX`, `CUTE_DSL_KEEP_CUBIN` and `CUTE_DSL_DUMP_DIR` in the environment keep
NVIDIA's PTX and cubin. The example files are only read.
"""

import argparse
import importlib.util
import os
import sys
import types

import torch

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
        else:
            sys.exit(f"no family {family}")


if __name__ == "__main__":
    main()
