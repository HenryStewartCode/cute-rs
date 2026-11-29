#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record what NVIDIA's CuTe DSL example kernels compute, for `cutedsl-check outputs`.

    python gen_outputs.py --examples CUTEDSL_EXAMPLES OUT_DIR [CASE...]

CUTEDSL_EXAMPLES is `examples/python/CuTeDSL` of a CUTLASS checkout (v4.8.1 was
used). For each case below, this script draws seeded inputs, runs the example's
own kernel on them on the GPU present (through the example's `@cute.jit` host
function or kernel class, called here instead of its `main`, which draws its
own inputs), and writes OUT_DIR/CASE/:

    case.txt        the example, its parameters, and each tensor's name, type and shape
    NAME.bin        each input, raw little-endian, row-major in the shape given
    NAME.dsl.bin    each output, the same way

`cutedsl-check outputs OUT_DIR` runs the cute-rs port of each case on the same
inputs and compares. The example files are only read; they are loaded as
modules with their directory on `sys.path`. Examples that compile with
`--enable-tvm-ffi` are compiled here without it (TVM FFI changes how the host
passes arguments, not the kernel), and get DLPack tensors.

The cases are those an sm_89 GPU runs: the examples that need no Hopper or
Blackwell instruction. Of the ported examples that might, warp_named_barrier.py,
pipeline_software_fill.py and cp_async_mbarrier_arrive_cta.py do not compile for
sm_89 (their mbarrier waits need sm_90), redux_sync.py's kernels 2 to 4 are
sm_100 only, and fp4_x2_tensor.py and cooperative_launch.py write no tensor. A
case that fails is reported and the others still run.
"""

import argparse
import functools
import importlib.util
import operator
import os
import sys
import traceback
import types

import numpy as np
import torch

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

EXAMPLES = None  # set by main()

# Type names in case.txt: the storage of each element.
TORCH_TYPES = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "i32": torch.int32,
    "i16": torch.int16,
    "u8": torch.uint8,
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}
CUTLASS_TYPES = {
    "f32": cutlass.Float32,
    "f16": cutlass.Float16,
    "bf16": cutlass.BFloat16,
    "i32": cutlass.Int32,
    "e4m3": cutlass.Float8E4M3FN,
    "e5m2": cutlass.Float8E5M2,
}


def load(path):
    """The example file `path` (relative to the examples tree) as a module."""
    full = os.path.join(EXAMPLES, path)
    folder = os.path.dirname(full)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    name = "outcheck_" + path.replace("/", "_").replace(".py", "")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, full)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Stub(types.ModuleType):
    """A stand-in for a test-only import (`pytest`): any attribute is a no-op decorator factory."""

    def __getattr__(self, name):
        return _Stub(name)

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return self


def without_tvm_ffi(mod):
    """Make `mod`'s `cute.compile` drop `--enable-tvm-ffi` from its options."""

    def compile_(*args, options=None, **kwargs):
        if options:
            options = " ".join(o for o in options.split() if o != "--enable-tvm-ffi")
        return cute.compile(*args, **({"options": options} if options else {}), **kwargs)

    proxy = types.ModuleType("cute_proxy")
    proxy.__dict__.update({k: getattr(cute, k) for k in dir(cute) if not k.startswith("__")})
    proxy.compile = compile_
    mod.cute = proxy
    return mod


def smem_of_this_gpu(mod):
    """The cute_ext examples launch with sm_80's shared-memory capacity as dynamic shared memory,
    more than an sm_89 block may have (CUDA rejects the launch). Make `mod`'s
    `get_smem_capacity_in_bytes` answer for sm_89 instead; the kernels do not use that memory."""
    import cutlass.utils

    def capacity(arch="sm_89", *args, **kwargs):
        return cutlass.utils.get_smem_capacity_in_bytes("sm_89")

    utils = types.ModuleType("utils_proxy")
    utils.__dict__.update({k: getattr(cutlass.utils, k) for k in dir(cutlass.utils) if not k.startswith("__")})
    utils.get_smem_capacity_in_bytes = capacity
    memory = types.SimpleNamespace(get_smem_capacity_in_bytes=capacity)
    pkg = types.ModuleType("cutlass_proxy")
    pkg.__dict__.update({k: getattr(cutlass, k) for k in dir(cutlass) if not k.startswith("__")})
    pkg.memory = memory
    pkg.utils = utils
    if hasattr(mod, "utils"):
        mod.utils = utils
    if hasattr(mod, "cutlass"):
        mod.cutlass = pkg
    return mod


def stream():
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def normal(gen, shape, ty):
    """Standard normal values in `ty` (rounded from f32)."""
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(TORCH_TYPES[ty])


def uniform(gen, shape, ty, lo=-1.0, hi=1.0):
    return (torch.rand(shape, generator=gen, dtype=torch.float32) * (hi - lo) + lo).to(TORCH_TYPES[ty])


def integers(gen, shape, lo, hi, ty="i32"):
    return torch.randint(lo, hi, shape, generator=gen, dtype=torch.int64).to(TORCH_TYPES[ty])


class Case:
    """One case's tensors and parameters, written to OUT_DIR/NAME/."""

    def __init__(self, example, **params):
        self.example = example
        self.params = params
        self.tensors = []  # (role, name, type, tensor)

    def input(self, name, ty, t):
        self.tensors.append(("input", name, ty, t))
        return t

    def output(self, name, ty, t):
        self.tensors.append(("output", name, ty, t))
        return t

    def write(self, folder):
        os.makedirs(folder, exist_ok=True)
        lines = [f"example {self.example}"]
        lines += [f"param {k} {v}" for k, v in self.params.items()]
        for role, name, ty, t in self.tensors:
            t = t.detach().contiguous().cpu()
            shape = ",".join(str(d) for d in t.shape) or "1"
            lines.append(f"{role} {name} {ty} {shape}")
            raw = t.reshape(-1).view(torch.uint8).numpy().tobytes()
            with open(os.path.join(folder, name + (".dsl.bin" if role == "output" else ".bin")), "wb") as f:
                f.write(raw)
        with open(os.path.join(folder, "case.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


def sentinel(shape, ty):
    """An output buffer filled with all-ones bytes (NaN for the float types, -1 for Int32), so
    that an element the kernel does not write shows."""
    t = torch.empty(shape, dtype=TORCH_TYPES[ty], device="cuda")
    t.view(torch.uint8).fill_(0xFF)
    return t


# ---------------------------------------------------------------------------
# The cases
# ---------------------------------------------------------------------------


def elementwise_add(gen, m, n):
    mod = load("cute/ampere/kernel/elementwise/elementwise_add.py")
    c = Case("elementwise_add", m=m, n=n)
    a = c.input("a", "f32", normal(gen, (m, n), "f32")).cuda()
    b = c.input("b", "f32", normal(gen, (m, n), "f32")).cuda()
    out = sentinel((m, n), "f32")
    ts = [from_dlpack(t).mark_layout_dynamic() for t in (a, b, out)]
    cute.compile(mod.elementwise_add, *ts)(*ts)
    torch.cuda.synchronize()
    c.output("c", "f32", out)
    return c


def elementwise_add_autotune(gen, m, n, copy_bits):
    """The tutorial's kernel class (`ElementwiseAddWrapper`) at one of the `copy_bits` it tunes over."""
    mod = load("cute/ampere/tutorial/elementwise_add_autotune.py")
    c = Case("elementwise_add_autotune", m=m, n=n, copy_bits=copy_bits)
    a = c.input("a", "f32", normal(gen, (m, n), "f32")).cuda()
    b = c.input("b", "f32", normal(gen, (m, n), "f32")).cuda()
    out = sentinel((m, n), "f32")
    mod.ElementwiseAddWrapper(copy_bits)(from_dlpack(a), from_dlpack(b), from_dlpack(out), m, n)
    torch.cuda.synchronize()
    c.output("c", "f32", out)
    return c


def elementwise_apply(gen, op, ty, m=256, n=512):
    mod = load("cute/ampere/kernel/elementwise/elementwise_apply.py")
    c = Case("elementwise_apply", op=op, dtype=ty, m=m, n=n)
    if op == "leaky_relu":
        fn, k = functools.partial(mod.leaky_relu, alpha=0.01), 1
    else:
        fn, k = getattr(operator, op), 2
    ins = []
    for i in range(k):
        x = normal(gen, (m, n), ty)
        if i == 1 and op in ("truediv", "floordiv"):
            x = torch.where(x == 0, torch.tensor(1.2, dtype=x.dtype), x)
        ins.append(c.input(f"in{i}", ty, x).cuda())
    out = sentinel((m, n), ty)
    ins_ = [from_dlpack(t, assumed_align=16) for t in ins]
    out_ = from_dlpack(out, assumed_align=16).mark_layout_dynamic()
    s = stream()
    cute.compile(mod.elementwise_apply, fn, ins_, out_, s)(ins_, out_, s)
    torch.cuda.synchronize()
    c.output("c", ty, out)
    return c


def tensorop_gemm(gen, m, n, k, ab):
    """C = A B^T with A (M, K) and B (N, K) K-major and Float32 C (M, N) row-major, L = 1."""
    mod = load("cute/ampere/kernel/dense_gemm/tensorop_gemm.py")
    c = Case("tensorop_gemm", m=m, n=n, k=k, ab=ab)
    ab_t = CUTLASS_TYPES[ab]
    fp8 = ab in ("e4m3", "e5m2")
    # Values exact in the input type, so that the f32 source and the stored values agree.
    a = c.input("a", ab, normal(gen, (m, k), ab))
    b = c.input("b", ab, normal(gen, (n, k), ab))
    # The layouts of the example's prepare_tensors with a_major = b_major = "k", c_major = "n".
    a_dev = a.reshape(1, m, k).cuda()
    b_dev = b.reshape(1, n, k).cuda().permute(0, 2, 1)
    c_dev = sentinel((1, m, n), "f32")
    if fp8:
        a_st, b_st = a_dev.view(torch.uint8), b_dev.view(torch.uint8)
        a32, b32 = a_dev.to(torch.float32), b_dev.to(torch.float32)
    else:
        a_st, b_st, a32, b32 = a_dev, b_dev, None, None
    a_, b_, c_ = mod.mark_dynamic_layout(a_st, b_st, c_dev, 2, 1, 2, ab_t, cutlass.Float32, a32, b32, None)
    fn = mod.compile_bmm((m, n, k, 1), a_, b_, c_, ab_t, cutlass.Float32, cutlass.Float32, (2, 2, 1))
    fn(a_, b_, c_, stream())
    torch.cuda.synchronize()
    stored = a_st.view(TORCH_TYPES[ab]).reshape(m, k).cpu()
    assert torch.equal(stored.view(torch.uint8), a.view(torch.uint8)), "A changed when made a CuTe tensor"
    c.output("c", "f32", c_dev.reshape(m, n))
    return c


def ampere_sgemm(gen, m, n, k, majors):
    """sgemm.py's host flow: A and C marked as its `run` marks them (A static, B and C dynamic)."""
    mod = load("cute/ampere/kernel/dense_gemm/sgemm.py")
    a_major, b_major, c_major = majors
    c = Case("ampere_sgemm", m=m, n=n, k=k, majors=majors)
    a = c.input("a", "f32", uniform(gen, (m, k), "f32"))
    b = c.input("b", "f32", uniform(gen, (n, k), "f32"))

    def place(t, mode0_major):
        return t.t().contiguous().t().cuda() if mode0_major else t.contiguous().cuda()

    a_dev = place(a, a_major == "m")
    b_dev = place(b, b_major == "n")
    c_dev = place(torch.full((m, n), float("nan")), c_major == "m")
    a_t = from_dlpack(a_dev, assumed_align=16)
    b_t = (from_dlpack(b_dev, assumed_align=16).mark_layout_dynamic(leading_dim=(1 if b_major == "k" else 0))
           .mark_compact_shape_dynamic(mode=(1 if b_major == "k" else 0),
                                       divisibility=b_dev.shape[1] if b_major == "k" else b_dev.shape[0]))
    c_t = (from_dlpack(c_dev, assumed_align=16).mark_layout_dynamic(leading_dim=(1 if c_major == "n" else 0))
           .mark_compact_shape_dynamic(mode=(1 if c_major == "n" else 0),
                                       divisibility=c_dev.shape[1] if c_major == "n" else c_dev.shape[0]))
    cute.compile(mod.SGemm(), a_t, b_t, c_t, stream=stream())(a_t, b_t, c_t)
    torch.cuda.synchronize()
    c.output("c", "f32", c_dev)
    return c


def cta_norm(gen, norm, ty, n, threads, m=8):
    mod = load("cute/hopper/kernel/cta_norm/cta_norm.py")
    c = Case("cta_norm", norm=norm, dtype=ty, m=m, n=n, threads=threads)
    x = c.input("x", ty, normal(gen, (m, n), ty)).cuda()
    w = c.input("w", ty, normal(gen, (n,), ty)).cuda()
    b = c.input("b", ty, normal(gen, (n,), ty)).cuda() if norm == "layer" else None
    y = sentinel((m, n), ty)
    t = lambda v: None if v is None else from_dlpack(v, assumed_align=16)
    args = (t(y), t(x), t(w), t(b))
    fn = cute.compile(mod.CtaNorm(n, norm, threads), *args)
    fn(*args, 1e-6)
    torch.cuda.synchronize()
    c.output("y", ty, y)
    return c


def rmsnorm(gen, ty, m, n):
    # rmsnorm.py imports its helper as `blackwell.kernel.reduce.reduce`, from the `cute` folder.
    sys.path.insert(0, os.path.join(EXAMPLES, "cute"))
    mod = load("cute/blackwell/kernel/rmsnorm/rmsnorm.py")
    c = Case("rmsnorm_cluster", dtype=ty, m=m, n=n)
    dt = CUTLASS_TYPES[ty]
    x = c.input("x", ty, normal(gen, (m, n), ty)).cuda()
    w = c.input("w", ty, normal(gen, (n,), ty)).cuda()
    o = sentinel((m, n), ty)
    s = stream()
    fn = mod.get_compiled_kernel(dt, n, True, s)
    ptr = lambda t: mod.make_ptr(dt, t.data_ptr())
    fn(ptr(x), ptr(w), ptr(o), cutlass.Int32(m), cutlass.Float32(1e-6), s)
    torch.cuda.synchronize()
    c.output("o", ty, o)
    return c


def block_reduce(gen, ty, op, data, row_tiles=4, items=4):
    """`data` "example" is block_smem_reduce.py's own (sums exact in every type), "random" normal values."""
    mod = without_tvm_ffi(load("experimental/primitives/reduction/block_smem_reduce.py"))
    c = Case("block_reduce", dtype=ty, op=op, data=data, row_tiles=row_tiles, items=items)
    rows, width = row_tiles * mod._ROWS_PER_CTA, mod._THREADS * items
    if data == "example":
        src = torch.arange(rows * width, dtype=torch.float32).reshape(rows, width)
        src = (src % 37.0) - 18.0
        if ty != "i32":
            src = src * 0.5
        src = src.to(TORCH_TYPES[ty])
    elif ty == "i32":
        src = integers(gen, (rows, width), -(1 << 20), 1 << 20)
    else:
        src = normal(gen, (rows, width), ty)
    src = c.input("src", ty, src).cuda()
    out = sentinel((rows,), ty)
    fn = mod.compile.__wrapped__(items, op, ty)
    fn(from_dlpack(src, assumed_align=16).mark_layout_dynamic(), from_dlpack(out, assumed_align=16).mark_layout_dynamic(),
       stream())
    torch.cuda.synchronize()
    c.output("out", ty, out)
    return c


def redux_sync(gen):
    mod = without_tvm_ffi(load("experimental/primitives/redux_sync.py"))
    c = Case("redux_sync")
    vals = c.input("vals", "i32", integers(gen, (32,), -(1 << 30), 1 << 30)).cuda()
    out = sentinel((8,), "i32")
    fn = mod.compile_integer_reductions.__wrapped__()
    fn(from_dlpack(vals, assumed_align=4), from_dlpack(out, assumed_align=4), stream())
    torch.cuda.synchronize()
    c.output("results", "i32", out)
    return c


def red(gen, ty, n, threads, data):
    mod = without_tvm_ffi(load("experimental/primitives/red.py"))
    c = Case("red", dtype=ty, n=n, threads=threads, data=data)
    if data == "example":
        src = ((torch.arange(n, dtype=torch.int32) % 23) - 11).to(TORCH_TYPES[ty])
    else:
        src = integers(gen, (n,), -(1 << 20), 1 << 20, ty)
    src = c.input("src", ty, src).cuda()
    out = torch.tensor([0, -(1 << 31)] if ty == "i32" else [0.0], dtype=TORCH_TYPES[ty], device="cuda")
    fn = mod.compile.__wrapped__(threads, CUTLASS_TYPES[ty])
    fn(from_dlpack(src, assumed_align=16).mark_layout_dynamic(), from_dlpack(out, assumed_align=8), stream())
    torch.cuda.synchronize()
    c.output("out", ty, out)
    return c


def cute_ext_memcpy(gen, m, n, l):
    """D = A + 5 over an (M, N, L) Float16 tensor with M contiguous, saved in memory order (L, N, M)."""
    mod = smem_of_this_gpu(load("cute_ext/ampere/memcpy_simt_universal_copy.py"))
    c = Case("cute_ext_memcpy", m=m, n=n, l=l)
    src = c.input("a", "f16", normal(gen, (l, n, m), "f16")).cuda().permute(2, 1, 0)
    dst = sentinel((l, n, m), "f16").permute(2, 1, 0)

    def mark(t):
        return (from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=0)
                .mark_compact_shape_dynamic(mode=0, stride_order=t.dim_order(), divisibility=8))

    mod.memcpy_simt_universal_copy(mark(src), mark(dst), cute.Float16(5.0), no_cache=True)
    torch.cuda.synchronize()
    c.output("d", "f16", dst.permute(2, 1, 0))
    return c


def cute_ext_sgemm(gen, m, n, k, l):
    """D = A B^T per batch: A (M, K, L) and B (N, K, L) K-major Float16, D (M, N, L) N-major
    Float32, each saved in memory order (L, rows, cols)."""
    mod = smem_of_this_gpu(load("cute_ext/ampere/sgemm.py"))
    c = Case("cute_ext_sgemm", m=m, n=n, k=k, l=l)
    a = c.input("a", "f16", normal(gen, (l, m, k), "f16")).cuda().permute(1, 2, 0)
    b = c.input("b", "f16", normal(gen, (l, n, k), "f16")).cuda().permute(1, 2, 0)
    d = sentinel((l, m, n), "f32").permute(1, 2, 0)
    ts = [from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=1) for t in (a, b, d)]
    mod.cute_ext.compile(mod.sgemm, *ts)(*ts)
    torch.cuda.synchronize()
    c.output("d", "f32", d.permute(2, 0, 1))
    return c


def call_bypass_dlpack(gen, m, n, k, l):
    """The tutorial's TensorOpGemm on raw pointers: A (M, K, L) and B (N, K, L) M- and N-major
    (saved in memory order (L, K, M) and (L, K, N)), Float16 C (M, N, L) N-major (saved (L, M, N))."""
    sys.path.insert(0, EXAMPLES)  # the tutorial imports `cute.ampere.kernel.dense_gemm.tensorop_gemm`
    mod = load("dsl_tutorials/call_bypass_dlpack.py")
    c = Case("call_bypass_dlpack", m=m, n=n, k=k, l=l)
    a = c.input("a", "f16", normal(gen, (l, k, m), "f16")).cuda()
    b = c.input("b", "f16", normal(gen, (l, k, n), "f16")).cuda()
    out = sentinel((l, m, n), "f16")
    ptr = lambda t: mod.make_ptr(cutlass.Float16, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=32)
    mod.tensor_op_gemm_wrapper(ptr(a), ptr(b), ptr(out), m, n, k, l, stream())
    torch.cuda.synchronize()
    c.output("c", "f16", out)
    return c


def ts_copy_grid_stride(gen, n, blocks, warps):
    """The task-scheduling tutorial's grid-stride Int16 copy (`gmem_copy_kernel_host`)."""
    mod = load("experimental/task_scheduling/blackwell/tutorial/01_copy_basics_ts/01_copy_grid_stride.py")
    c = Case("ts_copy_grid_stride", n=n, blocks=blocks, warps=warps)
    src = c.input("src", "i16", integers(gen, (n,), -32768, 32768, "i16")).cuda()
    dst = sentinel((n,), "i16")
    s_t, d_t = from_dlpack(src), from_dlpack(dst)
    fn = cute.compile[cute.FrontendNext](mod.gmem_copy_kernel_host, n, s_t, d_t, blocks, warps, False)
    fn(n, s_t, d_t, blocks)
    torch.cuda.synchronize()
    c.output("dst", "i16", dst)
    return c


CASES = {}
for m, n in [(1024, 1024), (300, 512), (17, 130)]:
    CASES[f"elementwise_add.{m}x{n}"] = functools.partial(elementwise_add, m=m, n=n)
for bits in [64, 128]:
    for m, n in [(1024, 512), (3, 12)]:
        CASES[f"elementwise_add_autotune.{bits}.{m}x{n}"] = functools.partial(
            elementwise_add_autotune, m=m, n=n, copy_bits=bits)
for op in ["add", "sub", "mul", "truediv", "floordiv", "leaky_relu"]:
    CASES[f"elementwise_apply.{op}.f32"] = functools.partial(elementwise_apply, op=op, ty="f32")
for op in ["add", "mul"]:
    for ty in ["f16", "bf16"]:
        CASES[f"elementwise_apply.{op}.{ty}"] = functools.partial(elementwise_apply, op=op, ty=ty)
for ab in ["f16", "bf16", "e4m3", "e5m2"]:
    for m, n, k in [(256, 256, 256), (384, 128, 512)]:
        CASES[f"tensorop_gemm.{ab}.{m}x{n}x{k}"] = functools.partial(tensorop_gemm, m=m, n=n, k=k, ab=ab)
for majors in ["mnn", "kkn", "knm"]:
    for m, n, k in [(256, 256, 64), (144, 112, 37), (520, 392, 301)]:
        CASES[f"ampere_sgemm.{majors}.{m}x{n}x{k}"] = functools.partial(ampere_sgemm, m=m, n=n, k=k, majors=majors)
for norm in ["layer", "rms"]:
    for ty in ["f16", "bf16", "f32"]:
        for n, threads in [(1024, 128), (1528, 64)]:
            CASES[f"cta_norm.{norm}.{ty}.{n}"] = functools.partial(cta_norm, norm=norm, ty=ty, n=n, threads=threads)
for ty in ["f16", "bf16", "f32"]:
    for m, n in [(64, 4096), (7, 1000)]:
        CASES[f"rmsnorm_cluster.{ty}.{m}x{n}"] = functools.partial(rmsnorm, ty=ty, m=m, n=n)
for ty in ["i32", "f32", "f16", "bf16"]:
    for op in ["add", "max", "min"]:
        if ty == "bf16" and op == "add":
            continue  # the BFloat16 sum's red needs sm_90
        for data in ["example", "random"]:
            CASES[f"block_reduce.{ty}.{op}.{data}"] = functools.partial(block_reduce, ty=ty, op=op, data=data)
CASES["redux_sync.integer"] = redux_sync
for ty in ["i32", "f32"]:
    for n, threads in [(4096, 128), (1000, 256)]:
        for data in ["example", "random"]:
            CASES[f"red.{ty}.{n}.{data}"] = functools.partial(red, ty=ty, n=n, threads=threads, data=data)
for mnl in [(136, 7, 9), (256, 128, 2), (1000, 65, 3)]:
    CASES["cute_ext_memcpy.{}x{}x{}".format(*mnl)] = functools.partial(cute_ext_memcpy, m=mnl[0], n=mnl[1], l=mnl[2])
for mnkl in [(64, 32, 32, 2), (128, 64, 200, 3)]:
    CASES["cute_ext_sgemm.{}x{}x{}x{}".format(*mnkl)] = functools.partial(cute_ext_sgemm, m=mnkl[0], n=mnkl[1],
                                                                       k=mnkl[2], l=mnkl[3])
for mnkl in [(256, 128, 64, 2), (512, 256, 128, 4)]:
    CASES["call_bypass_dlpack.{}x{}x{}x{}".format(*mnkl)] = functools.partial(call_bypass_dlpack, m=mnkl[0],
                                                                           n=mnkl[1], k=mnkl[2], l=mnkl[3])
for n, blocks, warps in [(1000, 3, 8), (100000, 16, 4)]:
    CASES[f"ts_copy_grid_stride.{n}"] = functools.partial(ts_copy_grid_stride, n=n, blocks=blocks, warps=warps)


def main():
    global EXAMPLES
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", required=True, help="examples/python/CuTeDSL of a CUTLASS checkout")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("out")
    ap.add_argument("cases", nargs="*", help="case names, or prefixes of them")
    a = ap.parse_args()
    EXAMPLES = os.path.abspath(a.examples)
    sys.modules.setdefault("pytest", _Stub("pytest"))
    names = [n for n in CASES if not a.cases or any(n == c or n.startswith(c + ".") for c in a.cases)]
    if not names:
        sys.exit("no case matches")
    failed = 0
    for i, name in enumerate(names):
        # Each case's inputs depend only on the seed and the case's name.
        gen = torch.Generator().manual_seed(a.seed + sum(ord(ch) * (j + 1) for j, ch in enumerate(name)))
        try:
            case = CASES[name](gen)
            case.write(os.path.join(a.out, name))
            print(f"{name:<45} recorded", flush=True)
        except Exception as e:
            failed += 1
            print(f"{name:<45} FAILED: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", flush=True)
            traceback.print_exc(file=sys.stderr)
    print(f"{len(names) - failed} of {len(names)} cases recorded")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
