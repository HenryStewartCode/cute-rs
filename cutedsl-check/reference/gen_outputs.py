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

The cases are those an sm_89 GPU runs (the examples that need no Hopper or
Blackwell instruction) and, on an sm_90 GPU, those that need Hopper: the Hopper
GEMMs (dense, persistent, FP8 with two accumulators, FP8 with a GELU epilogue,
grouped) and attention, the TMA tutorials, the task-scheduling TMA copies, the
mbarrier primitives (whose waits need sm_90), RMSNorm split across clusters, and
BFloat16 sums (`red` of BFloat16 needs sm_90). On an sm_100 GPU, the Blackwell
GEMMs: the tutorial GEMMs fp16_gemm_0 to fp16_gemm_4 and nvfp4_gemm_0,
dense_gemm.py and cute_ext's dense_gemm_persistent.py, nvfp4_gemm_0.py with UE8M0 scale factors, the
mixed-input GEMM and the three EFC GEMMs (custom, activation and synthetic epilogues). A GPU older than a case
needs skips it, and one other than sm_90 skips the Hopper GEMMs and attention
(WGMMA is sm_90 only). redux_sync.py's kernels 2 to 4 are sm_100 only, and
fp4_x2_tensor.py and cooperative_launch.py write no tensor. A case that fails is
reported and the others still run.

`--compile-only ARCH` (for the sm_100 cases written in the style of `compile_` and `launch_`
below: the mixed-input GEMM, NVFP4 and the EFC GEMMs) runs each case as far as the compile,
for ARCH (`sm_100a`), on whatever GPU is present, and stops before the launch: tensors are
made, the kernel is traced and compiled, and nothing is recorded. It shows that the recorder
gets through NVIDIA's DSL for that architecture without the GPU that can run it.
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

# CuTe DSL's file cache can hand back another case's compiled function, so it is off.
os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"

import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

EXAMPLES = None  # set by main()
COMPILE_ONLY = None  # the architecture of `--compile-only`, or None

# Type names in case.txt: the storage of each element.
TORCH_TYPES = {
    "f32": torch.float32,
    "f16": torch.float16,
    "bf16": torch.bfloat16,
    "i32": torch.int32,
    "i16": torch.int16,
    "i8": torch.int8,
    "u8": torch.uint8,
    "e4m3": torch.float8_e4m3fn,
    "e5m2": torch.float8_e5m2,
}
CUTLASS_TYPES = {
    "f32": cutlass.Float32,
    "f16": cutlass.Float16,
    "bf16": cutlass.BFloat16,
    "i32": cutlass.Int32,
    "i8": cutlass.Int8,
    "u8": cutlass.Uint8,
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


def ts_copy_persistent_skip_tile(gen, rows, cols, overlaunch):
    """The task-scheduling tutorial's persistent Float16 copy that skips over-launched tiles
    (`tma_copy_persistent_skip_kernel_host`, 128-column tiles, one CTA per scheduled tile)."""
    mod = load("experimental/task_scheduling/blackwell/tutorial/03_persistent_scheduling_dynamic_domain_ts/"
               "01_copy_persistent_skip_tile.py")
    c = Case("ts_copy_persistent_skip_tile", rows=rows, cols=cols, overlaunch=overlaunch)
    a = c.input("a", "f16", normal(gen, (rows, cols), "f16")).cuda()
    b = sentinel((rows, cols), "f16")
    a_, b_ = from_dlpack(a), from_dlpack(b)
    fn = cute.compile[cute.FrontendNext](mod.tma_copy_persistent_skip_kernel_host, (rows, cols), a_, b_,
                                         cols // 128, overlaunch)
    fn((rows, cols), a_, b_)
    torch.cuda.synchronize()
    c.output("b", "f16", b)
    return c


# ---------------------------------------------------------------------------
# The cases that need sm_90
# ---------------------------------------------------------------------------


def hopper_gemm(gen, m, n, k, l, ab, acc, c_ty, majors, tile, cluster, persistent=None):
    """dense_gemm.py's HopperWgmmaGemmKernel, or with `persistent` = (swizzle_size,
    raster_along_m, max_active_clusters) dense_gemm_persistent.py's
    HopperWgmmaGemmPersistentKernel. Each tensor is saved in memory order, as the example's
    create_and_permute_tensor lays it out: A (L, K, M) if M-major else (L, M, K), B (L, K, N) or
    (L, N, K), C (L, N, M) or (L, M, N). max_active_clusters 0 is the device's
    (`HardwareInfo().get_max_active_clusters`)."""
    a_ty, b_ty = ab
    a_major, b_major, c_major = majors
    params = dict(m=m, n=n, k=k, l=l, a=a_ty, b=b_ty, acc=acc, c=c_ty, majors=majors,
                  tile=f"{tile[0]}x{tile[1]}", cluster=f"{cluster[0]}x{cluster[1]}")
    if persistent:
        swizzle, raster_m, clusters = persistent
        if clusters == 0:
            clusters = cutlass.utils.HardwareInfo().get_max_active_clusters(cluster[0] * cluster[1])
        params.update(swizzle=swizzle, raster_m=str(raster_m).lower(), clusters=clusters)
        mod = load("cute/hopper/kernel/dense_gemm/dense_gemm_persistent.py")
        c = Case("hopper_persistent_gemm", **params)
    else:
        mod = load("cute/hopper/kernel/dense_gemm/dense_gemm.py")
        c = Case("hopper_gemm", **params)

    def operand(name, ty, mode0, mode1, mode0_major, values=True):
        shape = (l, mode1, mode0) if mode0_major else (l, mode0, mode1)
        if not values:
            dev = sentinel(shape, ty)
        elif ty == "i8":
            dev = c.input(name, ty, integers(gen, shape, -8, 8, "i8")).cuda()
        elif ty == "u8":
            dev = c.input(name, ty, integers(gen, shape, 0, 16, "u8")).cuda()
        else:
            dev = c.input(name, ty, normal(gen, shape, ty)).cuda()
        storage = dev.view(torch.uint8) if ty in ("e4m3", "e5m2") else dev
        t = from_dlpack(storage.permute((2, 1, 0) if mode0_major else (1, 2, 0)), assumed_align=align)
        t.element_type = CUTLASS_TYPES[ty]
        return dev, t.mark_layout_dynamic(leading_dim=0 if mode0_major else 1)

    _, m_a = operand("a", a_ty, m, k, a_major == "m")
    _, m_b = operand("b", b_ty, n, k, b_major == "n")
    c_dev, m_c = operand("c", c_ty, m, n, c_major == "m", values=False)
    s = stream()
    if persistent:
        gemm = mod.HopperWgmmaGemmPersistentKernel(CUTLASS_TYPES[acc], tile, cluster, swizzle, raster_m)
        cute.compile(gemm, m_a, m_b, m_c, clusters, s)(m_a, m_b, m_c, s)
    else:
        gemm = mod.HopperWgmmaGemmKernel(CUTLASS_TYPES[acc], tile, cluster)
        cute.compile(gemm, m_a, m_b, m_c, s)(m_a, m_b, m_c, s)
    torch.cuda.synchronize()
    c.output("c", c_ty, c_dev)
    return c


def max_active_clusters(cluster_size):
    """`HardwareInfo().get_max_active_clusters`, after PyTorch has made the CUDA context it asks in."""
    torch.zeros(1, device="cuda")
    if COMPILE_ONLY:
        # The occupancy query would load a kernel built for COMPILE_ONLY on this GPU; the grid
        # is not part of the compiled code, so any count will do.
        return max(1, torch.cuda.get_device_properties(0).multi_processor_count // cluster_size)
    return cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_size)


def compile_(fn, *args, **kwargs):
    """`fn(*args, **kwargs)`, a call that compiles (`cute.compile`, an EFC GEMM's `compile`).
    With `--compile-only` the options get `--gpu-arch ARCH` and `CUTE_DSL_ARCH` is ARCH during
    the call (the tcgen05 operations read it while the kernel is traced); it is not set while
    the example's tensors are made, so that the kernels they launch run on the GPU present."""
    if not COMPILE_ONLY:
        return fn(*args, **kwargs)
    kwargs["options"] = (kwargs.get("options") or "") + f" --gpu-arch {COMPILE_ONLY}"
    saved = os.environ.get("CUTE_DSL_ARCH")
    os.environ["CUTE_DSL_ARCH"] = COMPILE_ONLY
    try:
        return fn(*args, **kwargs)
    finally:
        if saved is None:
            del os.environ["CUTE_DSL_ARCH"]
        else:
            os.environ["CUTE_DSL_ARCH"] = saved


def launch_(compiled, *args):
    """Run a compiled kernel and wait for it; with `--compile-only`, do nothing."""
    if not COMPILE_ONLY:
        compiled(*args)
        torch.cuda.synchronize()


def gemm_values(c, gen, name, ty, shape, values=True):
    """A GEMM operand's values on the GPU: normal values in the type (integers in [-8, 8) for
    Int8, [0, 16) for Uint8), recorded as input `name`; or, for an output, the sentinel."""
    if not values:
        return sentinel(shape, ty)
    if ty == "i8":
        return c.input(name, ty, integers(gen, shape, -8, 8, "i8")).cuda()
    if ty == "u8":
        return c.input(name, ty, integers(gen, shape, 0, 16, "u8")).cuda()
    return c.input(name, ty, normal(gen, shape, ty)).cuda()


def gemm_operand(c, gen, name, ty, l, mode0, mode1, mode0_major, values=True, align=16):
    """One operand of the Hopper GEMMs, as the examples' `cutlass_torch.matrix` lays it out:
    (L, mode1, mode0) in memory if mode 0 is contiguous, else (L, mode0, mode1); seen by CuTe as
    (mode0, mode1, L) with a dynamic layout, its values from `gemm_values`."""
    shape = (l, mode1, mode0) if mode0_major else (l, mode0, mode1)
    dev = gemm_values(c, gen, name, ty, shape, values)
    storage = dev.view(torch.uint8) if ty in ("e4m3", "e5m2") else dev
    t = from_dlpack(storage.permute((2, 1, 0) if mode0_major else (1, 2, 0)), assumed_align=align)
    t.element_type = CUTLASS_TYPES[ty]
    return dev, t.mark_layout_dynamic(leading_dim=0 if mode0_major else 1)


def hopper_fp8_2xacc_gemm(gen, m, n, k, l, d_ty, tile, cluster, swizzle, raster_m, interval, scales, clusters):
    """dense_gemm_fp8_2xacc.py's HopperFP8WarpSpecialized2xAccGemmKernel: E4M3 A (L, M, K) and B
    (L, N, K), D (L, M, N), the scales as one-element Float32 tensors. `clusters` 0 is the
    device's `max_active_clusters`."""
    mod = load("cute/hopper/kernel/dense_gemm/dense_gemm_fp8_2xacc.py")
    if clusters == 0:
        clusters = max_active_clusters(cluster[0] * cluster[1])
    c = Case("hopper_fp8_2xacc_gemm", m=m, n=n, k=k, l=l, d=d_ty, tile=f"{tile[0]}x{tile[1]}",
             cluster=f"{cluster[0]}x{cluster[1]}", swizzle=swizzle, raster_m=str(raster_m).lower(),
             interval=interval, scale_a=repr(float(scales[0])), scale_b=repr(float(scales[1])), clusters=clusters)
    _, a = gemm_operand(c, gen, "a", "e4m3", l, m, k, False)
    _, b = gemm_operand(c, gen, "b", "e4m3", l, n, k, False)
    d_dev, d = gemm_operand(c, gen, "d", d_ty, l, m, n, False, values=False)
    sa_dev = torch.tensor([scales[0]], dtype=torch.float32, device="cuda")
    sb_dev = torch.tensor([scales[1]], dtype=torch.float32, device="cuda")
    sa, sb = from_dlpack(sa_dev, assumed_align=16), from_dlpack(sb_dev, assumed_align=16)
    gemm = mod.HopperFP8WarpSpecialized2xAccGemmKernel(tile, cluster, swizzle, raster_m, interval)
    s = stream()
    cute.compile(gemm, a, b, d, sa, sb, clusters, s)(a, b, d, sa, sb, s)
    torch.cuda.synchronize()
    c.output("d", d_ty, d_dev)
    return c


def hopper_fp8_gelu_gemm(gen, m, n, k, l, ab, c_ty, majors, tile, cluster, swizzle, raster_m, op, scales, clusters):
    """dense_gemm_fp8_gelu_persistent.py's HopperFP8GeluPersistentGemmKernel with a Float32
    accumulator: C = op(scale_a * scale_b * A B), the scales' product rounded to Float32 on the
    host and `apply_scale` set when it is not 1, as the example's `run` does. `op` is `erf` or
    `poly11`; `clusters` 0 is the device's `max_active_clusters`."""
    mod = load("cute/hopper/kernel/dense_gemm/dense_gemm_fp8_gelu_persistent.py")
    if clusters == 0:
        clusters = max_active_clusters(cluster[0] * cluster[1])
    a_ty, b_ty = ab
    a_major, b_major, c_major = majors
    scale_ab = float(torch.tensor(scales[0], dtype=torch.float32) * torch.tensor(scales[1], dtype=torch.float32))
    apply_scale = scale_ab != 1.0
    c = Case("hopper_fp8_gelu_gemm", m=m, n=n, k=k, l=l, a=a_ty, b=b_ty, c=c_ty, majors=majors,
             tile=f"{tile[0]}x{tile[1]}", cluster=f"{cluster[0]}x{cluster[1]}", swizzle=swizzle,
             raster_m=str(raster_m).lower(), op=op, scale_ab=repr(scale_ab), clusters=clusters)
    _, a = gemm_operand(c, gen, "a", a_ty, l, m, k, a_major == "m")
    _, b = gemm_operand(c, gen, "b", b_ty, l, n, k, b_major == "n")
    c_dev, c_t = gemm_operand(c, gen, "c", c_ty, l, m, n, c_major == "m", values=False)
    epilogue_op = mod.erf_gelu if op == "erf" else mod.poly11_gelu
    gemm = mod.HopperFP8GeluPersistentGemmKernel(cutlass.Float32, tile, cluster, swizzle, raster_m)
    s = stream()
    fn = cute.compile(gemm, a, b, c_t, scale_ab, apply_scale, clusters, s, epilogue_op)
    fn(a, b, c_t, scale_ab, s)
    torch.cuda.synchronize()
    c.output("c", c_ty, c_dev)
    return c


def hopper_grouped_gemm(gen, groups, ab, acc, c_ty, majors, tile, cluster, mode):
    """grouped_gemm.py's HopperGroupedGemmPersistentKernel as its `run` calls it: each group's A
    (M, K), B (N, K) and C (M, N), L = 1, in its own allocation, laid out as
    `create_tensors_for_all_groups` lays them out and saved in memory order as `aG`, `bG`,
    `cG`; the tables of shapes, strides and addresses; small initial tensors that carry the
    types and majors; a tensor-map workspace for `max_active_clusters(1)` CTAs; the device's
    `max_active_clusters` for the cluster."""
    mod = load("cute/hopper/kernel/grouped_gemm/grouped_gemm.py")
    import cutlass.torch as cutlass_torch

    a_ty, b_ty = ab
    a_major, b_major, c_major = majors
    sm_count = max_active_clusters(1)
    clusters = max_active_clusters(cluster[0] * cluster[1])
    c = Case("hopper_grouped_gemm", groups=len(groups), a=a_ty, b=b_ty, acc=acc, c=c_ty, majors=majors,
             tile=f"{tile[0]}x{tile[1]}", cluster=f"{cluster[0]}x{cluster[1]}", mode=mode, clusters=clusters,
             mnk=",".join(f"{m}x{n}x{k}" for m, n, k in groups))

    def operand(name, ty, mode0, mode1, mode0_major, values=True):
        dev = gemm_values(c, gen, name, ty, (1, mode1, mode0) if mode0_major else (1, mode0, mode1), values)
        return dev, (1, mode0) if mode0_major else (mode1, 1)

    # The kernel sees the groups' tensors only through their addresses: every one is kept here
    # until it has run.
    outs, ptrs, strides, held = [], [], [], []
    for g, (m, n, k) in enumerate(groups):
        a, sa = operand(f"a{g}", a_ty, m, k, a_major == "m")
        b, sb = operand(f"b{g}", b_ty, n, k, b_major == "n")
        cc, sc = operand(f"c{g}", c_ty, m, n, c_major == "m", values=False)
        held += [a, b]
        outs.append((f"c{g}", cc))
        ptrs.append([a.data_ptr(), b.data_ptr(), cc.data_ptr()])
        strides.append([sa, sb, sc])
    ab_size = 16 * 8 // CUTLASS_TYPES[a_ty].width
    c_size = 16 * 8 // CUTLASS_TYPES[c_ty].width
    initial = [
        mod.create_tensor_and_stride(1, ab_size, ab_size, a_major == "m", CUTLASS_TYPES[a_ty])[2],
        mod.create_tensor_and_stride(1, ab_size, ab_size, b_major == "n", CUTLASS_TYPES[b_ty])[2],
        mod.create_tensor_and_stride(1, c_size, c_size, c_major == "m", CUTLASS_TYPES[c_ty])[2],
    ]
    K = mod.HopperGroupedGemmPersistentKernel
    tensormaps, _ = cutlass_torch.cute_tensor_like(
        torch.empty((sm_count, K.num_tensormaps, K.bytes_per_tensormap // 8), dtype=torch.int64), cutlass.Int64,
        is_dynamic_layout=False)

    def table(values, ty, cty):
        return cutlass_torch.cute_tensor_like(torch.tensor(values, dtype=ty), cty, is_dynamic_layout=False,
                                              assumed_align=16)[0]

    shapes = table([[m, n, k, 1] for m, n, k in groups], torch.int32, cutlass.Int32)
    strides_t = table(strides, torch.int32, cutlass.Int32)
    ptrs_t = table(ptrs, torch.int64, cutlass.Int64)
    cluster_tile = (tile[0] * cluster[0], tile[1] * cluster[1])
    total = sum(-(-m // cluster_tile[0]) * -(-n // cluster_tile[1]) for m, n, _ in groups)
    gemm = K(CUTLASS_TYPES[acc], tile, cluster, swizzle_size=1, raster_along_m=True,
             tensormap_update_mode=getattr(cutlass.utils.TensorMapUpdateMode, mode))
    s = stream()
    fn = cute.compile(gemm, *initial, len(groups), shapes, strides_t, ptrs_t, total, tensormaps, clusters, s)
    fn(*initial, shapes, strides_t, ptrs_t, tensormaps, s)
    torch.cuda.synchronize()
    del held
    for name, cc in outs:
        c.output(name, c_ty, cc)
    return c


def hopper_fmha(gen, b, s_q, s_k, h, h_k, d, ty, tile, persistent, causal=False, window=(None, None),
                bottom_right=False):
    """fmha.py's HopperFusedMultiHeadAttentionForward with the mask `run` picks. Q and O are
    saved in memory order (B, S_q, H_k, H_r, D), K and V (B, S_k, H_k, D), the log-sum-exp
    (B, S_q, H_k, H_r). Inputs are uniform in [-1, 1) in the input type; the softmax scale is
    1/sqrt(D) (rounded to Float32, as are the other scales, and saved as such)."""
    sys.path.insert(0, EXAMPLES)  # fmha.py imports `helpers.fmha_helpers`
    mod = load("cute/hopper/kernel/attention/fmha.py")
    h_r = h // h_k
    wl, wr = window
    if causal:
        wr = 0
    mask = mod.fmha_utils.MaskEnum.WINDOW_MASK_INFERENCE if bottom_right else mod.fmha_utils.MaskEnum.WINDOW_MASK
    if wl is None and wr is None and s_k % tile[1] != 0:
        mask = mod.fmha_utils.MaskEnum.RESIDUAL_MASK
    f32 = lambda x: float(np.float32(x))
    scale = f32(1.0 / np.sqrt(d))
    scale_log2 = f32(scale * 1.4426950408889634074)
    c = Case("hopper_fmha", b=b, s_q=s_q, s_k=s_k, h=h, h_k=h_k, d=d, dtype=ty, tile=f"{tile[0]}x{tile[1]}",
             persistent=str(persistent).lower(), window_left="none" if wl is None else wl,
             window_right="none" if wr is None else wr, bottom_right=str(bottom_right).lower(),
             mask=mask.name, scale_softmax=repr(scale), scale_softmax_log2=repr(scale_log2), scale_output=1.0)

    def tensor(name, shape, ty_, role):
        if role == "input":
            dev = c.input(name, ty_, uniform(gen, shape, ty_)).cuda()
        else:
            dev = sentinel(shape, ty_)
        t = from_dlpack(dev.permute(1, 4, 3, 2, 0), assumed_align=16)
        t.element_type = CUTLASS_TYPES[ty_]
        return dev, t.mark_layout_dynamic(leading_dim=1)

    _, q = tensor("q", (b, s_q, h_k, h_r, d), ty, "input")
    _, k = tensor("k", (b, s_k, h_k, 1, d), ty, "input")
    _, v = tensor("v", (b, s_k, h_k, 1, d), ty, "input")
    o_dev, o = tensor("o", (b, s_q, h_k, h_r, d), ty, "output")
    lse_dev, lse = tensor("lse", (b, s_q, h_k, h_r, 1), "f32", "output")
    fmha = mod.HopperFusedMultiHeadAttentionForward(cutlass.Float32, cutlass.Float32, (*tile, d), persistent, mask)
    i32 = lambda x: None if x is None else cutlass.Int32(x)
    s = stream()
    fn = cute.compile(fmha, q, k, v, o, lse, scale_log2, scale, 1.0, i32(wl), i32(wr), s)
    fn(q, k, v, o, lse, scale_log2, scale, 1.0, i32(wl), i32(wr), s)
    torch.cuda.synchronize()
    c.output("o", ty, o_dev)
    c.output("lse", "f32", lse_dev.reshape(b, s_q, h_k, h_r))
    return c


def mbarrier_pipe(gen, example, stages, num_tiles):
    """warp_named_barrier.py (dst is the sum of src's tiles) or pipeline_software_fill.py (dst is
    src), compiled on the actual tensors with `host`."""
    mod = load(f"experimental/primitives/{example}.py")
    c = Case(example, stages=stages, num_tiles=num_tiles)
    tile = 32
    src = c.input("src", "f32", normal(gen, (tile * num_tiles,), "f32")).cuda()
    dst = sentinel((tile,) if example == "warp_named_barrier" else (tile * num_tiles,), "f32")
    if example == "warp_named_barrier":
        dst.zero_()  # the kernel adds into it (`run` passes zeros)
    s_, d_ = from_dlpack(src, assumed_align=16), from_dlpack(dst, assumed_align=16)
    extra = (stages,) if example == "warp_named_barrier" else (tile, stages)
    fn = cute.compile(mod.host, s_, d_, cutlass.Int32(num_tiles), *extra)
    fn(s_, d_, cutlass.Int32(num_tiles))
    torch.cuda.synchronize()
    c.output("dst", "f32", dst)
    return c


def cp_async_mbarrier_arrive(gen, kind):
    """cp_async_mbarrier_arrive_cta.py (dst is src, 128 Float32) or _cluster.py (dst is the first
    4 elements of each CTA's 128-element tile)."""
    mod = load(f"experimental/primitives/cp_async_mbarrier_arrive_{kind}.py")
    c = Case("cp_async_mbarrier_arrive", kind=kind)
    n = 128 if kind == "cta" else 256
    src = c.input("src", "f32", normal(gen, (n,), "f32")).cuda()
    dst = sentinel((n if kind == "cta" else 8,), "f32")
    s_, d_ = from_dlpack(src, assumed_align=16), from_dlpack(dst, assumed_align=16)
    cute.compile(mod.host, s_, d_)(s_, d_)
    torch.cuda.synchronize()
    c.output("dst", "f32", dst)
    return c


def tma_tutorial(gen, which, m, n):
    """tma_v0.py's copy (dst is src) or tma_v1.py's transpose (dst (N, M) is src transposed),
    Float16, as the tutorials mark the tensors."""
    path = "cute/blackwell/tutorial/tutorial_tma/" + ("tma_v0.py" if which == "tma_copy" else "tma_v1.py")
    mod = load(path)
    c = Case(which, m=m, n=n)
    a = c.input("src", "f16", normal(gen, (m, n), "f16")).cuda()
    b = sentinel((m, n) if which == "tma_copy" else (n, m), "f16")

    def mark(t):
        return (from_dlpack(t, assumed_align=16).mark_layout_dynamic(leading_dim=1)
                .mark_compact_shape_dynamic(mode=1, divisibility=16))

    kernel = mod.Sm100SimpleCopyKernel() if which == "tma_copy" else mod.Sm100MatrixTransposeKernelV1()
    a_, b_ = mark(a), mark(b)
    cute.compile(kernel, a_, b_)(a_, b_)
    torch.cuda.synchronize()
    c.output("dst", "f16", b)
    return c


def ts_copy_tma(gen, rows, cols):
    """The task-scheduling tutorial's TMA copy (`tma_copy_kernel_host`, the TaskManager kernel)."""
    mod = load("experimental/task_scheduling/blackwell/tutorial/01_copy_basics_ts/02_copy_tma.py")
    c = Case("ts_copy_tma", rows=rows, cols=cols)
    a = c.input("src", "f16", normal(gen, (rows, cols), "f16")).cuda()
    b = sentinel((rows, cols), "f16")
    a_, b_ = from_dlpack(a), from_dlpack(b)
    fn = cute.compile[cute.FrontendNext](mod.tma_copy_kernel_host, (rows, cols), a_, b_, False)
    fn((rows, cols), a_, b_, False)
    torch.cuda.synchronize()
    c.output("dst", "f16", b)
    return c


def ts_merge_copy(gen, n, tma_for_b):
    """The group-pipeline tutorial's Merge copy (`host_function`): DA is A, DB is B, with B loaded
    by TMA or not (the module's `use_tma_for_b`)."""
    mod = load("experimental/task_scheduling/blackwell/tutorial/07_group_pipeline_ts/01_merge_copy.py")
    mod.use_tma_for_b = tma_for_b
    c = Case("ts_merge_copy", n=n, tma_for_b=str(tma_for_b).lower())
    a = c.input("a", "f16", normal(gen, (n,), "f16")).cuda()
    b = c.input("b", "f16", normal(gen, (1, n), "f16")).cuda()
    da, db = sentinel((n,), "f16"), sentinel((1, n), "f16")
    ts = [from_dlpack(t).mark_layout_dynamic() for t in (a, b, da, db)]
    fn = cute.compile[cute.FrontendNext](mod.host_function, *ts, n // 128)
    fn(*ts)
    torch.cuda.synchronize()
    c.output("da", "f16", da)
    c.output("db", "f16", db.reshape(n))
    return c


def programmatic_dependent_launch(gen, m, n):
    """The PDL tutorial's two kernels in one stream, the second launched with `use_pdl`:
    w = u + v, then y = w + x."""
    mod = load("dsl_tutorials/programmatic_dependent_launch.py")
    c = Case("programmatic_dependent_launch", m=m, n=n)
    u, v, x = (c.input(name, "f32", normal(gen, (m, n), "f32")).cuda() for name in "uvx")
    w, y = sentinel((m, n), "f32"), sentinel((m, n), "f32")
    u_, v_, w_, x_, y_ = (from_dlpack(t).mark_layout_dynamic() for t in (u, v, w, x, y))
    s = stream()
    first = cute.compile(mod.elementwise_add, u_, v_, w_, s, True, is_first_kernel=True)
    second = cute.compile(mod.elementwise_add, w_, x_, y_, s, True, is_first_kernel=False)
    first(u_, v_, w_, s)
    second(w_, x_, y_, s)
    torch.cuda.synchronize()
    c.output("w", "f32", w)
    c.output("y", "f32", y)
    return c


# ---------------------------------------------------------------------------
# Blackwell (sm_100)
# ---------------------------------------------------------------------------


def blackwell_fp16_gemm(gen, which, m, n, k):
    """The Blackwell tutorial GEMM `which` (fp16_gemm_0 to fp16_gemm_4): C = A B^T with A (M, K)
    and B (N, K) K-major Float16 and Float16 C (M, N) row-major, called as each tutorial's
    `run_dense_gemm` calls its `host_function` (the tensors marked the same way; the persistent
    ones given the device's cluster counts), on normal values instead of its integers."""
    mod = load(f"cute/blackwell/tutorial/tutorial_gemm/{which}.py")
    c = Case("blackwell_fp16_gemm", which=which, m=m, n=n, k=k)
    a = c.input("a", "f16", normal(gen, (m, k), "f16")).cuda()
    b = c.input("b", "f16", normal(gen, (n, k), "f16")).cuda()
    out = sentinel((m, n), "f16")
    if which in ("fp16_gemm_0", "fp16_gemm_1"):
        ts = [from_dlpack(t, assumed_align=32).mark_layout_dynamic(leading_dim=1)
              .mark_compact_shape_dynamic(mode=1, divisibility=d) for t, d in ((a, k), (b, k), (out, n))]
    else:
        ts = [from_dlpack(t).mark_layout_dynamic() for t in (a, b, out)]
    extra = []
    if which in ("fp16_gemm_3", "fp16_gemm_3_1"):
        extra = [max_active_clusters(2)]
    elif which == "fp16_gemm_4":
        extra = [max_active_clusters(8), max_active_clusters(2)]
    if extra:
        c.params["clusters"] = extra[0]
    mod.host_function(*ts, *extra, no_cache=True)
    torch.cuda.synchronize()
    c.output("c", "f16", out)
    return c


def blackwell_dense_gemm(gen, m, n, k, c_ty, c_major, use_2cta, tile, cluster):
    """blackwell/kernel/dense_gemm/dense_gemm.py's DenseGemmKernel with the TMA-store epilogue:
    K-major Float16 A (M, K) and B (N, K), Float32 accumulator, C of `c_ty` N- or M-major (saved
    (M, N) or (N, M)), L = 1, the tensors laid out as its `create_tensors` lays them out."""
    mod = load("cute/blackwell/kernel/dense_gemm/dense_gemm.py")
    c = Case("blackwell_dense_gemm", m=m, n=n, k=k, c=c_ty, c_major=c_major, two_cta=str(use_2cta).lower(),
             tile=f"{tile[0]}x{tile[1]}", cluster=f"{cluster[0]}x{cluster[1]}")
    _, m_a = gemm_operand(c, gen, "a", "f16", 1, m, k, False)
    _, m_b = gemm_operand(c, gen, "b", "f16", 1, n, k, False)
    c_dev, m_c = gemm_operand(c, gen, "c", c_ty, 1, m, n, c_major == "m", values=False)
    gemm = mod.DenseGemmKernel(cutlass.Float32, use_2cta, tile, cluster, True)
    s = stream()
    cute.compile(gemm, m_a, m_b, m_c, s)(m_a, m_b, m_c, s)
    torch.cuda.synchronize()
    c.output("c", c_ty, c_dev)
    return c


def cute_ext_dense_gemm_persistent(gen, m, n, k, tile, use_2cta, cluster, fallback, swizzle, raster_m):
    """cute_ext/blackwell/dense_gemm/dense_gemm_persistent.py's PersistentDenseGemmKernel: K-major
    Float16 A (M, K) and B (N, K), Float32 D (M, N) row-major, L = 1, the device's cluster
    counts, compiled with `cute_ext.compile` as its `run` does."""
    sys.path.insert(0, EXAMPLES)  # the example imports `helpers.cli_helper`
    mod = load("cute_ext/blackwell/dense_gemm/dense_gemm_persistent.py")
    clusters = max_active_clusters(cluster[0] * cluster[1])
    fallback_clusters = max_active_clusters(fallback[0] * fallback[1]) if fallback else None
    c = Case("cute_ext_dense_gemm_persistent", m=m, n=n, k=k, tile=f"{tile[0]}x{tile[1]}",
             two_cta=str(use_2cta).lower(), cluster=f"{cluster[0]}x{cluster[1]}",
             fallback=f"{fallback[0]}x{fallback[1]}" if fallback else "none", swizzle=swizzle,
             raster_m=str(raster_m).lower(), clusters=clusters)
    _, m_a = gemm_operand(c, gen, "a", "f16", 1, m, k, False)
    _, m_b = gemm_operand(c, gen, "b", "f16", 1, n, k, False)
    d_dev, m_d = gemm_operand(c, gen, "d", "f32", 1, m, n, False, values=False)
    gemm = mod.PersistentDenseGemmKernel(
        mn_tiler=tile, mma_dtype=(cutlass.Float16, cutlass.Float32), tmem_output_dtype=cutlass.Float32,
        max_active_clusters=clusters, use_2cta_instrs=use_2cta, cluster_shape_mn=cluster,
        fallback_cluster_shape_mn=fallback, max_active_fallback_clusters=fallback_clusters,
        swizzle_size=swizzle, raster_along_m=raster_m)
    compiled = mod.cute_ext.compile(gemm, m_a, m_b, m_d)
    compiled.engine.initialize()
    compiled(m_a, m_b, m_d)
    torch.cuda.synchronize()
    c.output("d", "f32", d_dev)
    return c


def blackwell_nvfp4_gemm(gen, m, n, k, sf="e4m3"):
    """nvfp4_gemm_0.py's Sm100BlockScaledDenseGemmKernel, called on pointers as the tutorial's
    `utils.run` calls it (L = 1): A (M, K) and B (N, K) Float4E2M1FN, K-major, two per byte with
    the even element in the low nibble (saved as bytes, (M, K / 2)); one 8-bit scale factor per
    16 K elements in CUTLASS's blocked layout, saved in memory order (row-tiles of 128, K-tiles
    of 4 factors, then 32 x 4 x 4 bytes); Float16 C (M, N) row-major. A and B take every E2M1
    code. The scale factors are Float8E4M3FN codes of 0.25 to 3.25 (`sf` "e4m3", the tutorial's
    own type) or Float8E8M0FNU codes of 0.25 to 2 (`sf` "ue8m0": the tutorial's module-level
    `sf_dtype`, which its kernel reads when it is traced, is set to the type, as its `run` is
    given the type as an argument)."""
    from cutlass.cute.runtime import make_ptr

    sys.path.insert(0, EXAMPLES)  # the tutorial imports `cute.blackwell.tutorial.tutorial_gemm.utils`
    mod = load("cute/blackwell/tutorial/tutorial_gemm/nvfp4_gemm_0.py")
    sf_ty, (lo, hi) = {"e4m3": (cutlass.Float8E4M3FN, (0x28, 0x46)), "ue8m0": (cutlass.Float8E8M0FNU, (125, 130))}[sf]
    mod.sf_dtype = sf_ty
    c = Case("blackwell_nvfp4_gemm", m=m, n=n, k=k, sf=sf)
    a = c.input("a", "u8", integers(gen, (m, k // 2), 0, 256, "u8")).cuda()
    b = c.input("b", "u8", integers(gen, (n, k // 2), 0, 256, "u8")).cuda()
    sf_k = k // 16

    def factors(name, rows):
        codes = integers(gen, (rows // 128, sf_k // 4, 32, 4, 4), lo, hi, "u8")
        return c.input(name, "u8", codes).cuda()

    sfa, sfb = factors("sfa", m), factors("sfb", n)
    out = sentinel((m, n), "f16")
    ptr = lambda ty, t, align: make_ptr(ty, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)
    args = (ptr(cutlass.Float4E2M1FN, a, 16), ptr(cutlass.Float4E2M1FN, b, 16), ptr(sf_ty, sfa, 32),
            ptr(sf_ty, sfb, 32), ptr(cutlass.Float16, out, 32), (m, n, k, 1), stream())
    launch_(compile_(cute.compile, mod.Sm100BlockScaledDenseGemmKernel(), *args), *args)
    c.output("c", "f16", out)
    return c


def blackwell_mixed_input_gemm(gen, m, n, k, mode, a_major, gk, two_cta, tile, cluster):
    """mixed_input_gemm.py's MixedInputGemmKernel with the TMA-store epilogue: Int4 A (M, K), K- or
    M-major, scaled per row and `gk` K elements by BFloat16 scale factors (M-major, as the kernel
    requires), BFloat16 K-major B (N, K), Float32 accumulator, Float32 C (M, N) row-major, L = 1,
    laid out as its `create_tensors` lays them out, from this script's values. A takes every Int4
    value. The example scales Int4 A always (its convert-only mode is for Int8 and Uint8); the
    cases of `mode` "convert" are scaled by ones, which is what the port's convert-only kernel
    computes."""
    sys.path.insert(0, EXAMPLES)  # the example imports `cute.blackwell.kernel.mixed_input_gemm.mixed_input_host_utils`
    mod = load("cute/blackwell/kernel/mixed_input_gemm/mixed_input_gemm.py")
    import cutlass.torch as cutlass_torch
    import cutlass.utils.mixed_input_helpers as mixed_input_utils

    c = Case("blackwell_mixed_input_gemm", m=m, n=n, k=k, mode=mode, a_major=a_major, scale_k=gk,
             two_cta=str(two_cta).lower(), tile="x".join(map(str, tile)), cluster=f"{cluster[0]}x{cluster[1]}")
    if not mod.MixedInputGemmKernel.can_implement((m, n, k, 1), cutlass.Int4, cutlass.BFloat16, cutlass.Float32,
                                                  a_major, "k", "n", 1, gk, tile, cluster, two_cta, True):
        raise ValueError("the example cannot implement this configuration")
    div = mixed_input_utils.get_divisibility
    a_vals = c.input("a", "i8", integers(gen, (m, k), -8, 8, "i8"))  # (M, K) row-major, whatever the major
    f32 = a_vals.to(torch.float32)
    a_t = f32.reshape(1, m, k).permute(1, 2, 0) if a_major == "k" else f32.t().contiguous().reshape(1, k, m).permute(2, 1, 0)
    a_tensor, _ = cutlass_torch.cute_tensor_like(a_t, cutlass.Int4, is_dynamic_layout=True,
                                                 assumed_align=div(m if a_major == "m" else k))
    nk = k // gk
    scales = normal(gen, (m, nk), "bf16") if mode == "scale" else torch.ones((m, nk), dtype=torch.bfloat16)
    c.input("scale", "bf16", scales)
    scale_dev = scales.t().contiguous().reshape(1, nk, m).permute(2, 1, 0).to("cuda")  # (M, K / gk, 1), M-major
    scale_tensor = from_dlpack(scale_dev, assumed_align=div(m if a_major == "m" else k)).mark_layout_dynamic(leading_dim=0)
    _, b_tensor = gemm_operand(c, gen, "b", "bf16", 1, n, k, False, align=div(k))
    c_dev, c_tensor = gemm_operand(c, gen, "c", "f32", 1, m, n, False, values=False, align=div(n))
    c_tensor = c_tensor.mark_compact_shape_dynamic(mode=1, stride_order=(2, 0, 1), divisibility=div(n))
    gemm = mod.MixedInputGemmKernel(1, gk, cutlass.Float32, two_cta, tile, cluster, True, False)
    try:
        from cutlass import CUDA_VERSION

        opt_level = 3 if (CUDA_VERSION.major == 13 and CUDA_VERSION.minor < 1) else 2
    except ImportError:
        opt_level = 3
    s = stream()
    args = (a_tensor, scale_tensor, b_tensor, c_tensor)
    launch_(compile_(cute.compile, gemm, *args, max_active_clusters(cluster[0] * cluster[1]), s,
                     options=f"--opt-level {opt_level}"), *args, s)
    c.output("c", "f32", c_dev)
    return c


def efc_gemm(gen, example, m, n, k, tile, two_cta, cluster, cd_major, signature, make, **params):
    """The EFC GEMMs (blackwell/efc/): Float16 K-major A (M, K) and B (N, K), L = 1, Float32
    accumulator and epilogue, the tensors of the epilogue `signature` (the order of its
    parameters after `efc_config`): ("s", name, value) for a scalar, ("t", name, type, "in" or
    "out") for an (M, N) tensor, N-major or, with `cd_major` "m", M-major (saved (N, M)), as the
    examples' `create_arguments` lay them out. `make(epilogue_parameters)` is the example's GEMM
    class; the tensors are the example's own calls' arguments (`gemm.compile` and the compiled
    function), from values drawn here."""
    c = Case(example, m=m, n=n, k=k, tile=f"{tile[0]}x{tile[1]}", two_cta=str(two_cta).lower(),
             cluster=f"{cluster[0]}x{cluster[1]}", cd_major=cd_major, **params)
    _, m_a = gemm_operand(c, gen, "a", "f16", 1, m, k, False)
    _, m_b = gemm_operand(c, gen, "b", "f16", 1, n, k, False)
    supplemental, outputs = [], []
    for item in signature:
        if item[0] == "s":
            c.params[item[1]] = item[2]
            supplemental.append(item[2])
        else:
            _, name, ty, role = item
            dev, t = gemm_operand(c, gen, name, ty, 1, m, n, cd_major == "m", values=role == "in")
            supplemental.append(t)
            if role == "out":
                outputs.append((name, ty, dev))
    gemm = make()
    first = next(t for t in supplemental if not isinstance(t, float))
    gemm.check_implementable(m_a, m_b, first)
    clusters = max_active_clusters(cluster[0] * cluster[1])
    c.params["clusters"] = clusters
    s = stream()
    compiled = compile_(gemm.compile, m_a, m_b, clusters, s, *supplemental, options="--opt-level=3")
    launch_(compiled, m_a, m_b, s, *supplemental)
    for name, ty, dev in outputs:
        c.output(name, ty, dev)
    return c


def custom_epilogue_dense_gemm(gen, m, n, k, tile, two_cta, cluster, cd_major, types, scalars):
    """custom_epilogue_dense_gemm.py: Y = A B, D = relu(alpha A B + beta C) + x_factor X."""
    mod = load("cute/blackwell/efc/custom_epilogue_dense_gemm.py")

    def epilogue(efc_config, C, D, alpha, beta, X, x_factor, Y):  # the example's epilogue
        Y.store(efc_config.accum())
        D.store(efc_config.relu(efc_config.accum() * alpha + C.load() * beta) + X.load() * x_factor)

    c_ty, d_ty, x_ty, y_ty = types
    alpha, beta, x_factor = scalars
    signature = [("t", "C", c_ty, "in"), ("t", "D", d_ty, "out"), ("s", "alpha", alpha), ("s", "beta", beta),
                 ("t", "X", x_ty, "in"), ("s", "x_factor", x_factor), ("t", "Y", y_ty, "out")]
    make = lambda: mod.DenseGemmAlphaBeta(cutlass.Float32, cutlass.Float32, two_cta, tile, cluster, epilogue)
    return efc_gemm(gen, "custom_epilogue_dense_gemm", m, n, k, tile, two_cta, cluster, cd_major, signature, make,
                    c_ty=c_ty, d_ty=d_ty, x_ty=x_ty, y_ty=y_ty)


def activation_custom_epilogue_dense_gemm(gen, m, n, k, tile, two_cta, cluster, cd_major, activation, types, scalars):
    """activation_custom_epilogue_dense_gemm.py: Aux = (alpha scale_a scale_b) A B + (beta scale_c) C + bias,
    D = activation(Aux)."""
    mod = load("cute/blackwell/efc/activation_custom_epilogue_dense_gemm.py")
    c_ty, aux_ty, d_ty = types
    alpha, beta, bias, scale_a, scale_b, scale_c, leaky = scalars
    signature = [("t", "C", c_ty, "in"), ("t", "Aux", aux_ty, "out"), ("s", "alpha", alpha), ("s", "beta", beta),
                 ("s", "bias", bias), ("s", "scale_a", scale_a), ("s", "scale_b", scale_b),
                 ("s", "scale_c", scale_c), ("t", "D", d_ty, "out"), ("s", "leaky_relu_alpha", leaky)]
    make = lambda: mod.DenseGemmActivation(cutlass.Float32, cutlass.Float32, two_cta, tile, cluster,
                                           mod.create_epilogue_function(activation), activation)
    return efc_gemm(gen, "activation_custom_epilogue_dense_gemm", m, n, k, tile, two_cta, cluster, cd_major,
                    signature, make, activation=activation, c_ty=c_ty, aux_ty=aux_ty, d_ty=d_ty)


def synthetic_custom_epilogue_dense_gemm(gen, m, n, k, tile, two_cta, cluster, cd_major, reads, writes, t_ty, scalars):
    """synthetic_custom_epilogue_dense_gemm.py: an epilogue for `reads` read and `writes` written
    tensors of type `t_ty`."""
    mod = load("cute/blackwell/efc/synthetic_custom_epilogue_dense_gemm.py")
    alpha, beta = scalars
    names = ["efc_config", "alpha", "beta"] + [f"read_t{i}" for i in range(reads)] + [f"written_t{i}" for i in range(writes)]

    def impl(efc_config, alpha, beta, *tensors):  # the example's epilogue
        read = beta
        for tensor in tensors[:reads]:
            read += tensor.load() * alpha
        if reads > 0:
            read = efc_config.where(read < 1, read, read * efc_config.full_like(read, 2))
        t = efc_config.accum()
        for tensor in tensors[reads:]:
            t = t * alpha + read + 5000
            tensor.store(t)

    signature = [("s", "alpha", alpha), ("s", "beta", beta)]
    signature += [("t", f"read_t{i}", t_ty, "in") for i in range(reads)]
    signature += [("t", f"written_t{i}", t_ty, "out") for i in range(writes)]
    make = lambda: mod.DenseGemmEFC(cutlass.Float32, cutlass.Float32, two_cta, tile, cluster,
                                    mod.common_efc.create_named_epilogue(names, impl))
    return efc_gemm(gen, "synthetic_custom_epilogue_dense_gemm", m, n, k, tile, two_cta, cluster, cd_major,
                    signature, make, reads=reads, writes=writes, t_ty=t_ty)


# Cases skipped on a GPU older than sm_90, and on one older than sm_100 (filled in below). The
# Hopper GEMMs and attention (WGMMA) run on sm_90 only.
NEEDS_SM90 = set()
NEEDS_SM100 = set()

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
for rows, cols, overlaunch in [(6, 256, 2), (256, 512, 4), (33, 640, 3)]:
    CASES[f"ts_copy_persistent_skip_tile.{rows}x{cols}"] = functools.partial(
        ts_copy_persistent_skip_tile, rows=rows, cols=cols, overlaunch=overlaunch)


def sm90(name, fn):
    CASES[name] = fn
    NEEDS_SM90.add(name)


# Hopper GEMMs: (A, B), accumulator, C, majors, tile, cluster, problems. The group of a case is
# its name without the problem, so the smallest problem of each configuration is simulated.
GEMMS = [
    (("f16", "f16"), "f32", "f16", "kkn", (128, 128), (1, 1), [(128, 128, 64, 1), (1000, 776, 520, 1),
                                                               (1024, 1024, 1024, 1)]),
    (("f16", "f16"), "f32", "f16", "kkn", (128, 128), (2, 1), [(256, 128, 64, 1), (1000, 776, 520, 1)]),
    (("f16", "f16"), "f32", "f16", "kkn", (128, 128), (1, 2), [(128, 256, 64, 1), (1000, 776, 520, 1)]),
    (("f16", "f16"), "f32", "f16", "kkn", (64, 64), (2, 2), [(128, 128, 64, 1), (520, 392, 264, 1)]),
    (("f16", "f16"), "f32", "f16", "kkn", (128, 256), (1, 1), [(128, 256, 64, 1), (1024, 1024, 512, 1)]),
    (("f16", "f16"), "f32", "f16", "mnm", (64, 128), (2, 1), [(128, 128, 64, 1), (512, 512, 256, 1)]),
    (("f16", "f16"), "f32", "f16", "mkn", (64, 64), (2, 1), [(128, 64, 64, 3)]),
    (("f16", "f16"), "f32", "f16", "knm", (128, 64), (1, 2), [(136, 128, 64, 1)]),
    (("f16", "f16"), "f32", "f16", "kkn", (128, 128), (1, 1), [(512, 384, 256, 4)]),
    (("bf16", "bf16"), "f32", "bf16", "kkn", (128, 128), (2, 1), [(256, 128, 128, 1)]),
    (("f16", "f16"), "f16", "f16", "kkn", (128, 128), (1, 2), [(128, 256, 128, 1), (1024, 1024, 1024, 1)]),
    (("f16", "f16"), "f32", "f32", "kkm", (128, 128), (2, 1), [(256, 128, 64, 1)]),
    (("e4m3", "e4m3"), "f32", "f16", "kkn", (128, 128), (1, 1), [(128, 128, 128, 1), (512, 512, 512, 1)]),
    (("e4m3", "e5m2"), "f32", "f32", "kkn", (128, 128), (2, 1), [(256, 128, 144, 1)]),
    (("e5m2", "e5m2"), "f32", "e5m2", "kkn", (128, 64), (2, 1), [(256, 64, 128, 1)]),
    (("i8", "i8"), "i32", "i32", "kkn", (128, 128), (2, 1), [(512, 256, 384, 1)]),
    (("u8", "i8"), "i32", "f16", "kkn", (64, 64), (1, 2), [(64, 128, 160, 1)]),
]
for ab, acc, c_ty, majors, tile, cluster, problems in GEMMS:
    for mnkl in problems:
        name = "hopper_gemm.{}.{}.{}.{}.{}x{}.{}x{}.{}x{}x{}x{}".format(
            ab[0] if ab[0] == ab[1] else "x".join(ab), acc, c_ty, majors, *tile, *cluster, *mnkl)
        sm90(name, functools.partial(hopper_gemm, m=mnkl[0], n=mnkl[1], k=mnkl[2], l=mnkl[3], ab=ab, acc=acc,
                                     c_ty=c_ty, majors=majors, tile=tile, cluster=cluster))
# Persistent: tile, cluster, swizzle, raster along M, problems with their cluster counts (0: the
# device's).
for tile, cluster, swizzle, raster_m in [((128, 128), (2, 1), 2, True), ((128, 128), (1, 2), 1, False),
                                         ((128, 256), (1, 1), 4, True)]:
    for mnkl, clusters in [((384, 256, 128, 1), 3), ((1024, 1024, 512, 1), 0), ((2000, 1032, 264, 2), 0),
                           ((2000, 1032, 264, 2), 3)]:
        name = "hopper_persistent_gemm.f16.{}x{}.{}x{}.s{}.{}.{}x{}x{}x{}c{}".format(
            *tile, *cluster, swizzle, "m" if raster_m else "n", *mnkl, clusters or "dev")
        sm90(name, functools.partial(hopper_gemm, m=mnkl[0], n=mnkl[1], k=mnkl[2], l=mnkl[3], ab=("f16", "f16"),
                                     acc="f32", c_ty="f16", majors="kkn", tile=tile, cluster=cluster,
                                     persistent=(swizzle, raster_m, clusters)))
# Attention: (b, s_q, s_k, h, h_k, d), type, tile, persistent, mask options.
FMHAS = [
    ("f16", 64, (64, 128), False, dict(causal=True), [(1, 128, 200, 2, 1), (1, 512, 777, 4, 4)]),
    ("f16", 64, (64, 128), True, dict(), [(2, 130, 200, 4, 2), (2, 1024, 1024, 8, 2)]),
    ("f16", 64, (64, 128), True, dict(causal=True), [(1, 300, 300, 2, 1), (2, 1024, 1024, 8, 2)]),
    ("f16", 64, (64, 64), False, dict(causal=True), [(1, 512, 777, 4, 4)]),
    ("bf16", 64, (64, 128), True, dict(), [(1, 256, 256, 2, 2), (2, 1000, 1000, 4, 1)]),
    ("f16", 128, (64, 128), True, dict(), [(1, 128, 128, 2, 2), (1, 1024, 1024, 4, 2)]),
    ("f16", 64, (64, 128), True, dict(window=(64, 32)), [(1, 256, 256, 2, 1), (1, 1024, 1024, 4, 2)]),
    ("f16", 64, (64, 128), True, dict(causal=True, bottom_right=True), [(1, 200, 300, 2, 1)]),
]
for ty, d, tile, persistent, opts, problems in FMHAS:
    mask = ("causal" if opts.get("causal") else "window" if "window" in opts else "none") + (
        ".br" if opts.get("bottom_right") else "")
    for b, s_q, s_k, h, h_k in problems:
        name = f"hopper_fmha.{ty}.d{d}.{tile[0]}x{tile[1]}.{'p' if persistent else 's'}.{mask}.{b}x{s_q}x{s_k}x{h}x{h_k}"
        sm90(name, functools.partial(hopper_fmha, b=b, s_q=s_q, s_k=s_k, h=h, h_k=h_k, d=d, ty=ty, tile=tile,
                                     persistent=persistent, **opts))
for example in ["warp_named_barrier", "pipeline_software_fill"]:
    for stages in [2, 4]:
        for tiles in [8, 16]:
            sm90(f"{example}.{stages}.{tiles}", functools.partial(mbarrier_pipe, example=example, stages=stages,
                                                                  num_tiles=tiles))
for kind in ["cta", "cluster"]:
    sm90(f"cp_async_mbarrier_arrive.{kind}", functools.partial(cp_async_mbarrier_arrive, kind=kind))
for m, n in [(512, 128), (256, 256), (200, 144), (1000, 2000)]:
    sm90(f"tma_copy.{m}x{n}", functools.partial(tma_tutorial, which="tma_copy", m=m, n=n))
for m, n in [(128, 128), (256, 128), (144, 208), (1024, 2048)]:
    sm90(f"tma_transpose.{m}x{n}", functools.partial(tma_tutorial, which="tma_transpose", m=m, n=n))
for rows, cols in [(6, 256), (256, 512)]:
    sm90(f"ts_copy_tma.{rows}x{cols}", functools.partial(ts_copy_tma, rows=rows, cols=cols))
for tma_for_b in [True, False]:
    for n in [1024, 8192]:
        sm90(f"ts_merge_copy.{'tma' if tma_for_b else 'plain'}.{n}",
             functools.partial(ts_merge_copy, n=n, tma_for_b=tma_for_b))
# Rows long enough that the example splits them across a cluster on sm_90 (2 to 8 CTAs).
for ty, m, n in [("f16", 8, 24576), ("f16", 4, 131072), ("bf16", 8, 32768), ("f32", 8, 49152), ("f32", 3, 131072)]:
    sm90(f"rmsnorm_cluster.cluster.{ty}.{m}x{n}", functools.partial(rmsnorm, ty=ty, m=m, n=n))
for m, n in [(256, 256), (1000, 1024)]:
    sm90(f"programmatic_dependent_launch.{m}x{n}", functools.partial(programmatic_dependent_launch, m=m, n=n))
for data in ["example", "random"]:
    sm90(f"block_reduce.bf16.add.{data}", functools.partial(block_reduce, ty="bf16", op="add", data=data))
# FP8 GEMM with two accumulators: D, tile, cluster, swizzle, raster along M, promotion interval,
# scales, problems with their cluster counts (0: the device's).
FP8_2XACC = [
    ("f16", (128, 128), (1, 2), 1, True, 4, (1.0, 1.0), [((256, 256, 512, 1), 0), ((1000, 776, 528, 1), 0),
                                                         ((1024, 1024, 1024, 1), 3)]),
    ("f32", (128, 256), (2, 1), 2, True, 8, (0.5, 2.0), [((512, 512, 256, 1), 0), ((520, 392, 272, 2), 3)]),
    ("e4m3", (64, 64), (2, 2), 1, False, 4, (0.25, 0.5), [((128, 128, 128, 1), 0), ((384, 256, 512, 1), 3)]),
    ("f16", (128, 64), (1, 1), 2, False, 12, (1.5, 0.75), [((256, 192, 160, 1), 0), ((640, 512, 736, 1), 0)]),
    ("f16", (128, 128), (1, 1), 1, True, 16, (1.0, 1.0), [((384, 256, 2048, 1), 0)]),
]
for d_ty, tile, cluster, swizzle, raster_m, interval, scales, problems in FP8_2XACC:
    for mnkl, clusters in problems:
        name = "hopper_fp8_2xacc_gemm.{}.{}x{}.{}x{}.s{}.{}.i{}.{}x{}x{}x{}c{}".format(
            d_ty, *tile, *cluster, swizzle, "m" if raster_m else "n", interval, *mnkl, clusters or "dev")
        sm90(name, functools.partial(hopper_fp8_2xacc_gemm, m=mnkl[0], n=mnkl[1], k=mnkl[2], l=mnkl[3], d_ty=d_ty,
                                     tile=tile, cluster=cluster, swizzle=swizzle, raster_m=raster_m,
                                     interval=interval, scales=scales, clusters=clusters))
# FP8 GEMM with a GELU epilogue: (A, B), C, majors, tile, cluster, swizzle, raster along M, the
# operation, scales, problems with their cluster counts.
FP8_GELU = [
    (("e4m3", "e4m3"), "f16", "kkn", (128, 128), (1, 1), 1, True, "erf", (1.0, 1.0),
     [((256, 256, 256, 1), 0), ((1000, 776, 512, 1), 3)]),
    (("e4m3", "e4m3"), "f16", "kkn", (128, 128), (1, 1), 1, True, "erf", (0.75, 1.25),
     [((256, 256, 256, 1), 0), ((2048, 1024, 768, 2), 0)]),
    (("e4m3", "e5m2"), "bf16", "kkn", (128, 256), (2, 1), 2, True, "poly11", (0.5, 1.0),
     [((256, 256, 256, 1), 0), ((1000, 776, 512, 1), 3)]),
    (("f16", "f16"), "f32", "mnm", (64, 128), (1, 2), 1, False, "erf", (1.0, 1.0), [((256, 256, 256, 1), 0)]),
    (("e5m2", "e5m2"), "f16", "kkn", (128, 64), (2, 2), 1, True, "poly11", (2.0, 1.0),
     [((256, 256, 256, 1), 0), ((1000, 776, 512, 1), 0)]),
]
for ab, c_ty, majors, tile, cluster, swizzle, raster_m, op, scales, problems in FP8_GELU:
    for mnkl, clusters in problems:
        name = "hopper_fp8_gelu_gemm.{}.{}.{}.{}x{}.{}x{}.s{}.{}.{}.{}.{}x{}x{}x{}c{}".format(
            ab[0] if ab[0] == ab[1] else "x".join(ab), c_ty, majors, *tile, *cluster, swizzle,
            "m" if raster_m else "n", op, "x".join(f"{s:g}" for s in scales), *mnkl, clusters or "dev")
        sm90(name, functools.partial(hopper_fp8_gelu_gemm, m=mnkl[0], n=mnkl[1], k=mnkl[2], l=mnkl[3], ab=ab,
                                     c_ty=c_ty, majors=majors, tile=tile, cluster=cluster, swizzle=swizzle,
                                     raster_m=raster_m, op=op, scales=scales, clusters=clusters))
# Grouped GEMM: (A, B), accumulator, C, majors, tile, cluster, tensor-map update mode, sets of
# groups (M, N, K), each contiguous extent a multiple of 16 bytes (the example's alignment
# check). The device's cluster count throughout.
GROUP_SETS = {
    "ragged": [(256, 192, 64), (48, 128, 192), (136, 72, 64)],
    "large": [(1024, 1024, 512), (512, 2048, 256), (1000, 776, 528), (8, 8, 16)],
    "kzero": [(128, 128, 128), (64, 64, 0), (200, 136, 64)],
    "many": [(64 + 8 * (i % 7), 64 + 16 * (i % 5), 32 + 32 * (i % 3)) for i in range(40)],
}
GROUPED = [
    (("f16", "f16"), "f32", "f16", "kkn", (128, 128), (1, 1), "SMEM", ["ragged", "large", "kzero"]),
    (("f16", "f16"), "f32", "f16", "kkn", (128, 128), (1, 1), "GMEM", ["ragged", "large"]),
    (("f16", "f16"), "f32", "f16", "kkn", (128, 256), (2, 1), "SMEM", ["ragged", "large"]),
    (("f16", "f16"), "f32", "f32", "kkn", (128, 128), (1, 2), "GMEM", ["ragged", "large"]),
    (("f16", "f16"), "f32", "f16", "mnm", (64, 64), (2, 2), "SMEM", ["ragged", "large"]),
    (("e4m3", "e4m3"), "f32", "f16", "kkn", (128, 128), (2, 1), "SMEM", ["ragged", "large"]),
    (("i8", "i8"), "i32", "i32", "kkn", (128, 128), (1, 1), "SMEM", ["ragged", "large"]),
    (("f16", "f16"), "f32", "f16", "kkn", (64, 128), (1, 1), "SMEM", ["many"]),
]
for ab, acc, c_ty, majors, tile, cluster, mode, sets in GROUPED:
    for set_name in sets:
        name = "hopper_grouped_gemm.{}.{}.{}.{}.{}x{}.{}x{}.{}.{}".format(
            ab[0] if ab[0] == ab[1] else "x".join(ab), acc, c_ty, majors, *tile, *cluster, mode.lower(), set_name)
        sm90(name, functools.partial(hopper_grouped_gemm, groups=GROUP_SETS[set_name], ab=ab, acc=acc, c_ty=c_ty,
                                     majors=majors, tile=tile, cluster=cluster, mode=mode))


def sm100(name, fn):
    CASES[name] = fn
    NEEDS_SM100.add(name)


# Blackwell tutorial GEMMs: which, problems. fp16_gemm_0 and fp16_gemm_1 store C without
# predicates, so their problems are whole tiles; the warp-specialized ones store it with TMA.
BW_TUTORIALS = [
    ("fp16_gemm_0", [(128, 256, 64), (512, 512, 256), (1024, 1024, 1024)]),
    ("fp16_gemm_1", [(256, 256, 64), (512, 512, 448), (1024, 1024, 1024)]),
    ("fp16_gemm_2", [(256, 256, 128), (1000, 1528, 520), (2048, 2048, 1024)]),
    ("fp16_gemm_3", [(256, 256, 128), (1000, 1528, 520), (2048, 2048, 1024)]),
    ("fp16_gemm_3_1", [(256, 256, 128), (1000, 1528, 520), (2048, 2048, 1024)]),
    ("fp16_gemm_4", [(512, 1024, 128), (1000, 1528, 520), (2048, 2048, 1024)]),
]
for which, problems in BW_TUTORIALS:
    for mnk in problems:
        sm100("blackwell_fp16_gemm.{}.{}x{}x{}".format(which, *mnk),
              functools.partial(blackwell_fp16_gemm, which=which, m=mnk[0], n=mnk[1], k=mnk[2]))
# Blackwell dense GEMM: C type, C major, CTA pair, tile, cluster, problems (N and K multiples of 8).
BW_DENSE = [
    ("f16", "n", False, (128, 128), (1, 1), [(128, 128, 64), (200, 136, 200), (1000, 776, 520), (2048, 2048, 1024)]),
    ("f32", "n", False, (128, 128), (1, 1), [(128, 128, 64), (1000, 776, 520)]),
    ("f16", "m", False, (128, 128), (1, 1), [(136, 72, 72), (1024, 512, 256)]),
    ("f16", "n", True, (256, 128), (2, 1), [(256, 128, 64), (264, 264, 136), (1000, 776, 520), (2048, 2048, 1024)]),
    ("f32", "n", True, (256, 128), (2, 1), [(256, 128, 64), (1000, 776, 520)]),
    ("f16", "m", True, (256, 128), (2, 1), [(256, 128, 64), (1024, 512, 256)]),
    ("f16", "n", True, (256, 128), (2, 2), [(256, 256, 64), (1000, 776, 520), (2048, 2048, 1024)]),
    ("f32", "n", True, (256, 128), (2, 2), [(256, 256, 64), (1000, 1528, 520)]),
]
for c_ty, c_major, two, tile, cluster, problems in BW_DENSE:
    for mnk in problems:
        name = "blackwell_dense_gemm.{}.{}.{}.{}x{}.{}x{}.{}x{}x{}".format(
            c_ty, c_major, "2cta" if two else "1cta", *tile, *cluster, *mnk)
        sm100(name, functools.partial(blackwell_dense_gemm, m=mnk[0], n=mnk[1], k=mnk[2], c_ty=c_ty,
                                      c_major=c_major, use_2cta=two, tile=tile, cluster=cluster))
# cute_ext persistent GEMM: tile, CTA pair, cluster, fallback cluster, swizzle, raster along M,
# problems (the port's configurations ONE_SM, TWO_SM, TWO_SM_MULTICAST, ONE_SM_FALLBACK).
CUTE_EXT_PERSISTENT = [
    ((128, 64), False, (1, 1), None, 1, True, [(256, 128, 128), (1000, 776, 520), (2048, 2048, 1024)]),
    ((256, 64), True, (2, 1), None, 1, True, [(256, 128, 128), (1000, 776, 520)]),
    ((256, 64), True, (2, 2), None, 1, True, [(256, 128, 128), (1000, 776, 520)]),
    ((128, 64), False, (1, 2), (1, 1), 2, False, [(200, 104, 72), (1000, 776, 520)]),
]
for tile, two, cluster, fallback, swizzle, raster_m, problems in CUTE_EXT_PERSISTENT:
    for mnk in problems:
        name = "cute_ext_dense_gemm_persistent.{}x{}.{}.{}x{}.{}.s{}.{}.{}x{}x{}".format(
            *tile, "2cta" if two else "1cta", *cluster, "f{}x{}".format(*fallback) if fallback else "nf", swizzle,
            "m" if raster_m else "n", *mnk)
        sm100(name, functools.partial(cute_ext_dense_gemm_persistent, m=mnk[0], n=mnk[1], k=mnk[2], tile=tile,
                                      use_2cta=two, cluster=cluster, fallback=fallback, swizzle=swizzle,
                                      raster_m=raster_m))

# NVFP4 tutorial GEMM (nvfp4_gemm_0.py): whole (128, 256, 256) tiles, as the tutorial requires.
for mnk in [(128, 256, 256), (256, 512, 512), (1024, 1024, 2048)]:
    sm100("blackwell_nvfp4_gemm.e4m3.{}x{}x{}".format(*mnk),
          functools.partial(blackwell_nvfp4_gemm, m=mnk[0], n=mnk[1], k=mnk[2]))

# NVFP4 with UE8M0 scale factors: the same tutorial kernel, its module-level scale-factor type changed.
for mnk in [(128, 256, 256), (256, 512, 512), (1024, 1024, 2048)]:
    sm100("blackwell_nvfp4_gemm.ue8m0.{}x{}x{}".format(*mnk),
          functools.partial(blackwell_nvfp4_gemm, m=mnk[0], n=mnk[1], k=mnk[2], sf="ue8m0"))

# Mixed-input GEMM: A major, CTA pair, MMA tile (M, N, K), cluster, scale granularity along K,
# the modes ("convert": the port's convert-only kernel, scaled by ones in the example), problems
# (whole tiles: the port builds its kernel for a fixed size).
BW_MIXED = [
    ("k", False, (128, 64, 64), (1, 1), 128, ("scale", "convert"), [(128, 64, 256), (256, 192, 512), (512, 256, 1024)]),
    ("m", False, (128, 64, 64), (1, 1), 128, ("scale", "convert"), [(128, 64, 256), (256, 192, 512), (512, 256, 1024)]),
    ("k", False, (128, 128, 64), (1, 1), 256, ("scale",), [(128, 128, 512), (384, 256, 1024)]),
    ("m", False, (128, 128, 64), (1, 1), 256, ("scale",), [(128, 128, 512), (384, 256, 1024)]),
    ("m", True, (256, 64, 64), (2, 1), 128, ("scale", "convert"), [(256, 64, 256), (512, 192, 512), (768, 256, 1024)]),
    ("m", True, (256, 128, 64), (2, 1), 256, ("scale",), [(256, 128, 512), (512, 256, 1024)]),
]
for a_major, two, tile, cluster, gk, modes, problems in BW_MIXED:
    for mode in modes:
        for mnk in problems:
            name = "blackwell_mixed_input_gemm.{}.{}.{}.{}.{}x{}.g{}.{}x{}x{}".format(
                mode, a_major, "2cta" if two else "1cta", "x".join(map(str, tile)), *cluster, gk, *mnk)
            sm100(name, functools.partial(blackwell_mixed_input_gemm, m=mnk[0], n=mnk[1], k=mnk[2], mode=mode,
                                          a_major=a_major, gk=gk, two_cta=two, tile=tile, cluster=cluster))

# The EFC GEMMs. The configurations are the port's: tile, CTA pair, cluster.
EFC_CONFIGS = {
    "1cta": ((128, 128), False, (1, 1)),
    "2cta": ((256, 128), True, (2, 1)),
    "2cta_mc": ((256, 128), True, (2, 2)),
}


def efc_cases(group, make, variants):
    """Register a case for each (tag, config, major, problem, kwargs) of `variants`."""
    for tag, cfg, major, mnk, kwargs in variants:
        tile, two, cluster = EFC_CONFIGS[cfg]
        name = "{}.{}.{}.{}.{}x{}x{}".format(group, tag, major, cfg, *mnk)
        sm100(name, functools.partial(make, m=mnk[0], n=mnk[1], k=mnk[2], tile=tile, two_cta=two, cluster=cluster,
                                      cd_major=major, **kwargs))


# custom_epilogue_dense_gemm: the element types of C, D, X and Y, and (alpha, beta, x_factor).
CUSTOM_TYPES = {
    "f32": (("f32",) * 4, (0.75, -1.5, 0.3)),
    "f16": (("f16",) * 4, (2.0, 1.0, 3.0)),
    "mix": (("bf16", "f32", "f16", "bf16"), (1.5, 0.5, -2.0)),
}
efc_cases("custom_epilogue_dense_gemm", custom_epilogue_dense_gemm, [
    (t, cfg, major, mnk, dict(types=CUSTOM_TYPES[t][0], scalars=CUSTOM_TYPES[t][1]))
    for t, cfg, major, mnks in [
        ("f32", "1cta", "n", [(128, 128, 64), (200, 136, 200), (1000, 776, 520)]),
        ("f32", "2cta", "n", [(264, 264, 136), (1000, 776, 520)]),
        ("f32", "2cta_mc", "n", [(264, 264, 136), (1000, 776, 520)]),
        ("f16", "1cta", "n", [(128, 128, 64), (200, 136, 200), (1000, 776, 520)]),
        ("f16", "2cta", "n", [(264, 264, 136), (1000, 776, 520)]),
        ("f16", "2cta_mc", "n", [(264, 264, 136)]),
        ("f16", "1cta", "m", [(200, 136, 200)]),
        ("f16", "2cta", "m", [(264, 264, 136)]),
        ("mix", "1cta", "n", [(200, 136, 200)]),
        ("mix", "2cta", "n", [(264, 264, 136)]),
    ] for mnk in mnks])

# activation_custom_epilogue_dense_gemm: the element types of C, Aux and D, and (alpha, beta, bias,
# scale_a, scale_b, scale_c, leaky_relu_alpha).
ACTIVATIONS = ["identity", "relu", "leaky_relu", "tanh", "sigmoid", "silu", "hardswish", "gelu"]
ACT_TYPES = {"f16": ("f16",) * 3, "f32": ("f32",) * 3, "mix": ("bf16", "f32", "f16")}
ACT_SCALARS = (0.5, 0.75, 0.25, 1.5, 0.5, 1.25, 0.1)
efc_cases("activation_custom_epilogue_dense_gemm", activation_custom_epilogue_dense_gemm, [
    (f"{act}.{t}", cfg, major, mnk, dict(activation=act, types=ACT_TYPES[t], scalars=ACT_SCALARS))
    for act, t, cfg, major, mnk in (
        [(a, "f16", "1cta", "n", (200, 136, 128)) for a in ACTIVATIONS]
        + [(a, "f32", "1cta", "n", (136, 128, 64)) for a in ACTIVATIONS]
        + [(a, "f16", "2cta", "n", (264, 264, 136)) for a in ("relu", "silu", "leaky_relu")]
        + [(a, "f16", "2cta_mc", "n", (1000, 776, 520)) for a in ("gelu", "tanh")]
        + [(a, "f16", "1cta", "m", (200, 136, 128)) for a in ("relu", "gelu", "leaky_relu")]
        + [(a, "mix", "1cta", "n", (200, 136, 128)) for a in ("relu", "sigmoid")])])

# synthetic_custom_epilogue_dense_gemm: the number of read and written tensors, their type, (alpha, beta).
SYNTH_SCALARS = {"f32": (2.0, 1.0), "f16": (0.5, 1.0), "bf16": (0.5, -1.0)}
efc_cases("synthetic_custom_epilogue_dense_gemm", synthetic_custom_epilogue_dense_gemm, [
    (f"r{r}w{w}.{t}", cfg, major, mnk, dict(reads=r, writes=w, t_ty=t, scalars=SYNTH_SCALARS[t]))
    for r, w, t, cfg, major, mnk in [
        (0, 1, "f32", "1cta", "n", (200, 136, 128)),
        (1, 1, "f32", "1cta", "n", (200, 136, 128)),
        (2, 3, "f32", "1cta", "n", (200, 136, 128)),
        (3, 2, "f32", "1cta", "n", (200, 136, 128)),
        (2, 3, "f32", "1cta", "n", (1000, 776, 520)),
        (1, 1, "f32", "2cta", "n", (264, 264, 136)),
        (2, 3, "f32", "2cta", "n", (264, 264, 136)),
        (2, 1, "f32", "2cta_mc", "n", (264, 264, 136)),
        (1, 1, "f16", "1cta", "n", (200, 136, 128)),
        (2, 2, "f16", "1cta", "n", (200, 136, 128)),
        (2, 3, "f16", "2cta", "n", (264, 264, 136)),
        (1, 1, "f16", "1cta", "m", (200, 136, 128)),
        (1, 2, "bf16", "1cta", "n", (200, 136, 128)),
        (2, 1, "bf16", "2cta_mc", "n", (264, 264, 136)),
    ]])

# The cases that stop at the compile with `--compile-only`: those that call `compile_` and `launch_`.
COMPILE_ONLY_OK = {n for n in NEEDS_SM100 if n.startswith(("blackwell_nvfp4_gemm.", "blackwell_mixed_input_gemm.",
                                                           "custom_epilogue_", "activation_custom_",
                                                           "synthetic_custom_"))}


def main():
    global EXAMPLES, COMPILE_ONLY
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--examples", required=True, help="examples/python/CuTeDSL of a CUTLASS checkout")
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--list", action="store_true", help="print the names of the cases, record nothing")
    ap.add_argument("--compile-only", metavar="ARCH", help="trace and compile the cases that can (see the "
                    "top of this file) for ARCH (sm_100a) and stop before the launch; records nothing")
    ap.add_argument("out")
    ap.add_argument("cases", nargs="*", help="case names, or prefixes of them")
    a = ap.parse_args()
    EXAMPLES = os.path.abspath(a.examples)
    sys.modules.setdefault("pytest", _Stub("pytest"))
    names = [n for n in CASES if not a.cases or any(n == c or n.startswith(c + ".") for c in a.cases)]
    if not names:
        sys.exit("no case matches")
    if a.list:
        print("\n".join(names))
        return
    major = torch.cuda.get_device_capability()[0]
    if a.compile_only:
        COMPILE_ONLY = a.compile_only
        major = 10  # the cases that need sm_100 are the ones this is for
        skipped = [n for n in names if n not in COMPILE_ONLY_OK]
        if skipped:
            print(f"skipping {len(skipped)} cases that cannot stop at the compile")
        names = [n for n in names if n in COMPILE_ONLY_OK]
        if not names:
            sys.exit("no case that can stop at the compile matches")
    skip = {
        "sm_90": [n for n in names if n in NEEDS_SM90 and (major < 9 or major > 9 and n.startswith("hopper_"))],
        "sm_100": [n for n in names if n in NEEDS_SM100 and major < 10],
    }
    for arch, skipped in skip.items():
        if skipped:
            print(f"skipping {len(skipped)} cases that need {arch}")
        names = [n for n in names if n not in skipped]
    failed = 0
    for i, name in enumerate(names):
        # Each case's inputs depend only on the seed and the case's name.
        gen = torch.Generator().manual_seed(a.seed + sum(ord(ch) * (j + 1) for j, ch in enumerate(name)))
        try:
            case = CASES[name](gen)
            if COMPILE_ONLY:
                print(f"{name:<45} compiled for {COMPILE_ONLY}", flush=True)
            else:
                case.write(os.path.join(a.out, name))
                print(f"{name:<45} recorded", flush=True)
        except Exception as e:
            failed += 1
            print(f"{name:<45} FAILED: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", flush=True)
            traceback.print_exc(file=sys.stderr)
    print(f"{len(names) - failed} of {len(names)} cases {'compiled' if COMPILE_ONLY else 'recorded'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
