# SPDX-License-Identifier: MIT OR Apache-2.0
"""cute-rs TVM-FFI functions called through the real ``tvm_ffi`` package on torch CUDA tensors.

    python check_tvm_ffi.py <libbindings_check.so> <libtvm_ffi_module.so> [<libtvm_ffi_add.so>]

Environment for the kernels' first call: CUTE_MLIR_OPT (path of mlir-opt).
"""

import ctypes
import sys

import numpy as np
import torch
import tvm_ffi

from checklib import check, finish, raises

bc_path = sys.argv[1]
module_path = sys.argv[2] if len(sys.argv) > 2 else None
add_path = sys.argv[3] if len(sys.argv) > 3 else None

print("tvm_ffi", getattr(tvm_ffi, "__version__", "?"), "torch", torch.__version__, "device", torch.cuda.get_device_name(0))

# The library registers `bc.add2d` and `bc.affine` when it is loaded (tvm_ffi_register_on_load!).
mod = tvm_ffi.load_module(bc_path)
dev = "cuda"


def rand(*shape, dtype=torch.float32):
    return torch.randn(*shape, device=dev, dtype=torch.float32).to(dtype)


def affine_ref(x, alpha, negate, shift):
    v = np.float32(alpha) * x + np.float32(shift)
    return -v if negate else v


@check("add2d: row-major 2-D tensors of several shapes match torch")
def _():
    for m, n in [(1, 7), (3, 5), (64, 33), (257, 129), (1000, 1000)]:
        a, b = rand(m, n), rand(m, n)
        c = torch.zeros(m, n, device=dev)
        mod.add2d(a, b, c)
        torch.cuda.synchronize()
        assert torch.equal(c, a + b), (m, n)


@check("add2d: a (1, 1) tensor has no leading dimension to deduce (as mark_layout_dynamic)")
def _():
    one = rand(1, 1)
    msg = raises(ValueError, mod.add2d, one, one, one.clone(), contains=("argument 0", "leading dimension"))
    return msg.split(": ")[-1][:120]


@check("add2d: a (5, 1) tensor (both strides 1) is computed correctly")
def _():
    a, b = rand(5, 1), rand(5, 1)
    c = torch.zeros(5, 1, device=dev)
    mod.add2d(a, b, c)
    torch.cuda.synchronize()
    assert torch.equal(c, a + b)


@check("add2d: row-strided views (the row stride is a runtime value)")
def _():
    big_a, big_b, big_c = rand(40, 64), rand(40, 64), torch.zeros(40, 64, device=dev)
    a, b, c = big_a[:, :48], big_b[:, :48], big_c[:, :48]
    assert a.stride() == (64, 1)
    mod.add2d(a, b, c)
    torch.cuda.synchronize()
    assert torch.equal(big_c[:, :48], big_a[:, :48] + big_b[:, :48])
    assert float(big_c[:, 48:].abs().sum()) == 0.0, "wrote outside the view"


@check("add2d: a tensor with a nonzero storage offset")
def _():
    base = rand(5000)
    a = base[100:100 + 12].view(3, 4)
    b, c = rand(3, 4), torch.zeros(3, 4, device=dev)
    mod.add2d(a, b, c)
    torch.cuda.synchronize()
    assert torch.equal(c, a + b)


@check("affine: float, bool and int arguments (every combination of the bool)")
def _():
    x = rand(1000)
    for alpha, negate, shift in [(2.5, False, 3), (2.5, True, 3), (-0.5, False, -7), (0.0, True, 0)]:
        y = torch.zeros_like(x)
        mod.affine(x, y, alpha, negate, shift)
        torch.cuda.synchronize()
        ref = affine_ref(x.cpu().numpy(), alpha, negate, shift)
        np.testing.assert_allclose(y.cpu().numpy(), ref, rtol=1e-6, atol=1e-6)


@check("affine: an int where a float is expected, and a bool where an int is")
def _():
    x = rand(64)
    y = torch.zeros_like(x)
    mod.affine(x, y, 2, False, True)
    torch.cuda.synchronize()
    np.testing.assert_allclose(y.cpu().numpy(), 2 * x.cpu().numpy() + 1, rtol=1e-6)


@check("affine: numpy scalars as arguments")
def _():
    x = rand(64)
    y = torch.zeros_like(x)
    try:
        mod.affine(x, y, np.float32(1.5), np.bool_(True), np.int32(2))
    except Exception as e:  # noqa: BLE001
        return f"refused by tvm_ffi or the binding: {type(e).__name__}: {e}"
    torch.cuda.synchronize()
    np.testing.assert_allclose(y.cpu().numpy(), -(1.5 * x.cpu().numpy() + 2), rtol=1e-6)
    return "accepted"


@check("affine: zero-length tensors")
def _():
    x, y = rand(0), rand(0)
    try:
        mod.affine(x, y, 1.0, False, 0)
    except ValueError as e:
        return f"refused: {e}"
    torch.cuda.synchronize()
    return "accepted"


@check("errors: wrong element type is a ValueError naming the argument")
def _():
    a, b = rand(8, 8), rand(8, 8)
    for bad in (a.half(), a.double(), a.int()):
        raises(ValueError, mod.add2d, bad, b, torch.zeros(8, 8, device=dev), contains=("argument 0", "`a`"))


@check("errors: a CPU tensor is a ValueError")
def _():
    a = rand(8, 8)
    raises(ValueError, mod.add2d, a.cpu(), a, a.clone(), contains=("argument 0", "cpu", "CUDA"))


@check("errors: mismatched shapes between tensors")
def _():
    a, b, c = rand(8, 8), rand(8, 9), torch.zeros(8, 8, device=dev)
    raises(ValueError, mod.add2d, a, b, c, contains=("argument 1",))


@check("errors: last stride not 1 (a transposed view)")
def _():
    a, b, c = rand(8, 16), rand(16, 8), torch.zeros(16, 8, device=dev)
    raises(ValueError, mod.add2d, a.t(), b, c, contains=("argument 0",))


@check("errors: wrong rank")
def _():
    a = rand(8)
    raises((ValueError, TypeError), mod.add2d, a, a, a)


@check("errors: wrong argument count, and a non-tensor where a tensor goes")
def _():
    a, b, c = rand(4, 4), rand(4, 4), rand(4, 4)
    raises(TypeError, mod.add2d, a, b)
    raises(TypeError, mod.add2d, a, b, c, c)
    raises(TypeError, mod.add2d, a, b, 3, contains=("argument 2",))
    raises(TypeError, mod.add2d, a, b, None, contains=("argument 2",))
    raises(TypeError, mod.add2d, a, b, "text", contains=("argument 2",))


@check("errors: scalar of the wrong kind or out of range")
def _():
    x = rand(8)
    y = torch.zeros_like(x)
    raises(TypeError, mod.affine, x, y, "2.0", False, 1, contains=("argument 2",))
    raises(TypeError, mod.affine, x, y, 2.0, 1.5, 1, contains=("argument 3",))
    raises(TypeError, mod.affine, x, y, 2.0, False, 1.5, contains=("argument 4",))
    raises(ValueError, mod.affine, x, y, 2.0, False, 2**40, contains=("argument 4", "does not fit"))
    raises(ValueError, mod.affine, x, y, 2.0, False, -(2**31) - 1, contains=("does not fit",))


@check("errors: the message carries the function signature")
def _():
    a = rand(4, 4)
    msg = raises(ValueError, mod.add2d, a.half(), a, a)
    assert "add2d(a: Tensor, b: Tensor, c: Tensor)" in msg, msg
    return msg[:160]


@check("errors: the exception can be caught and the function called again")
def _():
    a, b, c = rand(4, 4), rand(4, 4), torch.zeros(4, 4, device=dev)
    for _ in range(3):
        raises(ValueError, mod.add2d, a.half(), b, c)
        mod.add2d(a, b, c)
        torch.cuda.synchronize()
        assert torch.equal(c, a + b)


def non_blocking_stream():
    """A CUDA stream that does not synchronise with the legacy default stream (torch's own
    side streams do, so on them a launch on the wrong stream would still come out ordered)."""
    libcuda = ctypes.CDLL("libcuda.so.1")
    handle = ctypes.c_void_p()
    assert libcuda.cuStreamCreate(ctypes.byref(handle), 1) == 0  # CU_STREAM_NON_BLOCKING
    return torch.cuda.ExternalStream(handle.value)


def busy_side_stream_call(call_on_side_stream):
    """Queue a long sleep and a fill of x on a side stream, then run affine(x, y) either on that
    stream or on the default one. Returns (y after everything finished, whether the side
    stream was still busy when the call returned)."""
    s = non_blocking_stream()
    x = torch.zeros(1 << 20, device=dev)
    y = torch.zeros(1 << 20, device=dev)
    # Warm up the sleep and fill on this stream and the first-call costs of the function, so
    # that the host is not held up while the real work is queued.
    with torch.cuda.stream(s):
        torch.cuda._sleep(1000)
        x.fill_(0.0)
    mod.affine(x, y, 1.0, False, 0)
    s.synchronize()
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        torch.cuda._sleep(300_000_000)
        x.fill_(3.0)
        if call_on_side_stream:
            mod.affine(x, y, 2.0, False, 1)
    if not call_on_side_stream:
        mod.affine(x, y, 2.0, False, 1)
    still_busy = not s.query()
    s.synchronize()
    torch.cuda.synchronize()
    return y, still_busy


@check("stream: the call runs on the framework's current stream, behind that stream's earlier work")
def _():
    y, still_busy = busy_side_stream_call(True)
    assert still_busy, "the side stream finished before the call returned: the check proves nothing"
    assert float(y.min()) == 7.0 and float(y.max()) == 7.0, (float(y.min()), float(y.max()))


@check("stream: the same check fails for a call made on the default stream (it can tell)")
def _():
    y, still_busy = busy_side_stream_call(False)
    assert still_busy
    assert float(y.max()) == 1.0, float(y.max())  # ran at once on zeros, not behind the fill


@check("stream: two different side streams in turn")
def _():
    for _ in range(2):
        y, still_busy = busy_side_stream_call(True)
        assert still_busy and float(y.min()) == 7.0


@check("stream: the default stream, after work on a side stream has been waited for")
def _():
    s = non_blocking_stream()
    x = torch.zeros(4096, device=dev)
    y = torch.zeros(4096, device=dev)
    torch.cuda.synchronize()
    with torch.cuda.stream(s):
        x.fill_(5.0)
    s.synchronize()
    mod.affine(x, y, 1.0, False, 0)  # no stream context: the default stream
    torch.cuda.synchronize()
    assert float(y.min()) == 5.0


@check("stream: a CUDA graph capture of a call")
def _():
    x = rand(1024)
    y = torch.zeros_like(x)
    mod.affine(x, y, 1.0, False, 0)  # warm up: the kernel is built on the first call
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        mod.affine(x, y, 2.0, False, 1)
    x.copy_(torch.arange(1024, device=dev, dtype=torch.float32))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(y, 2 * x + 1)


@check("dlpack: a jax array on the GPU passed straight to the function")
def _():
    import jax
    import jax.numpy as jnp

    x = jnp.arange(256, dtype=jnp.float32)
    y = torch.zeros(256, device=dev)
    try:
        mod.affine(x, y, 1.0, False, 1)
    except Exception as e:  # noqa: BLE001
        return f"not accepted by tvm_ffi: {type(e).__name__}: {str(e)[:120]}"
    torch.cuda.synchronize()
    assert torch.equal(y, torch.arange(256, device=dev, dtype=torch.float32) + 1)
    return "accepted"


@check("dlpack: a numpy CPU array is refused as a CPU tensor")
def _():
    a = np.zeros((4, 4), dtype=np.float32)
    raises((ValueError, TypeError), mod.add2d, a, a, a)


@check("global functions: bc.add2d is registered at load time and callable")
def _():
    f = tvm_ffi.get_global_func("bc.add2d")
    a, b, c = rand(5, 6), rand(5, 6), torch.zeros(5, 6, device=dev)
    f(a, b, c)
    torch.cuda.synchronize()
    assert torch.equal(c, a + b)


@check("global functions: cute_tvm_ffi_register_all() reports 0 failures and bc.affine works")
def _():
    lib = ctypes.CDLL(bc_path)
    lib.cute_tvm_ffi_register_all.restype = ctypes.c_int
    assert lib.cute_tvm_ffi_register_all() == 0
    f = tvm_ffi.get_global_func("bc.affine")
    x, y = rand(16), torch.zeros(16, device=dev)
    f(x, y, 2.0, True, 1)
    torch.cuda.synchronize()
    np.testing.assert_allclose(y.cpu().numpy(), -(2 * x.cpu().numpy() + 1), rtol=1e-6)


@check("global functions: an error raised from a global function reaches Python")
def _():
    f = tvm_ffi.get_global_func("bc.add2d")
    a = rand(4, 4)
    raises(ValueError, f, a.half(), a, a)


if add_path:

    @check("tvm_ffi_add.so: add_one and add_one_static (the tutorials' functions)")
    def _():
        m = tvm_ffi.load_module(add_path)
        a = torch.arange(10, dtype=torch.float32, device=dev)
        b = torch.zeros(10, device=dev)
        m.add_one(a, b)
        torch.cuda.synchronize()
        assert torch.equal(b, a + 1)
        b.zero_()
        m.add_one_static(a, b)
        torch.cuda.synchronize()
        assert torch.equal(b, a + 1)
        raises(ValueError, m.add_one_static, torch.arange(5, dtype=torch.float32, device=dev), b, contains=("argument 0 (`a`)",))
        raises(ValueError, m.add_one, a.half(), b)
        raises(ValueError, m.add_one, a.cpu(), b)
        raises(TypeError, m.add_one, a, 3)
        raises(TypeError, m.add_one, a)


if module_path:

    @check("module of two kernels: the second function sees the first's globals; one module load")
    def _():
        m = tvm_ffi.load_module(module_path)
        loads = ctypes.CDLL(module_path).cute_rs_tvm_ffi_module_loads
        loads.restype = ctypes.c_uint64
        a = rand(100)
        b = torch.zeros(100, device=dev)
        before = loads()
        m.mk_stash(a)
        m.mk_unstash(b)
        torch.cuda.synchronize()
        np.testing.assert_allclose(b.cpu().numpy(), 2 * a.cpu().numpy() + 1, rtol=1e-6)
        after = loads()
        assert after - before == 1, f"module loads {before} -> {after}"
        # More calls and a different length: still the same load.
        a2, b2 = rand(7), torch.zeros(7, device=dev)
        m.mk_stash(a2)
        m.mk_unstash(b2)
        torch.cuda.synchronize()
        np.testing.assert_allclose(b2.cpu().numpy(), 2 * a2.cpu().numpy() + 1, rtol=1e-6)
        assert loads() == after
        return f"loads {before} -> {loads()}"


@check("threads: calls from several Python threads (each builds its own callable)")
def _():
    import threading

    errors = []

    def work(seed):
        try:
            torch.manual_seed(seed)
            for _ in range(3):
                a, b, c = rand(33, 17), rand(33, 17), torch.zeros(33, 17, device=dev)
                mod.add2d(a, b, c)
                torch.cuda.synchronize()
                assert torch.equal(c, a + b)
        except BaseException as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")

    ts = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors, errors


finish("tvm_ffi")
