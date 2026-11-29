# SPDX-License-Identifier: MIT OR Apache-2.0
"""cute-rs XLA FFI targets called through the real ``jax.ffi`` (``register_ffi_target`` and
``ffi_call``) on GPU arrays.

    PYTHONPATH=<repo>/python python check_jax.py <libbindings_check.so> [nograph]

``nograph`` registers and calls the handler that does not declare command-buffer
compatibility. XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL
lets XLA capture the compatible handler into CUDA graphs.

Environment for the kernels' first call: CUTE_MLIR_OPT (path of mlir-opt).
"""

import ctypes
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

import cute_rs_jax as cj
from checklib import check, finish, raises

path = sys.argv[1]
GRAPH = not (len(sys.argv) > 2 and sys.argv[2] == "nograph")

print("jax", jax.__version__, "devices", jax.devices())
assert jax.devices()[0].platform == "gpu", jax.devices()

lib = cj.register_ffi(path, allow_cuda_graph=GRAPH)
print("ffi target:", cj.get_cutlass_call_ffi_name(GRAPH), "XLA_FLAGS:", os.environ.get("XLA_FLAGS", ""))


def cutlass_call(*args, **kwargs):
    return cj.cutlass_call(*args, allow_cuda_graph=GRAPH, **kwargs)



def launch_stats():
    """(kernel launches by the handler, launches made while XLA's stream was capturing a graph)."""
    out = (ctypes.c_uint64 * 2)()
    lib.cute_rs_launch_stats(out)
    return out[0], out[1]


def command_buffers_flag():
    """True or False when XLA_FLAGS sets which commands go into command buffers (True if it
    names CUSTOM_CALL), None when it does not (XLA's default for this jaxlib applies)."""
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split() if f.startswith("--xla_gpu_enable_command_buffer=")]
    return ("CUSTOM_CALL" in flags[-1]) if flags else None


def rand(*shape, dtype=np.float32, seed=0):
    return jnp.asarray(np.random.default_rng(seed).standard_normal(shape).astype(dtype))


def affine_ref(x, alpha, negate, shift):
    v = np.float32(alpha) * np.asarray(x) + np.float32(shift)
    return -v if negate else v


def sds(shape, dtype=jnp.float32):
    return jax.ShapeDtypeStruct(shape, dtype)


@check("add2d under jit: several shapes match numpy")
def _():
    for m, n in [(1, 7), (3, 5), (64, 33), (257, 129), (1000, 1000)]:
        a, b = rand(m, n, seed=1), rand(m, n, seed=2)
        f = jax.jit(cutlass_call("add2d", sds((m, n))))
        out = f(a, b)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(a) + np.asarray(b))


@check("add2d: a (1, 1) array has no leading dimension to deduce (as mark_layout_dynamic)")
def _():
    one = rand(1, 1, seed=30)
    f = jax.jit(cutlass_call("add2d", sds((1, 1))))
    msg = raises(Exception, lambda: f(one, one).block_until_ready(), contains=("add2d", "leading dimension"))
    return msg.split(": ")[-1][:120]


@check("add2d: called without jit (op-by-op)")
def _():
    a, b = rand(8, 8, seed=3), rand(8, 8, seed=4)
    out = cutlass_call("add2d", sds((8, 8)))(a, b)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(a) + np.asarray(b))


@check("affine: float, bool and int attributes (every combination of the bool)")
def _():
    x = rand(1000, seed=5)
    for alpha, negate, shift in [(2.5, False, 3), (2.5, True, 3), (-0.5, False, -7), (0.0, True, 0)]:
        f = jax.jit(cutlass_call("affine", sds((1000,)), alpha=alpha, negate=negate, shift=shift))
        np.testing.assert_allclose(np.asarray(f(x)), affine_ref(x, alpha, negate, shift), rtol=1e-6, atol=1e-6)


@check("affine: attribute types as JAX lowers them (numpy scalars of several widths)")
def _():
    x = rand(64, seed=6)
    for alpha, negate, shift in [
        (np.float32(1.5), np.bool_(True), np.int32(2)),
        (np.float64(1.5), True, np.int64(2)),
        (np.float32(1.5), False, np.int8(2)),
    ]:
        f = jax.jit(cutlass_call("affine", sds((64,)), alpha=alpha, negate=negate, shift=shift))
        np.testing.assert_allclose(np.asarray(f(x)), affine_ref(x, float(alpha), bool(negate), int(shift)), rtol=1e-6)


@check("different attribute values give different results in one process (cache keyed by spec)")
def _():
    x = rand(32, seed=7)
    for shift in range(4):
        f = jax.jit(cutlass_call("affine", sds((32,)), alpha=1.0, negate=False, shift=shift))
        np.testing.assert_allclose(np.asarray(f(x)), np.asarray(x) + shift, rtol=1e-6)


@check("a chain of XLA ops around the call (the kernel runs on XLA's stream, in order)")
def _():
    n = 1 << 22
    x = rand(n, seed=8)
    call = cutlass_call("affine", sds((n,)), alpha=2.0, negate=False, shift=1)

    @jax.jit
    def f(x):
        h = jnp.sin(x) * jnp.cos(x) + x * x
        h = jnp.tanh(h) + jnp.exp(-h * h)
        y = call(h)
        return jnp.sqrt(jnp.abs(y)) + y

    h = np.sin(np.asarray(x)) * np.cos(np.asarray(x)) + np.asarray(x) ** 2
    h = np.tanh(h) + np.exp(-h * h)
    y = 2.0 * h + 1
    ref = np.sqrt(np.abs(y)) + y
    np.testing.assert_allclose(np.asarray(f(x)), ref, rtol=1e-4, atol=1e-4)


@check("repeated calls and a different shape (new compile per call spec)")
def _():
    for n in (100, 100, 5000, 100):
        x = rand(n, seed=n)
        f = jax.jit(cutlass_call("affine", sds((n,)), alpha=3.0, negate=True, shift=0))
        np.testing.assert_allclose(np.asarray(f(x)), -3.0 * np.asarray(x), rtol=1e-6)


@check("input_output_aliases with donation: the output is the input's memory")
def _():
    x = rand(4096, seed=9)
    ref = np.asarray(x) + 2
    f = jax.jit(
        cutlass_call("affine", sds((4096,)), alpha=1.0, negate=False, shift=2, input_output_aliases={0: 0}),
        donate_argnums=0,
    )
    out = f(x)
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-6)


@check("input_output_aliases without donation (XLA copies the input first)")
def _():
    x = rand(512, seed=10)
    f = jax.jit(cutlass_call("affine", sds((512,)), alpha=1.0, negate=False, shift=2, input_output_aliases={0: 0}))
    np.testing.assert_allclose(np.asarray(f(x)), np.asarray(x) + 2, rtol=1e-6)
    np.testing.assert_allclose(np.asarray(x), np.asarray(rand(512, seed=10)))  # x unchanged


@check("column-major input layout: refused with an error naming the argument")
def _():
    a, b = rand(8, 16, seed=11), rand(8, 16, seed=12)
    f = jax.jit(cutlass_call("add2d", sds((8, 16)), input_layouts=[(0, 1), (0, 1)]))
    raises(Exception, lambda: f(a, b).block_until_ready(), contains=("add2d",))


@check("wrong element type: float16 is refused")
def _():
    a, b = rand(8, 8, seed=13).astype(jnp.float16), rand(8, 8, seed=14).astype(jnp.float16)
    f = jax.jit(cutlass_call("add2d", sds((8, 8), jnp.float16)))
    msg = raises(Exception, lambda: f(a, b).block_until_ready(), contains=("add2d",))
    return msg.replace("\n", " ")[:200]


@check("mismatched shapes between arguments is refused")
def _():
    a, b = rand(8, 8, seed=15), rand(8, 9, seed=16)
    f = jax.jit(cutlass_call("add2d", sds((8, 8))))
    msg = raises(Exception, lambda: f(a, b).block_until_ready(), contains=("add2d",))
    return msg.replace("\n", " ")[:200]


@check("wrong number of arguments and an unknown target")
def _():
    a = rand(8, 8, seed=17)
    raises(Exception, lambda: jax.jit(cutlass_call("add2d", sds((8, 8))))(a).block_until_ready(), contains=("add2d",))
    raises(Exception, lambda: jax.jit(cutlass_call("nope", sds((8, 8))))(a).block_until_ready(), contains=("nope",))


@check("after errors the same target still works")
def _():
    a, b = rand(8, 8, seed=18), rand(8, 8, seed=19)
    out = jax.jit(cutlass_call("add2d", sds((8, 8))))(a, b)
    np.testing.assert_array_equal(np.asarray(out), np.asarray(a) + np.asarray(b))


@check("scalar attribute errors: a missing attribute and a wrong type")
def _():
    x = rand(8, seed=20)
    raises(Exception, lambda: jax.jit(cutlass_call("affine", sds((8,)), alpha=1.0))(x).block_until_ready())
    raises(
        Exception,
        lambda: jax.jit(cutlass_call("affine", sds((8,)), alpha=1.0, negate=1.5, shift=1))(x).block_until_ready(),
    )


@check("vmap over the call")
def _():
    x = rand(4, 16, seed=21)
    call = cutlass_call("affine", sds((16,)), alpha=2.0, negate=False, shift=1)
    try:
        out = jax.vmap(call)(x)
    except Exception as e:  # noqa: BLE001
        return f"not supported by ffi_call here: {type(e).__name__}: {str(e)[:100]}"
    np.testing.assert_allclose(np.asarray(out), 2 * np.asarray(x) + 1, rtol=1e-6)
    return "supported"


@check("jax.export of a function with the call (custom call whitelisted)")
def _():
    x = rand(16, seed=22)
    f = jax.jit(cutlass_call("affine", sds((16,)), alpha=2.0, negate=False, shift=1))
    exported = jax.export.export(f, disabled_checks=cj.get_export_disabled_safety_checks())(x)
    assert "cute_rs_cutlass_call" in exported.mlir_module()
    out = exported.call(x)
    np.testing.assert_allclose(np.asarray(out), 2 * np.asarray(x) + 1, rtol=1e-6)


@check("a scan over the call (the handler runs many times inside a while loop)")
def _():
    call = cutlass_call("affine", sds((128,)), alpha=1.0, negate=False, shift=1)

    @jax.jit
    def run(x):
        return jax.lax.fori_loop(0, 20, lambda i, v: call(v), x)

    x = rand(128, seed=23)
    np.testing.assert_allclose(np.asarray(run(x)), np.asarray(x) + 20, rtol=1e-5)


@check("command buffers: two calls (below XLA's minimum graph size), results right with the flags on")
def _():
    call = cutlass_call("affine", sds((1 << 16,)), alpha=1.0, negate=False, shift=1)

    @jax.jit
    def run(x):
        y = jnp.tanh(x)
        y = call(y)
        y = y * 2.0
        return call(y)

    x = rand(1 << 16, seed=31)
    for _ in range(3):
        out = run(x)
    h = np.tanh(np.asarray(x)) + 1
    ref = h * 2 + 1
    np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-5, atol=1e-5)
    return os.environ.get("XLA_FLAGS", "default flags")


@check("command buffers: the handler runs while XLA records the call into a CUDA graph, then not at all")
def _():
    # XLA turns a run of commands into a command buffer only when it has at least
    # --xla_gpu_graph_min_graph_size (default 5) of them, so the function holds six calls.
    calls = 6
    call = cutlass_call("affine", sds((1 << 16,)), alpha=1.0, negate=False, shift=1)

    @jax.jit
    def run(x):
        y = jnp.tanh(x)
        for _ in range(calls):
            y = call(y)
        return y

    per_run = []
    for i in range(8):
        x = rand(1 << 16, seed=40 + i)
        before = launch_stats()
        out = run(x).block_until_ready()
        after = launch_stats()
        per_run.append((after[0] - before[0], after[1] - before[1]))
        np.testing.assert_allclose(np.asarray(out), np.tanh(np.asarray(x)) + calls, rtol=1e-5, atol=1e-5)
    text = "handler launches (captured) per execution: " + ", ".join(
        f"{n}" if c == 0 else f"{n} ({c})" for n, c in per_run
    )
    captured = any(c for _, c in per_run)
    if GRAPH and (command_buffers_flag() or (command_buffers_flag() is None and captured)):
        # The first execution runs directly, the next ones record (capture) the graph; the
        # graph replays afterwards without calling the handler.
        assert captured, f"XLA never captured the call; {text}"
        assert all(n == 0 for n, _ in per_run[-3:]), f"the handler still runs on later executions; {text}"
        return "captured and replayed: " + text
    assert not captured and all(n == calls for n, _ in per_run), f"unexpected launches; {text}"
    why = "the handler has no command-buffer trait" if not GRAPH else "CUSTOM_CALL is not in the flag"
    return f"not captured ({why}): " + text


@check("many threads in Python calling jitted functions")
def _():
    import threading

    errors = []
    f = jax.jit(cutlass_call("affine", sds((256,)), alpha=2.0, negate=False, shift=1))

    def work(seed):
        try:
            for k in range(5):
                x = rand(256, seed=seed * 10 + k)
                np.testing.assert_allclose(np.asarray(f(x)), 2 * np.asarray(x) + 1, rtol=1e-6)
        except BaseException as e:  # noqa: BLE001
            errors.append(f"{type(e).__name__}: {e}")

    ts = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors, errors


finish("jax")
