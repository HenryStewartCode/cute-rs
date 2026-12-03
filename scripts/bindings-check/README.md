# bindings-check

Calls cute-rs kernels through the **real** `tvm_ffi` (apache-tvm-ffi) and `jax.ffi` packages on a
GPU, and compares the results with numpy and torch. The Rust tests of `cute_rs::tvm_ffi` and
`cute_rs::xla_ffi` use stand-ins written in this repository; these scripts are the check against
the libraries themselves.

| File | What it is |
|---|---|
| `../../examples/bindings_check.rs` | A `cdylib`: TVM-FFI functions `add2d` (three 2-D Float32 tensors, runtime row stride) and `affine` (two tensors, then a float, a Boolean and an int), the same two as XLA targets (`affine` takes them as attributes), and global registration (`bc.add2d`, `bc.affine`) |
| `check_tvm_ffi.py` | The TVM-FFI checks, on torch CUDA tensors |
| `check_jax.py` | The XLA FFI checks, and whether XLA captures the call into a CUDA graph, through `jax.ffi.register_ffi_target` and `jax.ffi.ffi_call` (via `python/cute_rs_jax`) |
| `checklib.py` | A small recorder: each check prints PASS or FAIL with the exception as raised; the exit code is 1 if any failed |
| `run.sh` | Builds the artifacts and runs everything |

## Setup (a CUDA machine)

```text
python3 -m venv $VENV
$VENV/bin/pip install apache-tvm-ffi numpy "jax[cuda12]" torch
```

`torch` is needed only to hand CUDA tensors to `tvm_ffi` through DLPack (and for the stream
checks). Versions of the last run: Python 3.12.3, apache-tvm-ffi 0.1.16, jax and jaxlib 0.12.1
(jax-cuda12-plugin and pjrt 0.12.1), torch 2.15.0+cu132, numpy 2.5.5. The kernels are compiled
with `mlir-opt` on the first call of each function, so `CUTE_MLIR_OPT` must be set at run time.

## Run

```text
VENV=/path/to/venv CUTE_MLIR_OPT=/path/to/mlir-opt scripts/bindings-check/run.sh
```

It builds `libbindings_check.so`, `libtvm_ffi_add.so`, `libtvm_ffi_module.so` and
`libxla_cutlass_call.so` (`cargo build --release --features cuda --example ...`), then runs

* `check_tvm_ffi.py libbindings_check.so libtvm_ffi_module.so libtvm_ffi_add.so`;
* `check_jax.py libbindings_check.so` three times: the handler registered with command-buffer
  compatibility (the default), the `nograph` handler, and with
  `XLA_FLAGS=--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL`;
* the repository's own example scripts `examples/tvm_ffi/*.py` and `examples/xla/cutlass_call_basic.py`.

## What is checked

TVM-FFI (`tvm_ffi.load_module(path).add2d(a, b, c)`):

* results against torch for several shapes, row-strided views, a tensor with a storage offset,
  zero-length tensors; a `(5, 1)` tensor;
* argument kinds: tensors (torch, and a jax array through DLPack), Python `float`, `bool` and
  `int` (an int where a float goes, a bool where an int goes), numpy scalars;
* errors, as real Python exceptions: wrong element type (`ValueError`), CPU tensor, shape
  mismatch between tensors, last stride not 1, wrong rank, wrong argument count, a non-tensor
  where a tensor goes, a scalar of the wrong kind or out of range (`TypeError` or
  `ValueError`); the message names the argument and carries the signature; the function works
  again after an error;
* streams: a call made inside `torch.cuda.stream(s)` is ordered behind that stream's earlier
  work (a long sleep and a fill), on a stream that does not synchronise with the legacy default
  stream, and the same check with the call on the default stream gives the other result, so it
  can tell; a call under CUDA graph capture;
* `tvm_ffi_register_on_load!` and `cute_tvm_ffi_register_all()` (`tvm_ffi.get_global_func`),
  an error raised through a global function;
* a module of two kernels sharing a `__device__` global, loaded once (`libtvm_ffi_module.so`);
* several Python threads calling the same function.

XLA FFI (`cute_rs_jax.cutlass_call(...)` over `jax.ffi.ffi_call`, under `jax.jit`):

* results against numpy for several shapes; scalar attributes (float, bool, int, and numpy
  scalars of several widths) reaching the kernel as scalar arguments; a new kernel per
  attribute value and per shape;
* a chain of XLA ops around the call on a 4M-element array (the call is ordered on XLA's
  stream, as far as the result shows), a `fori_loop` of calls, `jax.export`, threads;
* `input_output_aliases` with and without donation;
* errors as `JaxRuntimeError` with the target and argument named: column-major input layout,
  `float16` for a Float32 kernel, shape mismatch, wrong argument count, an unknown target,
  missing and wrongly typed attributes; the target works again afterwards;
* the `nograph` handler, and the default handler under XLA's command-buffer flags;
* whether XLA records the call into a CUDA graph: the handler counts its launches and asks the
  driver (`cuStreamIsCapturing`) whether XLA's stream is capturing at each one
  (`cute_rs::xla_ffi::launch_stats`, read from Python as `cute_rs_launch_stats`). A function with
  six calls runs eight times: with the command-buffer trait and `CUSTOM_CALL` among the
  command types, the handler runs for the first executions (the first directly, the next two
  inside a capture) and not at all afterwards, while the results stay right for new inputs;
  without either it runs six times on every execution and never inside a capture.

Not checked: multi-GPU; `vmap` (this `ffi_call` wants a `vmap_method`, which
`cute_rs_jax.cutlass_call` does not pass).

## Is the call captured into a CUDA graph? Yes, for six calls in one function

Measured on jaxlib 0.12.1 (`check_jax.py`, the check "command buffers: the handler runs while
XLA records the call..."). Handler launches per execution of a jitted function of six calls,
eight executions, with the number made inside a capture in brackets:

| Handler and `XLA_FLAGS` | Launches per execution |
|---|---|
| default handler, no flag (XLA's default command-buffer types) | 6, 6 (6), 6 (6), 0, 0, 0, 0, 0 |
| default handler, `--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL` | 6, 6 (6), 6 (6), 0, 0, 0, 0, 0 |
| default handler, `...=FUSION,CUBLAS,CUDNN` (no `CUSTOM_CALL`) or `...=` | 6 on every execution, none captured |
| `nograph` handler, any flags | 6 on every execution, none captured |

So the handler's trait does what it should: XLA runs it once directly, records it into a CUDA
graph (the handler runs inside a capture on two executions), and replays the graph without
calling the handler. The results of the replays are right for new input arrays.

Two details that look like failures and are not:

* A function with fewer than five commands is not turned into a command buffer at all:
  XLA's `--xla_gpu_graph_min_graph_size` defaults to 5. Two calls in one `jit` (what this check
  used to run) are launched directly on every execution, flags or not; with
  `--xla_gpu_graph_min_graph_size=1` they are captured as above. That is the XLA restriction,
  not the handler.
* The default handler is captured even without `XLA_FLAGS` on this jaxlib: the default command
  buffer types already include custom calls. Setting the flag without `CUSTOM_CALL` turns it
  off.

## Results (RTX 2000 Ada, sm_89, CUDA 12.8 toolkit, driver 595)

`run.sh` exit 0: `check_tvm_ffi.py` 31 of 31, `check_jax.py` 21 of 21 in each of the three
modes (22 of 22 since the capture check was added, run on its own with the flag variants above), and the three example scripts print `ok`.

Faults found and fixed by this run:

* **XLA metadata query (fixed).** XLA registers a handler by calling it once with a call frame
  that carries `XLA_FFI_Metadata_Extension` and expects the handler to fill in its API version
  and traits. The handlers ignored it, so with jaxlib 0.12.1
  `jax.ffi.register_ffi_target(..., platform="CUDA")` raised
  `SystemError: nanobind::detail::nb_func_error_except(): exception could not be translated!`
  (before or after the backend started), and with the lower-case `"cuda"` the registration was
  silently never applied (`NOT_FOUND: No FFI handler registered for cute_rs_cutlass_call_v2 on a
  platform CUDA`). `cute_rs::xla_ffi` now answers the query (API 0.1, the command-buffer trait for
  `cute_xla_cutlass_call` and none for `cute_xla_cutlass_call_nograph`);
  `src/xla_ffi.rs` has unit tests for it and for the struct sizes of `c_api.h`.

Behaviour that differs from what one might assume, and is as intended:

* A `(1, 1)` tensor, or any tensor whose unit-stride mode cannot be told apart, is refused:
  `Can't deduce the leading dimension from layout: several modes have stride 1 and none of them
  has size > 1; specify leading_dim`. This is the `mark_layout_dynamic()` rule CuTe DSL applies
  to a tensor passed straight to a compiled function.
