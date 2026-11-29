#!/bin/bash
# SPDX-License-Identifier: MIT OR Apache-2.0
#
# Build the artifacts and run both checks. Usage (on the GPU machine, from anywhere):
#   VENV=/path/to/venv CUTE_MLIR_OPT=/path/to/mlir-opt scripts/bindings-check/run.sh
# VENV is a Python environment with apache-tvm-ffi, torch, jax[cuda12] and numpy.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
: "${VENV:?set VENV to the Python environment}"
: "${CUTE_MLIR_OPT:?set CUTE_MLIR_OPT to the mlir-opt binary}"
export CUTE_MLIR_OPT
target="${CARGO_TARGET_DIR:-$repo/target}"

(cd "$repo" && cargo build --release --features cuda \
    --example bindings_check --example tvm_ffi_add --example tvm_ffi_module --example xla_cutlass_call)
lib="$target/release/examples"

cd "$here"
status=0
"$VENV/bin/python" check_tvm_ffi.py "$lib/libbindings_check.so" "$lib/libtvm_ffi_module.so" \
    "$lib/libtvm_ffi_add.so" || status=1
jax_check() { PYTHONPATH="$repo/python" "$VENV/bin/python" check_jax.py "$lib/libbindings_check.so" "$@"; }
jax_check || status=1
jax_check nograph || status=1
XLA_FLAGS="--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUDNN,CUSTOM_CALL" jax_check || status=1
# The repository's own example scripts, against their own libraries.
for script in jit_and_use_in_torch error_reporting; do
    "$VENV/bin/python" "$repo/examples/tvm_ffi/$script.py" "$lib/libtvm_ffi_add.so" || status=1
done
PYTHONPATH="$repo/python" "$VENV/bin/python" "$repo/examples/xla/cutlass_call_basic.py" \
    "$lib/libxla_cutlass_call.so" || status=1
exit $status
