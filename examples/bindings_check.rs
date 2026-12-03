// SPDX-License-Identifier: MIT OR Apache-2.0

//! One shared library for `scripts/bindings-check`: TVM-FFI functions and XLA FFI targets over
//! the same kernels, called from Python by the real `tvm_ffi` and `jax.ffi` packages
//! (`crate-type = ["cdylib"]`).
//!
//! * TVM-FFI `__tvm_ffi_add2d`: `c = a + b` over `M x N` Float32 CUDA tensors whose row stride
//!   is a runtime value (the last stride must be 1);
//! * TVM-FFI `__tvm_ffi_affine`: `y = (alpha * x + shift) * (negate ? -1 : 1)` over 1-D Float32
//!   tensors, with a float, a Boolean and an integer argument after the tensors;
//! * XLA targets `add2d` (two arrays, one result) and `affine` (one array, one result, the
//!   attributes `alpha`, `negate` and `shift`, which reach the kernel as scalars in name order;
//!   the output may alias the input when the call has the attribute `alias`);
//! * `cute_rs_launch_stats`, which reads the handler's launch counters (Python's `ctypes`).
//!
//! ```text
//! cargo build --release --features cuda --example bindings_check
//! ```

use cute_rs::prelude::*;
use cute_rs::tvm_ffi::TvmFfiFunction;
use cute_rs::xla_ffi::{XlaCallSpec, XlaTarget, launch_stats, register_cutlass_call};

cute_rs::xla_ffi_export!();

type Add2dParams = (DlTensor<f32>, DlTensor<f32>, DlTensor<f32>);

/// `c = a + b`, a grid-stride loop of one element per thread.
fn add2d_kernel() -> TypedKernel<Add2dParams> {
    let (m, n, s) = (sym_int32(1, Some("M")), sym_int32(1, Some("N")), sym_int64(1, Some("S")));
    let t = make_fake_tensor::<f32>((m, n), (s, 1));
    Kernel::builder("bc_add2d").block_dim([128, 1, 1]).jit(
        (t.clone(), t.clone(), t),
        |a: DlTensor<f32>, b: DlTensor<f32>, c: DlTensor<f32>| {
            let m: Int32 = size(a.tensor(), &[0]).into_value();
            let n: Int32 = size(a.tensor(), &[1]).into_value();
            let start = block_idx().x * 128 + thread_idx().x;
            for_range(start, m * n, grid_dim().x * 128, |i| {
                let (r, k) = (i / n, i % n);
                c.store((r, k), a.load((r, k)) + b.load((r, k)));
            });
        },
    )
}

type AffineParams = (DlTensor<f32>, DlTensor<f32>, Float32, Boolean, Int32);

/// `y = (alpha * x + shift) * (negate ? -1 : 1)`.
fn affine_kernel() -> TypedKernel<AffineParams> {
    let n = sym_int32(1, Some("n"));
    let t = make_fake_tensor::<f32>((n,), (1,));
    Kernel::builder("bc_affine").block_dim([128, 1, 1]).jit(
        (t.clone(), t, ScalarSpec::Plain, ScalarSpec::Plain, ScalarSpec::Plain),
        |x: DlTensor<f32>, y: DlTensor<f32>, alpha: Float32, negate: Boolean, shift: Int32| {
            let n: Int32 = size(x.tensor(), &[0]).into_value();
            let shift: Float32 = shift.to();
            for_range(thread_idx().x + block_idx().x * 128, n, grid_dim().x * 128, |i| {
                let v = alpha * x.load(i) + shift;
                y.store(i, select(negate, -v, v));
            });
        },
    )
}

/// Enough 128-thread blocks for `elems` elements, at most 64 (the kernels loop).
fn blocks(elems: i64) -> u32 {
    (elems as u64).div_ceil(128).clamp(1, 64) as u32
}

fn make_add2d() -> Result<TvmFfiFunction<Add2dParams>, Box<dyn std::error::Error>> {
    let toolchain = Toolchain::discover().ok_or("no mlir-opt found (set CUTE_MLIR_OPT)")?;
    let options = CompileOptions::new().with_env()?;
    let f = TvmFfiFunction::compile(add2d_kernel(), &toolchain, &options, |h| {
        let elems: i64 = h.0.shape().iter().product();
        Ok(LaunchConfig::new([blocks(elems), 1, 1], [128, 1, 1]))
    })?;
    Ok(f.with_arg_names(&["a", "b", "c"]))
}

fn make_affine() -> Result<TvmFfiFunction<AffineParams>, Box<dyn std::error::Error>> {
    let toolchain = Toolchain::discover().ok_or("no mlir-opt found (set CUTE_MLIR_OPT)")?;
    let options = CompileOptions::new().with_env()?;
    let f = TvmFfiFunction::compile(affine_kernel(), &toolchain, &options, |h| {
        let elems: i64 = h.0.shape().iter().product();
        Ok(LaunchConfig::new([blocks(elems), 1, 1], [128, 1, 1]))
    })?;
    Ok(f.with_arg_names(&["x", "y", "alpha", "negate", "shift"]))
}

cute_rs::tvm_ffi_export!(add2d, make_add2d());
cute_rs::tvm_ffi_export!(affine, make_affine());

// Global functions `bc.add2d` and `bc.affine`, registered when the library is loaded into a
// process that has `libtvm_ffi` (and again, on request, by `cute_tvm_ffi_register_all`).
cute_rs::tvm_ffi_register_all!("bc.add2d" => add2d, "bc.affine" => affine);
cute_rs::tvm_ffi_register_on_load!();

fn build_add2d(spec: &XlaCallSpec) -> Result<XlaTarget, String> {
    if spec.args.len() != 2 || spec.rets.len() != 1 {
        return Err(format!("add2d takes two arrays and returns one, got {} and {}", spec.args.len(), spec.rets.len()));
    }
    Ok(XlaTarget::new(Box::new(make_add2d().map_err(|e| e.to_string())?)))
}

fn build_affine(spec: &XlaCallSpec) -> Result<XlaTarget, String> {
    if spec.args.len() != 1 || spec.rets.len() != 1 {
        return Err(format!("affine takes one array and returns one, got {} and {}", spec.args.len(), spec.rets.len()));
    }
    let target = XlaTarget::new(Box::new(make_affine().map_err(|e| e.to_string())?));
    Ok(if spec.attr("alias").is_some() { target.alias(0, 0) } else { target })
}

/// Register the library's XLA targets (Python calls this once after loading the library).
#[unsafe(no_mangle)]
pub extern "C" fn cute_rs_register_targets() {
    register_cutlass_call("add2d", build_add2d);
    register_cutlass_call("affine", build_affine);
}

/// Write the handler's launch counters to `out[0..2]`: kernel launches, and how many of them
/// found XLA's stream capturing a CUDA graph (`cute_rs::xla_ffi::launch_stats`).
///
/// # Safety
///
/// `out` points to two writable `u64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn cute_rs_launch_stats(out: *mut u64) {
    let s = launch_stats();
    // SAFETY: the caller's contract.
    unsafe {
        out.write(s.launches);
        out.add(1).write(s.captured);
    }
}
