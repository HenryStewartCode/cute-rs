// SPDX-License-Identifier: MIT OR Apache-2.0

//! The simulator's FMA contraction mode (`SimOptions::fp_contract`): additions and
//! subtractions that LLVM's NVPTX backend fuses with a multiplication of the same block are
//! computed as one `fma.rn`; the rest, and everything with the mode off, as the IR writes
//! them. With `mlir-opt` (`CUTE_MLIR_OPT`), the kernels are also compiled and their PTX holds
//! one `fma.rn` per addition the mode fuses.

use cute_rs::prelude::*;

/// `1 + 2^-12`: its square is `1 + 2^-11 + 2^-24`, which rounds to `1 + 2^-11` in Float32.
fn x() -> f32 {
    1.0 + f32::powi(2.0, -12)
}

fn run(kernel: &Kernel, input: &[f32], outputs: usize, fp_contract: bool) -> Vec<f32> {
    let mut args = [KernelArg::f32(input.to_vec()), KernelArg::f32(vec![0.0; 32 * outputs])];
    let opts = SimOptions { fp_contract, ..SimOptions::default() };
    kernel.simulate_with(LaunchConfig::new([1, 1, 1], [32, 1, 1]), &mut args, &opts).unwrap();
    args[1].to_vec::<f32>().chunks(32).map(|c| c[0]).collect()
}

/// The PTX of `kernel` for sm_90a, if `mlir-opt` is found.
fn ptx(kernel: &Kernel) -> Option<String> {
    let tc = Toolchain::discover()?;
    Some(kernel.compile_with(&tc, &CompileOptions::new().gpu_arch(Arch::Sm90a)).unwrap().ptx().to_string())
}

/// `x*x - c` with `c = 1 + 2^-11`: 2^-24 fused, 0 as written; `c - x*x` the negation;
/// `x*x + d` with `d = -c` from the right; `p + q` and `p - q` of two products fuse the
/// one with fewer uses, which here is `q`.
#[test]
fn fused_where_llvm_fuses() {
    let kernel = Kernel::builder("contract").block_dim([32, 1, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::col_major(4));
        let c = global_parameter_tensor::<f32>("c", Layout::col_major(32 * 6));
        let t = thread_idx().x;
        let (x, k, one) = (a.load(0), a.load(1), a.load(2));
        let sq = x * x;
        c.store(t, sq - k);
        c.store(t + 32, k - sq);
        c.store(t + 64, -k + sq);
        // p = x*x has three uses (two here and `sq - k` above, ...), q = one*k fewer.
        let q = one * k;
        c.store(t + 96, sq + q);
        c.store(t + 128, sq - q);
        // A product with one rounding either way: not changed.
        c.store(t + 160, sq * one);
    });
    let c = 1.0 + f32::powi(2.0, -11);
    let input = [x(), c, 1.0, 0.0];
    let tiny = f32::powi(2.0, -24);
    let plain = run(&kernel, &input, 6, false);
    assert_eq!(plain, vec![0.0, 0.0, 0.0, 2.0 * c, 0.0, c]);
    let fused = run(&kernel, &input, 6, true);
    // `sq + q` and `sq - q` fuse q = 1 * c, exact either way: fma(1, c, sq) and fma(-1, c, sq).
    assert_eq!(fused, vec![tiny, -tiny, tiny, 2.0 * c, 0.0, c]);
    if let Some(ptx) = ptx(&kernel) {
        assert_eq!(ptx.matches("fma.rn.f32").count(), 5, "{ptx}");
    }
}

/// A multiplication in one region and an addition in another (a loop) are not fused: LLVM
/// fuses within a basic block. An `fma` the kernel asks for is one either way, and the mode
/// changes nothing when it is off.
#[test]
fn not_fused_across_regions() {
    let kernel = Kernel::builder("across").block_dim([32, 1, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::col_major(4));
        let c = global_parameter_tensor::<f32>("c", Layout::col_major(32 * 2));
        let t = thread_idx().x;
        let (x, k, n) = (a.load(0), a.load(1), a.load(3));
        let sq = x * x;
        let acc = for_range_carry(0, n.to::<i32>(), 1, -k, |_, acc| acc + sq);
        c.store(t, acc);
        c.store(t + 32, fma(x, x, -k));
    });
    let input = [x(), 1.0 + f32::powi(2.0, -11), 0.0, 1.0];
    let tiny = f32::powi(2.0, -24);
    assert_eq!(run(&kernel, &input, 2, true), vec![0.0, tiny]);
    assert_eq!(run(&kernel, &input, 2, false), vec![0.0, tiny]);
    if let Some(ptx) = ptx(&kernel) {
        assert_eq!(ptx.matches("fma.rn.f32").count(), 1, "{ptx}");
    }
}

/// A sum of squares from zero, `0 + x0*x0 + x1*x1`: LLVM drops the addition of zero (a square
/// cannot be -0) and fuses the first square into the second addition, `fma(x0, x0, x1*x1)`.
/// With `x0 = 1 + 2^-12` and `x1 = 2^-12` that is `1 + 2^-11 + 2^-23`; fusing the second
/// square instead, or nothing, gives `1 + 2^-11`.
#[test]
fn sum_of_squares_from_zero() {
    let kernel = Kernel::builder("squares").block_dim([32, 1, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::col_major(4));
        let c = global_parameter_tensor::<f32>("c", Layout::col_major(32));
        let t = thread_idx().x;
        let (x0, x1) = (a.load(0), a.load(1));
        c.store(t, Float32::from(0.0f32) + x0 * x0 + x1 * x1);
    });
    let input = [x(), f32::powi(2.0, -12), 0.0, 0.0];
    let base = 1.0 + f32::powi(2.0, -11);
    assert_eq!(run(&kernel, &input, 1, true), vec![base + f32::powi(2.0, -23)]);
    assert_eq!(run(&kernel, &input, 1, false), vec![base]);
    if let Some(ptx) = ptx(&kernel) {
        assert_eq!(ptx.matches("fma.rn.f32").count(), 1, "{ptx}");
    }
}

/// With the mode on, a symbolic run records a fused addition as a multiply-add.
#[test]
fn symbolic_run_follows_the_mode() {
    use cute_rs::sim::symbolic::Expr;
    let kernel = Kernel::builder("axpy").block_dim([32, 1, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::col_major(32));
        let b = global_parameter_tensor::<f32>("b", Layout::col_major(32));
        let c = global_parameter_tensor::<f32>("c", Layout::col_major(32));
        let t = thread_idx().x;
        c.store(t, a.load(t) * b.load(t) + c.load(t));
    });
    let cfg = LaunchConfig::new([1, 1, 1], [32, 1, 1]);
    let args = [KernelArg::f32(vec![0.0; 32]), KernelArg::f32(vec![0.0; 32]), KernelArg::f32(vec![0.0; 32])];
    let (a, b, c) = (|i| Expr::input("a", i), |i| Expr::input("b", i), |i| Expr::input("c", i));
    let plain = kernel.prove(cfg, &args, &SimOptions { fp_contract: false, ..Default::default() }).unwrap();
    plain.equals("c", |i| a(i) * b(i) + c(i)).unwrap();
    let fused = kernel.prove(cfg, &args, &SimOptions { fp_contract: true, ..Default::default() }).unwrap();
    fused.equals("c", |i| a(i).fma(b(i), c(i))).unwrap();
}
