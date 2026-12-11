// SPDX-License-Identifier: MIT OR Apache-2.0

//! Symbolic runs (`Kernel::prove`): kernels from `examples/` proved for every value of their
//! inputs at fixed sizes (an element-wise kernel and two copies exactly, two GEMMs as sums
//! of products), and broken kernels the proof refutes with a counterexample.

// The examples are included as modules: their `main`s, and the helpers this file does not call, are unused here.
#![allow(dead_code)]

#[path = "../examples/elementwise_add.rs"]
mod elementwise_add;
#[path = "../examples/hopper_gemm.rs"]
mod hopper_gemm;
#[path = "../examples/missing_wait.rs"]
mod missing_wait;
#[path = "../examples/prove_gemm.rs"]
mod prove_gemm;
#[path = "../examples/tensorop_gemm.rs"]
mod tensorop_gemm;
#[path = "../examples/tma_copy.rs"]
mod tma_copy;

use cute_rs::prelude::*;
use cute_rs::sim::symbolic::{Expr, ProveError, ProveOptions};

fn zeros(n: usize) -> KernelArg {
    KernelArg::f32(vec![0.0; n])
}

/// The tiled element-wise addition (128-bit vector loads and stores, a predicated partial
/// last row of tiles): `c[i]` is exactly `a[i] + b[i]`, written once; `a` and `b` are left
/// alone.
#[test]
fn elementwise_add_is_proved_exactly() {
    const M: usize = 300;
    const N: usize = 512;
    let kernel = elementwise_add::tiled();
    let cfg = LaunchConfig::new(elementwise_add::TILED_GRID, [128, 1, 1]);
    let proof = kernel.prove(cfg, &[zeros(M * N), zeros(M * N), zeros(M * N)], &SimOptions::default()).unwrap();
    proof.written_exactly_once("c").unwrap();
    proof.written_times("a", |_| 0).unwrap();
    proof.written_times("b", |_| 0).unwrap();
    proof.equals("c", |i| Expr::input("a", i) + Expr::input("b", i)).unwrap();
    // The operands of one addition may come in either order; associativity is not used.
    proof.equals("c", |i| Expr::input("b", i) + Expr::input("a", i)).unwrap();
    let wrong = proof.equals("c", |i| Expr::input("a", i) + Expr::input("a", i)).unwrap_err();
    assert_eq!(wrong.index, 0, "{wrong}");
    assert!(wrong.found.contains("a[0] + b[0]"), "{wrong}");
}

/// The TMA tutorial's copy (a TMA load into shared memory, an mbarrier wait, a TMA store):
/// `dst` is `src`, element for element.
#[test]
fn tma_copy_is_proved_exactly() {
    let (m, n) = (256, 128);
    let copy = tma_copy::Sm100SimpleCopyKernel::new();
    let args = tma_copy::args(m, n);
    let proof = copy.build().prove(copy.launch(m, n), &args, &SimOptions::default()).unwrap();
    proof.written_exactly_once("dst").unwrap();
    proof.equals("dst", |i| Expr::input("src", i)).unwrap();
}

/// A `cp.async` copy through shared memory that writes every fourth element: those are
/// written once and hold `src`'s, the others are never written and keep their own.
#[test]
fn cp_async_copy_is_proved_exactly() {
    let kernel = missing_wait::staged_copy(true);
    let proof = kernel.prove(missing_wait::launch(), &missing_wait::args(), &SimOptions::default()).unwrap();
    proof.written_times("dst", |i| u32::from(i % 4 == 0)).unwrap();
    proof.equals("dst", |i| if i % 4 == 0 { Expr::input("src", i) } else { Expr::input("dst", i) }).unwrap();
    let e = proof.written_exactly_once("dst").unwrap_err();
    assert_eq!((e.index, e.found.as_str()), (1, "no write"), "{e}");
}

/// Without its `cp_async_wait_group`, the copy races the read: the symbolic run reports the
/// simulator's own error, unchanged.
#[test]
fn missing_wait_is_the_simulators_error() {
    let kernel = missing_wait::staged_copy(false);
    let plain = kernel.simulate(missing_wait::launch(), &mut missing_wait::args()).unwrap_err();
    let err = kernel.prove(missing_wait::launch(), &missing_wait::args(), &SimOptions::default()).unwrap_err();
    let ProveError::Simulation(e) = &err else { panic!("expected the simulator's error, got {err}") };
    assert_eq!(e.to_string(), plain.to_string());
    assert!(err.to_string().contains("while a cp.async is still writing it (missing cp_async_wait_group?)"), "{err}");
}

/// The expected products of a GEMM with C `(m, n)` row-major and A `(m, k)` and B `(n, k)`
/// K-major: `c[i, j]` sums `a[i, l] * b[j, l]` over `l`.
fn tn_products(n: usize, k: usize, e: usize) -> Vec<Vec<Expr>> {
    let (i, j) = (e / n, e % n);
    (0..k).map(|l| vec![Expr::input("a", i * k + l), Expr::input("b", j * k + l)]).collect()
}

/// The Ampere tensor-core GEMM (`cp.async` pipeline, swizzled shared memory, `ldmatrix`,
/// `mma.sync.m16n8k16`, a register pipeline) on one 128x128 tile with two K tiles: each
/// element of C is written once and is the sum of its 64 products.
#[test]
fn tensorop_gemm_is_a_sum_of_products() {
    let (m, n, k) = (128, 128, 64);
    let cfg = tensorop_gemm::GemmConfig::new(m, n, k);
    let kernel = tensorop_gemm::build(cfg);
    let a = tensorop_gemm::input(DType::F16, &vec![0.0; m * k]);
    let b = tensorop_gemm::input(DType::F16, &vec![0.0; n * k]);
    let launch = LaunchConfig::new([1, 1, 1], [128, 1, 1]);
    let proof = kernel.prove(launch, &[a, b, zeros(m * n)], &SimOptions::default()).unwrap();
    proof.written_exactly_once("c").unwrap();
    proof.writes_agree("c").unwrap();
    let r = proof.is_sum_of_products("c", |e| tn_products(n, k, e)).unwrap();
    assert_eq!(r.products, m * n * k);
    // Float16 products are exact in Float32: nothing was erased.
    assert!(r.erased.is_empty(), "{r}");
    // Exactly: the mma.sync instructions' sums in order of K, one per k-block of 16.
    let t = proof.term("c", 0);
    assert!(t.starts_with("mma.sync.aligned.m16n8k16"), "{t}");
}

/// The Hopper GEMM (TMA loads, an mbarrier pipeline, `wgmma` from shared memory, `stmatrix`
/// and a TMA store) with Float16 C on one 128x128 tile with four k-tiles, under every
/// built-in schedule: each element of C is the sum of its products, the Float32
/// accumulator's rounding to Float16 erased and named.
#[test]
fn hopper_gemm_is_a_sum_of_products() {
    let (m, n, k) = (128, 128, 256);
    let gemm = hopper_gemm::HopperWgmmaGemmKernel::new(DType::F32, (128, 128), (1, 1)).setup(
        DType::F16,
        DType::F16,
        DType::F16,
        hopper_gemm::Majors::KKN,
    );
    let kernel = gemm.build();
    let args = hopper_gemm::inputs(&gemm, &hopper_gemm::Problem::new(m, n, k, 1));
    let proof =
        kernel.prove_all_orders(gemm.launch(m, n, 1), &args, &SimOptions::default(), &ProveOptions::default()).unwrap();
    assert_eq!(proof.schedules().len(), 4);
    proof.written_exactly_once("c").unwrap();
    let r = proof.is_sum_of_products("c", |e| tn_products(n, k, e)).unwrap();
    assert_eq!(r.erased, vec![("Float32".to_string(), "Float16".to_string(), false)], "{r}");
    assert!(proof.term("c", 0).starts_with("Float16(wgmma.m64n"), "{}", proof.term("c", 0));
}

/// The GEMM of `examples/prove_gemm.rs`, proved under every built-in schedule.
#[test]
fn small_gemm_is_proved_under_every_schedule() {
    let (m, n, k) = (16, 16, 32);
    let kernel = prove_gemm::gemm(m, n, k, k / 8);
    let inputs = [zeros(m * k), zeros(k * n), zeros(m * n)];
    let proof =
        kernel.prove_all_orders(prove_gemm::launch(m, n), &inputs, &SimOptions::default(), &ProveOptions::default());
    let proof = proof.unwrap();
    proof.written_exactly_once("c").unwrap();
    proof.is_sum_of_products("c", |e| prove_gemm::products(n, k, e)).unwrap();
}

/// A GEMM that skips its last k-block is refuted: the counterexample names the element,
/// the products it lacks and the store that wrote it.
#[test]
fn skipped_k_block_is_refuted() {
    let (m, n, k) = (16, 16, 32);
    let kernel = prove_gemm::gemm(m, n, k, k / 8 - 1);
    let inputs = [zeros(m * k), zeros(k * n), zeros(m * n)];
    let proof = kernel.prove(prove_gemm::launch(m, n), &inputs, &SimOptions::default()).unwrap();
    proof.written_exactly_once("c").unwrap();
    let e = proof.is_sum_of_products("c", |e| prove_gemm::products(n, k, e)).unwrap_err();
    let text = e.to_string();
    assert_eq!(e.index, 0, "{text}");
    assert!(text.contains("8 of them are missing: a[24]*b[384]"), "{text}");
    assert!(text.contains("(24 products in all)"), "{text}");
    assert!(text.contains("examples/prove_gemm.rs"), "{text}");
}

/// A copy in which thread 0 also writes element 1, with another value: element 1 is
/// written twice, and the two writes disagree.
#[test]
fn double_write_is_refuted() {
    let kernel = Kernel::builder("double_write").block_dim([32, 1, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::col_major(32));
        let b = global_parameter_tensor::<f32>("b", Layout::col_major(32));
        let c = global_parameter_tensor::<f32>("c", Layout::col_major(32));
        let t = thread_idx().x;
        if_(t.eq(0), || c.store(1, b.load(0)));
        sync_threads();
        c.store(t, a.load(t));
    });
    let cfg = LaunchConfig::new([1, 1, 1], [32, 1, 1]);
    let proof = kernel.prove(cfg, &[zeros(32), zeros(32), zeros(32)], &SimOptions::default()).unwrap();
    let once = proof.written_exactly_once("c").unwrap_err();
    assert_eq!(once.index, 1, "{once}");
    assert!(once.found.starts_with("2 writes"), "{once}");
    let agree = proof.writes_agree("c").unwrap_err();
    assert!(agree.found.contains("b[0] written by `store`") && agree.found.contains("then a[1]"), "{agree}");
    // The final value is the last write's.
    proof.equals("c", |i| Expr::input("a", i)).unwrap();
}

/// A branch on an input value: the run does not stand for every input, and the error says
/// where, in which thread, and on which element.
#[test]
fn data_dependent_branch_is_refuted() {
    let kernel = Kernel::builder("relu_copy").block_dim([32, 1, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::col_major(32));
        let c = global_parameter_tensor::<f32>("c", Layout::col_major(32));
        let t = thread_idx().x;
        let x = a.load(t);
        if_(x.gt(Float32::from(0.0f32)), || c.store(t, x));
    });
    let cfg = LaunchConfig::new([1, 1, 1], [32, 1, 1]);
    let a = KernelArg::f32((0..32).map(|i| i as f32 - 16.0).collect());
    let err = kernel.prove(cfg, &[a, zeros(32)], &SimOptions::default()).unwrap_err();
    let ProveError::DataDependent(found) = &err else { panic!("expected a data dependence, got {err}") };
    assert_eq!(found.len(), 1, "{err}");
    let d = &found[0];
    assert_eq!((d.role.as_str(), d.thread), ("the condition of an if", Some([0, 0, 0])), "{err}");
    assert_eq!(d.inputs, vec![("a".to_string(), 0)], "{err}");
    assert_eq!(d.more, 31, "{err}");
    let text = err.to_string();
    assert!(text.starts_with("not proved: 1 decision of the run depends on the input data"), "{text}");
    assert!(text.contains("tests/symbolic.rs:"), "{text}");
}

/// A gather: its addresses come from an index buffer, so the run proves nothing until the
/// indices are fixed; with them fixed it proves the gather for every value of `a`.
#[test]
fn gather_needs_its_indices_fixed() {
    let kernel = Kernel::builder("gather").block_dim([32, 1, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::col_major(32));
        let idx = global_parameter_tensor::<i32>("idx", Layout::col_major(32));
        let c = global_parameter_tensor::<f32>("c", Layout::col_major(32));
        let t = thread_idx().x;
        c.store(t, a.load(idx.load(t)));
    });
    let cfg = LaunchConfig::new([1, 1, 1], [32, 1, 1]);
    let idx: Vec<i32> = (0..32).map(|i| (i * 7) % 32).collect();
    let args = [zeros(32), KernelArg::i32(idx.clone()), zeros(32)];
    let err = kernel.prove(cfg, &args, &SimOptions::default()).unwrap_err();
    assert!(err.to_string().contains("the address of `load` is idx[0], which depends on `idx`[0]"), "{err}");
    let fixed = ProveOptions::default().fixed("idx");
    let proof = kernel.prove_with(cfg, &args, &SimOptions::default(), &fixed).unwrap();
    proof.equals("c", |i| Expr::input("a", idx[i] as usize)).unwrap();
}
