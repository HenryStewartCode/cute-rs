// SPDX-License-Identifier: MIT OR Apache-2.0

//! Proofs about the Blackwell GEMMs for every value of their inputs, and the refutation of a
//! launch that sums too few products.
//!
//! The tutorial GEMM (`examples/blackwell_fp16_gemm.rs`, `fp16_gemm_0`) loads A and B with
//! TMA, accumulates `128x256x16` `tcgen05.mma`s in tensor memory and drains the accumulator
//! with `tcgen05.ld`; the dense GEMM (`examples/blackwell_dense_gemm.rs`) here runs on a CTA
//! pair, whose MMAs read both CTAs' shared memory and write both CTAs' tensor memory, and
//! stores C with TMA. A symbolic run (`Kernel::prove`) simulates each once on zero inputs and
//! keeps beside each value, and each byte of shared and tensor memory, how it was computed
//! from the input elements. No branch, loop bound, address or descriptor depends on those
//! elements, so the run stands for every input of these sizes: each element of C is written
//! once and, read as a real number, is the sum of the K products of its row of A and row of
//! B (both K-major), the Float32 accumulator's rounding to Float16 aside. The last run passes
//! `k` = 64 for operands of 128 columns, and the check names the products element 0 misses.
//!
//! ```text
//! cargo run --release --example prove_blackwell_gemm
//! ```

// The GEMM examples are included as modules: their `main`s and most of their helpers are unused here.
#![allow(dead_code)]

#[path = "blackwell_dense_gemm.rs"]
mod blackwell_dense_gemm;
#[path = "blackwell_fp16_gemm.rs"]
mod blackwell_fp16_gemm;

use cute_rs::prelude::*;
use cute_rs::sim::symbolic::Expr;

/// `c[i, j]` (C `(m, n)` row-major) is the sum over `l` of `a[i, l] * b[j, l]`.
fn products(n: usize, k: usize, e: usize) -> Vec<Vec<Expr>> {
    let (i, j) = (e / n, e % n);
    (0..k).map(|l| vec![Expr::input("a", i * k + l), Expr::input("b", j * k + l)]).collect()
}

/// The arguments `m`, `n`, `k` (as passed to the kernel), then A `(m, k)`, B `(n, k)` and C
/// `(m, n)` of `k_buffers` columns, all zero: sizes matter, values do not.
fn args((m, n, k): (usize, usize, usize), k_buffers: usize) -> Vec<KernelArg> {
    let z = |len: usize| KernelArg::buffer(&vec![F16::from_f32(0.0); len]);
    let s = |x: usize| KernelArg::scalar(x as i32);
    vec![s(m), s(n), s(k), z(m * k_buffers), z(n * k_buffers), z(m * n)]
}

/// Prove what `kernel` computes for an `m x n x k_spec` GEMM and print the result.
fn report(kernel: &Kernel, launch: LaunchConfig, args: &[KernelArg], (m, n, k_spec): (usize, usize, usize)) {
    let proof = match kernel.prove(launch, args, &SimOptions::default()) {
        Ok(proof) => proof,
        Err(e) => return println!("{e}"),
    };
    println!("{proof}");
    match proof.written_exactly_once("c") {
        Ok(()) => println!("each of the {} elements of `c` is written exactly once", m * n),
        Err(e) => println!("refuted: {e}"),
    }
    match proof.is_sum_of_products("c", |e| products(n, k_spec, e)) {
        Ok(r) => println!("{r}"),
        Err(e) => println!("refuted: {e}"),
    }
}

fn main() {
    let tutorial = blackwell_fp16_gemm::FP16_GEMM_0;
    let (m, n, k) = (128, 256, 128);
    println!("The tutorial GEMM (fp16_gemm_0), {m}x{n}x{k}:");
    report(&tutorial.build(), tutorial.launch(m, n), &args((m, n, k), k), (m, n, k));

    let dense = blackwell_dense_gemm::DENSE_GEMM_2CTA;
    let (m, n, k) = (256, 128, 128);
    println!("\nThe dense GEMM on a CTA pair, {m}x{n}x{k}:");
    report(&dense.build::<F16>(), dense.launch(m, n), &args((m, n, k), k), (m, n, k));

    let (m, n, k) = (128, 256, 128);
    println!("\nThe tutorial GEMM launched with k = 64 for A and B of {k} columns:");
    report(&tutorial.build(), tutorial.launch(m, n), &args((m, n, 64), k), (m, n, k));
}
