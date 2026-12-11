// SPDX-License-Identifier: MIT OR Apache-2.0

//! A proof about a GEMM for every value of its inputs, and the refutation of a broken one.
//!
//! `gemm` stages 8 x 8 tiles of A and B through shared memory and gives each thread one
//! element of C. A symbolic run (`Kernel::prove`) simulates it once, on inputs that are all
//! zero, and keeps beside each value how it was computed from the input elements. Since no
//! branch, loop bound or address depends on those elements, the run stands for every input:
//! the proof says that each element of C is written once and, read as a real number, is
//! the sum of the K products of its row of A and column of B. The second kernel stops one
//! k-block early; the same check names an element and the products it misses.
//!
//! ```text
//! cargo run --example prove_gemm
//! ```

use cute_rs::prelude::*;
use cute_rs::sim::symbolic::Expr;

/// The tile edge and the k-block.
const T: usize = 8;

/// C = A * B for row-major A `(m, k)`, B `(k, n)` and C `(m, n)`, summing the first
/// `k_blocks` k-blocks of 8.
pub fn gemm(m: usize, n: usize, k: usize, k_blocks: usize) -> Kernel {
    Kernel::builder("gemm").block_dim([T as u32, T as u32, 1]).build(|| {
        let a = global_parameter_tensor::<f32>("a", Layout::row_major((m, k)));
        let b = global_parameter_tensor::<f32>("b", Layout::row_major((k, n)));
        let c = global_parameter_tensor::<f32>("c", Layout::row_major((m, n)));
        let s_a = make_shared_memory_tensor::<f32>(Layout::row_major((T, T)));
        let s_b = make_shared_memory_tensor::<f32>(Layout::row_major((T, T)));
        let (tx, ty) = (thread_idx().x, thread_idx().y);
        let row = block_idx().y * T as i32 + ty;
        let col = block_idx().x * T as i32 + tx;
        let acc = for_range_carry(0, k_blocks, 1, Float32::from(0.0f32), |kb, acc| {
            s_a.store((ty, tx), a.load((row, kb * T as i32 + tx)));
            s_b.store((ty, tx), b.load((kb * T as i32 + ty, col)));
            sync_threads();
            let mut acc = acc;
            for kk in 0..T as i32 {
                acc = acc + s_a.load((ty, Int32::from(kk))) * s_b.load((Int32::from(kk), tx));
            }
            sync_threads();
            acc
        });
        c.store((row, col), acc);
    })
}

/// The launch for an `m x n` C.
pub fn launch(m: usize, n: usize) -> LaunchConfig {
    LaunchConfig::new([(n / T) as u32, (m / T) as u32, 1], [T as u32, T as u32, 1])
}

/// What C must be: element `(i, j)` is the sum over `l` of `a[i, l] * b[l, j]`.
pub fn products(n: usize, k: usize, e: usize) -> Vec<Vec<Expr>> {
    let (i, j) = (e / n, e % n);
    (0..k).map(|l| vec![Expr::input("a", i * k + l), Expr::input("b", l * n + j)]).collect()
}

/// Prove what `kernel` computes and print the result.
pub fn report(kernel: &Kernel, (m, n, k): (usize, usize, usize)) {
    // Sizes matter; values do not.
    let inputs = [KernelArg::f32(vec![0.0; m * k]), KernelArg::f32(vec![0.0; k * n]), KernelArg::f32(vec![0.0; m * n])];
    let proof = match kernel.prove(launch(m, n), &inputs, &SimOptions::default()) {
        Ok(proof) => proof,
        Err(e) => return println!("{e}"),
    };
    println!("{proof}");
    match proof.written_exactly_once("c") {
        Ok(()) => println!("each element of `c` is written exactly once"),
        Err(e) => println!("refuted: {e}"),
    }
    match proof.is_sum_of_products("c", |e| products(n, k, e)) {
        Ok(r) => println!("{r}"),
        Err(e) => println!("refuted: {e}"),
    }
}

fn main() {
    let (m, n, k) = (16, 16, 32);
    println!("The GEMM:");
    report(&gemm(m, n, k, k / T), (m, n, k));
    println!("\nThe same GEMM stopping one k-block early:");
    report(&gemm(m, n, k, k / T - 1), (m, n, k));
}
