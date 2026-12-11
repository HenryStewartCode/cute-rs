// SPDX-License-Identifier: MIT OR Apache-2.0

//! The simulator finding a mistake a GPU can hide: shared memory read before the `cp.async`
//! copy that fills it has finished.
//!
//! The kernel stages 128 floats through shared memory with `cp.async`, and each thread then
//! reads a value another thread copied. Leaving out `cp_async_wait_group` makes that read
//! race the copy. Where the copy happens to have finished, the kernel returns the right
//! numbers, so a run that passes proves little. The simulator completes each copy as late as
//! the kernel allows, finds the read every time, and names the source line.
//!
//! ```text
//! cargo run --example missing_wait
//! ```

use cute_rs::prelude::*;

/// Stage `src` through shared memory, then have every thread store a value that its
/// neighbour staged.
pub fn staged_copy(wait: bool) -> Kernel {
    Kernel::builder("staged_copy").block_dim([32, 1, 1]).build(|| {
        let src = global_parameter_tensor::<f32>("src", Layout::col_major(128));
        let dst = global_parameter_tensor::<f32>("dst", Layout::col_major(128));
        let smem = make_shared_memory_tensor::<f32>(Layout::col_major(128));
        let t = thread_idx().x;

        // 32 threads, each copying 4 floats (16 bytes) from global to shared memory.
        let atom = make_copy_atom::<f32>(CopyOp::CpAsync { bytes: 16, bypass_l1: true });
        let tiled = make_tiled_copy_tv(&atom, &Layout::col_major(32), &Layout::col_major(4));
        let thr = tiled.copy_thread_view(t);
        copy(&tiled, &thr.create_source_view_for_thread(&src), &thr.create_destination_view_for_thread(&smem));
        cp_async_commit_group();
        if wait {
            cp_async_wait_group(0);
        }
        sync_threads();

        // The next thread's first value.
        let i = (t + 1) % 32 * 4;
        dst.store(i, smem.load(i));
    })
}

pub fn launch() -> LaunchConfig {
    LaunchConfig::new([1, 1, 1], [32, 1, 1])
}

pub fn args() -> Vec<KernelArg> {
    vec![KernelArg::f32((0..128).map(|i| i as f32).collect()), KernelArg::f32(vec![0.0; 128])]
}

/// Whether `dst` holds what a correct kernel stores.
pub fn correct(args: &[KernelArg]) -> bool {
    (0..32).all(|t| args[1].as_f32()[4 * t] == (4 * t) as f32)
}

fn main() {
    println!("Without cp_async_wait_group, copies completing as late as they may (the default):");
    match staged_copy(false).simulate(launch(), &mut args()) {
        Ok(_) => println!("  no error"),
        Err(e) => println!("  {e}"),
    }

    println!("\nThe same kernel, copies completing at once:");
    let early = SimOptions { async_completion: AsyncCompletion::Early, ..SimOptions::default() };
    let mut a = args();
    match staged_copy(false).simulate_with(launch(), &mut a, &early) {
        Ok(_) => println!("  no error, and the output is {}", if correct(&a) { "right" } else { "wrong" }),
        Err(e) => println!("  {e}"),
    }

    println!("\nWith the wait, under every schedule and both ways of completing copies:");
    let mut a = args();
    match staged_copy(true).simulate_all_orders(launch(), &mut a, &SimOptions::default()) {
        Ok(_) => println!("  no error, and the output is {}", if correct(&a) { "right" } else { "wrong" }),
        Err(e) => println!("  {e}"),
    }
}
