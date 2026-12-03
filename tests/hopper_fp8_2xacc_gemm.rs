// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Hopper FP8 2xAcc GEMM port: the simulator against a plain Rust GEMM scaled by
//! `scale_a * scale_b`, with promotion intervals that leave a residue, more k-tiles
//! than stages, grids with fewer clusters than tiles, every tile and cluster shape,
//! partial tiles, the three output types, several scheduler seeds with the race
//! detector on, and the checks the configuration makes.

// The examples are included as modules: their `main`s, and the helpers this file does not call, are unused here.
#![allow(dead_code)]

#[path = "../examples/hopper_fp8_2xacc_gemm.rs"]
mod hopper_fp8_2xacc_gemm;

use cute_rs::prelude::*;
use hopper_fp8_2xacc_gemm::HopperFP8WarpSpecialized2xAccGemmKernel as Gemm;

type Problem = hopper_fp8_2xacc_gemm::Problem;

/// A configuration: tile, cluster, swizzle, raster and promotion interval, D of `c`.
fn gemm(
    c: DType,
    tile: (usize, usize),
    cluster: (usize, usize),
    swizzle: usize,
    raster_m: bool,
    interval: usize,
) -> Gemm {
    Gemm::new(tile, cluster, swizzle, raster_m, interval).setup(c)
}

/// One problem `(m, n, k, l)`, the scales, and the most clusters resident.
type Case = ((usize, usize, usize, usize), (f32, f32), u32);

fn check_all(g: &Gemm, problems: &[Case]) {
    let kernel = g.build();
    for &(mnkl, scales, clusters) in problems {
        let (m, n, k, l) = mnkl;
        g.run(&kernel, &Problem::new(m, n, k, l), scales, clusters);
    }
}

/// What `f` panics with.
fn panic_text(f: impl FnOnce() -> Gemm + std::panic::UnwindSafe) -> String {
    let e = std::panic::catch_unwind(f).expect_err("expected a panic");
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

/// The configuration the example takes: one DMA warpgroup, one or two MMA ones, the
/// persistent kernel's stages, and the checks of `_setup_attributes`.
#[test]
fn configuration() {
    let g = gemm(DType::F16, (128, 128), (1, 2), 1, true, 4);
    assert_eq!((g.gemm.threads_per_cta, g.gemm.base.tile_shape_mnk), (256, (128, 128, 128)));
    assert_eq!((g.gemm.base.acc_dtype, g.gemm.base.cluster_shape_mn), (DType::F32, (1, 2)));
    let two = gemm(DType::F32, (128, 256), (1, 1), 1, true, 8);
    assert_eq!((two.gemm.num_mma_warp_groups, two.gemm.threads_per_cta, two.gemm.base.epi_tile), (2, 384, (128, 32)));
    let e = panic_text(|| gemm(DType::F16, (128, 128), (1, 1), 1, true, 6));
    assert!(e.contains("mma_promotion_interval (6) must be a multiple of num_k_blocks (4)"), "{e}");
    let e = panic_text(|| gemm(DType::F16, (256, 128), (1, 1), 1, true, 4));
    assert!(e.contains("CTA tile shape M must be 64/128"), "{e}");
    let e = panic_text(|| gemm(DType::BF16, (128, 128), (1, 1), 1, true, 4));
    assert!(e.contains("D dtype"), "{e}");
}

/// Promotion every k-tile, every other, every fourth and with a residue (k-tiles that
/// are not a multiple of the interval), on more k-tiles than the 2 forced stages and
/// on exactly one.
#[test]
fn promotion_intervals_and_residues() {
    for interval in [4, 8, 16] {
        let mut g = gemm(DType::F16, (64, 64), (1, 1), 1, true, interval);
        g.gemm.base.ab_stage = 2;
        // 1, 2, 3, 5 and 7 k-tiles of 128: whole intervals and residues.
        check_all(&g, &[((64, 64, 128, 1), (1.0, 1.0), 1), ((128, 64, 256, 1), (1.0, 1.0), 2)]);
        check_all(&g, &[((64, 128, 384, 1), (0.5, 1.5), 2), ((136, 72, 640, 1), (1.0, 1.0), 1)]);
        check_all(&g, &[((64, 64, 896, 2), (2.0, 0.25), 3)]);
    }
}

/// The scales: neutral, powers of two and ones that are not.
#[test]
fn scales() {
    let g = gemm(DType::F16, (64, 64), (1, 1), 1, true, 4);
    check_all(
        &g,
        &[
            ((128, 64, 256, 1), (1.0, 1.0), 2),
            ((128, 64, 256, 1), (0.5, 0.25), 2),
            ((128, 64, 256, 1), (1.5, 0.75), 2),
            ((128, 64, 256, 1), (-1.0, 2.0), 2),
        ],
    );
}

/// D of Float16, Float32 and E4M3.
#[test]
fn output_types() {
    for c in [DType::F16, DType::F32, DType::F8E4M3FN] {
        let g = gemm(c, (64, 64), (1, 1), 1, true, 8);
        check_all(&g, &[((128, 128, 384, 1), (0.5, 0.5), 2), ((72, 144, 256, 1), (1.0, 1.0), 1)]);
    }
}

/// Grids with fewer clusters than tiles in each swizzle and raster order.
#[test]
fn fewer_clusters_than_tiles() {
    for (swizzle, along_m) in [(1, true), (1, false), (2, true), (2, false)] {
        let g = gemm(DType::F16, (64, 64), (1, 1), swizzle, along_m, 4);
        check_all(&g, &[((192, 128, 256, 1), (1.0, 1.0), 2), ((136, 200, 128, 1), (1.0, 1.0), 3)]);
    }
}

/// Every cluster shape (the example's default is 1x2), with multicast along M, N or
/// both and tiles that cross the edge of the problem.
#[test]
fn clusters() {
    check_all(&gemm(DType::F16, (64, 64), (2, 1), 1, true, 4), &[((256, 128, 256, 1), (1.0, 1.0), 2)]);
    check_all(&gemm(DType::F16, (64, 64), (1, 2), 2, false, 4), &[((128, 256, 256, 1), (0.5, 1.0), 2)]);
    check_all(&gemm(DType::F16, (64, 64), (2, 2), 2, true, 8), &[((192, 192, 128, 1), (1.0, 1.0), 2)]);
    check_all(&gemm(DType::F16, (128, 128), (1, 2), 1, true, 4), &[((200, 264, 256, 1), (1.0, 1.0), 4)]);
}

/// The tile shapes the example offers: 128x128, 128x256 (two MMA warpgroups), 128x64.
#[test]
fn tile_shapes() {
    check_all(&gemm(DType::F16, (128, 128), (1, 1), 1, true, 4), &[((136, 200, 256, 1), (1.0, 1.0), 2)]);
    check_all(&gemm(DType::F16, (128, 256), (1, 1), 1, true, 8), &[((128, 512, 128, 1), (1.0, 1.0), 1)]);
    check_all(&gemm(DType::F16, (128, 64), (1, 1), 1, true, 4), &[((200, 72, 256, 2), (0.5, 1.0), 2)]);
}

/// The scheduler's seeds: the DMA warp loads ahead while the MMA warpgroups work, and
/// the race detector stays quiet.
#[test]
fn random_schedules() {
    let g = gemm(DType::F16, (64, 64), (2, 1), 1, true, 8);
    let kernel = g.build();
    for seed in [1, 2, 3, 7, 11] {
        let opts = SimOptions { schedule: Schedule::Random { seed }, detect_races: true, ..SimOptions::default() };
        g.run_with(&kernel, &Problem::new(256, 128, 384, 1), (1.0, 1.0), 2, &opts);
    }
}

/// The small case under every order the simulator knows.
#[test]
fn all_orders_on_a_small_case() {
    let mut g = gemm(DType::F16, (64, 64), (1, 1), 1, true, 4);
    g.gemm.base.ab_stage = 2;
    let kernel = g.build();
    let problem = Problem::new(64, 64, 256, 1);
    let mut args = g.inputs(&problem, 1.0, 1.0);
    kernel
        .simulate_all_orders(g.gemm.launch(64, 64, 1, 1), &mut args, &SimOptions::default())
        .unwrap_or_else(|e| panic!("{e}"));
    g.check(&problem, (1.0, 1.0), &args);
}
