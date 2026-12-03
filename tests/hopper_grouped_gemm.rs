// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Hopper grouped GEMM port: the simulator against a plain Rust GEMM per group, with
//! groups of different shapes (ragged ones, one smaller than a tile, one with no k-tiles,
//! more than the scheduler's window of 32), both tensor-map update modes and the example's
//! debug switches, every cluster shape, grids with fewer clusters than tiles, FP8 and 8-bit
//! integer inputs, the other majors, two MMA warpgroups, several scheduler seeds with the
//! race detector on, and the checks of the configuration. The simulator also checks the
//! tensor-map proxy rules (release before acquire, no rewrite under a store in flight) and
//! that C is written only inside the groups.

// The examples are included as modules: their `main`s, and the helpers this file does not call, are unused here.
#![allow(dead_code)]

#[path = "../examples/hopper_grouped_gemm.rs"]
mod hopper_grouped_gemm;

use cute_rs::prelude::*;
use cute_rs::utils::TensorMapUpdateMode::{self, GMEM, SMEM};
use hopper_grouped_gemm::{Groups, HopperGroupedGemmPersistentKernel as Gemm, Majors};

const F16: DType = DType::F16;
const E4: DType = DType::F8E4M3FN;
const E5: DType = DType::F8E5M2;

fn gemm(
    (a, b, c): (DType, DType, DType),
    acc: DType,
    majors: Majors,
    tile: (usize, usize),
    cluster: (usize, usize),
    groups: usize,
    mode: TensorMapUpdateMode,
) -> Gemm {
    Gemm::new(acc, tile, cluster, groups, mode).setup(a, b, c, majors)
}

fn f16_gemm(tile: (usize, usize), cluster: (usize, usize), groups: usize, mode: TensorMapUpdateMode) -> Gemm {
    gemm((F16, F16, F16), DType::F32, Majors::KKN, tile, cluster, groups, mode)
}

/// Build once, then simulate and check each (groups, clusters) pair.
fn check_all(g: &Gemm, cases: &[(&[(usize, usize, usize)], u32)]) {
    let kernel = g.build();
    for &(mnk, clusters) in cases {
        g.run(&kernel, &Groups::new(mnk), clusters);
    }
}

/// What `f` panics with.
fn panic_text(f: impl FnOnce() + std::panic::UnwindSafe) -> String {
    let e = std::panic::catch_unwind(f).expect_err("expected a panic");
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

/// The configuration, and what the example accepts.
#[test]
fn configuration_and_validity() {
    let g = f16_gemm((128, 128), (2, 1), 3, SMEM);
    assert_eq!((g.gemm.threads_per_cta, g.gemm.base.tile_shape_mnk), (256, (128, 128, 64)));
    assert_eq!(g.cluster_tile_shape_mnk, [256, 128, 64]);
    // 3 tensor maps of 128 bytes in shared memory in SMEM mode, none in GMEM mode.
    assert_eq!(g.size_tensormap_in_i64(), 48);
    assert!(g.delegate_tensormap_ab_init);
    let h = f16_gemm((128, 256), (1, 1), 3, GMEM);
    assert_eq!((h.size_tensormap_in_i64(), h.delegate_tensormap_ab_init), (0, false));
    assert_eq!((h.gemm.num_mma_warp_groups, h.gemm.threads_per_cta), (2, 384));
    assert!(Gemm::is_valid_dtypes(E4, E5, DType::F32, DType::F32, 'k', 'k'));
    assert!(Gemm::is_valid_dtypes(DType::I8, DType::I8, DType::I32, DType::I32, 'k', 'k'));
    assert!(!Gemm::is_valid_dtypes(DType::BF16, DType::BF16, DType::F32, DType::F16, 'k', 'k'));
    assert!(!Gemm::is_valid_dtypes(E4, E4, DType::F32, DType::F16, 'm', 'k'));
    let e = panic_text(|| {
        let g = f16_gemm((64, 64), (1, 1), 2, SMEM);
        let kernel = g.build();
        // 3 groups for a kernel built for 2.
        g.run(&kernel, &Groups::new(&[(64, 64, 64), (64, 64, 64), (64, 64, 64)]), 1);
    });
    assert!(e.contains("built for 2 groups"), "{e}");
    let e = panic_text(|| {
        let g = f16_gemm((64, 64), (1, 1), 1, SMEM);
        let kernel = g.build();
        g.run(&kernel, &Groups::new(&[(64, 60, 64)]), 1);
    });
    assert!(e.contains("not 16-byte aligned"), "{e}");
}

/// Groups of different shapes, in both update modes: ragged ones, one smaller than a tile,
/// one with no k-tiles (its C is stored as zeros) and a repeated shape; more tiles than CTAs.
#[test]
fn groups_of_different_shapes() {
    let groups: &[(usize, usize, usize)] = &[(130, 72, 64), (48, 128, 192), (64, 64, 0), (200, 40, 128), (64, 64, 64)];
    for mode in [SMEM, GMEM] {
        let g = f16_gemm((64, 64), (1, 1), groups.len(), mode);
        check_all(&g, &[(groups, 2), (groups, 1), (groups, 3), (groups, 100)]);
    }
}

/// The example's default and its example command's shape: a tile of 128x256 (two MMA warpgroups).
#[test]
fn two_warpgroups_and_wide_tiles() {
    let groups: &[(usize, usize, usize)] = &[(260, 192, 64), (16, 384, 128), (128, 40, 64)];
    check_all(&f16_gemm((128, 256), (1, 1), 3, SMEM), &[(groups, 2)]);
    check_all(&f16_gemm((128, 128), (1, 1), 3, SMEM), &[(groups, 2)]);
    check_all(&f16_gemm((128, 64), (1, 1), 3, GMEM), &[(groups, 3)]);
}

/// Every cluster shape: multicast of A along N and B along M, groups whose edges fall inside a cluster.
#[test]
fn clusters() {
    let groups: &[(usize, usize, usize)] = &[(200, 136, 64), (128, 128, 128), (72, 200, 64)];
    for cluster in [(2, 1), (1, 2), (2, 2)] {
        for mode in [SMEM, GMEM] {
            check_all(&f16_gemm((64, 64), cluster, 3, mode), &[(groups, 2)]);
        }
    }
}

/// More k-tiles than the 2 forced stages in a group, and a group of one.
#[test]
fn k_tiles_and_stages() {
    let mut g = f16_gemm((64, 64), (1, 1), 3, SMEM);
    g.gemm.base.ab_stage = 2;
    check_all(&g, &[(&[(64, 64, 64), (128, 64, 576), (72, 72, 320)], 2)]);
}

/// The example's debug switches: the true shared-memory update and publish of the manager,
/// with and without the pre-update.
#[test]
fn true_smem_tensormap_switches() {
    let groups: &[(usize, usize, usize)] = &[(128, 64, 64), (64, 128, 128), (72, 72, 64)];
    for (preupdate, publish) in [(true, true), (false, true), (true, false)] {
        let mut g = f16_gemm((64, 64), (1, 1), 3, SMEM);
        g.enable_true_smem_tmap = true;
        g.enable_true_smem_tmap_preupdate = preupdate;
        g.enable_true_smem_tmap_publish = publish;
        // Without the preupdate the shared copies are never rewritten, so the published
        // descriptors are the atoms' and the loads read the wrong tensors: the combination
        // is only fit for the investigation the example's switches were made for.
        if preupdate {
            check_all(&g, &[(groups, 2)]);
        }
    }
}

/// FP8 inputs (E4M3, E5M2, mixed), 8-bit integers, Float32 and E5M2 output, a Float16 accumulator.
#[test]
fn input_and_output_types() {
    let groups: &[(usize, usize, usize)] = &[(128, 64, 128), (64, 128, 64)];
    check_all(&gemm((E4, E4, F16), DType::F32, Majors::KKN, (64, 64), (1, 1), 2, SMEM), &[(groups, 2)]);
    check_all(&gemm((E4, E5, DType::F32), DType::F32, Majors::KKN, (64, 64), (1, 2), 2, SMEM), &[(groups, 2)]);
    check_all(&gemm((E5, E4, F16), F16, Majors::KKN, (64, 64), (1, 1), 2, GMEM), &[(groups, 2)]);
    check_all(&gemm((E5, E5, E5), DType::F32, Majors::KKN, (64, 64), (1, 1), 2, SMEM), &[(groups, 2)]);
    check_all(
        &gemm((DType::I8, DType::I8, DType::I32), DType::I32, Majors::KKN, (64, 64), (1, 1), 2, SMEM),
        &[(groups, 2)],
    );
    check_all(&gemm((DType::U8, DType::I8, F16), DType::I32, Majors::KKN, (64, 64), (1, 1), 2, GMEM), &[(groups, 2)]);
    check_all(&gemm((F16, F16, DType::F32), DType::F32, Majors::KKN, (64, 64), (1, 1), 2, SMEM), &[(groups, 2)]);
    check_all(&gemm((F16, F16, F16), F16, Majors::KKN, (64, 64), (1, 1), 2, SMEM), &[(groups, 2)]);
}

/// The other majors of Float16 operands: A in M, B in N, C in M (each group's strides come from the table).
#[test]
fn other_majors() {
    let groups: &[(usize, usize, usize)] = &[(136, 72, 64), (64, 200, 128)];
    for (a, b, c) in [('m', 'k', 'n'), ('k', 'n', 'n'), ('k', 'k', 'm'), ('m', 'n', 'm')] {
        check_all(&gemm((F16, F16, F16), DType::F32, Majors::new(a, b, c), (64, 64), (1, 1), 2, SMEM), &[(groups, 2)]);
    }
}

/// More groups than the scheduler's window of 32, some empty along M or N.
#[test]
fn more_groups_than_the_search_window() {
    let mut groups = Vec::new();
    for i in 0..37 {
        groups.push(match i % 5 {
            0 => (64, 64, 64),
            1 => (0, 64, 64),
            2 => (72, 0, 64),
            3 => (64, 72, 16),
            _ => (16, 16, 64),
        });
    }
    let g = f16_gemm((64, 64), (1, 1), groups.len(), SMEM);
    check_all(&g, &[(&groups, 3)]);
}

/// Two seeds' worth of scheduler interleavings (the DMA warp runs ahead, the C descriptor is
/// rewritten while stores are in flight), race detector on.
#[test]
fn random_schedules() {
    let groups: &[(usize, usize, usize)] = &[(128, 64, 128), (64, 128, 64), (72, 72, 192)];
    for (cluster, mode) in [((1, 1), SMEM), ((2, 1), GMEM)] {
        let g = f16_gemm((64, 64), cluster, 3, mode);
        let kernel = g.build();
        for seed in [1, 2, 3, 7] {
            let opts = SimOptions { schedule: Schedule::Random { seed }, detect_races: true, ..SimOptions::default() };
            g.run_with(&kernel, &Groups::new(groups), 2, &opts);
        }
    }
}

/// The small case under every order the simulator knows.
#[test]
fn all_orders_on_a_small_case() {
    let g = f16_gemm((64, 64), (1, 1), 2, SMEM);
    let kernel = g.build();
    let groups = Groups::new(&[(64, 64, 64), (64, 64, 128)]);
    let host = g.host_problem(&groups);
    let launch = g.launch(2, 2);
    let ctas = launch.grid.iter().map(|&x| x as usize).product::<usize>();
    let mut args = g.inputs(&groups, &host, ctas);
    kernel.simulate_all_orders(launch, &mut args, &SimOptions::default()).unwrap_or_else(|e| panic!("{e}"));
    g.check(&groups, &host, &args);
}
