// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Hopper FP8 GEMM + GELU port: the simulator against a plain Rust GEMM followed by an
//! f64 erf GELU, with the example's tolerances, for both GELU kinds, scales that are and are
//! not neutral, Float16, BFloat16 and Float32 output, FP8 and Float16 inputs in every major
//! the example allows, grids with fewer clusters than tiles, every cluster and tile shape,
//! partial tiles, more k-tiles than stages, several scheduler seeds with the race detector
//! on, and the checks of the configuration.

// The examples are included as modules: their `main`s, and the helpers this file does not call, are unused here.
#![allow(dead_code)]

#[path = "../examples/hopper_fp8_gelu_persistent_gemm.rs"]
mod hopper_fp8_gelu_persistent_gemm;

use cute_rs::prelude::*;
use hopper_fp8_gelu_persistent_gemm::{Data, GeluKind, HopperFP8GeluPersistentGemmKernel as Gemm, Majors, Problem};

const E4: DType = DType::F8E4M3FN;
const E5: DType = DType::F8E5M2;

fn gemm(
    (a, b, c): (DType, DType, DType),
    majors: Majors,
    tile: (usize, usize),
    cluster: (usize, usize),
    swizzle: usize,
    raster_m: bool,
    kind: GeluKind,
) -> Gemm {
    Gemm::new(tile, cluster, swizzle, raster_m, kind).setup(a, b, c, majors)
}

/// Inputs whose GEMM values reach a few units (both signs), where GELU bends.
fn problem(m: usize, n: usize, k: usize, l: usize) -> Problem {
    let mut p = Problem::new(m, n, k, l);
    p.data = Data::Fractions;
    p
}

/// A problem, the product of the scales and the most clusters resident.
type Case = ((usize, usize, usize, usize), (f32, f32), u32);

fn check_all(g: &Gemm, cases: &[Case]) {
    check_all_with(g, cases, Data::Fractions);
}

fn check_all_with(g: &Gemm, cases: &[Case], data: Data) {
    // One kernel for each `apply_scale`.
    for apply in [false, true] {
        let cases: Vec<_> = cases.iter().filter(|&&(_, (a, b), _)| Gemm::combined_scale(a, b).1 == apply).collect();
        if cases.is_empty() {
            continue;
        }
        let kernel = g.build(apply);
        for &&((m, n, k, l), (sa, sb), clusters) in &cases {
            let (scale_ab, _) = Gemm::combined_scale(sa, sb);
            g.run(&kernel, &Problem { data, ..Problem::new(m, n, k, l) }, scale_ab, clusters);
        }
    }
}

/// What `f` panics with.
fn panic_text(f: impl FnOnce() -> Gemm + std::panic::UnwindSafe) -> String {
    let e = std::panic::catch_unwind(f).expect_err("expected a panic");
    e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()
}

/// The configuration, and the combinations of types and majors the example takes.
#[test]
fn configuration_and_validity() {
    let g = gemm((E4, E4, DType::F16), Majors::KKN, (128, 128), (1, 1), 1, true, GeluKind::Erf);
    assert_eq!((g.gemm.threads_per_cta, g.gemm.base.tile_shape_mnk), (256, (128, 128, 128)));
    let two = gemm((E4, E4, DType::BF16), Majors::KKN, (128, 256), (1, 1), 1, true, GeluKind::Poly11);
    assert_eq!((two.gemm.num_mma_warp_groups, two.gemm.threads_per_cta), (2, 384));
    assert!(Gemm::is_valid_dtypes(E4, E5, DType::F32, DType::BF16, 'k', 'k'));
    assert!(Gemm::is_valid_dtypes(DType::F16, DType::F16, DType::F32, DType::F16, 'm', 'n'));
    // 8-bit types are K-major only; BFloat16 inputs and Int32 sums are not the example's.
    assert!(!Gemm::is_valid_dtypes(E4, E4, DType::F32, DType::F16, 'm', 'k'));
    assert!(!Gemm::is_valid_dtypes(DType::BF16, DType::BF16, DType::F32, DType::BF16, 'k', 'k'));
    assert!(!Gemm::is_valid_dtypes(E4, DType::F16, DType::F32, DType::F16, 'k', 'k'));
    let e = panic_text(|| gemm((E4, E4, DType::I32), Majors::KKN, (128, 128), (1, 1), 1, true, GeluKind::Erf));
    assert!(e.contains("unsupported combination of types and majors"), "{e}");
    let e = panic_text(|| gemm((E4, E4, DType::F16), Majors::KKN, (256, 128), (1, 1), 1, true, GeluKind::Erf));
    assert!(e.contains("CTA tile shape M must be 64/128"), "{e}");
    // BFloat16 output gets the looser relative tolerance, a given one wins.
    use hopper_fp8_gelu_persistent_gemm::resolve_validation_rtol as rtol;
    assert_eq!(rtol(DType::F16, None), 1.0e-3);
    assert_eq!(rtol(DType::BF16, None), 1.6e-2);
    assert_eq!(rtol(DType::BF16, Some(0.5)), 0.5);
}

/// The two GELUs against the f64 erf form, on a vector sweep through the range the
/// polynomial clips (a bound on how far each strays, which the example's tolerance
/// allows).
#[test]
fn gelu_functions() {
    use hopper_fp8_gelu_persistent_gemm::{erf, erf_gelu, poly11_gelu};
    // The f64 erf.
    assert!((erf(0.5) - 0.520_499_877_813_046_5).abs() < 1e-14);
    assert!((erf(3.0) - 0.999_977_909_503_001_4).abs() < 1e-14);
    assert!((erf(-1.2) + 0.910_313_978_229_635_4).abs() < 1e-14);
    let xs: Vec<f32> = (-120..=120).map(|i| i as f32 * 0.05).collect();
    let kernel = Kernel::builder("gelu_functions").block_dim([1, 1, 1]).build({
        let n = xs.len();
        move || {
            let x = global_parameter_tensor::<f32>("x", Layout::col_major(n));
            let e = global_parameter_tensor::<f32>("e", Layout::col_major(n));
            let p = global_parameter_tensor::<f32>("p", Layout::col_major(n));
            let v = x.load_ssa();
            e.store_ssa(&erf_gelu(&v));
            p.store_ssa(&poly11_gelu(&v));
        }
    });
    let mut args =
        vec![KernelArg::f32(xs.clone()), KernelArg::f32(vec![0.0; xs.len()]), KernelArg::f32(vec![0.0; xs.len()])];
    kernel.simulate(LaunchConfig::new([1, 1, 1], [1, 1, 1]), &mut args).unwrap_or_else(|e| panic!("{e}"));
    let (e, p) = (args[1].to_f32(), args[2].to_f32());
    for (i, &x) in xs.iter().enumerate() {
        let x = f64::from(x);
        let want = 0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2));
        assert!((f64::from(e[i]) - want).abs() <= 1e-6 + 1e-6 * want.abs(), "erf_gelu({x}): {} vs {want}", e[i]);
        assert!((f64::from(p[i]) - want).abs() <= 2e-3 + 1e-3 * want.abs(), "poly11_gelu({x}): {} vs {want}", p[i]);
    }
}

/// Both operations, neutral and other scales, with Float16 output on FP8 inputs.
#[test]
fn kinds_and_scales() {
    for kind in [GeluKind::Erf, GeluKind::Poly11] {
        let g = gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (1, 1), 1, true, kind);
        check_all(
            &g,
            &[
                ((128, 64, 256, 1), (1.0, 1.0), 2),
                ((128, 64, 256, 1), (0.75, 1.25), 2),
                ((72, 80, 128, 1), (0.5, 0.25), 1),
                ((64, 64, 128, 1), (-1.0, 1.0), 1),
            ],
        );
    }
}

/// Float16, BFloat16 and Float32 output; E4M3 and E5M2 inputs in every pairing.
#[test]
fn output_and_input_types() {
    for c in [DType::F16, DType::BF16, DType::F32] {
        let g = gemm((E4, E4, c), Majors::KKN, (64, 64), (1, 1), 1, true, GeluKind::Erf);
        check_all(&g, &[((128, 64, 256, 1), (0.75, 1.25), 2)]);
    }
    for (a, b) in [(E4, E5), (E5, E4), (E5, E5)] {
        let g = gemm((a, b, DType::BF16), Majors::KKN, (64, 64), (1, 1), 1, true, GeluKind::Erf);
        check_all(&g, &[((64, 128, 128, 1), (0.5, 1.5), 2)]);
    }
}

/// Float16 inputs in the other majors (the example allows A in M and B in N, and C in M).
#[test]
fn float16_majors() {
    for (a, b, c) in [('m', 'k', 'n'), ('k', 'n', 'n'), ('k', 'k', 'm'), ('m', 'n', 'm')] {
        let g =
            gemm((DType::F16, DType::F16, DType::F16), Majors::new(a, b, c), (64, 64), (1, 1), 1, true, GeluKind::Erf);
        check_all(&g, &[((136, 72, 128, 1), (1.0, 1.0), 2)]);
    }
}

/// More k-tiles than the 2 forced stages, and a single k-tile.
#[test]
fn k_tiles_and_stages() {
    let mut g = gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (1, 1), 1, true, GeluKind::Erf);
    g.gemm.base.ab_stage = 2;
    // Small integers: the H100 sums FP8 products with 13 bits of fraction (`CUTE_RS_SIM_MMA=hopper`
    // models it), so fractional sums over 768 k miss the example's tolerance; integer sums are exact.
    check_all_with(
        &g,
        &[((64, 64, 128, 1), (1.0, 1.0), 1), ((128, 64, 768, 1), (0.5, 1.0), 2), ((72, 72, 640, 2), (1.0, 1.0), 3)],
        Data::Integers,
    );
}

/// Grids with fewer clusters than tiles in each swizzle and raster order.
#[test]
fn fewer_clusters_than_tiles() {
    for (swizzle, along_m) in [(1, true), (1, false), (2, true), (2, false)] {
        let g = gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (1, 1), swizzle, along_m, GeluKind::Erf);
        check_all(&g, &[((192, 128, 128, 1), (1.0, 1.0), 2), ((136, 200, 128, 1), (0.75, 1.25), 3)]);
    }
}

/// Every cluster shape, tile shape (including two MMA warpgroups) and the partial tiles.
#[test]
fn clusters_and_tiles() {
    let k = GeluKind::Erf;
    check_all(
        &gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (2, 1), 1, true, k),
        &[((256, 128, 128, 1), (1.0, 1.0), 2)],
    );
    check_all(
        &gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (1, 2), 2, false, k),
        &[((128, 256, 128, 1), (1.0, 1.0), 2)],
    );
    check_all(
        &gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (2, 2), 2, true, k),
        &[((192, 192, 128, 1), (1.0, 1.0), 2)],
    );
    check_all(
        &gemm((E4, E4, DType::F16), Majors::KKN, (128, 128), (1, 1), 1, true, k),
        &[((136, 200, 256, 1), (1.0, 1.0), 2)],
    );
    check_all(
        &gemm((E4, E4, DType::F16), Majors::KKN, (128, 256), (1, 1), 1, true, k),
        &[((128, 512, 128, 1), (0.75, 1.25), 1)],
    );
    check_all(
        &gemm((E4, E4, DType::F16), Majors::KKN, (128, 64), (1, 1), 1, true, k),
        &[((200, 72, 128, 2), (1.0, 1.0), 2)],
    );
}

/// The scheduler's seeds, race detector on.
#[test]
fn random_schedules() {
    let g = gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (2, 1), 1, true, GeluKind::Erf);
    let kernel = g.build(true);
    for seed in [1, 2, 3, 7, 11] {
        let opts = SimOptions { schedule: Schedule::Random { seed }, detect_races: true, ..SimOptions::default() };
        g.run_with(&kernel, &problem(256, 128, 256, 1), 0.9375, 2, &opts);
    }
}

/// The small case under every order the simulator knows.
#[test]
fn all_orders_on_a_small_case() {
    let mut g = gemm((E4, E4, DType::F16), Majors::KKN, (64, 64), (1, 1), 1, true, GeluKind::Poly11);
    g.gemm.base.ab_stage = 2;
    let kernel = g.build(true);
    let p = problem(64, 64, 256, 1);
    let mut args = g.inputs(&p, 0.75);
    kernel
        .simulate_all_orders(g.gemm.launch(64, 64, 1, 1), &mut args, &SimOptions::default())
        .unwrap_or_else(|e| panic!("{e}"));
    g.check(&p, 0.75, &args, 2.0e-3, None);
}
