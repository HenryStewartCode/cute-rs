// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Hopper examples on an sm_90 GPU: the WGMMA dense GEMM (clusters, multicast, every
//! major mode, Float16, BFloat16, FP8 and 8-bit integers, batches), the persistent GEMM with
//! the device's real cluster count, the FMHA forward (causal, grouped-query, persistent), the
//! FP8 GEMM with two accumulators, the FP8 GEMM with a GELU epilogue and the grouped GEMM,
//! each checked against the same CPU references as the simulator tests (`tests/hopper_gemm.rs`,
//! `tests/hopper_persistent_gemm.rs`, `tests/hopper_fmha.rs`, `tests/hopper_fp8_2xacc_gemm.rs`,
//! `tests/hopper_fp8_gelu_persistent_gemm.rs`, `tests/hopper_grouped_gemm.rs`), on problems
//! larger than the simulator can run. The `#[ignore]`d `bench_*` tests time the GEMM and the
//! FMHA at full size.
//!
//! Skipped on anything but sm_90 (set `CUTE_RS_EXPECT_SM=90` to make that a failure):
//!
//! ```text
//! cargo test --release --features cuda --test gpu_hopper
//! cargo test --release --features cuda --test gpu_hopper -- --ignored --nocapture bench_
//! ```

// hopper_persistent_gemm loads its own copy of hopper_gemm; this one gives its reference.
#![allow(clippy::duplicate_mod)]
// The examples are included as modules: their `main`s, and the helpers this file does not call, are unused here.
#![allow(dead_code)]

#[path = "../examples/hopper_gemm.rs"]
mod hopper_gemm;

#[path = "../examples/hopper_persistent_gemm.rs"]
mod hopper_persistent_gemm;

#[path = "../examples/hopper_fmha.rs"]
mod hopper_fmha;

#[path = "../examples/hopper_fp8_2xacc_gemm.rs"]
mod hopper_fp8_2xacc_gemm;

#[path = "../examples/hopper_fp8_gelu_persistent_gemm.rs"]
mod hopper_fp8_gelu_persistent_gemm;

#[path = "../examples/hopper_grouped_gemm.rs"]
mod hopper_grouped_gemm;

#[path = "support/gpu_device.rs"]
mod gpu_device;

use cute_rs::prelude::*;
use gpu_device::{Device, device, report};
use hopper_gemm::{Data, HopperWgmmaGemmKernel, Majors, Problem};

fn hopper(what: &str) -> Option<Device> {
    device(9, what)
}

fn gemm(
    ab: (DType, DType),
    c: DType,
    acc: DType,
    majors: Majors,
    tile_mn: (usize, usize),
    cluster_mn: (usize, usize),
) -> HopperWgmmaGemmKernel {
    HopperWgmmaGemmKernel::new(acc, tile_mn, cluster_mn).setup(ab.0, ab.1, c, majors)
}

fn f16(majors: Majors, tile_mn: (usize, usize), cluster_mn: (usize, usize)) -> HopperWgmmaGemmKernel {
    gemm((DType::F16, DType::F16), DType::F16, DType::F32, majors, tile_mn, cluster_mn)
}

/// Build `g` once, then run and check each problem on the device.
fn check_all(dev: &Device, g: &HopperWgmmaGemmKernel, problems: &[(usize, usize, usize, usize)], data: Data) {
    let kernel = g.build();
    let loaded = dev.load(&kernel);
    for &(m, n, k, l) in problems {
        let problem = Problem { data, ..Problem::new(m, n, k, l) };
        let mut args = hopper_gemm::inputs(g, &problem);
        loaded.launch(g.launch(m, n, l), &mut args);
        hopper_gemm::check(g, &problem, &args);
    }
}

#[test]
fn gemm_float16_clusters_on_device() {
    let Some(dev) = hopper("gemm_float16_clusters_on_device") else { return };
    let problems = [(128, 128, 64, 1), (200, 136, 72, 1), (1024, 1024, 1024, 1), (1000, 776, 520, 1)];
    for (tile, cluster) in [((128, 128), (1, 1)), ((128, 128), (2, 1)), ((128, 128), (1, 2)), ((64, 64), (2, 2))] {
        check_all(&dev, &f16(Majors::KKN, tile, cluster), &problems, Data::Integers);
    }
}

#[test]
fn gemm_float16_every_major_mode_on_device() {
    let Some(dev) = hopper("gemm_float16_every_major_mode_on_device") else { return };
    for a in ['k', 'm'] {
        for b in ['k', 'n'] {
            for c in ['n', 'm'] {
                let majors = Majors::new(a, b, c);
                check_all(
                    &dev,
                    &f16(majors, (64, 128), (2, 1)),
                    &[(128, 136, 72, 1), (512, 512, 256, 1)],
                    Data::Integers,
                );
                check_all(&dev, &f16(majors, (128, 64), (1, 2)), &[(136, 128, 64, 1)], Data::Integers);
            }
        }
    }
}

#[test]
fn gemm_two_warpgroups_and_batches_on_device() {
    let Some(dev) = hopper("gemm_two_warpgroups_and_batches_on_device") else { return };
    check_all(&dev, &f16(Majors::KKN, (128, 256), (1, 1)), &[(200, 264, 72, 1), (1024, 1024, 512, 1)], Data::Integers);
    check_all(&dev, &f16(Majors::new('m', 'n', 'm'), (128, 256), (2, 1)), &[(256, 256, 64, 1)], Data::Integers);
    check_all(&dev, &f16(Majors::new('m', 'k', 'n'), (64, 64), (2, 1)), &[(128, 64, 64, 3)], Data::Integers);
    check_all(&dev, &f16(Majors::KKN, (128, 128), (1, 1)), &[(136, 72, 80, 2), (512, 384, 256, 4)], Data::Integers);
}

#[test]
fn gemm_other_types_on_device() {
    use DType::{BF16, F8E4M3FN as E4, F8E5M2 as E5, F16, F32, I8, I32, U8};
    let Some(dev) = hopper("gemm_other_types_on_device") else { return };
    let cases = [
        (gemm((BF16, BF16), BF16, F32, Majors::KKN, (128, 128), (2, 1)), (256, 128, 128, 1)),
        (gemm((BF16, BF16), BF16, F32, Majors::new('m', 'n', 'm'), (64, 128), (1, 2)), (72, 200, 64, 1)),
        (gemm((F16, F16), F16, F16, Majors::KKN, (128, 128), (1, 2)), (128, 200, 128, 1)),
        (gemm((F16, F16), F32, F32, Majors::new('k', 'k', 'm'), (128, 128), (2, 1)), (200, 128, 64, 1)),
        (gemm((E4, E4), F16, F32, Majors::KKN, (128, 128), (1, 1)), (512, 512, 512, 1)),
        (gemm((E4, E5), F32, F32, Majors::KKN, (128, 128), (2, 1)), (256, 128, 144, 1)),
        (gemm((E5, E4), F16, F16, Majors::new('k', 'k', 'm'), (64, 128), (1, 2)), (64, 256, 128, 1)),
        (gemm((E5, E5), E5, F32, Majors::KKN, (128, 64), (2, 1)), (200, 64, 128, 1)),
        (gemm((I8, I8), I32, I32, Majors::KKN, (128, 128), (2, 1)), (512, 256, 384, 1)),
        (gemm((U8, I8), F16, I32, Majors::KKN, (64, 64), (1, 2)), (64, 128, 160, 1)),
    ];
    for (g, problem) in &cases {
        check_all(&dev, g, &[*problem], Data::Integers);
    }
}

#[test]
fn gemm_fractions_on_device() {
    let Some(dev) = hopper("gemm_fractions_on_device") else { return };
    let cases = [
        f16(Majors::KKN, (128, 128), (2, 1)),
        gemm((DType::BF16, DType::BF16), DType::BF16, DType::F32, Majors::KKN, (128, 128), (1, 2)),
        gemm((DType::F16, DType::F16), DType::F16, DType::F16, Majors::new('m', 'n', 'n'), (128, 64), (1, 1)),
        gemm((DType::F8E4M3FN, DType::F8E5M2), DType::F32, DType::F32, Majors::KKN, (128, 128), (1, 1)),
    ];
    for g in &cases {
        check_all(&dev, g, &[(136, 256, 256, 1), (768, 512, 1024, 1)], Data::Fractions);
    }
}

/// The persistent GEMM with as many clusters as the device holds, and with fewer (so each
/// cluster runs several tiles), checked with the dense port's reference.
#[test]
fn persistent_gemm_on_device() {
    let Some(dev) = hopper("persistent_gemm_on_device") else { return };
    for (tile, cluster, swizzle, along_m) in
        [((128, 128), (2, 1), 2, true), ((128, 128), (1, 2), 1, false), ((128, 256), (1, 1), 4, true)]
    {
        let p =
            hopper_persistent_gemm::HopperWgmmaGemmPersistentKernel::new(DType::F32, tile, cluster, swizzle, along_m)
                .setup(DType::F16, DType::F16, DType::F16, hopper_persistent_gemm::Majors::KKN);
        // The same configuration as the dense port sees it, for its reference and check.
        let twin = f16(Majors::KKN, tile, cluster);
        let device_clusters = p.max_active_clusters_on_device().expect("max active clusters");
        let kernel = p.build();
        let loaded = dev.load(&kernel);
        for (m, n, k, l) in [(384, 256, 128, 1), (1024, 1024, 512, 1), (2000, 1032, 264, 2)] {
            for clusters in [device_clusters, 3] {
                let problem = hopper_persistent_gemm::Problem::new(m, n, k, l);
                let mut args = p.inputs(&problem);
                loaded.launch(p.launch(m, n, l, clusters), &mut args);
                hopper_gemm::check(&twin, &Problem::new(m, n, k, l), &args[..7]);
            }
        }
    }
}

/// The FMHA forward: plain, causal, grouped-query and persistent, against the CPU's
/// attention and log-sum-exp.
#[test]
fn fmha_on_device() {
    use hopper_fmha::{Problem as Attn, check, fmha_for, inputs};
    let Some(dev) = hopper("fmha_on_device") else { return };
    let sms = dev.sm_count() as usize;
    let cases = [
        (Attn::new(1, 128, 200, 2, 1, 64).causal(), (64, 128), false),
        (Attn::new(2, 130, 200, 4, 2, 64), (64, 128), true),
        (Attn::new(1, 300, 300, 2, 1, 64).causal(), (64, 128), true),
        (Attn::new(2, 1024, 1024, 8, 2, 64), (64, 128), true),
        (Attn::new(1, 512, 777, 4, 4, 64).causal(), (64, 64), false),
    ];
    for (p, tile, persistent) in &cases {
        let fmha = fmha_for(p, *tile, DType::F16, DType::F16, *persistent);
        let kernel = fmha.build();
        let mut args = inputs(&fmha, p);
        dev.run(&kernel, fmha.launch(p.s_q, p.h, p.b, sms), &mut args);
        check(&fmha, p, &args);
    }
}

/// Float16 GEMM throughput at 8192^3 (fractions; C unchecked: the tests above check the same
/// kernels). Compare with CUTLASS's `hopper` example or cuBLAS on the same GPU.
#[test]
#[ignore = "a timing, for the hardware runs"]
fn bench_gemm() {
    let Some(dev) = hopper("bench_gemm") else { return };
    let (m, n, k) = (8192, 8192, 8192);
    for (tile, cluster) in [((128, 128), (2, 1)), ((128, 256), (2, 1)), ((128, 256), (1, 2))] {
        let g = f16(Majors::KKN, tile, cluster);
        let kernel = g.build();
        let loaded = dev.load(&kernel);
        let mut args = hopper_gemm::inputs(&g, &Problem { data: Data::Fractions, ..Problem::new(m, n, k, 1) });
        let s = loaded.best_of(10, g.launch(m, n, 1), &mut args);
        report(&g.name(), &format!("{m}x{n}x{k}"), 2.0 * (m * n * k) as f64, s);
    }
    let p = hopper_persistent_gemm::HopperWgmmaGemmPersistentKernel::new(DType::F32, (128, 256), (2, 1), 4, true)
        .setup(DType::F16, DType::F16, DType::F16, hopper_persistent_gemm::Majors::KKN);
    let kernel = p.build();
    let loaded = dev.load(&kernel);
    let mut args = p.inputs(&hopper_persistent_gemm::Problem::new(m, n, k, 1));
    let clusters = p.max_active_clusters_on_device().expect("max active clusters");
    let s = loaded.best_of(10, p.launch(m, n, 1, clusters), &mut args);
    report(&p.name(), &format!("{m}x{n}x{k}"), 2.0 * (m * n * k) as f64, s);
}

/// FMHA forward throughput (Float16, head dim 64), not causal and causal.
#[test]
#[ignore = "a timing, for the hardware runs"]
fn bench_fmha() {
    use hopper_fmha::{Problem as Attn, fmha_for, inputs};
    let Some(dev) = hopper("bench_fmha") else { return };
    let sms = dev.sm_count() as usize;
    for p in [Attn::new(4, 4096, 4096, 16, 16, 64), Attn::new(4, 4096, 4096, 16, 16, 64).causal()] {
        let fmha = fmha_for(&p, (64, 128), DType::F16, DType::F16, true);
        let kernel = fmha.build();
        let loaded = dev.load(&kernel);
        let mut args = inputs(&fmha, &p);
        let s = loaded.best_of(10, fmha.launch(p.s_q, p.h, p.b, sms), &mut args);
        let full = 4.0 * (p.b * p.h * p.s_q * p.s_k * p.d) as f64;
        let flops = if p.is_causal { full / 2.0 } else { full };
        report(
            &fmha.name(),
            &format!("b{}h{}s{}d{}{}", p.b, p.h, p.s_q, p.d, if p.is_causal { "c" } else { "" }),
            flops,
            s,
        );
    }
}

/// The FP8 GEMM with two accumulators: each problem with as many clusters as the device holds
/// and with 3 (so that each cluster runs several tiles), checked against the scaled CPU GEMM.
#[test]
fn fp8_2xacc_gemm_on_device() {
    use hopper_fp8_2xacc_gemm::{Data, HopperFP8WarpSpecialized2xAccGemmKernel as Gemm, Problem};
    let Some(dev) = hopper("fp8_2xacc_gemm_on_device") else { return };
    // (tile, cluster, swizzle, raster along M, promotion interval, D), scales, problems, data.
    type Config = ((usize, usize), (usize, usize), usize, bool, usize, DType);
    let cases: [(Config, (f32, f32), &[(usize, usize, usize, usize)], Data); 6] = [
        (
            ((128, 128), (1, 2), 1, true, 4, DType::F16),
            (1.0, 1.0),
            &[(256, 256, 512, 1), (1000, 776, 528, 1), (1024, 1024, 1024, 1)],
            Data::Integers,
        ),
        (
            ((128, 256), (2, 1), 2, true, 8, DType::F32),
            (0.5, 2.0),
            &[(512, 512, 256, 1), (520, 392, 272, 2)],
            Data::Integers,
        ),
        (
            ((64, 64), (2, 2), 1, false, 4, DType::F8E4M3FN),
            (0.25, 0.5),
            &[(128, 128, 128, 1), (384, 256, 512, 1)],
            Data::Integers,
        ),
        (
            ((128, 64), (1, 1), 2, false, 12, DType::F16),
            (1.0, 1.0),
            &[(256, 192, 160, 1), (640, 512, 736, 1)],
            Data::Integers,
        ),
        (
            ((128, 128), (2, 1), 1, true, 4, DType::F16),
            (1.5, 0.75),
            &[(256, 256, 1024, 1), (768, 512, 1024, 2)],
            Data::Fractions,
        ),
        (((128, 128), (1, 1), 1, true, 16, DType::F32), (1.0, 1.0), &[(384, 256, 2048, 1)], Data::Fractions),
    ];
    for ((tile, cluster, swizzle, along_m, interval, d), scales, problems, data) in cases {
        let g = Gemm::new(tile, cluster, swizzle, along_m, interval).setup(d);
        let device_clusters = g.max_active_clusters_on_device().expect("max active clusters");
        let kernel = g.build();
        let loaded = dev.load(&kernel);
        for &(m, n, k, l) in problems {
            for clusters in [device_clusters, 3] {
                let problem = Problem { data, ..Problem::new(m, n, k, l) };
                let mut args = g.inputs(&problem, scales.0, scales.1);
                loaded.launch(g.gemm.launch(m, n, l, clusters), &mut args);
                g.check(&problem, scales, &args);
            }
        }
    }
}

/// The FP8 GEMM with the GELU epilogue: both GELUs, neutral and other scales, FP8 and Float16
/// inputs, Float16, BFloat16 and Float32 output, against the f64 GELU of the CPU GEMM with
/// the example's tolerances. The FP8 inputs are small integers: the tensor cores sum FP8
/// products with fewer bits than Float32 (which is what the 2xAcc example works around), so
/// fractions over a few hundred k drift past the example's tolerance on the device (on CuTe
/// DSL's build of the example as on the port's); the Float16 inputs are fractions.
#[test]
fn fp8_gelu_persistent_gemm_on_device() {
    use DType::{BF16, F8E4M3FN as E4, F8E5M2 as E5, F16, F32};
    use hopper_fp8_gelu_persistent_gemm::{
        DEFAULT_VALIDATION_ATOL, Data, GeluKind, HopperFP8GeluPersistentGemmKernel as Gemm, Majors, Problem,
    };
    let Some(dev) = hopper("fp8_gelu_persistent_gemm_on_device") else { return };
    let problems = [(256, 256, 256, 1), (1000, 776, 512, 1), (1024, 512, 768, 2)];
    let cases = [
        (Gemm::new((128, 128), (1, 1), 1, true, GeluKind::Erf).setup(E4, E4, F16, Majors::KKN), (1.0, 1.0)),
        (Gemm::new((128, 128), (1, 1), 1, true, GeluKind::Erf).setup(E4, E4, F16, Majors::KKN), (0.75, 1.25)),
        (Gemm::new((128, 256), (2, 1), 2, true, GeluKind::Poly11).setup(E4, E5, BF16, Majors::KKN), (0.5, 1.0)),
        (
            Gemm::new((64, 128), (1, 2), 1, false, GeluKind::Erf).setup(F16, F16, F32, Majors::new('m', 'n', 'm')),
            (1.0, 1.0),
        ),
        (Gemm::new((128, 64), (2, 2), 1, true, GeluKind::Poly11).setup(E5, E5, F16, Majors::KKN), (2.0, 1.0)),
    ];
    for (g, (sa, sb)) in &cases {
        let (scale_ab, apply_scale) = Gemm::combined_scale(*sa, *sb);
        let data = if g.gemm.base.a_dtype.bits() == 8 { Data::Integers } else { Data::Fractions };
        let device_clusters = g.max_active_clusters_on_device().expect("max active clusters");
        let kernel = g.build(apply_scale);
        let loaded = dev.load(&kernel);
        for &(m, n, k, l) in &problems {
            for clusters in [device_clusters, 3] {
                let problem = Problem { data, ..Problem::new(m, n, k, l) };
                let mut args = g.inputs(&problem, scale_ab);
                loaded.launch(g.gemm.launch(m, n, l, clusters), &mut args);
                g.check(&problem, scale_ab, &args, DEFAULT_VALIDATION_ATOL, None);
            }
        }
    }
}

/// Run the grouped GEMM `g` on `groups` with at most `clusters` clusters on the device and check
/// every group's C and the elements between the groups. Each group must pass the example's
/// alignment check: a TMA descriptor's strides are multiples of 16 bytes, and the device
/// computes wrong tiles for a group whose contiguous extent is not (the simulator does not).
fn grouped_on_device(
    loaded: &gpu_device::Loaded<'_>,
    g: &hopper_grouped_gemm::HopperGroupedGemmPersistentKernel,
    groups: &hopper_grouped_gemm::Groups,
    clusters: u32,
) {
    let b = &g.gemm.base;
    let majors = hopper_gemm::Majors::new(
        if b.a_layout.is_m_major_a() { 'm' } else { 'k' },
        if b.b_layout.is_n_major_b() { 'n' } else { 'k' },
        if b.c_layout.is_m_major_c() { 'm' } else { 'n' },
    );
    for &(m, n, k) in &groups.mnk {
        assert!(
            hopper_gemm::HopperWgmmaGemmKernel::is_valid_tensor_alignment(m, n, k, 1, b.a_dtype, b.c_dtype, majors),
            "group {m}x{n}x{k}: a contiguous extent is not 16-byte aligned"
        );
    }
    let host = g.host_problem(groups);
    let total = groups
        .total_num_clusters((b.tile_shape_mnk.0 * b.cluster_shape_mn.0, b.tile_shape_mnk.1 * b.cluster_shape_mn.1));
    let launch = g.launch(total, clusters);
    let ctas = launch.grid.iter().map(|&x| x as usize).product::<usize>();
    let mut args = g.inputs(groups, &host, ctas);
    loaded.launch(launch, &mut args);
    g.check(groups, &host, &args);
}

/// The grouped GEMM: ragged groups, a group smaller than a tile and one with no k-tiles, more
/// groups than the scheduler's search window, both tensor-map update modes, every cluster
/// shape, two MMA warpgroups, FP8 and 8-bit integer inputs and the other majors.
#[test]
fn grouped_gemm_on_device() {
    use DType::{F8E4M3FN as E4, F16, F32, I8, I32};
    use cute_rs::utils::TensorMapUpdateMode::{GMEM, SMEM};
    use hopper_grouped_gemm::{Data, Groups, HopperGroupedGemmPersistentKernel as Gemm, Majors};
    let Some(dev) = hopper("grouped_gemm_on_device") else { return };
    // Every contiguous extent a multiple of 16 bytes, as the example requires of each group.
    let ragged: &[(usize, usize, usize)] = &[(256, 192, 64), (48, 128, 192), (136, 72, 64), (64, 64, 0)];
    let large: &[(usize, usize, usize)] = &[(1024, 1024, 512), (512, 2048, 256), (1000, 776, 528), (8, 8, 16)];
    let many: Vec<(usize, usize, usize)> =
        (0..40).map(|i| (64 + 8 * (i % 7), 64 + 16 * (i % 5), 32 + 32 * (i % 3))).collect();
    let cases: Vec<(Gemm, Vec<&[(usize, usize, usize)]>)> = vec![
        (Gemm::new(F32, (128, 128), (1, 1), 4, SMEM).setup(F16, F16, F16, Majors::KKN), vec![ragged, large]),
        (Gemm::new(F32, (128, 128), (1, 1), 4, GMEM).setup(F16, F16, F16, Majors::KKN), vec![ragged, large]),
        (Gemm::new(F32, (128, 256), (2, 1), 4, SMEM).setup(F16, F16, F16, Majors::KKN), vec![ragged, large]),
        (Gemm::new(F32, (128, 128), (1, 2), 4, GMEM).setup(F16, F16, F32, Majors::KKN), vec![ragged, large]),
        (
            Gemm::new(F32, (64, 64), (2, 2), 4, SMEM).setup(F16, F16, F16, Majors::new('m', 'n', 'm')),
            vec![ragged, large],
        ),
        (Gemm::new(F32, (128, 128), (2, 1), 4, SMEM).setup(E4, E4, F16, Majors::KKN), vec![ragged, large]),
        (Gemm::new(I32, (128, 128), (1, 1), 4, SMEM).setup(I8, I8, I32, Majors::KKN), vec![ragged, large]),
        (Gemm::new(F32, (64, 128), (1, 1), 40, SMEM).setup(F16, F16, F16, Majors::KKN), vec![&many]),
    ];
    for (g, sets) in &cases {
        let device_clusters = g.max_active_clusters_on_device().expect("max active clusters");
        let kernel = g.build();
        let loaded = dev.load(&kernel);
        for mnk in sets {
            for clusters in [device_clusters, 2] {
                grouped_on_device(&loaded, g, &Groups::new(mnk), clusters);
            }
        }
    }
    // Fractions, whose sums round: within the check's tolerance.
    let g = Gemm::new(F32, (128, 128), (2, 1), 3, SMEM).setup(F16, F16, F16, Majors::KKN);
    let kernel = g.build();
    let loaded = dev.load(&kernel);
    let groups =
        Groups { data: Data::Fractions, ..Groups::new(&[(512, 512, 1024), (136, 256, 64), (1024, 128, 2048)]) };
    grouped_on_device(&loaded, &g, &groups, g.max_active_clusters_on_device().expect("max active clusters"));
}

/// Many launches of one configuration of each of the three ports, every output checked, with
/// fewer clusters than tiles so that every cluster walks several tiles: nothing hangs and every
/// launch gives the same right answer.
#[test]
fn fp8_and_grouped_gemms_many_launches_on_device() {
    use cute_rs::utils::TensorMapUpdateMode::SMEM;
    const LAUNCHES: usize = 100;
    let Some(dev) = hopper("fp8_and_grouped_gemms_many_launches_on_device") else { return };
    {
        use hopper_fp8_2xacc_gemm::{HopperFP8WarpSpecialized2xAccGemmKernel as Gemm, Problem};
        let g = Gemm::new((128, 128), (1, 2), 1, true, 4).setup(DType::F16);
        let kernel = g.build();
        let loaded = dev.load(&kernel);
        let problem = Problem::new(512, 512, 512, 1);
        for i in 0..LAUNCHES {
            let mut args = g.inputs(&problem, 1.0, 1.0);
            // D starts as NaN, so that a launch that leaves a tile unwritten shows.
            args[6] = KernelArg::f16_from_f32(&vec![f32::NAN; 512 * 512]);
            loaded.launch(g.gemm.launch(512, 512, 1, 3 + (i % 5) as u32), &mut args);
            g.check(&problem, (1.0, 1.0), &args);
        }
    }
    {
        use hopper_fp8_gelu_persistent_gemm::{
            DEFAULT_VALIDATION_ATOL, Data, GeluKind, HopperFP8GeluPersistentGemmKernel as Gemm, Majors, Problem,
        };
        let g = Gemm::new((128, 128), (2, 1), 1, true, GeluKind::Erf).setup(
            DType::F8E4M3FN,
            DType::F8E4M3FN,
            DType::F16,
            Majors::KKN,
        );
        let kernel = g.build(true);
        let loaded = dev.load(&kernel);
        let problem = Problem { data: Data::Integers, ..Problem::new(512, 512, 512, 1) };
        for i in 0..LAUNCHES {
            let mut args = g.inputs(&problem, 0.75);
            args[6] = KernelArg::f16_from_f32(&vec![f32::NAN; 512 * 512]);
            loaded.launch(g.gemm.launch(512, 512, 1, 3 + (i % 5) as u32), &mut args);
            g.check(&problem, 0.75, &args, DEFAULT_VALIDATION_ATOL, None);
        }
    }
    {
        use hopper_grouped_gemm::{Groups, HopperGroupedGemmPersistentKernel as Gemm, Majors};
        let groups = Groups::new(&[(256, 192, 64), (48, 128, 192), (136, 72, 64), (64, 64, 0), (512, 384, 256)]);
        let g = Gemm::new(DType::F32, (128, 128), (2, 1), groups.mnk.len(), SMEM).setup(
            DType::F16,
            DType::F16,
            DType::F16,
            Majors::KKN,
        );
        let kernel = g.build();
        let loaded = dev.load(&kernel);
        for i in 0..LAUNCHES {
            grouped_on_device(&loaded, &g, &groups, 2 + (i % 4) as u32);
        }
    }
}
