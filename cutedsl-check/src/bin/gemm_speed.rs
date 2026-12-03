// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device time of the `tensorop_gemm`, `ampere_sgemm`, `hopper_gemm`, `hopper_persistent_gemm`,
//! `hopper_fp8_2xacc_gemm`, `hopper_fp8_gelu_persistent_gemm`, `hopper_grouped_gemm` and
//! `hopper_fmha` ports on large problems, for the comparison with NVIDIA's kernels,
//! `torch.matmul` and PyTorch's attention that `reference/time_gemms.py` times.
//!
//! ```text
//! gemm_speed [--warmup N] [--reps N] [--dump DIR] [--ptxas] CASE...
//! ```
//!
//! A case is `tensorop.TYPE.MxNxK` (TYPE `f16`, `bf16`, `e4m3` or `e5m2`; Float32 C; options may
//! follow the type, as `f16+raster+regpipe+permn+s4`: `GemmConfig::raster`, `reg_pipeline`,
//! `permute_n` on, `noraster`, `noregpipe`, `nopermn` off, `sN` the number of stages),
//! `sgemm.MAJORS.MxNxK` (MAJORS the A, B and C major modes, as `mkn`),
//! `hopper.TYPE.MxNxK` or `hpersist.TYPE.MxNxK` (TYPE `f16` or `bf16` for A, B and C, K-major A
//! and B, N-major C, a Float32 accumulator; options `tMxN` the CTA tile, default 128x256, `cMxN`
//! the cluster, default 2x1, `clusterrel` to release peer CTAs' stages at cluster scope, and for
//! the persistent kernel `swS` the scheduler's swizzle and `rn` rastering along N; its grid has
//! the device's `max_active_clusters`), `fp8x2.D.MxNxK` (the FP8 GEMM with two accumulators: E4M3
//! A and B, D `f16`, `f32` or `e4m3`, scales 1; options `tMxN`, `cMxN`, `swS` and `rn` as above,
//! default 128x128 and 1x2 as the example's, and `iN` the promotion interval, default 4),
//! `fp8gelu.AB.MxNxK` (the FP8 GEMM with the erf GELU epilogue: A and B both `e4m3`, `e5m2` or
//! `f16`, Float16 C, no scale; options as above, default 128x128 and 1x1, `poly` for the
//! polynomial GELU, `scaled` for a scale of 0.5), `grouped.TYPE.GxMxNxK` (the grouped GEMM on G
//! groups of M x N x K: TYPE `f16` or `e4m3` A and B, Float16 C; options `tMxN`, `cMxN`, default
//! 128x128 and 1x1, `gmem` for the global-memory tensor-map update), all K-major with an
//! N-major output and the device's `max_active_clusters`, or `fmha.TYPE.BxHxSxD` (Float16 or BFloat16, H heads of
//! queries and of keys; options `causal`, `nN` the K/V tile, default 128, `static` for one CTA
//! per tile, `nowaitlimit` for waits without a suspend-time hint). Each kernel is compiled once,
//! its inputs (uniform in [-1, 1) rounded to the input type; the FMHA's are its example's)
//! uploaded once, and then launched `--warmup` times and `--reps` times more, every launch
//! between its own pair of CUDA events on one stream, all queued before the host waits, so the
//! times are the kernels' alone. The median and the minimum are printed, with TFLOP/s at the
//! median, the registers per thread and a check: 256 elements of C against a float64 reference
//! (of the GELU for `fp8gelu`, over the groups for `grouped`), or for the FMHA 64 rows of O
//! against an f64 attention. `--dump DIR` keeps the PTX (and with
//! `--ptxas` the cubin and SASS) in DIR; `--ptxas` loads the cubin of the CUDA toolkit's
//! `ptxas` instead of leaving the PTX to the driver's JIT. Needs the `cuda` feature.

#![allow(dead_code, unexpected_cfgs, clippy::duplicate_mod, clippy::too_many_arguments, clippy::type_complexity)]

#[cfg(feature = "cuda")]
#[path = "../../../examples/ampere_sgemm.rs"]
mod ampere_sgemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/blackwell_dense_gemm.rs"]
mod blackwell_dense_gemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/blackwell_fp16_gemm.rs"]
mod blackwell_fp16_gemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/cute_ext_dense_gemm_persistent.rs"]
mod cute_ext_dense_gemm_persistent;
#[cfg(feature = "cuda")]
#[path = "../../../examples/hopper_fmha.rs"]
mod hopper_fmha;
#[cfg(feature = "cuda")]
#[path = "../../../examples/hopper_fp8_2xacc_gemm.rs"]
mod hopper_fp8_2xacc_gemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/hopper_fp8_gelu_persistent_gemm.rs"]
mod hopper_fp8_gelu_persistent_gemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/hopper_gemm.rs"]
mod hopper_gemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/hopper_grouped_gemm.rs"]
mod hopper_grouped_gemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/hopper_persistent_gemm.rs"]
mod hopper_persistent_gemm;
#[cfg(feature = "cuda")]
#[path = "../../../examples/tensorop_gemm.rs"]
mod tensorop_gemm;

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!(
        "gemm_speed needs the cuda feature: cargo run --release -p cute-rs-cutedsl-check --features cuda --bin gemm_speed"
    );
    std::process::exit(2);
}

#[cfg(feature = "cuda")]
fn main() {
    if let Err(e) = speed::main() {
        eprintln!("gemm_speed: {e}");
        std::process::exit(1);
    }
}

#[cfg(feature = "cuda")]
mod speed {
    use super::{
        ampere_sgemm, blackwell_dense_gemm, blackwell_fp16_gemm, cute_ext_dense_gemm_persistent, hopper_fmha,
        hopper_fp8_2xacc_gemm, hopper_fp8_gelu_persistent_gemm, hopper_gemm, hopper_grouped_gemm,
        hopper_persistent_gemm, tensorop_gemm,
    };
    use cute_rs::cuda::{CudaContext, DeviceArg, EventFlags};
    use cute_rs::prelude::*;

    struct Args {
        warmup: usize,
        reps: usize,
        dump: Option<String>,
        ptxas: bool,
        cases: Vec<String>,
    }

    fn parse_args() -> Result<Args, String> {
        let mut a = Args { warmup: 10, reps: 50, dump: None, ptxas: false, cases: Vec::new() };
        let mut it = std::env::args().skip(1);
        while let Some(arg) = it.next() {
            let mut value = |name: &str| it.next().ok_or(format!("{name} takes a value"));
            match arg.as_str() {
                "--warmup" => a.warmup = value("--warmup")?.parse().map_err(|e| format!("--warmup: {e}"))?,
                "--reps" => a.reps = value("--reps")?.parse().map_err(|e| format!("--reps: {e}"))?,
                "--dump" => a.dump = Some(value("--dump")?),
                "--ptxas" => a.ptxas = true,
                c if !c.starts_with("--") => a.cases.push(c.to_string()),
                other => return Err(format!("unknown option {other}")),
            }
        }
        if a.cases.is_empty() || a.reps == 0 {
            return Err("usage: gemm_speed [--warmup N] [--reps N] [--dump DIR] [--ptxas] CASE...".into());
        }
        Ok(a)
    }

    /// `AxBx...` as numbers.
    fn dims(s: &str) -> Result<Vec<usize>, String> {
        s.split('x').map(|x| x.parse().map_err(|e| format!("{s}: {e}"))).collect()
    }

    /// Values uniform in [-1, 1) from `seed`.
    fn uniform(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// The largest error of sampled elements of the output, from its argument.
    type Check = Box<dyn Fn(&KernelArg) -> f64>;

    /// One problem ready to launch: the kernel, its launch, its packed arguments, which
    /// argument is checked and how, and the flops of one launch.
    struct Problem {
        kernel: Kernel,
        launch: LaunchConfig,
        args: Vec<KernelArg>,
        out: usize,
        check: Check,
        tol: f64,
        flops: f64,
    }

    /// `TYPE+option+...`: the type and the options.
    fn options(variant: &str) -> (&str, Vec<&str>) {
        let mut it = variant.split('+');
        (it.next().unwrap_or_default(), it.collect())
    }

    /// `tMxN` or `cMxN` (tile or cluster) as a pair.
    fn pair(opt: &str) -> Result<(usize, usize), String> {
        let v = dims(&opt[1..])?;
        match v[..] {
            [a, b] => Ok((a, b)),
            _ => Err(format!("{opt}: not {}MxN", &opt[..1])),
        }
    }

    /// The largest error of 256 elements of C (read row-major from its argument by `c_row_major`)
    /// against float64 over the row-major `M x K` A and `N x K` B, relative to `sum |a| |b|`.
    fn gemm_check(a: Vec<f32>, b: Vec<f32>, (m, n, k): (usize, usize, usize), c_row_major: RowMajor) -> Check {
        Box::new(move |arg| {
            let c = c_row_major(arg);
            let mut worst = 0.0f64;
            let mut state = 99u64;
            for _ in 0..256 {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let (i, j) = ((state >> 33) as usize % m, (state >> 13) as usize % n);
                let (mut s, mut abs) = (0.0f64, 0.0f64);
                for l in 0..k {
                    let x = a[i * k + l] as f64 * b[j * k + l] as f64;
                    s += x;
                    abs += x.abs();
                }
                worst = worst.max((c[i * n + j] as f64 - s).abs() / abs.max(1e-30));
            }
            worst
        })
    }

    /// C as a row-major `M x N` matrix, from its argument.
    type RowMajor = Box<dyn Fn(&KernelArg) -> Vec<f32>>;

    fn problem(case: &str) -> Result<Problem, String> {
        let parts: Vec<&str> = case.split('.').collect();
        let [family, variant, shape] = parts[..] else { return Err(format!("{case}: not FAMILY.VARIANT.SIZE")) };
        let d = dims(shape)?;
        if family == "fmha" {
            return fmha(case, variant, &d);
        }
        if family == "grouped" {
            return grouped(case, variant, &d);
        }
        let [m, n, k] = d[..] else { return Err(format!("{case}: not MxNxK")) };
        let gemm_flops = 2.0 * (m * n * k) as f64;
        match family {
            "tensorop" => {
                use tensorop_gemm::GemmConfig;
                // `TYPE+option+...`: `raster`, `regpipe` (GemmConfig's fields) and `sN`
                // (N pipeline stages).
                let (ty, opts) = options(variant);
                let mut cfg = match ty {
                    "f16" => GemmConfig::new(m, n, k),
                    "bf16" => GemmConfig { ab: DType::BF16, ..GemmConfig::new(m, n, k) },
                    "e4m3" => GemmConfig::fp8(m, n, k, DType::F8E4M3FN),
                    "e5m2" => GemmConfig::fp8(m, n, k, DType::F8E5M2),
                    t => return Err(format!("{case}: no tensorop type {t}")),
                };
                for opt in opts {
                    match opt {
                        "raster" => cfg.raster = true,
                        "noraster" => cfg.raster = false,
                        "regpipe" => cfg.reg_pipeline = true,
                        "noregpipe" => cfg.reg_pipeline = false,
                        "permn" => cfg.permute_n = true,
                        "nopermn" => cfg.permute_n = false,
                        s if s.starts_with('s') && s[1..].parse::<usize>().is_ok() => {
                            cfg.stages = s[1..].parse().unwrap()
                        }
                        o => return Err(format!("{case}: no tensorop option {o}")),
                    }
                }
                let a_arg = tensorop_gemm::input(cfg.ab, &uniform(m * k, 1));
                let b_arg = tensorop_gemm::input(cfg.ab, &uniform(n * k, 2));
                let (a, b) = (a_arg.to_f32(), b_arg.to_f32());
                Ok(Problem {
                    kernel: tensorop_gemm::build(cfg),
                    launch: LaunchConfig::new([(m / cfg.bm) as u32, (n / cfg.bn) as u32, 1], [128, 1, 1]),
                    args: vec![a_arg, b_arg, KernelArg::f32(vec![0.0; m * n])],
                    out: 2,
                    check: gemm_check(a, b, (m, n, k), Box::new(|c| c.to_f32())),
                    tol: 1e-3,
                    flops: gemm_flops,
                })
            }
            "sgemm" => {
                let mj: Vec<char> = variant.chars().collect();
                let [ma, mb, mc] = mj[..] else { return Err(format!("{case}: majors are three letters")) };
                let d = [16, 4, 1].into_iter().find(|d| m.is_multiple_of(*d) && n.is_multiple_of(*d)).unwrap();
                let majors = ampere_sgemm::Majors::new(ma, mb, mc, d);
                let typed = ampere_sgemm::build_for(majors);
                let (a, b) = (uniform(m * k, 1), uniform(n * k, 2));
                let (a_m, b_n) = (ma == 'm', mb == 'n');
                let host = (
                    ampere_sgemm::host_tensor(&a, m, k, a_m, if a_m { d } else { 1 }),
                    ampere_sgemm::host_tensor(&b, n, k, b_n, if b_n { d } else { 1 }),
                    ampere_sgemm::host_tensor(&vec![0.0; m * n], m, n, mc == 'm', d),
                );
                let args = typed.pack(&host).map_err(|e| e.to_string())?;
                let c_stride = (*host.2.stride().leaves()[0], *host.2.stride().leaves()[1]);
                Ok(Problem {
                    kernel: typed.into_kernel(),
                    launch: ampere_sgemm::launch(m, n),
                    args,
                    out: 2,
                    check: gemm_check(
                        a,
                        b,
                        (m, n, k),
                        Box::new(move |c| {
                            let data = c.to_f32();
                            (0..m * n).map(|e| data[(e / n) * c_stride.0 + (e % n) * c_stride.1]).collect()
                        }),
                    ),
                    tol: 1e-3,
                    flops: gemm_flops,
                })
            }
            "hopper" | "hpersist" => {
                // `TYPE+tMxN+cMxN+swS+rn`: tile, cluster, the persistent scheduler's swizzle and
                // rastering along N.
                let (ty, opts) = options(variant);
                let dt = match ty {
                    "f16" => DType::F16,
                    "bf16" => DType::BF16,
                    t => return Err(format!("{case}: no Hopper GEMM type {t}")),
                };
                let (mut tile, mut cluster, mut swizzle, mut along_m) = ((128, 256), (2, 1), 1, true);
                let mut cluster_release = false;
                for opt in opts {
                    match opt {
                        "rn" => along_m = false,
                        "clusterrel" => cluster_release = true,
                        o if o.starts_with("sw") => swizzle = o[2..].parse().map_err(|e| format!("{case}: {e}"))?,
                        o if o.starts_with('t') => tile = pair(o)?,
                        o if o.starts_with('c') => cluster = pair(o)?,
                        o => return Err(format!("{case}: no Hopper GEMM option {o}")),
                    }
                }
                let a_arg = hopper_gemm::buffer(dt, &uniform(m * k, 1));
                let b_arg = hopper_gemm::buffer(dt, &uniform(n * k, 2));
                let (a, b) = (a_arg.to_f32(), b_arg.to_f32());
                let mut args = vec![
                    KernelArg::ScalarI32(m as i32),
                    KernelArg::ScalarI32(n as i32),
                    KernelArg::ScalarI32(k as i32),
                    KernelArg::ScalarI32(1),
                    a_arg,
                    b_arg,
                    hopper_gemm::buffer(dt, &vec![0.0; m * n]),
                ];
                let (kernel, launch) = if family == "hopper" {
                    let mut g = hopper_gemm::HopperWgmmaGemmKernel::new(DType::F32, tile, cluster).setup(
                        dt,
                        dt,
                        dt,
                        hopper_gemm::Majors::KKN,
                    );
                    g.peer_release_cluster_scope = cluster_release;
                    (g.build(), g.launch(m, n, 1))
                } else {
                    use hopper_persistent_gemm::{HopperWgmmaGemmPersistentKernel, Majors};
                    let mut p = HopperWgmmaGemmPersistentKernel::new(DType::F32, tile, cluster, swizzle, along_m)
                        .setup(dt, dt, dt, Majors::KKN);
                    p.base.peer_release_cluster_scope = cluster_release;
                    args.extend(p.tile_sched_params(m, n, 1).kernel_args());
                    let clusters = p.max_active_clusters_on_device().map_err(|e| e.to_string())?;
                    (p.build(), p.launch(m, n, 1, clusters))
                };
                Ok(Problem {
                    kernel,
                    launch,
                    args,
                    out: 6,
                    check: gemm_check(a, b, (m, n, k), Box::new(|c| c.to_f32())),
                    tol: 1e-3,
                    flops: gemm_flops,
                })
            }
            "fp8x2" | "fp8gelu" => fp8(case, family, variant, (m, n, k)),
            "bwtut" | "bwdense" | "bwext" => blackwell(case, family, variant, (m, n, k)),
            f => Err(format!("{case}: no family {f}")),
        }
    }

    /// `max_active_clusters` of clusters of `size` CTAs on device 0.
    fn device_clusters(size: usize) -> Result<u32, String> {
        cute_rs::cuda::HardwareInfo::new(0)
            .and_then(|hw| hw.get_max_active_clusters(size as u32, None))
            .map_err(|e| e.to_string())
    }

    /// The Blackwell GEMMs, all `C = A B^T` with K-major Float16 A and B, a Float32 accumulator
    /// and a row-major C: `bwtut.G` the tutorial `fp16_gemm_G.py` (G `0`, `1`, `2`, `3`, `3_1`,
    /// `4`), `bwdense.V` dense_gemm.py with the TMA-store epilogue and Float16 C (V `1cta`,
    /// `2cta` or `mc`, the port's three configurations), `bwext.V` cute_ext's persistent GEMM
    /// with Float32 D (V `1sm`, `2sm`, `mc` or `fb`, its four configurations, options `sN` the mainloop stages and `tMxN` the MMA tile).
    fn blackwell(case: &str, family: &str, variant: &str, (m, n, k): (usize, usize, usize)) -> Result<Problem, String> {
        let a_arg = hopper_gemm::buffer(DType::F16, &uniform(m * k, 1));
        let b_arg = hopper_gemm::buffer(DType::F16, &uniform(n * k, 2));
        let (a, b) = (a_arg.to_f32(), b_arg.to_f32());
        let mut out_ty = DType::F16;
        let (kernel, launch) = match (family, variant) {
            ("bwtut", "0") => (blackwell_fp16_gemm::FP16_GEMM_0.build(), blackwell_fp16_gemm::FP16_GEMM_0.launch(m, n)),
            ("bwtut", "1") => (blackwell_fp16_gemm::FP16_GEMM_1.build(), blackwell_fp16_gemm::FP16_GEMM_1.launch(m, n)),
            ("bwtut", v) => {
                use blackwell_fp16_gemm::*;
                let cfg = match v {
                    "2" => FP16_GEMM_2,
                    "3" => FP16_GEMM_3,
                    "3_1" => FP16_GEMM_3_1,
                    "4" => FP16_GEMM_4,
                    _ => return Err(format!("{case}: no tutorial GEMM {v}")),
                };
                let (cx, cy, cz) = cfg.cluster_shape_mnk;
                (cfg.build(), cfg.launch(m, n, device_clusters(cx * cy * cz)?))
            }
            ("bwdense", v) => {
                use blackwell_dense_gemm::*;
                // `V+tMxN`: the MMA tile.
                let (v, opts) = options(v);
                let mut cfg = match v {
                    "1cta" => DENSE_GEMM_1CTA,
                    "2cta" => DENSE_GEMM_2CTA,
                    "mc" => DENSE_GEMM_2CTA_MULTICAST,
                    _ => return Err(format!("{case}: no dense GEMM configuration {v}")),
                };
                for o in opts {
                    match o {
                        o if o.starts_with('t') => cfg.mma_tiler_mn = pair(o)?,
                        o => return Err(format!("{case}: no dense GEMM option {o}")),
                    }
                }
                (cfg.build::<F16>(), cfg.launch(m, n))
            }
            ("bwext", v) => {
                use cute_ext_dense_gemm_persistent::*;
                // `V+sN+tMxN`: the mainloop stages and the MMA tile.
                let (v, opts) = options(v);
                let mut cfg = match v {
                    "1sm" => ONE_SM,
                    "2sm" => TWO_SM,
                    "mc" => TWO_SM_MULTICAST,
                    "fb" => ONE_SM_FALLBACK,
                    _ => return Err(format!("{case}: no cute_ext configuration {v}")),
                };
                for o in opts {
                    match o {
                        o if o.starts_with('s') => {
                            cfg.mainloop_stage = o[1..].parse().map_err(|e| format!("{case}: {e}"))?
                        }
                        o if o.starts_with('t') => cfg.mn_tiler = pair(o)?,
                        o => return Err(format!("{case}: no cute_ext option {o}")),
                    }
                }
                out_ty = DType::F32;
                let (cm, cn) = cfg.cluster_shape_mn;
                (cfg.build(), cfg.launch(m, n, device_clusters(cm * cn)?))
            }
            _ => return Err(format!("{case}: no Blackwell GEMM {family}.{variant}")),
        };
        Ok(Problem {
            kernel,
            launch,
            args: vec![
                KernelArg::ScalarI32(m as i32),
                KernelArg::ScalarI32(n as i32),
                KernelArg::ScalarI32(k as i32),
                a_arg,
                b_arg,
                hopper_gemm::buffer(out_ty, &vec![0.0; m * n]),
            ],
            out: 5,
            check: gemm_check(a, b, (m, n, k), Box::new(|c| c.to_f32())),
            tol: 1e-3,
            flops: 2.0 * (m * n * k) as f64,
        })
    }

    /// The options shared by the persistent Hopper kernels: `tMxN`, `cMxN`, `swS`, `rn`, and the
    /// rest returned.
    struct Persistent<'a> {
        tile: (usize, usize),
        cluster: (usize, usize),
        swizzle: usize,
        along_m: bool,
        rest: Vec<&'a str>,
    }

    fn persistent<'a>(
        case: &str,
        opts: Vec<&'a str>,
        tile: (usize, usize),
        cluster: (usize, usize),
    ) -> Result<Persistent<'a>, String> {
        let mut p = Persistent { tile, cluster, swizzle: 1, along_m: true, rest: vec![] };
        for opt in opts {
            match opt {
                "rn" => p.along_m = false,
                o if o.starts_with("sw") => p.swizzle = o[2..].parse().map_err(|e| format!("{case}: {e}"))?,
                o if o.starts_with('t') && o.contains('x') => p.tile = pair(o)?,
                o if o.starts_with('c') && o.contains('x') => p.cluster = pair(o)?,
                o => p.rest.push(o),
            }
        }
        Ok(p)
    }

    /// `fp8x2.D+opts.MxNxK` and `fp8gelu.AB+opts.MxNxK` (K-major A and B, N-major output).
    fn fp8(case: &str, family: &str, variant: &str, (m, n, k): (usize, usize, usize)) -> Result<Problem, String> {
        let (ty, opts) = options(variant);
        let dtype = |t: &str| match t {
            "f16" => Ok(DType::F16),
            "f32" => Ok(DType::F32),
            "e4m3" => Ok(DType::F8E4M3FN),
            "e5m2" => Ok(DType::F8E5M2),
            t => Err(format!("{case}: no type {t}")),
        };
        let gemm_flops = 2.0 * (m * n * k) as f64;
        let mn_args = |ab: DType, c: DType| {
            let a_arg = hopper_gemm::buffer(ab, &uniform(m * k, 1));
            let b_arg = hopper_gemm::buffer(ab, &uniform(n * k, 2));
            let (a, b) = (a_arg.to_f32(), b_arg.to_f32());
            let args = vec![
                KernelArg::ScalarI32(m as i32),
                KernelArg::ScalarI32(n as i32),
                KernelArg::ScalarI32(k as i32),
                KernelArg::ScalarI32(1),
                a_arg,
                b_arg,
                hopper_gemm::buffer(c, &vec![0.0; m * n]),
            ];
            (args, a, b)
        };
        if family == "fp8x2" {
            use hopper_fp8_2xacc_gemm::HopperFP8WarpSpecialized2xAccGemmKernel as Gemm;
            let p = persistent(case, opts, (128, 128), (1, 2))?;
            let mut interval = 4;
            for o in p.rest {
                match o {
                    o if o.starts_with('i') => interval = o[1..].parse().map_err(|e| format!("{case}: {e}"))?,
                    o => return Err(format!("{case}: no fp8x2 option {o}")),
                }
            }
            let g = Gemm::new(p.tile, p.cluster, p.swizzle, p.along_m, interval).setup(dtype(ty)?);
            let (mut args, a, b) = mn_args(DType::F8E4M3FN, dtype(ty)?);
            args.push(KernelArg::f32(vec![1.0]));
            args.push(KernelArg::f32(vec![1.0]));
            args.extend(g.gemm.tile_sched_params(m, n, 1).kernel_args());
            let clusters = g.max_active_clusters_on_device().map_err(|e| e.to_string())?;
            return Ok(Problem {
                kernel: g.build(),
                launch: g.gemm.launch(m, n, 1, clusters),
                args,
                out: 6,
                check: gemm_check(a, b, (m, n, k), Box::new(|c| c.to_f32())),
                tol: 1e-3,
                flops: gemm_flops,
            });
        }
        use hopper_fp8_gelu_persistent_gemm::{GeluKind, HopperFP8GeluPersistentGemmKernel as Gemm, Majors};
        let p = persistent(case, opts, (128, 128), (1, 1))?;
        let (mut kind, mut scale) = (GeluKind::Erf, 1.0f32);
        for o in p.rest {
            match o {
                "poly" => kind = GeluKind::Poly11,
                "scaled" => scale = 0.5,
                o => return Err(format!("{case}: no fp8gelu option {o}")),
            }
        }
        let ab = dtype(ty)?;
        let g = Gemm::new(p.tile, p.cluster, p.swizzle, p.along_m, kind).setup(ab, ab, DType::F16, Majors::KKN);
        let (mut args, a, b) = mn_args(ab, DType::F16);
        args.push(KernelArg::ScalarF32(scale));
        args.extend(g.gemm.tile_sched_params(m, n, 1).kernel_args());
        let clusters = g.max_active_clusters_on_device().map_err(|e| e.to_string())?;
        // The GELU of the scaled f64 GEMM at 256 elements, the error relative to `sum |a| |b|`.
        let check: Check = Box::new(move |arg| {
            let c = arg.to_f32();
            let mut worst = 0.0f64;
            let mut state = 99u64;
            for _ in 0..256 {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let (i, j) = ((state >> 33) as usize % m, (state >> 13) as usize % n);
                let (mut s, mut abs) = (0.0f64, 0.0f64);
                for l in 0..k {
                    let x = a[i * k + l] as f64 * b[j * k + l] as f64;
                    s += x;
                    abs += x.abs();
                }
                let x = s * f64::from(scale);
                let want = 0.5 * x * (1.0 + hopper_fp8_gelu_persistent_gemm::erf(x * std::f64::consts::FRAC_1_SQRT_2));
                worst = worst.max((c[i * n + j] as f64 - want).abs() / abs.max(1e-30));
            }
            worst
        });
        Ok(Problem {
            kernel: g.build(scale != 1.0),
            launch: g.gemm.launch(m, n, 1, clusters),
            args,
            out: 6,
            check,
            tol: 1e-3,
            flops: gemm_flops,
        })
    }

    /// `grouped.TYPE+opts.GxMxNxK`: G groups of M x N x K, K-major A and B, N-major Float16 C,
    /// values uniform in [-1, 1) rounded to TYPE.
    fn grouped(case: &str, variant: &str, d: &[usize]) -> Result<Problem, String> {
        use cute_rs::utils::TensorMapUpdateMode;
        use hopper_grouped_gemm::{Groups, HopperGroupedGemmPersistentKernel as Gemm, Majors};
        let [groups, m, n, k] = d[..] else { return Err(format!("{case}: not GxMxNxK")) };
        let (ty, opts) = options(variant);
        let ab = match ty {
            "f16" => DType::F16,
            "e4m3" => DType::F8E4M3FN,
            t => return Err(format!("{case}: no grouped type {t}")),
        };
        let p = persistent(case, opts, (128, 128), (1, 1))?;
        let mut mode = TensorMapUpdateMode::SMEM;
        for o in p.rest {
            match o {
                "gmem" => mode = TensorMapUpdateMode::GMEM,
                o => return Err(format!("{case}: no grouped option {o}")),
            }
        }
        let g = Gemm::new(DType::F32, p.tile, p.cluster, groups, mode).setup(ab, ab, DType::F16, Majors::KKN);
        let set = Groups::new(&vec![(m, n, k); groups]);
        let mut host = g.host_problem(&set);
        let held = |v: Vec<f32>| hopper_gemm::buffer(ab, &v).to_f32();
        host.a = held(uniform(host.a.len(), 1));
        host.b = held(uniform(host.b.len(), 2));
        let cluster_tile = (p.tile.0 * p.cluster.0, p.tile.1 * p.cluster.1);
        let clusters = g.max_active_clusters_on_device().map_err(|e| e.to_string())?;
        let launch = g.launch(set.total_num_clusters(cluster_tile), clusters);
        let ctas = launch.grid.iter().map(|&x| x as usize).product::<usize>();
        let args = g.inputs(&set, &host, ctas);
        let (a, b, offsets) = (host.a, host.b, host.offsets);
        let check: Check = Box::new(move |arg| {
            let c = arg.to_f32();
            let mut worst = 0.0f64;
            let mut state = 99u64;
            for _ in 0..256 {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let (gi, i, j) =
                    ((state >> 50) as usize % groups, (state >> 33) as usize % m, (state >> 13) as usize % n);
                let o = offsets[gi];
                let (mut s, mut abs) = (0.0f64, 0.0f64);
                for l in 0..k {
                    let x = a[o[0] + i * k + l] as f64 * b[o[1] + j * k + l] as f64;
                    s += x;
                    abs += x.abs();
                }
                worst = worst.max((c[o[2] + i * n + j] as f64 - s).abs() / abs.max(1e-30));
            }
            worst
        });
        Ok(Problem {
            kernel: g.build(),
            launch,
            args,
            out: 2,
            check,
            tol: 1e-3,
            flops: 2.0 * (groups * m * n * k) as f64,
        })
    }

    /// `fmha.TYPE+causal+nN+static.BxHxSxD`: the Hopper FMHA forward on B batches of H heads
    /// (as many key heads), S queries and keys, head dimension D, an MMA tile of 64 x N
    /// (default 128), persistent unless `static`. The check compares 64 sampled rows of O with
    /// an f64 attention.
    fn fmha(case: &str, variant: &str, d: &[usize]) -> Result<Problem, String> {
        let [b, h, s, hd] = d[..] else { return Err(format!("{case}: not BxHxSxD")) };
        let (ty, opts) = options(variant);
        let dt = match ty {
            "f16" => DType::F16,
            "bf16" => DType::BF16,
            t => return Err(format!("{case}: no FMHA type {t}")),
        };
        let (mut causal, mut tile_n, mut persistent, mut wait_limit) = (false, 128, true, true);
        for opt in opts {
            match opt {
                "causal" => causal = true,
                "nowaitlimit" => wait_limit = false,
                "static" => persistent = false,
                o if o.starts_with('n') => tile_n = o[1..].parse().map_err(|e| format!("{case}: {e}"))?,
                o => return Err(format!("{case}: no FMHA option {o}")),
            }
        }
        let mut p = hopper_fmha::Problem::new(b, s, s, h, h, hd);
        if causal {
            p = p.causal();
        }
        let mut f = hopper_fmha::fmha_for(&p, (64, tile_n), dt, dt, persistent);
        if !wait_limit {
            f.wait_time_limit = None;
        }
        let args = hopper_fmha::inputs(&f, &p);
        let sms = cute_rs::cuda::HardwareInfo::new(0)
            .and_then(|hw| hw.get_device_multiprocessor_count())
            .map_err(|e| e.to_string())?;
        let (q, k, v) = (args[5].to_f32(), args[6].to_f32(), args[7].to_f32());
        let scale = f64::from(p.scale_softmax());
        let check: Check = Box::new(move |o| {
            let o = o.to_f32();
            let mut worst = 0.0f64;
            let mut state = 7u64;
            for _ in 0..64 {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                let (bi, hi, i) = ((state >> 50) as usize % b, (state >> 33) as usize % h, (state >> 8) as usize % s);
                let row = |t: &[f32], j: usize| -> Vec<f64> {
                    t[((bi * s + j) * h + hi) * hd..][..hd].iter().map(|&x| f64::from(x)).collect()
                };
                let qr = row(&q, i);
                let keys = if causal { i + 1 } else { s };
                let scores: Vec<f64> =
                    (0..keys).map(|j| row(&k, j).iter().zip(&qr).map(|(a, c)| a * c).sum::<f64>() * scale).collect();
                let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = scores.iter().map(|&x| (x - max).exp()).collect();
                let sum: f64 = w.iter().sum();
                let mut want = vec![0.0f64; hd];
                for (j, wj) in w.iter().enumerate() {
                    for (x, vv) in want.iter_mut().zip(row(&v, j)) {
                        *x += wj / sum * vv;
                    }
                }
                let got = row(&o, i);
                for (g, w) in got.iter().zip(&want) {
                    worst = worst.max((g - w).abs());
                }
            }
            worst
        });
        let full = 4.0 * (b * h * s * s * hd) as f64;
        Ok(Problem {
            kernel: f.build(),
            launch: f.launch(s, h, b, sms as usize),
            args,
            out: 8,
            check,
            tol: 0.02,
            flops: if causal { full / 2.0 } else { full },
        })
    }

    pub fn main() -> Result<(), String> {
        let args = parse_args()?;
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let tc = Toolchain::discover().ok_or("no mlir-opt found (set CUTE_MLIR_OPT)")?;
        let arch = ctx.best_target(&tc).ok_or("no target for this GPU")?;
        println!(
            "# {} (sm_{}{}), target {arch}, {} warmup, {} timed",
            ctx.name(),
            ctx.compute_capability().0,
            ctx.compute_capability().1,
            args.warmup,
            args.reps
        );
        println!(
            "# {:<28} {:>10} {:>10} {:>8} {:>5} {:>10}",
            "case", "median_ms", "min_ms", "TFLOP/s", "regs", "rel_err"
        );
        for case in &args.cases {
            let p = problem(case)?;
            let old = p.kernel.min_llvm_version().is_some_and(|need| tc.llvm_version().is_some_and(|v| v < need));
            let mut options = CompileOptions::new().gpu_arch(arch).mma_inline_ptx(old);
            if let Some(dir) = &args.dump {
                options = options.keep_ptx(true).dump_dir(dir);
            }
            if args.ptxas {
                options = options.use_ptxas(true);
                if args.dump.is_some() {
                    options = options.keep_cubin(true).keep_sass(true);
                }
            }
            let options = options.with_env().map_err(|e| e.to_string())?;
            let compiled = p.kernel.compile_with(&tc, &options).map_err(|e| format!("{case}: {e}"))?;
            let function = ctx.load(&compiled).map_err(|e| format!("{case}: {e}"))?;
            let regs = function.resource_usage().ok().and_then(|r| r.registers).unwrap_or(0);
            let stream = ctx.stream().map_err(|e| e.to_string())?;
            let buffers: Vec<_> = p
                .kernel
                .ir()
                .args
                .iter()
                .zip(&p.args)
                .map(|(param, arg)| match param {
                    cute_rs::ir::Param::Buffer(_) => ctx.upload(arg).map(Some),
                    _ => Ok(None),
                })
                .collect::<Result<_, _>>()
                .map_err(|e| e.to_string())?;
            let device_args: Vec<DeviceArg<'_>> = buffers
                .iter()
                .zip(&p.args)
                .map(|(b, a)| match b {
                    Some(b) => DeviceArg::Buffer(b),
                    None => DeviceArg::Scalar(a.clone()),
                })
                .collect();
            let launch = || {
                function
                    .launch_builder(p.launch)
                    .and_then(|l| l.stream(&stream).args(&device_args).submit())
                    .map_err(|e| format!("{case}: {e}"))
            };
            for _ in 0..args.warmup {
                launch()?;
            }
            let events: Vec<_> = (0..args.reps)
                .map(|_| Ok((ctx.event(EventFlags::DEFAULT)?, ctx.event(EventFlags::DEFAULT)?)))
                .collect::<Result<_, cute_rs::cuda::CudaError>>()
                .map_err(|e| e.to_string())?;
            for (start, end) in &events {
                start.record(&stream).map_err(|e| e.to_string())?;
                launch()?;
                end.record(&stream).map_err(|e| e.to_string())?;
            }
            stream.synchronize().map_err(|e| e.to_string())?;
            let mut ms: Vec<f32> = events
                .iter()
                .map(|(s, e)| e.elapsed_ms_since(s))
                .collect::<Result<_, _>>()
                .map_err(|e| e.to_string())?;
            ms.sort_by(f32::total_cmp);
            let median =
                if ms.len() % 2 == 1 { ms[ms.len() / 2] } else { (ms[ms.len() / 2 - 1] + ms[ms.len() / 2]) / 2.0 };
            let mut out = p.args[p.out].clone();
            ctx.download(buffers[p.out].as_ref().ok_or("the checked argument is not a buffer")?, &mut out)
                .map_err(|e| e.to_string())?;
            let err = (p.check)(&out);
            let tflops = p.flops / (median as f64 * 1e-3) / 1e12;
            println!("{case:<30} {median:>10.4} {:>10.4} {tflops:>8.2} {regs:>5} {err:>10.2e}", ms[0]);
            if err > p.tol {
                return Err(format!("{case}: the output is wrong (error {err:.2e})"));
            }
        }
        Ok(())
    }
}
