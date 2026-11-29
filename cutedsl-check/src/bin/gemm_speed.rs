// SPDX-License-Identifier: MIT OR Apache-2.0

//! Device time of the `tensorop_gemm` and `ampere_sgemm` ports on large problems, for the
//! comparison with NVIDIA's kernels and `torch.matmul` that `reference/time_gemms.py` times.
//!
//! ```text
//! gemm_speed [--warmup N] [--reps N] [--dump DIR] [--ptxas] CASE...
//! ```
//!
//! A case is `tensorop.TYPE.MxNxK` (TYPE `f16`, `bf16`, `e4m3` or `e5m2`; Float32 C; options may
//! follow the type, as `f16+raster+regpipe+permn+s4`: `GemmConfig::raster`, `reg_pipeline`,
//! `permute_n` on, `noraster`, `noregpipe`, `nopermn` off, `sN` the number of stages) or
//! `sgemm.MAJORS.MxNxK` (MAJORS the A, B and C major modes, as `mkn`). Each kernel is compiled
//! once, its inputs (uniform in [-1, 1), rounded to the input type) uploaded once, and then
//! launched `--warmup` times and `--reps` times more, every launch between its own pair of CUDA
//! events on one stream, all queued before the host waits, so the times are the kernels'
//! alone. The median and the minimum are printed, with TFLOP/s at the median, the registers per
//! thread and a check of 256 elements of C against a float64 reference. `--dump DIR` keeps the
//! PTX (and with `--ptxas` the cubin and SASS) in DIR; `--ptxas` loads the cubin of the CUDA
//! toolkit's `ptxas` instead of leaving the PTX to the driver's JIT. Needs the `cuda` feature.

#![allow(dead_code, unexpected_cfgs, clippy::duplicate_mod)]

#[cfg(feature = "cuda")]
#[path = "../../../examples/ampere_sgemm.rs"]
mod ampere_sgemm;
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
    use super::{ampere_sgemm, tensorop_gemm};
    use cute::cuda::{CudaContext, DeviceArg, EventFlags};
    use cute::prelude::*;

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

    fn size(s: &str) -> Result<(usize, usize, usize), String> {
        let v: Vec<usize> =
            s.split('x').map(|x| x.parse().map_err(|e| format!("{s}: {e}"))).collect::<Result<_, _>>()?;
        match v[..] {
            [m, n, k] => Ok((m, n, k)),
            _ => Err(format!("{s}: not MxNxK")),
        }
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

    /// C as a row-major `M x N` matrix, from its argument.
    type RowMajor = Box<dyn Fn(&KernelArg) -> Vec<f32>>;

    /// One problem ready to launch: the kernel, its launch, its packed arguments, and how to
    /// read C and A and B (row-major, as f32) for the check.
    struct Problem {
        kernel: Kernel,
        launch: LaunchConfig,
        args: Vec<KernelArg>,
        a: Vec<f32>,
        b: Vec<f32>,
        mnk: (usize, usize, usize),
        c_row_major: RowMajor,
    }

    fn problem(case: &str) -> Result<Problem, String> {
        let parts: Vec<&str> = case.split('.').collect();
        let [family, variant, dims] = parts[..] else { return Err(format!("{case}: not FAMILY.VARIANT.MxNxK")) };
        let (m, n, k) = size(dims)?;
        match family {
            "tensorop" => {
                use tensorop_gemm::GemmConfig;
                // `TYPE+option+...`: `raster`, `regpipe` (GemmConfig's fields) and `sN`
                // (N pipeline stages).
                let mut opts = variant.split('+');
                let ty = opts.next().unwrap_or_default();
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
                    a,
                    b,
                    mnk: (m, n, k),
                    c_row_major: Box::new(|c| c.to_f32()),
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
                    a,
                    b,
                    mnk: (m, n, k),
                    c_row_major: Box::new(move |c| {
                        let data = c.to_f32();
                        (0..m * n).map(|e| data[(e / n) * c_stride.0 + (e % n) * c_stride.1]).collect()
                    }),
                })
            }
            f => Err(format!("{case}: no family {f}")),
        }
    }

    /// The largest error of 256 elements of C against float64, relative to `sum |a| |b|`.
    fn check(p: &Problem, c: &[f32]) -> f64 {
        let (m, n, k) = p.mnk;
        let mut worst = 0.0f64;
        let mut state = 99u64;
        for _ in 0..256 {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let (i, j) = ((state >> 33) as usize % m, (state >> 13) as usize % n);
            let (mut s, mut abs) = (0.0f64, 0.0f64);
            for l in 0..k {
                let x = p.a[i * k + l] as f64 * p.b[j * k + l] as f64;
                s += x;
                abs += x.abs();
            }
            worst = worst.max((c[i * n + j] as f64 - s).abs() / abs.max(1e-30));
        }
        worst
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
                    cute::ir::Param::Buffer(_) => ctx.upload(arg).map(Some),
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
                .collect::<Result<_, cute::cuda::CudaError>>()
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
            // C is the third buffer parameter (after A and B).
            let c_arg = buffers.iter().enumerate().filter(|(_, b)| b.is_some()).nth(2).ok_or("no C buffer")?.0;
            let mut c = p.args[c_arg].clone();
            ctx.download(buffers[c_arg].as_ref().unwrap(), &mut c).map_err(|e| e.to_string())?;
            let err = check(&p, &(p.c_row_major)(&c));
            let (m, n, k) = p.mnk;
            let tflops = 2.0 * (m * n * k) as f64 / (median as f64 * 1e-3) / 1e12;
            println!("{case:<30} {median:>10.4} {:>10.4} {tflops:>8.2} {regs:>5} {err:>10.2e}", ms[0]);
            if err > 1e-3 {
                return Err(format!("{case}: C is wrong (relative error {err:.2e})"));
            }
        }
        Ok(())
    }
}
