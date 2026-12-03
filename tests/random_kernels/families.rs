// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which kind of kernel each index gets, and the generated case.

use std::collections::HashMap;

use cute_rs::ir::ValueId;
use cute_rs::prelude::*;

use super::prog::{OutBuf, Place, Prog};
use super::rng::Rng;
use super::scalar;

pub struct Case {
    pub family: &'static str,
    pub kernel: Kernel,
    pub cfg: LaunchConfig,
    pub args: Vec<KernelArg>,
    pub outs: Vec<OutBuf>,
    pub extras: Vec<super::prog::Extra>,
    pub places: HashMap<ValueId, Place>,
    pub constants: HashMap<ValueId, cute_rs::ir::Literal>,
    pub threads: usize,
    pub lines: Vec<String>,
    /// The undefined instruction the kernel ends in, if it is a probe.
    pub probe: Option<&'static str>,
    /// For a warpgroup MMA kernel, what it computes.
    pub tile: Option<super::wgmma::Tile>,
    /// For a tcgen05 MMA kernel, what it computes.
    pub umma: Option<super::tcgen05::Tile>,
}

impl Case {
    /// The kernel as the generator built it, one instruction per line.
    pub fn listing(&self) -> String {
        format!("kernel {} ({}):\n{}", self.kernel.name(), self.family, self.lines.join("\n"))
    }
}

/// The architecture the kernels are generated for: `CUTE_RS_RANDOM_ARCH` (`sm_89`, the
/// default, `sm_90` or `sm_90a`). For sm_90 the generator also uses what sm_90 adds (BFloat16
/// add, sub and ex2, `cvt.rn.bf16.s8`, `stmatrix`, `mbarrier.try_wait`, arrival counts and
/// transaction counts), with `elect`, `activemask` and named barriers, which are older but
/// were not in the sm_89 runs; an sm_89 run is unchanged. For sm_90a, 55 kernels in 100 are
/// warpgroup MMAs ([`super::wgmma`]) and 20 FP8 `mma.sync`s on sparse operands; the others are
/// the sm_90 run's kernels of the same seed and index. For sm_100a, 60 kernels in 100 are
/// tcgen05 MMAs ([`super::tcgen05`]); the others are the sm_90 run's kernels. With
/// `CUTE_RS_RANDOM_TCGEN05_FORMS=all` ([`extended_tcgen05`]) 60 in 100 of those are of the
/// extended families.
pub fn target() -> Arch {
    match std::env::var("CUTE_RS_RANDOM_ARCH").as_deref() {
        Ok("sm_90" | "90") => Arch::Sm90,
        Ok("sm_90a" | "90a") => Arch::Sm90a,
        Ok("sm_100a" | "100a") => Arch::Sm100a,
        Ok("" | "sm_89" | "89") | Err(_) => Arch::Sm89,
        Ok(other) => panic!("CUTE_RS_RANDOM_ARCH={other}: the generator knows sm_89, sm_90, sm_90a and sm_100a"),
    }
}

/// Kernel `index` of the run with seed `seed`, for [`target`].
pub fn generate(seed: u64, index: u64) -> Case {
    generate_for(seed, index, target())
}

/// Whether the sm_100a run also generates the tcgen05 forms of [`super::tcgen05::generate_ext`]:
/// `CUTE_RS_RANDOM_TCGEN05_FORMS=all` (the default, `dense`, generates the kernels of the
/// first sm_100a runs).
pub fn extended_tcgen05() -> bool {
    match std::env::var("CUTE_RS_RANDOM_TCGEN05_FORMS").as_deref() {
        Ok("all") => true,
        Ok("" | "dense") | Err(_) => false,
        Ok(other) => panic!("CUTE_RS_RANDOM_TCGEN05_FORMS={other}: it is `dense` (the default) or `all`"),
    }
}

/// Kernel `index` of the run with seed `seed`, for `arch`.
pub fn generate_for(seed: u64, index: u64, arch: Arch) -> Case {
    generate_with(seed, index, arch, extended_tcgen05())
}

/// Kernel `index` of the run with seed `seed`, for `arch`; for sm_100a with `extended`, 60 in
/// 100 of the tcgen05 kernels are of the extended families (a draw of their own, so the others
/// are the kernels the same seed and index give without it).
pub fn generate_with(seed: u64, index: u64, arch: Arch, extended: bool) -> Case {
    let name = format!("rk_{seed}_{index}");
    if arch == Arch::Sm90a {
        // A draw of its own, so that the other kernels are the sm_90 run's.
        let mut rng = Rng::for_kernel(seed ^ 0x9a9a_9a9a_9a9a_9a9a, index);
        match rng.below(100) {
            0..55 => return wgmma_case(&name, &mut rng),
            55..75 => return fp8_mma_case(seed, index, &name, &mut rng),
            _ => {}
        }
    }
    if arch == Arch::Sm100a {
        let mut rng = Rng::for_kernel(seed ^ 0x1001_1001_1001_1001, index);
        if rng.below(100) < 60 {
            let mut ext = Rng::for_kernel(seed ^ 0x1002_1002_1002_1002, index);
            if extended && ext.below(100) < 60 {
                return tcgen05_case(&name, &mut ext, true);
            }
            return tcgen05_case(&name, &mut rng, false);
        }
    }
    let mut rng = Rng::for_kernel(seed, index);
    let grid = rng.range(1, 2) as u32;
    let block = 32 * rng.range(1, 4) as u32;
    let p = Prog::new(&name, grid, block);
    let roll = rng.below(100);
    let mut g = scalar::Gen::new(p, &mut rng);
    g.sm90 = arch.sm() >= 90;
    let family = match roll {
        0..50 => {
            let n = g.rng.range(20, 60);
            g.run(n, true);
            "scalar"
        }
        50..64 => {
            g.control = false;
            let n = g.rng.range(4, 12);
            g.run(n, false);
            let n = g.rng.range(4, 12);
            g.warp_ops(n);
            "warp"
        }
        64..82 => {
            let n = g.rng.range(4, 16);
            g.run(n, false);
            for _ in 0..g.rng.range(1, 3) {
                match g.rng.below(if g.sm90 { 5 } else { 3 }) {
                    0 => g.smem_exchange(),
                    1 => g.cp_async(),
                    2 => g.atomics(),
                    3 => g.named_barrier_exchange(),
                    _ => g.mbarrier(),
                }
            }
            "memory"
        }
        _ => {
            g.control = false;
            let n = g.rng.range(2, 6);
            g.run(n, false);
            for _ in 0..g.rng.range(1, 2) {
                if g.sm90 {
                    match g.rng.below(8) {
                        0..5 => g.mma(),
                        5 => g.ldmatrix(),
                        _ => g.stmatrix(),
                    }
                } else if g.rng.chance(75) {
                    g.mma()
                } else {
                    g.ldmatrix()
                }
            }
            "tensor core"
        }
    };
    let probe = g.probe;
    let p = g.p;
    let cfg = p.cfg();
    let (ir, f) = p.finish();
    let lines = f.lines;
    let kernel = match Kernel::from_ir(ir) {
        Ok(k) => k,
        Err(e) => panic!("the generator built an invalid kernel {name}: {e}\n{}", lines.join("\n")),
    };
    if let Err(e) = cute_rs::validate::check_target(kernel.ir(), arch) {
        panic!("the generator built a kernel {name} that {arch} cannot run: {e}\n{}", lines.join("\n"));
    }
    Case {
        family,
        kernel,
        cfg,
        args: f.args,
        outs: f.outs,
        extras: f.extras,
        places: f.places,
        constants: f.constants,
        threads: f.threads,
        lines,
        probe,
        tile: None,
        umma: None,
    }
}

/// A warpgroup MMA kernel (sm_90a): its result buffer is compared as a whole.
fn wgmma_case(name: &str, rng: &mut Rng) -> Case {
    let (kernel, cfg, args, tile) = super::wgmma::generate(name, rng);
    let lines = vec![format!("{tile:?}")];
    Case {
        family: "wgmma",
        kernel,
        cfg,
        args,
        outs: Vec::new(),
        extras: vec![super::prog::Extra {
            arg: super::wgmma::ARG_D,
            ty: tile.acc,
            label: format!("D of wgmma {}{}{} (tensor core)", tile.a.name(), tile.b.name(), tile.acc.name()),
        }],
        places: HashMap::new(),
        constants: HashMap::new(),
        threads: 128,
        lines,
        probe: None,
        tile: Some(tile),
        umma: None,
    }
}

/// A tcgen05 MMA kernel (sm_100a), of the extended families with `extended`: its result
/// buffer is compared as a whole.
fn tcgen05_case(name: &str, rng: &mut Rng, extended: bool) -> Case {
    let (kernel, cfg, args, tile) =
        if extended { super::tcgen05::generate_ext(name, rng) } else { super::tcgen05::generate(name, rng) };
    let lines = vec![format!("{tile:?}")];
    Case {
        family: if extended { "tcgen05 (extended)" } else { "tcgen05" },
        kernel,
        cfg,
        args,
        outs: Vec::new(),
        extras: vec![super::prog::Extra {
            arg: super::tcgen05::ARG_D,
            ty: DType::U32,
            label: format!("D of tcgen05.mma {}{}{} (tensor core)", tile.a.name(), tile.b.name(), tile.acc.name()),
        }],
        places: HashMap::new(),
        constants: HashMap::new(),
        threads: if tile.ext.is_some_and(|e| e.pair) { 256 } else { 128 },
        lines,
        probe: None,
        tile: None,
        umma: Some(tile),
    }
}

/// An FP8 `mma.sync` on sparse operands, after a few scalar instructions (sm_90a).
fn fp8_mma_case(seed: u64, index: u64, name: &str, rng: &mut Rng) -> Case {
    let _ = (seed, index);
    let block = 32 * rng.range(1, 2) as u32;
    let p = Prog::new(name, 1, block);
    let mut g = scalar::Gen::new(p, rng);
    g.sm90 = true;
    g.control = false;
    g.mma_fp8_targeted();
    let p = g.p;
    let cfg = p.cfg();
    let (ir, f) = p.finish();
    let lines = f.lines;
    let kernel = Kernel::from_ir(ir).unwrap_or_else(|e| panic!("the generator built an invalid kernel {name}: {e}"));
    Case {
        family: "fp8 mma",
        kernel,
        cfg,
        args: f.args,
        outs: f.outs,
        extras: f.extras,
        places: f.places,
        constants: f.constants,
        threads: f.threads,
        lines,
        probe: None,
        tile: None,
        umma: None,
    }
}

/// Run a probe the simulator refused on GPU 0, and log whether the device ran it, to the
/// cross-check log.
#[cfg(feature = "cuda")]
pub fn run_refused_on_device(case: &Case, args: &[KernelArg], probe: &str) {
    use cute_rs::cuda::CudaContext;
    let Ok(path) = std::env::var("CUTE_RS_CROSSCHECK_GPU") else { return };
    let log = |line: String| {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(f, "{line}");
        }
    };
    let name = case.kernel.name();
    let Some(tc) = Toolchain::discover() else { return };
    let options = CompileOptions::new().gpu_arch(target()).fp_contract(false);
    let compiled = match case.kernel.compile_with(&tc, &options) {
        Ok(c) => c,
        Err(e) => return log(format!("REFUSED {name} ({probe}): the device compile failed: {e}")),
    };
    let ctx = match CudaContext::new(0) {
        Ok(c) => c,
        Err(e) => return log(format!("REFUSED {name} ({probe}): no device: {e}")),
    };
    let function = match ctx.load(&compiled) {
        Ok(f) => f,
        Err(e) => return log(format!("REFUSED {name} ({probe}): load failed: {e}")),
    };
    let mut args = args.to_vec();
    match ctx.launch(&case.kernel, &function, case.cfg, &mut args) {
        Ok(_) => log(format!("REFUSED {name} ({probe}): the simulator refuses it; the device runs it")),
        Err(e) => log(format!("REFUSED {name} ({probe}): the simulator refuses it; the launch failed: {e}")),
    }
}
