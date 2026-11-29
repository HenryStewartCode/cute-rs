// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which kind of kernel each index gets, and the generated case.

use std::collections::HashMap;

use cute::ir::ValueId;
use cute::prelude::*;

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
    pub constants: HashMap<ValueId, cute::ir::Literal>,
    pub threads: usize,
    pub lines: Vec<String>,
    /// The undefined instruction the kernel ends in, if it is a probe.
    pub probe: Option<&'static str>,
}

impl Case {
    /// The kernel as the generator built it, one instruction per line.
    pub fn listing(&self) -> String {
        format!("kernel {} ({}):\n{}", self.kernel.name(), self.family, self.lines.join("\n"))
    }
}

/// Kernel `index` of the run with seed `seed`.
pub fn generate(seed: u64, index: u64) -> Case {
    let mut rng = Rng::for_kernel(seed, index);
    let name = format!("rk_{seed}_{index}");
    let grid = rng.range(1, 2) as u32;
    let block = 32 * rng.range(1, 4) as u32;
    let p = Prog::new(&name, grid, block);
    let roll = rng.below(100);
    let mut g = scalar::Gen::new(p, &mut rng);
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
                match g.rng.below(3) {
                    0 => g.smem_exchange(),
                    1 => g.cp_async(),
                    _ => g.atomics(),
                }
            }
            "memory"
        }
        _ => {
            g.control = false;
            let n = g.rng.range(2, 6);
            g.run(n, false);
            for _ in 0..g.rng.range(1, 2) {
                if g.rng.chance(75) { g.mma() } else { g.ldmatrix() }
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
    if let Err(e) = cute::validate::check_target(kernel.ir(), Arch::Sm89) {
        panic!("the generator built a kernel {name} that sm_89 cannot run: {e}\n{}", lines.join("\n"));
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
    }
}

/// Run a probe the simulator refused on GPU 0, and log whether the device ran it, to the
/// cross-check log.
#[cfg(feature = "cuda")]
pub fn run_refused_on_device(case: &Case, args: &[KernelArg], probe: &str) {
    use cute::cuda::CudaContext;
    let Ok(path) = std::env::var("CUTE_RS_CROSSCHECK_GPU") else { return };
    let log = |line: String| {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = writeln!(f, "{line}");
        }
    };
    let name = case.kernel.name();
    let Some(tc) = Toolchain::discover() else { return };
    let options = CompileOptions::new().gpu_arch(Arch::Sm89).fp_contract(false);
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
