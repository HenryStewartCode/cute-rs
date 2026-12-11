// SPDX-License-Identifier: MIT OR Apache-2.0

//! The cute-rs side of the output comparison: each example port run on the GPU on the inputs
//! that `reference/gen_outputs.py` gave NVIDIA's kernel, and its outputs compared with NVIDIA's.
//!
//! ```text
//! cutedsl-check outputs DIR [--no-sim | --sim-only] [--no-fp-contract] [NAME...]
//! ```
//!
//! reads every case folder in `DIR` (or those named, or whose names start with `NAME.`): its
//! `case.txt`, the inputs `NAME.bin` and CuTe DSL's outputs `NAME.dsl.bin`. It runs the port,
//! writes its outputs as `NAME.rs.bin`, and compares them element by element. Where the bits
//! differ, both sides are also measured against a float64 reference computed here from the
//! inputs. A difference counts as explained when the port is documented to compute the value
//! another way (`reason` below) and the port's largest error against the reference is at most
//! twice CuTe DSL's (or one unit in the last place of the output type); anything else is a
//! fault, and makes the exit status 1, as does a port that fails to build or run. Results whose
//! rounding depends on an order neither side fixes (atomic adds) are instead held to the bound
//! on the error of any order of summation. Unless `--no-sim` is given, the smallest case of each
//! group (the case name without its last part) is also simulated, and the simulator's outputs
//! compared with the GPU's; that comparison is reported and does not change the exit status.
//! The ports are compiled as `cargo run` would, FMA contraction on (as CuTe DSL compiles);
//! `--no-fp-contract` turns it off.
//!
//! `--sim-only` runs nothing on the GPU: it simulates the smallest case of each group and
//! compares the simulator with the GPU outputs an earlier run saved (`NAME.rs.bin`, and the
//! GPU's compute capability and SM count in `DIR/device.txt`). With `--no-sim` on the GPU and
//! then `--sim-only`, a GPU shared with other work is held only while kernels run there.

// The examples are included as modules: their `main`s and most of their helpers are unused here.
#![allow(dead_code, unexpected_cfgs, clippy::duplicate_mod, clippy::too_many_arguments, clippy::type_complexity)]

use std::collections::BTreeMap;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use cute_rs::cuda::CudaContext;
use cute_rs::prelude::*;

#[path = "../../examples/activation_custom_epilogue_dense_gemm.rs"]
mod activation_custom_epilogue_dense_gemm;
#[path = "../../examples/ampere_sgemm.rs"]
mod ampere_sgemm;
#[path = "../../examples/blackwell_dense_gemm.rs"]
mod blackwell_dense_gemm;
#[path = "../../examples/blackwell_fp16_gemm.rs"]
mod blackwell_fp16_gemm;
#[path = "../../examples/blackwell_mixed_input_gemm.rs"]
mod blackwell_mixed_input_gemm;
#[path = "../../examples/blackwell_nvfp4_gemm.rs"]
mod blackwell_nvfp4_gemm;
#[path = "../../examples/block_reduce.rs"]
mod block_reduce;
#[path = "../../examples/call_bypass_dlpack.rs"]
mod call_bypass_dlpack;
#[path = "../../examples/cp_async_mbarrier_arrive.rs"]
mod cp_async_mbarrier_arrive;
#[path = "../../examples/cta_norm.rs"]
mod cta_norm;
#[path = "../../examples/custom_epilogue_dense_gemm.rs"]
mod custom_epilogue_dense_gemm;
#[path = "../../examples/cute_ext_dense_gemm_persistent.rs"]
mod cute_ext_dense_gemm_persistent;
#[path = "../../examples/cute_ext_memcpy.rs"]
mod cute_ext_memcpy;
#[path = "../../examples/cute_ext_sgemm.rs"]
mod cute_ext_sgemm;
#[path = "../../examples/elementwise_add.rs"]
mod elementwise_add;
#[path = "../../examples/elementwise_add_autotune.rs"]
mod elementwise_add_autotune;
#[path = "../../examples/elementwise_apply.rs"]
mod elementwise_apply;
#[path = "../../examples/hopper_fmha.rs"]
mod hopper_fmha;
#[path = "../../examples/hopper_fp8_2xacc_gemm.rs"]
mod hopper_fp8_2xacc_gemm;
#[path = "../../examples/hopper_fp8_gelu_persistent_gemm.rs"]
mod hopper_fp8_gelu_persistent_gemm;
#[path = "../../examples/hopper_gemm.rs"]
mod hopper_gemm;
#[path = "../../examples/hopper_grouped_gemm.rs"]
mod hopper_grouped_gemm;
#[path = "../../examples/hopper_persistent_gemm.rs"]
mod hopper_persistent_gemm;
#[path = "../../examples/pipeline_software_fill.rs"]
mod pipeline_software_fill;
#[path = "../../examples/programmatic_dependent_launch.rs"]
mod programmatic_dependent_launch;
#[path = "../../examples/red.rs"]
mod red;
#[path = "../../examples/redux_sync.rs"]
mod redux_sync;
#[path = "../../examples/rmsnorm_cluster.rs"]
mod rmsnorm_cluster;
#[path = "../../examples/runtime_gemm.rs"]
mod runtime_gemm;
#[path = "../../examples/synthetic_custom_epilogue_dense_gemm.rs"]
mod synthetic_custom_epilogue_dense_gemm;
#[path = "../../examples/tensorop_gemm.rs"]
mod tensorop_gemm;
#[path = "../../examples/tma_copy.rs"]
mod tma_copy;
#[path = "../../examples/tma_transpose.rs"]
mod tma_transpose;
#[path = "../../examples/ts_copy_grid_stride.rs"]
mod ts_copy_grid_stride;
#[path = "../../examples/ts_copy_persistent_skip_tile.rs"]
mod ts_copy_persistent_skip_tile;
#[path = "../../examples/ts_copy_tma.rs"]
mod ts_copy_tma;
#[path = "../../examples/ts_merge_copy.rs"]
mod ts_merge_copy;
#[path = "../../examples/warp_named_barrier.rs"]
mod warp_named_barrier;

/// The element types of `case.txt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    F32,
    F16,
    BF16,
    I32,
    I16,
    I8,
    U8,
    E4M3,
    E5M2,
}

impl Ty {
    fn parse(s: &str) -> Result<Ty, String> {
        Ok(match s {
            "f32" => Ty::F32,
            "f16" => Ty::F16,
            "bf16" => Ty::BF16,
            "i32" => Ty::I32,
            "i16" => Ty::I16,
            "i8" => Ty::I8,
            "u8" => Ty::U8,
            "e4m3" => Ty::E4M3,
            "e5m2" => Ty::E5M2,
            _ => return Err(format!("unknown type `{s}`")),
        })
    }

    fn dtype(self) -> DType {
        match self {
            Ty::F32 => DType::F32,
            Ty::F16 => DType::F16,
            Ty::BF16 => DType::BF16,
            Ty::I32 => DType::I32,
            Ty::I16 => DType::I16,
            Ty::I8 => DType::I8,
            Ty::U8 => DType::U8,
            Ty::E4M3 => DType::F8E4M3FN,
            Ty::E5M2 => DType::F8E5M2,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Ty::F32 | Ty::I32 => 4,
            Ty::F16 | Ty::BF16 | Ty::I16 => 2,
            Ty::I8 | Ty::U8 | Ty::E4M3 | Ty::E5M2 => 1,
        }
    }

    fn is_float(self) -> bool {
        !matches!(self, Ty::I32 | Ty::I16 | Ty::I8 | Ty::U8)
    }

    /// Element `i` of `data`, exactly.
    fn get(self, data: &[u8], i: usize) -> f64 {
        let b = &data[i * self.bytes()..(i + 1) * self.bytes()];
        match self {
            Ty::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
            Ty::F16 => F16(u16::from_le_bytes(b.try_into().unwrap())).to_f32() as f64,
            Ty::BF16 => BF16(u16::from_le_bytes(b.try_into().unwrap())).to_f32() as f64,
            Ty::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
            Ty::I16 => i16::from_le_bytes(b.try_into().unwrap()) as f64,
            Ty::I8 => b[0] as i8 as f64,
            Ty::U8 => b[0] as f64,
            Ty::E4M3 => F8E4M3FN::from_bits(b[0] as u64).to_f32() as f64,
            Ty::E5M2 => F8E5M2::from_bits(b[0] as u64).to_f32() as f64,
        }
    }

    /// The spacing of this type's values at magnitude `x` (1 for the integers).
    fn ulp(self, x: f64) -> f64 {
        let (mant, min_exp) = match self {
            Ty::F32 => (23, -126),
            Ty::F16 => (10, -14),
            Ty::BF16 => (7, -126),
            Ty::E4M3 => (3, -6),
            Ty::E5M2 => (2, -14),
            Ty::I32 | Ty::I16 | Ty::I8 | Ty::U8 => return 1.0,
        };
        let e = if x == 0.0 { min_exp } else { (x.abs().log2().floor() as i32).max(min_exp) };
        2f64.powi(e - mant)
    }
}

/// A tensor of a case: its name, element type, shape and bytes.
struct Data {
    name: String,
    ty: Ty,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Data {
    fn len(&self) -> usize {
        self.bytes.len() / self.ty.bytes()
    }

    fn f64s(&self) -> Vec<f64> {
        (0..self.len()).map(|i| self.ty.get(&self.bytes, i)).collect()
    }

    fn f32s(&self) -> Vec<f32> {
        self.f64s().into_iter().map(|x| x as f32).collect()
    }

    /// The tensor as a kernel argument of its type.
    fn arg(&self) -> KernelArg {
        match self.ty {
            Ty::F32 => KernelArg::f32(self.f32s()),
            Ty::I32 => KernelArg::i32(self.bytes.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect()),
            ty => KernelArg::Bytes { elem: ty.dtype(), data: self.bytes.clone() },
        }
    }
}

/// One recorded case.
struct Case {
    name: String,
    dir: PathBuf,
    example: String,
    params: BTreeMap<String, String>,
    inputs: Vec<Data>,
    /// CuTe DSL's outputs.
    outputs: Vec<Data>,
}

impl Case {
    fn load(dir: &Path) -> Result<Case, String> {
        let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
        let path = dir.join("case.txt");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut case = Case {
            name,
            dir: dir.to_path_buf(),
            example: String::new(),
            params: BTreeMap::new(),
            inputs: vec![],
            outputs: vec![],
        };
        for line in text.lines().filter(|l| !l.trim().is_empty()) {
            let f: Vec<&str> = line.split_whitespace().collect();
            match f.as_slice() {
                ["example", e] => case.example = e.to_string(),
                ["param", k, v] => {
                    case.params.insert(k.to_string(), v.to_string());
                }
                [role @ ("input" | "output"), name, ty, shape] => {
                    let file =
                        dir.join(if *role == "input" { format!("{name}.bin") } else { format!("{name}.dsl.bin") });
                    let bytes = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
                    let ty = Ty::parse(ty)?;
                    let shape: Vec<usize> = shape
                        .split(',')
                        .map(|d| d.parse().map_err(|_| format!("bad shape in {line}")))
                        .collect::<Result<_, _>>()?;
                    if shape.iter().product::<usize>() * ty.bytes() != bytes.len() {
                        return Err(format!("{}: {} bytes for shape {shape:?}", file.display(), bytes.len()));
                    }
                    let data = Data { name: name.to_string(), ty, shape, bytes };
                    if *role == "input" { case.inputs.push(data) } else { case.outputs.push(data) }
                }
                _ => return Err(format!("{}: cannot read `{line}`", path.display())),
            }
        }
        Ok(case)
    }

    fn param<T: std::str::FromStr>(&self, key: &str) -> T {
        let v = self.params.get(key).unwrap_or_else(|| panic!("no parameter `{key}`"));
        v.parse().unwrap_or_else(|_| panic!("parameter `{key}` = `{v}`"))
    }

    fn input(&self, name: &str) -> &Data {
        self.inputs.iter().find(|d| d.name == name).unwrap_or_else(|| panic!("no input `{name}`"))
    }

    fn output(&self, name: &str) -> &Data {
        self.outputs.iter().find(|d| d.name == name).unwrap_or_else(|| panic!("no output `{name}`"))
    }

    fn ty(&self) -> Ty {
        Ty::parse(&self.param::<String>("dtype")).unwrap()
    }
}

/// The bytes of a buffer argument, little-endian.
fn bytes_of(arg: &KernelArg) -> Vec<u8> {
    match arg {
        KernelArg::F32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        KernelArg::F16(v) => v.iter().flat_map(|x| x.0.to_le_bytes()).collect(),
        KernelArg::I32(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        KernelArg::Bytes { data, .. } => data.clone(),
        _ => panic!("not a buffer"),
    }
}

/// What one port gave for a case.
struct PortRun {
    /// The example port (a case may run more than one, on the same inputs).
    port: &'static str,
    /// One buffer per output of the case, in the same order.
    gpu: Vec<Vec<u8>>,
    /// The simulator's, where it was run.
    sim: Option<Vec<Vec<u8>>>,
    /// A float64 reference per output.
    reference: Vec<Vec<f64>>,
    /// Why the port's results may differ from CuTe DSL's in the last bits, if it computes them
    /// another way.
    reason: Option<&'static str>,
    /// For results whose rounding depends on an order neither side fixes (atomic adds): a bound
    /// per element on the error of any order of summation, which both sides' errors must keep.
    bound: Option<Vec<f64>>,
}

struct Device {
    /// None with `--sim-only`: nothing runs on a GPU.
    ctx: Option<CudaContext>,
    toolchain: Toolchain,
    /// Let LLVM contract multiplies and adds into FMAs (the default; `--no-fp-contract` turns it off).
    contract: bool,
    /// The compute capability as `major * 10 + minor`, and the number of SMs.
    sm_version: u32,
    sm_count: u32,
}

impl Device {
    /// The options `kernel` is compiled with: as `ptx.rs` does, an LLVM older than the kernel
    /// needs gets the MMAs as inline PTX.
    /// Runs `f` on the GPU; does nothing with `--sim-only`.
    fn on_gpu<T, E: std::fmt::Display>(&self, f: impl FnOnce(&CudaContext) -> Result<T, E>) -> Result<(), String> {
        match &self.ctx {
            Some(ctx) => f(ctx).map(|_| ()).map_err(|e| e.to_string()),
            None => Ok(()),
        }
    }

    fn options(&self, kernel: &Kernel) -> CompileOptions {
        let old = kernel.min_llvm_version().is_some_and(|need| self.toolchain.llvm_version().is_some_and(|v| v < need));
        let options = CompileOptions::new().mma_inline_ptx(old);
        let options = if self.contract { options } else { options.fp_contract(false) };
        options.with_env().unwrap_or_else(|e| panic!("{e}"))
    }
}

/// The bound on the error of a sum of `x` in any order, with unit roundoff `u`:
/// `(len - 1) u sum |x|`.
fn sum_bound(x: &[f64], u: f64) -> f64 {
    (x.len().saturating_sub(1)) as f64 * u * x.iter().map(|v| v.abs()).sum::<f64>()
}

/// Runs `kernel` on the GPU on `args` (and on the simulator if `sim`); returns the arguments
/// after each run.
fn launch(
    dev: &Device,
    kernel: &Kernel,
    cfg: LaunchConfig,
    args: &[KernelArg],
    sim: bool,
) -> Result<(Vec<KernelArg>, Option<Vec<KernelArg>>), String> {
    let mut gpu = args.to_vec();
    dev.on_gpu(|ctx| kernel.run_cuda_with(ctx, &dev.toolchain, &dev.options(kernel), cfg, &mut gpu))
        .map_err(|e| format!("{}: {e}", kernel.name()))?;
    // The tests have no GPU: they build every kernel's PTX instead.
    #[cfg(test)]
    kernel
        .compile_with(&dev.toolchain, &dev.options(kernel).use_ptxas(false))
        .map_err(|e| format!("{} (PTX): {e}", kernel.name()))?;
    let sim = if sim {
        let mut s = args.to_vec();
        kernel.simulate(cfg, &mut s).map_err(|e| format!("{} (simulator): {e}", kernel.name()))?;
        Some(s)
    } else {
        None
    };
    Ok((gpu, sim))
}

fn simple(
    port: &'static str,
    (gpu, sim): (Vec<KernelArg>, Option<Vec<KernelArg>>),
    out: &[usize],
    reference: Vec<Vec<f64>>,
) -> PortRun {
    let pick = |a: &[KernelArg]| out.iter().map(|&i| bytes_of(&a[i])).collect();
    PortRun { port, gpu: pick(&gpu), sim: sim.as_deref().map(pick), reference, reason: None, bound: None }
}

type Runner = fn(&Case, &Device, bool) -> Result<Vec<PortRun>, String>;

fn runner(example: &str) -> Option<Runner> {
    Some(match example {
        "elementwise_add" => run_elementwise_add,
        "elementwise_add_autotune" => run_elementwise_add_autotune,
        "elementwise_apply" => run_elementwise_apply,
        "tensorop_gemm" => run_tensorop_gemm,
        "ampere_sgemm" => run_ampere_sgemm,
        "cta_norm" => run_cta_norm,
        "rmsnorm_cluster" => run_rmsnorm,
        "block_reduce" => run_block_reduce,
        "redux_sync" => run_redux_sync,
        "red" => run_red,
        "cute_ext_memcpy" => run_cute_ext_memcpy,
        "cute_ext_sgemm" => run_cute_ext_sgemm,
        "call_bypass_dlpack" => run_call_bypass_dlpack,
        "ts_copy_grid_stride" => run_ts_copy_grid_stride,
        "ts_copy_persistent_skip_tile" => run_ts_copy_persistent_skip_tile,
        "hopper_gemm" => run_hopper_gemm,
        "hopper_persistent_gemm" => run_hopper_persistent_gemm,
        "hopper_fmha" => run_hopper_fmha,
        "hopper_fp8_2xacc_gemm" => run_hopper_fp8_2xacc_gemm,
        "hopper_fp8_gelu_gemm" => run_hopper_fp8_gelu_gemm,
        "hopper_grouped_gemm" => run_hopper_grouped_gemm,
        "blackwell_fp16_gemm" => run_blackwell_fp16_gemm,
        "blackwell_dense_gemm" => run_blackwell_dense_gemm,
        "blackwell_nvfp4_gemm" => run_blackwell_nvfp4_gemm,
        "blackwell_mixed_input_gemm" => run_blackwell_mixed_input_gemm,
        "custom_epilogue_dense_gemm" => run_custom_epilogue_dense_gemm,
        "activation_custom_epilogue_dense_gemm" => run_activation_custom_epilogue_dense_gemm,
        "synthetic_custom_epilogue_dense_gemm" => run_synthetic_custom_epilogue_dense_gemm,
        "cute_ext_dense_gemm_persistent" => run_cute_ext_dense_gemm_persistent,
        "warp_named_barrier" => run_warp_named_barrier,
        "pipeline_software_fill" => run_pipeline_software_fill,
        "cp_async_mbarrier_arrive" => run_cp_async_mbarrier_arrive,
        "tma_copy" | "tma_transpose" => run_tma_tutorial,
        "ts_copy_tma" => run_ts_copy_tma,
        "ts_merge_copy" => run_ts_merge_copy,
        "programmatic_dependent_launch" => run_programmatic_dependent_launch,
        "pipe.cp_async.data" => run_pipe_cp_async_data,
        _ => return None,
    })
}

fn run_elementwise_add(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (m, n): (usize, usize) = (case.param("m"), case.param("n"));
    let (a, b) = (case.input("a").f32s(), case.input("b").f32s());
    let kernel = elementwise_add::dynamic();
    let cfg = LaunchConfig::new(elementwise_add::dynamic_grid(m, n), [128, 1, 1]);
    let mut host = elementwise_add::dynamic_host(&a, &b, m, n);
    *host.2.data_mut() = KernelArg::f32(vec![f32::NAN; m * n]);
    let sim_out = if sim {
        let mut s = elementwise_add::dynamic_host(&a, &b, m, n);
        *s.2.data_mut() = KernelArg::f32(vec![f32::NAN; m * n]);
        kernel.simulate(cfg, &mut s).map_err(|e| e.to_string())?;
        Some(vec![bytes_of(s.2.data())])
    } else {
        None
    };
    let options = dev.options(kernel.kernel());
    dev.on_gpu(|ctx| kernel.run_cuda_with(ctx, &dev.toolchain, &options, cfg, &mut host))?;
    let reference = vec![a.iter().zip(&b).map(|(&x, &y)| x as f64 + y as f64).collect()];
    let gpu = vec![bytes_of(host.2.data())];
    Ok(vec![PortRun { port: "elementwise_add", gpu, sim: sim_out, reference, reason: None, bound: None }])
}

fn run_elementwise_add_autotune(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (m, n, bits): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("copy_bits"));
    let cfg = elementwise_add_autotune::CANDIDATES
        .into_iter()
        .find(|c| c.threads == (4, 32) && c.copy_bits == bits)
        .ok_or(format!("no candidate of 4 x 32 threads and {bits} bits"))?;
    let (a, b) = (case.input("a").f32s(), case.input("b").f32s());
    let host = || {
        let mut h = elementwise_add_autotune::host(&a, &b, m, n);
        *h.2.data_mut() = KernelArg::f32(vec![f32::NAN; m * n]);
        h
    };
    let kernel = elementwise_add_autotune::kernel(cfg);
    let mut gpu = host();
    let options = dev.options(kernel.kernel());
    dev.on_gpu(|ctx| kernel.run_cuda_with(ctx, &dev.toolchain, &options, cfg.launch(m, n), &mut gpu))?;
    let sim = if sim {
        let mut s = host();
        kernel.simulate(cfg.launch(m, n), &mut s).map_err(|e| e.to_string())?;
        Some(vec![bytes_of(s.2.data())])
    } else {
        None
    };
    let reference = vec![a.iter().zip(&b).map(|(&x, &y)| x as f64 + y as f64).collect()];
    let gpu = vec![bytes_of(gpu.2.data())];
    Ok(vec![PortRun { port: "elementwise_add_autotune", gpu, sim, reference, reason: None, bound: None }])
}

fn run_elementwise_apply(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use elementwise_apply::ApplyOp;
    let (m, n): (usize, usize) = (case.param("m"), case.param("n"));
    if (m, n) != (elementwise_apply::M, elementwise_apply::N) {
        return Err(format!("the port is built for {}x{}", elementwise_apply::M, elementwise_apply::N));
    }
    let op = match case.param::<String>("op").as_str() {
        "add" => ApplyOp::Add,
        "sub" => ApplyOp::Sub,
        "mul" => ApplyOp::Mul,
        "truediv" => ApplyOp::TrueDiv,
        "floordiv" => ApplyOp::FloorDiv,
        "leaky_relu" => ApplyOp::LeakyRelu,
        o => return Err(format!("no op {o}")),
    };
    let ty = case.ty();
    let apply = match ty {
        Ty::F32 => elementwise_apply::f32_kernel(op),
        Ty::F16 => elementwise_apply::f16_kernel(op),
        Ty::BF16 => elementwise_apply::bf16_kernel(op),
        t => return Err(format!("no {t:?} kernel")),
    };
    let ins: Vec<&Data> = (0..op.inputs()).map(|i| case.input(&format!("in{i}"))).collect();
    let mut args: Vec<KernelArg> = ins.iter().map(|d| d.arg()).collect();
    args.push(KernelArg::Bytes { elem: ty.dtype(), data: vec![0xFF; m * n * ty.bytes()] });
    let x: Vec<Vec<f64>> = ins.iter().map(|d| d.f64s()).collect();
    let reference = (0..m * n)
        .map(|i| match op {
            ApplyOp::Add => x[0][i] + x[1][i],
            ApplyOp::Sub => x[0][i] - x[1][i],
            ApplyOp::Mul => x[0][i] * x[1][i],
            ApplyOp::TrueDiv => x[0][i] / x[1][i],
            ApplyOp::FloorDiv => (x[0][i] / x[1][i]).floor(),
            ApplyOp::LeakyRelu => {
                if x[0][i] > 0.0 {
                    x[0][i]
                } else {
                    x[0][i] * elementwise_apply::ALPHA as f64
                }
            }
        })
        .collect();
    let out = args.len() - 1;
    Ok(vec![simple("elementwise_apply", launch(dev, &apply.kernel, apply.cfg, &args, sim)?, &[out], vec![reference])])
}

/// `C = A B^T` in float64, A `m x k` and B `n x k` row-major.
fn gemm_reference(m: usize, n: usize, k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut c = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            c[i * n + j] = (0..k).map(|l| a[i * k + l] * b[j * k + l]).sum();
        }
    }
    c
}

fn run_tensorop_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use tensorop_gemm::GemmConfig;
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    let ab = Ty::parse(&case.param::<String>("ab"))?;
    let cfg = match ab {
        Ty::F16 => GemmConfig::new(m, n, k),
        Ty::BF16 => GemmConfig { ab: DType::BF16, ..GemmConfig::new(m, n, k) },
        Ty::E4M3 | Ty::E5M2 => GemmConfig::fp8(m, n, k, ab.dtype()),
        t => return Err(format!("no {t:?} GEMM")),
    };
    let (a, b) = (case.input("a"), case.input("b"));
    let reference = vec![gemm_reference(m, n, k, &a.f64s(), &b.f64s())];
    let args = vec![a.arg(), b.arg(), KernelArg::f32(vec![f32::NAN; m * n])];
    let launch_cfg = LaunchConfig::new([(m / cfg.bm) as u32, (n / cfg.bn) as u32, 1], [128, 1, 1]);
    let mut runs = vec![simple(
        "tensorop_gemm",
        launch(dev, &tensorop_gemm::build(cfg), launch_cfg, &args, sim)?,
        &[2],
        reference.clone(),
    )];
    if ab == Ty::F16 {
        // runtime_gemm is tensorop_gemm with runtime extents: the same DSL kernel.
        let mut args = args.clone();
        args.extend([KernelArg::ScalarI32(m as i32), KernelArg::ScalarI32(n as i32), KernelArg::ScalarI32(k as i32)]);
        let (cfg, _) = runtime_gemm::problem_on(m, n, k, &a.f32s(), &b.f32s());
        runs.push(simple(
            "runtime_gemm",
            launch(dev, &runtime_gemm::build_dynamic(), cfg, &args, sim)?,
            &[2],
            reference,
        ));
    }
    Ok(runs)
}

fn run_ampere_sgemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    let majors: Vec<char> = case.param::<String>("majors").chars().collect();
    // The widest copy the sizes allow (it changes only the copy width, not what is computed).
    let d = [16, 4, 1].into_iter().find(|d| m.is_multiple_of(*d) && n.is_multiple_of(*d)).unwrap();
    let mj = ampere_sgemm::Majors::new(majors[0], majors[1], majors[2], d);
    let kernel = ampere_sgemm::build_for(mj);
    let (a, b) = (case.input("a").f32s(), case.input("b").f32s());
    let (a_m, b_n) = (mj.a == 'm', mj.b == 'n');
    let host = || {
        (
            ampere_sgemm::host_tensor(&a, m, k, a_m, if a_m { d } else { 1 }),
            ampere_sgemm::host_tensor(&b, n, k, b_n, if b_n { d } else { 1 }),
            ampere_sgemm::host_tensor(&vec![f32::NAN; m * n], m, n, mj.c == 'm', d),
        )
    };
    let cfg = ampere_sgemm::launch(m, n);
    let mut gpu = host();
    let options = dev.options(kernel.kernel());
    dev.on_gpu(|ctx| kernel.run_cuda_with(ctx, &dev.toolchain, &options, cfg, &mut gpu))?;
    let as_bytes = |c: &[f32]| c.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let sim = if sim {
        let mut s = host();
        kernel.simulate_with(cfg, &mut s, &ampere_sgemm::sim_options(k)).map_err(|e| e.to_string())?;
        Some(vec![as_bytes(&ampere_sgemm::c_row_major(&s.2, m, n))])
    } else {
        None
    };
    let (a64, b64) = (case.input("a").f64s(), case.input("b").f64s());
    Ok(vec![PortRun {
        port: "ampere_sgemm",
        gpu: vec![as_bytes(&ampere_sgemm::c_row_major(&gpu.2, m, n))],
        sim,
        reference: vec![gemm_reference(m, n, k, &a64, &b64)],
        reason: None,
        bound: None,
    }])
}

fn run_cta_norm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use cta_norm::{Norm, NormConfig};
    let norm = if case.param::<String>("norm") == "layer" { Norm::Layer } else { Norm::Rms };
    let cfg = NormConfig { norm, n: case.param("n"), threads: case.param("threads") };
    if case.param::<usize>("m") != cta_norm::M {
        return Err(format!("the port runs {} rows", cta_norm::M));
    }
    let ty = case.ty();
    let kernel = match ty {
        Ty::F16 => cta_norm::cta_norm::<F16>(cfg),
        Ty::BF16 => cta_norm::cta_norm::<BF16>(cfg),
        Ty::F32 => cta_norm::cta_norm::<f32>(cfg),
        t => return Err(format!("no {t:?} kernel")),
    };
    let mut args = vec![case.input("x").arg(), case.input("w").arg()];
    if norm == Norm::Layer {
        args.push(case.input("b").arg());
    }
    args.push(KernelArg::Bytes { elem: ty.dtype(), data: vec![0xFF; case.output("y").bytes.len()] });
    let b = (norm == Norm::Layer).then(|| case.input("b").f64s());
    let reference = vec![cta_norm::reference(cfg, &case.input("x").f64s(), &case.input("w").f64s(), b.as_deref())];
    let out = args.len() - 1;
    let mut run = simple("cta_norm", launch(dev, &kernel, cfg.launch(), &args, sim)?, &[out], reference);
    run.reason = Some(
        "with FMA contraction on both sides, LLVM contracts a thread's sum of squares `0 + x0^2 + x1^2 + ...` \
         as fma(x0, x0, x1^2), ... where CuTe DSL's NVVM gives fma(x1, x1, fma(x0, x0, 0)), ...: \
         the first two terms round in the other order",
    );
    Ok(vec![run])
}

fn run_rmsnorm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use rmsnorm_cluster::RMSNormConfig;
    let (m, n): (usize, usize) = (case.param("m"), case.param("n"));
    let ty = case.ty();
    // The example sizes its cluster for the GPU present (one CTA per row before sm_90).
    let cfg = RMSNormConfig::new(ty.dtype(), n, true, dev.sm_version);
    let kernel = match ty {
        Ty::F16 => rmsnorm_cluster::rmsnorm::<F16>(cfg),
        Ty::BF16 => rmsnorm_cluster::rmsnorm::<BF16>(cfg),
        Ty::F32 => rmsnorm_cluster::rmsnorm::<f32>(cfg),
        t => return Err(format!("no {t:?} kernel")),
    };
    let args = vec![
        case.input("x").arg(),
        case.input("w").arg(),
        KernelArg::Bytes { elem: ty.dtype(), data: vec![0xFF; m * n * ty.bytes()] },
        KernelArg::ScalarI32(m as i32),
        KernelArg::ScalarF32(rmsnorm_cluster::EPS),
    ];
    let w = case.input("w").f64s();
    let reference =
        vec![rmsnorm_cluster::rmsnorm_ref(&case.input("x").f64s(), Some(&w), n, rmsnorm_cluster::EPS as f64)];
    Ok(vec![simple("rmsnorm_cluster", launch(dev, &kernel, cfg.launch(m), &args, sim)?, &[2], reference)])
}

fn run_block_reduce(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use block_reduce::ReduceOp;
    let (row_tiles, items): (usize, usize) = (case.param("row_tiles"), case.param("items"));
    let op = match case.param::<String>("op").as_str() {
        "add" => ReduceOp::Add,
        "max" => ReduceOp::Max,
        _ => ReduceOp::Min,
    };
    let ty = case.ty();
    let kernel = match ty {
        Ty::I32 => block_reduce::build::<i32>(row_tiles, items, op),
        Ty::F32 => block_reduce::build::<f32>(row_tiles, items, op),
        Ty::F16 => block_reduce::build::<F16>(row_tiles, items, op),
        Ty::BF16 => block_reduce::build::<BF16>(row_tiles, items, op),
        t => return Err(format!("no {t:?} kernel")),
    };
    let src = case.input("src");
    // The output starts as CuTe DSL's did (all-ones bytes: it is `torch.empty` in the example).
    let args = vec![src.arg(), KernelArg::Bytes { elem: ty.dtype(), data: case_initial(case, "out") }];
    let x = src.f64s();
    let width = x.len() / src.shape[0];
    let reference = vec![
        x.chunks(width)
            .map(|r| match op {
                ReduceOp::Add => r.iter().sum(),
                ReduceOp::Max => r.iter().copied().fold(f64::MIN, f64::max),
                ReduceOp::Min => r.iter().copied().fold(f64::MAX, f64::min),
            })
            .collect(),
    ];
    let mut run =
        simple("block_reduce", launch(dev, &kernel, block_reduce::launch(row_tiles), &args, sim)?, &[1], reference);
    if op == ReduceOp::Add && ty.is_float() {
        run.reason = Some("the warps' partial sums are added with `red` in whatever order they land, on both sides");
        let u = ty.ulp(1.0) / 2.0;
        run.bound = Some(x.chunks(width).map(|r| sum_bound(r, u)).collect());
    }
    Ok(vec![run])
}

/// The initial contents CuTe DSL's output `name` had: all-ones bytes (see `gen_outputs.py`'s
/// `sentinel`).
fn case_initial(case: &Case, name: &str) -> Vec<u8> {
    vec![0xFF; case.output(name).bytes.len()]
}

fn run_redux_sync(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let vals = case.input("vals");
    let v: Vec<i32> = vals.f64s().into_iter().map(|x| x as i32).collect();
    let args = vec![vals.arg(), KernelArg::i32(vec![-1; 8]), KernelArg::i32(vec![-1; 8])];
    let want = redux_sync::integer_reference(&v);
    let reference = vec![want.iter().map(|&x| x as f64).collect()];
    Ok(vec![simple(
        "redux_sync",
        launch(dev, &redux_sync::integer_reductions(), redux_sync::launch(), &args, sim)?,
        &[1],
        reference,
    )])
}

fn run_red(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (n, threads): (usize, usize) = (case.param("n"), case.param("threads"));
    let ty = case.ty();
    let src = case.input("src");
    let (kernel, out) = match ty {
        Ty::I32 => (red::build::<i32>(n, threads), KernelArg::i32(vec![0, i32::MIN])),
        Ty::F32 => (red::build::<f32>(n, threads), KernelArg::f32(vec![0.0])),
        t => return Err(format!("no {t:?} kernel")),
    };
    let x = src.f64s();
    let mut reference = vec![x.iter().sum::<f64>()];
    if ty == Ty::I32 {
        reference.push(x.iter().copied().fold(f64::MIN, f64::max));
    }
    let args = vec![src.arg(), out];
    let mut run = simple("red", launch(dev, &kernel, red::launch(n, threads), &args, sim)?, &[1], vec![reference]);
    if ty == Ty::F32 {
        run.reason = Some("every thread adds its value with `red` in whatever order they land, on both sides");
        run.bound = Some(vec![sum_bound(&x, f32::EPSILON as f64 / 2.0)]);
    }
    Ok(vec![run])
}

fn run_cute_ext_memcpy(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let mnl: (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("l"));
    let a = case.input("a");
    let values: Vec<F16> = a.bytes.as_chunks::<2>().0.iter().map(|c| F16(u16::from_le_bytes(*c))).collect();
    let host = || {
        let mut d = cute_ext_memcpy::host_tensor(&values, mnl);
        *d.data_mut() = KernelArg::Bytes { elem: DType::F16, data: vec![0xFF; a.bytes.len()] };
        (cute_ext_memcpy::host_tensor(&values, mnl), d, F16::from_f32(cute_ext_memcpy::ADDEND))
    };
    let kernel = cute_ext_memcpy::kernel();
    let cfg = cute_ext_memcpy::launch(mnl);
    let mut gpu = host();
    dev.on_gpu(|ctx| kernel.run_cuda_with(ctx, &dev.toolchain, &dev.options(kernel.kernel()), cfg, &mut gpu))?;
    let sim = if sim {
        let mut s = host();
        kernel.simulate(cfg, &mut s).map_err(|e| e.to_string())?;
        Some(vec![bytes_of(s.1.data())])
    } else {
        None
    };
    let reference = vec![a.f64s().into_iter().map(|x| x + cute_ext_memcpy::ADDEND as f64).collect()];
    Ok(vec![PortRun {
        port: "cute_ext_memcpy",
        gpu: vec![bytes_of(gpu.1.data())],
        sim,
        reference,
        reason: None,
        bound: None,
    }])
}

fn run_cute_ext_sgemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let mnkl: (usize, usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"), case.param("l"));
    let (a, b) = (case.input("a"), case.input("b"));
    let args = vec![a.arg(), b.arg(), KernelArg::Bytes { elem: DType::F32, data: case_initial(case, "d") }];
    let reference = vec![cute_ext_sgemm::reference(mnkl, &a.f32s(), &b.f32s())];
    let kernel = cute_ext_sgemm::build(mnkl);
    Ok(vec![simple("cute_ext_sgemm", launch(dev, &kernel, cute_ext_sgemm::launch(mnkl), &args, sim)?, &[2], reference)])
}

fn run_call_bypass_dlpack(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (m, n, k, l): (usize, usize, usize, usize) =
        (case.param("m"), case.param("n"), case.param("k"), case.param("l"));
    let (a, b) = (case.input("a"), case.input("b"));
    let host = || {
        let c = KernelArg::Bytes { elem: DType::F16, data: case_initial(case, "c") };
        (a.arg(), b.arg(), c, m as i32, n as i32, k as i32, l as i32)
    };
    let kernel = call_bypass_dlpack::build();
    let cfg = call_bypass_dlpack::launch(m, n, l);
    let mut gpu = host();
    dev.on_gpu(|ctx| kernel.run_cuda_with(ctx, &dev.toolchain, &dev.options(kernel.kernel()), cfg, &mut gpu))?;
    let sim = if sim {
        let mut s = host();
        kernel.simulate(cfg, &mut s).map_err(|e| e.to_string())?;
        Some(vec![bytes_of(&s.2)])
    } else {
        None
    };
    // A and B are (L, K, M) and (L, K, N) in memory, C (L, M, N).
    let (a, b) = (a.f64s(), b.f64s());
    let mut reference = vec![0.0; m * n * l];
    for bt in 0..l {
        for r in 0..m {
            for col in 0..n {
                reference[(bt * m + r) * n + col] =
                    (0..k).map(|kk| a[(bt * k + kk) * m + r] * b[(bt * k + kk) * n + col]).sum();
            }
        }
    }
    Ok(vec![PortRun {
        port: "call_bypass_dlpack",
        gpu: vec![bytes_of(&gpu.2)],
        sim,
        reference: vec![reference],
        reason: Some(
            "a one-element-per-thread GEMM (an f32 FMA chain over K) stands in for the tutorial's TensorOpGemm \
             (docs/examples.md), so the f32 sums round differently before the Float16 conversion",
        ),
        bound: None,
    }])
}

fn run_ts_copy_grid_stride(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (n, blocks, warps): (usize, u32, u32) = (case.param("n"), case.param("blocks"), case.param("warps"));
    let src = case.input("src");
    let args = vec![src.arg(), KernelArg::Bytes { elem: DType::I16, data: case_initial(case, "dst") }];
    let kernel = ts_copy_grid_stride::build(n, warps, 1, None);
    let cfg = ts_copy_grid_stride::launch(blocks, warps);
    Ok(vec![simple("ts_copy_grid_stride", launch(dev, &kernel, cfg, &args, sim)?, &[1], vec![src.f64s()])])
}

/// The persistent skip-tile copy on 64-column tiles with 3 persistent CTAs (the tutorial's tiles are 128
/// columns, one CTA each; the copied matrix is the same).
fn run_ts_copy_persistent_skip_tile(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use ts_copy_persistent_skip_tile as ps;
    let (rows, cols, overlaunch): (usize, usize, usize) =
        (case.param("rows"), case.param("cols"), case.param("overlaunch"));
    let a = case.input("a");
    let args = vec![a.arg(), sentinel_arg(case, "b")];
    let kernel = ps::build(rows, cols / ps::TILE, overlaunch);
    Ok(vec![simple(
        "ts_copy_persistent_skip_tile",
        launch(dev, &kernel, ps::launch(3), &args, sim)?,
        &[1],
        vec![a.f64s()],
    )])
}

/// `AxB` of a parameter such as `tile 128x64`.
fn pair(case: &Case, key: &str) -> (usize, usize) {
    let v: String = case.param(key);
    let (a, b) = v.split_once('x').unwrap_or_else(|| panic!("parameter `{key}` = `{v}`"));
    (a.parse().expect("a number"), b.parse().expect("a number"))
}

/// The output buffer CuTe DSL's case started from (all-ones bytes), as an argument of `ty`.
fn sentinel_arg(case: &Case, name: &str) -> KernelArg {
    let out = case.output(name);
    KernelArg::Bytes { elem: out.ty.dtype(), data: case_initial(case, name) }
}

/// The configuration of a `hopper_gemm` or `hopper_persistent_gemm` case, the problem and the
/// f64 reference of C in its memory order.
fn hopper_gemm_case(
    case: &Case,
) -> Result<(hopper_gemm::HopperWgmmaGemmKernel, hopper_gemm::Problem, Vec<f64>), String> {
    let (m, n, k, l): (usize, usize, usize, usize) =
        (case.param("m"), case.param("n"), case.param("k"), case.param("l"));
    let ty = |key: &str| Ty::parse(&case.param::<String>(key)).map(Ty::dtype);
    let majors: Vec<char> = case.param::<String>("majors").chars().collect();
    let majors = hopper_gemm::Majors::new(majors[0], majors[1], majors[2]);
    let gemm = hopper_gemm::HopperWgmmaGemmKernel::new(ty("acc")?, pair(case, "tile"), pair(case, "cluster")).setup(
        ty("a")?,
        ty("b")?,
        ty("c")?,
        majors,
    );
    let (a, b) = (case.input("a").f64s(), case.input("b").f64s());
    let c = batched_gemm_reference((m, n, k, l), &a, &b, (majors.a == 'm', majors.b == 'n', majors.c == 'm'));
    Ok((gemm, hopper_gemm::Problem::new(m, n, k, l), c))
}

/// `C = A B^T` in float64 per batch, each tensor in memory order as the Hopper examples lay it
/// out: A (L, K, M) if M-major else (L, M, K), B (L, K, N) or (L, N, K), C (L, N, M) or
/// (L, M, N).
fn batched_gemm_reference(
    (m, n, k, l): (usize, usize, usize, usize),
    a: &[f64],
    b: &[f64],
    (a_m, b_n, c_m): (bool, bool, bool),
) -> Vec<f64> {
    let at = |x: &[f64], i: usize, kk: usize, bt: usize, rows: usize, mode0_major: bool| {
        x[bt * rows * k + if mode0_major { kk * rows + i } else { i * k + kk }]
    };
    let mut c = vec![0.0; m * n * l];
    let mut arow = vec![0.0; k];
    for bt in 0..l {
        for i in 0..m {
            for (kk, v) in arow.iter_mut().enumerate() {
                *v = at(a, i, kk, bt, m, a_m);
            }
            for j in 0..n {
                let sum: f64 = arow.iter().enumerate().map(|(kk, &x)| x * at(b, j, kk, bt, n, b_n)).sum();
                c[bt * m * n + if c_m { j * m + i } else { i * n + j }] = sum;
            }
        }
    }
    c
}

/// Why an 8-bit floating-point C may differ in its last bit: the conversion of the Float32
/// accumulator.
const FP8_OUTPUT: &str = "C is converted from the Float32 accumulator to an 8-bit type";

fn run_hopper_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (gemm, problem, reference) = hopper_gemm_case(case)?;
    let (m, n, _, l) = problem.mnkl;
    let mut args = hopper_gemm::inputs(&gemm, &problem);
    args[4] = case.input("a").arg();
    args[5] = case.input("b").arg();
    args[6] = sentinel_arg(case, "c");
    let mut run =
        simple("hopper_gemm", launch(dev, &gemm.build(), gemm.launch(m, n, l), &args, sim)?, &[6], vec![reference]);
    if gemm.c_dtype.bits() == 8 {
        run.reason = Some(FP8_OUTPUT);
    }
    Ok(vec![run])
}

fn run_hopper_persistent_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (base, problem, reference) = hopper_gemm_case(case)?;
    let (m, n, _, l) = problem.mnkl;
    let raster_m = case.param::<String>("raster_m") == "true";
    let gemm = hopper_persistent_gemm::HopperWgmmaGemmPersistentKernel::new(
        base.acc_dtype,
        pair(case, "tile"),
        pair(case, "cluster"),
        case.param("swizzle"),
        raster_m,
    )
    // The persistent port includes its own copy of the dense one, whose types are its own.
    .setup(base.a_dtype, base.b_dtype, base.c_dtype, {
        let mj = hopper_gemm::gemm_majors(&base);
        hopper_persistent_gemm::Majors::new(mj.a, mj.b, mj.c)
    });
    let mut args = gemm.inputs(&hopper_persistent_gemm::Problem::new(m, n, problem.mnkl.2, l));
    args[4] = case.input("a").arg();
    args[5] = case.input("b").arg();
    args[6] = sentinel_arg(case, "c");
    let cfg = gemm.launch(m, n, l, case.param("clusters"));
    Ok(vec![simple("hopper_persistent_gemm", launch(dev, &gemm.build(), cfg, &args, sim)?, &[6], vec![reference])])
}

/// `m`, `n`, `k`, then A and B as recorded and the output's sentinel: the arguments of every
/// Blackwell GEMM port here.
fn blackwell_gemm_args(case: &Case, out: &str) -> Vec<KernelArg> {
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    vec![
        KernelArg::scalar(m as i32),
        KernelArg::scalar(n as i32),
        KernelArg::scalar(k as i32),
        case.input("a").arg(),
        case.input("b").arg(),
        sentinel_arg(case, out),
    ]
}

fn run_blackwell_fp16_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use blackwell_fp16_gemm::*;
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    let which: String = case.param("which");
    let (kernel, cfg) = match which.as_str() {
        "fp16_gemm_0" => (FP16_GEMM_0.build(), FP16_GEMM_0.launch(m, n)),
        "fp16_gemm_1" => (FP16_GEMM_1.build(), FP16_GEMM_1.launch(m, n)),
        ws => {
            let cfg = match ws {
                "fp16_gemm_2" => FP16_GEMM_2,
                "fp16_gemm_3" => FP16_GEMM_3,
                "fp16_gemm_3_1" => FP16_GEMM_3_1,
                "fp16_gemm_4" => FP16_GEMM_4,
                _ => return Err(format!("no port of `{ws}`")),
            };
            let clusters = case.params.get("clusters").map_or(1, |c| c.parse().expect("a number"));
            (cfg.build(), cfg.launch(m, n, clusters))
        }
    };
    let args = blackwell_gemm_args(case, "c");
    let reference = gemm_reference(m, n, k, &case.input("a").f64s(), &case.input("b").f64s());
    Ok(vec![simple("blackwell_fp16_gemm", launch(dev, &kernel, cfg, &args, sim)?, &[5], vec![reference])])
}

fn run_blackwell_dense_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use blackwell_dense_gemm::{DENSE_GEMM_1CTA, DenseGemm};
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    let c_m = case.param::<String>("c_major") == "m";
    let cfg = DenseGemm {
        name: "blackwell_dense_gemm",
        use_2cta_instrs: case.param::<String>("two_cta") == "true",
        mma_tiler_mn: pair(case, "tile"),
        cluster_shape_mn: pair(case, "cluster"),
        c_layout: if c_m { cute_rs::utils::LayoutEnum::COL_MAJOR } else { cute_rs::utils::LayoutEnum::ROW_MAJOR },
        ..DENSE_GEMM_1CTA
    };
    let kernel = match Ty::parse(&case.param::<String>("c"))? {
        Ty::F16 => cfg.build::<F16>(),
        Ty::F32 => cfg.build::<f32>(),
        t => return Err(format!("C of {t:?} is not ported")),
    };
    let args = blackwell_gemm_args(case, "c");
    let (a, b) = (case.input("a").f64s(), case.input("b").f64s());
    let reference = batched_gemm_reference((m, n, k, 1), &a, &b, (false, false, c_m));
    Ok(vec![simple("blackwell_dense_gemm", launch(dev, &kernel, cfg.launch(m, n), &args, sim)?, &[5], vec![reference])])
}

fn run_blackwell_nvfp4_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use blackwell_nvfp4_gemm::{AbDtype, NVFP4_GEMM_0, NVFP4_GEMM_0_UE8M0, decode_e2m1, decode_sf, sf_offset, typed};
    // The scale factors' type: UE4M3 (the first cases, recorded without a `sf` parameter) or UE8M0.
    let ue8m0 = case.params.get("sf").is_some_and(|s| s == "ue8m0");
    let cfg = if ue8m0 { NVFP4_GEMM_0_UE8M0 } else { NVFP4_GEMM_0 };
    let sf_arg = |codes: &[u8]| if ue8m0 { typed::<F8E8M0FNU>(codes) } else { typed::<F8E4M3FN>(codes) };
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    // Two E2M1 codes a byte, the even element in the low nibble.
    let codes = |name: &str| -> Vec<u8> { case.input(name).bytes.iter().flat_map(|&b| [b & 15, b >> 4]).collect() };
    let (a, b) = (codes("a"), codes("b"));
    let (sfa, sfb) = (&case.input("sfa").bytes, &case.input("sfb").bytes);
    let args = vec![
        KernelArg::scalar(m as i32),
        KernelArg::scalar(n as i32),
        KernelArg::scalar(k as i32),
        typed::<AbDtype>(&a),
        typed::<AbDtype>(&b),
        sf_arg(sfa),
        sf_arg(sfb),
        sentinel_arg(case, "c"),
    ];
    // The f64 reference, decoding the codes and the scale factors in their blocked layout.
    let vs = cfg.sf_vec_size;
    let dec = |codes: &[u8], sf: &[u8], rows: usize| -> Vec<f64> {
        (0..rows * k)
            .map(|i| {
                let (r, kk) = (i / k, i % k);
                decode_e2m1(codes[i]) as f64 * decode_sf(sf[sf_offset(r, kk / vs, k, vs)], cfg.sf_dtype) as f64
            })
            .collect()
    };
    let reference = gemm_reference(m, n, k, &dec(&a, sfa, m), &dec(&b, sfb, n));
    Ok(vec![simple(
        "blackwell_nvfp4_gemm",
        launch(dev, &cfg.build(), cfg.launch(m, n), &args, sim)?,
        &[7],
        vec![reference],
    )])
}

fn run_cute_ext_dense_gemm_persistent(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use cute_ext_dense_gemm_persistent::{ONE_SM, PersistentDenseGemmConfig};
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    let fallback: String = case.param("fallback");
    let cfg = PersistentDenseGemmConfig {
        name: "cute_ext_dense_gemm_persistent",
        mn_tiler: pair(case, "tile"),
        use_2cta_instrs: case.param::<String>("two_cta") == "true",
        cluster_shape_mn: pair(case, "cluster"),
        fallback_cluster_shape_mn: (fallback != "none").then(|| pair(case, "fallback")),
        swizzle_size: case.param("swizzle"),
        raster_along_m: case.param::<String>("raster_m") == "true",
        ..ONE_SM
    };
    let args = blackwell_gemm_args(case, "d");
    let reference = gemm_reference(m, n, k, &case.input("a").f64s(), &case.input("b").f64s());
    let launch_cfg = cfg.launch(m, n, case.param("clusters"));
    Ok(vec![simple(
        "cute_ext_dense_gemm_persistent",
        launch(dev, &cfg.build(), launch_cfg, &args, sim)?,
        &[5],
        vec![reference],
    )])
}

/// `AxBxC` of a parameter such as `tile 128x64x64`.
fn triple(case: &Case, key: &str) -> (usize, usize, usize) {
    let v: String = case.param(key);
    let f: Vec<usize> =
        v.split('x').map(|d| d.parse().unwrap_or_else(|_| panic!("parameter `{key}` = `{v}`"))).collect();
    let [a, b, c] = f.as_slice() else { panic!("parameter `{key}` = `{v}`") };
    (*a, *b, *c)
}

/// The mixed-input GEMM's configuration for a case.
fn mixed_input_config(case: &Case) -> blackwell_mixed_input_gemm::MixedInputGemm {
    use blackwell_mixed_input_gemm::MixedInputGemm;
    use cute_rs::tcgen05::MN_Major_Or_K_Major;
    let scaled = case.param::<String>("mode") == "scale";
    MixedInputGemm {
        name: "blackwell_mixed_input_gemm",
        scale_granularity_m: usize::from(scaled),
        scale_granularity_k: if scaled { case.param("scale_k") } else { 0 },
        use_2cta_instrs: case.param::<String>("two_cta") == "true",
        mma_tiler_mnk: triple(case, "tile"),
        cluster_shape_mn: pair(case, "cluster"),
        a_major: if case.param::<String>("a_major") == "k" {
            MN_Major_Or_K_Major::K_Major
        } else {
            MN_Major_Or_K_Major::MN_Major
        },
        shuffle_a: false,
    }
}

fn run_blackwell_mixed_input_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use blackwell_mixed_input_gemm::Problem;
    let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
    let cfg = mixed_input_config(case);
    let scaled = cfg.scale_granularity_k != 0;
    // A's Int4 values (M, K) and the scales (M, K / granularity) as recorded, row-major.
    let a: Vec<i8> = case.input("a").f64s().into_iter().map(|x| x as i8).collect();
    let scale: Vec<f32> = if scaled { case.input("scale").f32s() } else { Vec::new() };
    let b = case.input("b").f32s();
    let p = Problem { mnk: (m, n, k), a, scale, b };
    let mut args = vec![KernelArg::buffer(&p.a_device(&cfg))];
    if scaled {
        args.push(KernelArg::buffer(&p.scale_device(&cfg)));
    }
    args.push(case.input("b").arg());
    args.push(sentinel_arg(case, "c"));
    // The f64 reference: A converted and scaled in BFloat16, as the transform warps do, times B.
    let bf16 = |x: f32| f64::from(BF16::from_f32(x).to_f32());
    let kg = if scaled { k / cfg.scale_granularity_k } else { 1 };
    let mut reference = vec![0.0; m * n];
    for r in 0..m {
        let a_scaled: Vec<f64> = (0..k)
            .map(|i| {
                bf16(
                    f32::from(p.a[r * k + i])
                        * if scaled { p.scale[r * kg + i / cfg.scale_granularity_k] } else { 1.0 },
                )
            })
            .collect();
        for col in 0..n {
            reference[r * n + col] = (0..k).map(|i| a_scaled[i] * f64::from(p.b[col * k + i])).sum();
        }
    }
    let out = args.len() - 1;
    Ok(vec![simple(
        "blackwell_mixed_input_gemm",
        launch(dev, &cfg.build((m, n, k)), cfg.launch(m, n), &args, sim)?,
        &[out],
        vec![reference],
    )])
}

/// The EFC GEMMs: the port for an example's epilogue, from the case's parameters. `$efc` makes
/// the epilogue (`Result<Efc, String>`) from the case and the tensors' layout. The arguments
/// are `m`, `n`, `k`, A, B, then the epilogue's scalars (as recorded) and tensors (the inputs
/// as recorded, the outputs as CuTe DSL's started: all-ones bytes); the host evaluation of the
/// epilogue on the f64 product is the reference.
macro_rules! efc_runner {
    ($name:ident, $port:literal, $m:ident, $efc:expr) => {
        fn $name(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
            use $m::efc::dense_gemm::{DenseGemmEfc, GemmConfig, matmul};
            use $m::efc::{HostArgs, Param};
            let (m, n, k): (usize, usize, usize) = (case.param("m"), case.param("n"), case.param("k"));
            let layout = if case.param::<String>("cd_major") == "m" {
                cute_rs::utils::LayoutEnum::COL_MAJOR
            } else {
                cute_rs::utils::LayoutEnum::ROW_MAJOR
            };
            let efc = ($efc)(case, layout)?;
            let cfg = GemmConfig {
                name: $port,
                use_2cta_instrs: case.param::<String>("two_cta") == "true",
                mma_tiler_mn: pair(case, "tile"),
                cluster_shape_mn: pair(case, "cluster"),
            };
            let gemm = DenseGemmEfc::new(cfg, efc);
            let roles = gemm.tensor_roles().map_err(|e| e.to_string())?;
            let mut args = vec![
                KernelArg::scalar(m as i32),
                KernelArg::scalar(n as i32),
                KernelArg::scalar(k as i32),
                case.input("a").arg(),
                case.input("b").arg(),
            ];
            let mut host = HostArgs::default();
            let mut written = vec![];
            for (i, p) in gemm.efc.params().iter().enumerate() {
                match p {
                    Param::Scalar(s) => {
                        let v: f64 = case.param(s);
                        host.scalars.insert(s.clone(), v);
                        args.push(KernelArg::scalar(v as f32));
                    }
                    Param::Tensor { name, .. } => match case.inputs.iter().find(|d| d.name == *name) {
                        Some(d) => {
                            host.tensors.insert(name.clone(), d.f64s());
                            args.push(d.arg());
                        }
                        None => {
                            host.tensors.insert(name.clone(), vec![f64::NAN; m * n]);
                            args.push(sentinel_arg(case, name));
                            written.push((name.clone(), 5 + i));
                        }
                    },
                    Param::Config => unreachable!(),
                }
            }
            let product = matmul(&case.input("a").f64s(), &case.input("b").f64s(), (m, n, k), roles.d_layout);
            gemm.efc.evaluate_on_host(&product, &mut host);
            // The outputs in the case's order.
            let mut out = vec![];
            let mut reference = vec![];
            for o in &case.outputs {
                let (_, arg) = written
                    .iter()
                    .find(|(name, _)| *name == o.name)
                    .ok_or_else(|| format!("the epilogue does not write `{}`", o.name))?;
                out.push(*arg);
                reference.push(host.tensors[&o.name].clone());
            }
            let cfg = gemm.launch(m, n, case.param("clusters"));
            Ok(vec![simple($port, launch(dev, &gemm.build(), cfg, &args, sim)?, &out, reference)])
        }
    };
}

/// The element type of the case's parameter `key`.
fn dtype_param(case: &Case, key: &str) -> Result<DType, String> {
    Ty::parse(&case.param::<String>(key)).map(Ty::dtype)
}

efc_runner!(
    run_custom_epilogue_dense_gemm,
    "custom_epilogue_dense_gemm",
    custom_epilogue_dense_gemm,
    |case: &Case, layout| {
        use custom_epilogue_dense_gemm::{Dtypes, epilogue};
        let t = Dtypes {
            c: dtype_param(case, "c_ty")?,
            d: dtype_param(case, "d_ty")?,
            x: dtype_param(case, "x_ty")?,
            y: dtype_param(case, "y_ty")?,
        };
        epilogue(t, layout).map_err(|e| e.to_string())
    }
);

efc_runner!(
    run_activation_gemm,
    "activation_custom_epilogue_dense_gemm",
    activation_custom_epilogue_dense_gemm,
    |case: &Case, layout| {
        activation_custom_epilogue_dense_gemm::create_epilogue_function_in(
            &case.param::<String>("activation"),
            dtype_param(case, "c_ty")?,
            dtype_param(case, "aux_ty")?,
            dtype_param(case, "d_ty")?,
            layout,
        )
        .map_err(|e| e.to_string())
    }
);

fn run_activation_custom_epilogue_dense_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let mut runs = run_activation_gemm(case, dev, sim)?;
    if matches!(case.param::<String>("activation").as_str(), "tanh" | "sigmoid" | "silu" | "gelu") {
        for run in &mut runs {
            run.reason = Some(
                "the activation's `exp` or `tanh`: cute-rs evaluates them with `cute_rs::math`, which need not be the \
                 instruction sequence CuTe DSL's epilogue compiles to",
            );
        }
    }
    Ok(runs)
}

efc_runner!(
    run_synthetic_custom_epilogue_dense_gemm,
    "synthetic_custom_epilogue_dense_gemm",
    synthetic_custom_epilogue_dense_gemm,
    |case: &Case, layout| {
        synthetic_custom_epilogue_dense_gemm::meta_epilogue_in(
            case.param("reads"),
            case.param("writes"),
            dtype_param(case, "t_ty")?,
            layout,
        )
        .map_err(|e| e.to_string())
    }
);

fn run_hopper_fp8_2xacc_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use hopper_fp8_2xacc_gemm::{HopperFP8WarpSpecialized2xAccGemmKernel as Gemm, Problem};
    let (m, n, k, l): (usize, usize, usize, usize) =
        (case.param("m"), case.param("n"), case.param("k"), case.param("l"));
    let d = Ty::parse(&case.param::<String>("d"))?.dtype();
    let g = Gemm::new(
        pair(case, "tile"),
        pair(case, "cluster"),
        case.param("swizzle"),
        case.param::<String>("raster_m") == "true",
        case.param("interval"),
    )
    .setup(d);
    let (scale_a, scale_b): (f32, f32) = (case.param("scale_a"), case.param("scale_b"));
    let mut args = g.inputs(&Problem::new(m, n, k, l), scale_a, scale_b);
    args[4] = case.input("a").arg();
    args[5] = case.input("b").arg();
    args[6] = sentinel_arg(case, "d");
    // D = scale_a * scale_b * (A B), the scales exact in float64.
    let scale = f64::from(scale_a) * f64::from(scale_b);
    let reference =
        batched_gemm_reference((m, n, k, l), &case.input("a").f64s(), &case.input("b").f64s(), (false, false, false))
            .into_iter()
            .map(|x| x * scale)
            .collect();
    let cfg = g.gemm.launch(m, n, l, case.param("clusters"));
    let mut run = simple("hopper_fp8_2xacc_gemm", launch(dev, &g.build(), cfg, &args, sim)?, &[6], vec![reference]);
    if d.bits() == 8 {
        run.reason = Some(FP8_OUTPUT);
    }
    Ok(vec![run])
}

fn run_hopper_fp8_gelu_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use hopper_fp8_gelu_persistent_gemm::{GeluKind, HopperFP8GeluPersistentGemmKernel as Gemm, Majors, Problem};
    let (m, n, k, l): (usize, usize, usize, usize) =
        (case.param("m"), case.param("n"), case.param("k"), case.param("l"));
    let ty = |key: &str| Ty::parse(&case.param::<String>(key)).map(Ty::dtype);
    let mj: Vec<char> = case.param::<String>("majors").chars().collect();
    let kind = match case.param::<String>("op").as_str() {
        "erf" => GeluKind::Erf,
        "poly11" => GeluKind::Poly11,
        o => return Err(format!("no GELU {o}")),
    };
    let g = Gemm::new(
        pair(case, "tile"),
        pair(case, "cluster"),
        case.param("swizzle"),
        case.param::<String>("raster_m") == "true",
        kind,
    )
    .setup(ty("a")?, ty("b")?, ty("c")?, Majors::new(mj[0], mj[1], mj[2]));
    let scale_ab: f32 = case.param("scale_ab");
    let mut args = g.inputs(&Problem::new(m, n, k, l), scale_ab);
    args[4] = case.input("a").arg();
    args[5] = case.input("b").arg();
    args[6] = sentinel_arg(case, "c");
    // The erf GELU of the scaled GEMM in float64, whichever operation the kernel applies (the
    // example's reference is the same).
    let reference = batched_gemm_reference(
        (m, n, k, l),
        &case.input("a").f64s(),
        &case.input("b").f64s(),
        (mj[0] == 'm', mj[1] == 'n', mj[2] == 'm'),
    )
    .into_iter()
    .map(|x| {
        let x = x * f64::from(scale_ab);
        0.5 * x * (1.0 + hopper_fp8_gelu_persistent_gemm::erf(x * std::f64::consts::FRAC_1_SQRT_2))
    })
    .collect();
    let cfg = g.gemm.launch(m, n, l, case.param("clusters"));
    let kernel = g.build(scale_ab != 1.0);
    let mut run = simple("hopper_fp8_gelu_gemm", launch(dev, &kernel, cfg, &args, sim)?, &[6], vec![reference]);
    if kind == GeluKind::Erf {
        run.reason = Some(
            "the GELU's erf: CuTe DSL compiles `cute.erf` to CUDA's `erff` (one polynomial and `ex2.approx`, \
             inlined), cute-rs's `math::erf` is msun's algorithm; they round some arguments the other way, and \
             where 1 + erf(x) cancels (x below about -3) that difference is a large part of a tiny result",
        );
    }
    Ok(vec![run])
}

fn run_hopper_grouped_gemm(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use cute_rs::utils::TensorMapUpdateMode;
    use hopper_grouped_gemm::{Groups, HopperGroupedGemmPersistentKernel as Gemm, Majors};
    let mnk: Vec<(usize, usize, usize)> = case
        .param::<String>("mnk")
        .split(',')
        .map(|g| {
            let d: Vec<usize> = g.split('x').map(|x| x.parse().expect("a group size")).collect();
            (d[0], d[1], d[2])
        })
        .collect();
    let ty = |key: &str| Ty::parse(&case.param::<String>(key)).map(Ty::dtype);
    let mj: Vec<char> = case.param::<String>("majors").chars().collect();
    let mode = match case.param::<String>("mode").as_str() {
        "SMEM" => TensorMapUpdateMode::SMEM,
        "GMEM" => TensorMapUpdateMode::GMEM,
        o => return Err(format!("no tensor-map update mode {o}")),
    };
    let g = Gemm::new(ty("acc")?, pair(case, "tile"), pair(case, "cluster"), mnk.len(), mode).setup(
        ty("a")?,
        ty("b")?,
        ty("c")?,
        Majors::new(mj[0], mj[1], mj[2]),
    );
    let groups = Groups::new(&mnk);
    // The port's concatenated buffers, with each group's recorded A and B in its place (the
    // recorded tensors are in the memory order the port's buffers use).
    let mut host = g.host_problem(&groups);
    for (gi, o) in host.offsets.clone().iter().enumerate() {
        let (a, b) = (case.input(&format!("a{gi}")).f32s(), case.input(&format!("b{gi}")).f32s());
        host.a[o[0]..o[0] + a.len()].copy_from_slice(&a);
        host.b[o[1]..o[1] + b.len()].copy_from_slice(&b);
    }
    let base = &g.gemm.base;
    let cluster_tile =
        (base.tile_shape_mnk.0 * base.cluster_shape_mn.0, base.tile_shape_mnk.1 * base.cluster_shape_mn.1);
    let cfg = g.launch(groups.total_num_clusters(cluster_tile), case.param("clusters"));
    let ctas = cfg.grid.iter().map(|&x| x as usize).product::<usize>();
    let args = g.inputs(&groups, &host, ctas);
    let c_bytes = Ty::parse(&case.param::<String>("c"))?.bytes();
    let pick = |a: &[KernelArg]| -> Vec<Vec<u8>> {
        let c = bytes_of(&a[2]);
        host.offsets
            .iter()
            .zip(&mnk)
            .map(|(o, &(m, n, _))| c[o[2] * c_bytes..(o[2] + m * n) * c_bytes].to_vec())
            .collect()
    };
    let reference = (0..mnk.len()).map(|gi| g.reference_group(&groups, &host, gi)).collect();
    let (gpu, sim_out) = launch(dev, &g.build(), cfg, &args, sim)?;
    Ok(vec![PortRun {
        port: "hopper_grouped_gemm",
        gpu: pick(&gpu),
        sim: sim_out.as_deref().map(pick),
        reference,
        reason: None,
        bound: None,
    }])
}

fn run_hopper_fmha(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use hopper_fmha::{MaskEnum, Problem};
    let p = |k: &str| case.param::<usize>(k);
    let (b, s_q, s_k, h, h_k, d) = (p("b"), p("s_q"), p("s_k"), p("h"), p("h_k"), p("d"));
    let window = |k: &str| -> Option<i32> {
        let v: String = case.param(k);
        (v != "none").then(|| v.parse().expect("a window size"))
    };
    let (wl, wr) = (window("window_left"), window("window_right"));
    let problem = Problem {
        // `run` turns causal into a right window of 0; the recorded window is that one.
        window: (wl, wr),
        bottom_right_align: case.param::<String>("bottom_right") == "true",
        ..Problem::new(b, s_q, s_k, h, h_k, d)
    };
    let ty = case.ty();
    let persistent = case.param::<String>("persistent") == "true";
    let fmha = hopper_fmha::fmha_for(&problem, pair(case, "tile"), ty.dtype(), ty.dtype(), persistent);
    let mask = match fmha.mask_type {
        MaskEnum::ResidualMask => "RESIDUAL_MASK",
        MaskEnum::WindowMask => "WINDOW_MASK",
        MaskEnum::WindowMaskInference => "WINDOW_MASK_INFERENCE",
    };
    if mask != case.param::<String>("mask") {
        return Err(format!("the port picks {mask}, CuTe DSL {}", case.param::<String>("mask")));
    }
    let (scale_log2, scale, scale_out): (f32, f32, f32) =
        (case.param("scale_softmax_log2"), case.param("scale_softmax"), case.param("scale_output"));
    let mut args = hopper_fmha::inputs(&fmha, &problem);
    args[5] = case.input("q").arg();
    args[6] = case.input("k").arg();
    args[7] = case.input("v").arg();
    args[8] = sentinel_arg(case, "o");
    args[9] = sentinel_arg(case, "lse");
    args[10] = KernelArg::ScalarF32(scale_log2);
    args[11] = KernelArg::ScalarF32(scale);
    args[12] = KernelArg::ScalarF32(scale_out);
    let kernel = fmha.build();
    // A persistent grid has one CTA per SM (the simulator's too, so that it walks the same tiles).
    let cfg = fmha.launch(s_q, h, b, dev.sm_count as usize);
    let (gpu, sim_out) = launch(dev, &kernel, cfg, &args, sim)?;
    // The port's log-sum-exp is (B, H, S_q), CuTe DSL's (B, S_q, H): put the port's in that order.
    let lse_order = |a: &[KernelArg]| -> Vec<u8> {
        let x = bytes_of(&a[9]);
        let mut out = vec![0u8; x.len()];
        for bb in 0..b {
            for hh in 0..h {
                for i in 0..s_q {
                    let (from, to) = (((bb * h + hh) * s_q + i) * 4, ((bb * s_q + i) * h + hh) * 4);
                    out[to..to + 4].copy_from_slice(&x[from..from + 4]);
                }
            }
        }
        out
    };
    let pick = |a: &[KernelArg]| vec![bytes_of(&a[8]), lse_order(a)];
    // The reference: attention in f64 over the recorded inputs, with the recorded scale.
    let (q, kk, v) = (case.input("q").f64s(), case.input("k").f64s(), case.input("v").f64s());
    let offset = if problem.bottom_right_align { s_k as i64 - s_q as i64 } else { 0 };
    let (mut o, mut lse) = (vec![0.0; b * s_q * h * d], vec![0.0; b * s_q * h]);
    let h_r = h / h_k;
    for bb in 0..b {
        for hh in 0..h {
            let hk = hh / h_r;
            for i in 0..s_q {
                let qrow = &q[((bb * s_q + i) * h + hh) * d..][..d];
                let scores: Vec<f64> = (0..s_k)
                    .map(|j| {
                        let (ii, jj) = (i as i64, j as i64);
                        let masked = wr.is_some_and(|r| jj > ii + offset + i64::from(r))
                            || wl.is_some_and(|l| jj < ii + offset - i64::from(l));
                        if masked {
                            return f64::NEG_INFINITY;
                        }
                        let krow = &kk[((bb * s_k + j) * h_k + hk) * d..][..d];
                        qrow.iter().zip(krow).map(|(x, y)| x * y).sum::<f64>() * f64::from(scale)
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let sum: f64 = scores.iter().map(|&s| (s - max).exp()).sum();
                lse[(bb * s_q + i) * h + hh] = max + sum.ln();
                for (j, &s) in scores.iter().enumerate() {
                    let w = (s - max).exp() / sum;
                    if w != 0.0 {
                        let vrow = &v[((bb * s_k + j) * h_k + hk) * d..][..d];
                        for (dd, &x) in vrow.iter().enumerate() {
                            o[((bb * s_q + i) * h + hh) * d + dd] += w * x * f64::from(scale_out);
                        }
                    }
                }
            }
        }
    }
    Ok(vec![PortRun {
        port: "hopper_fmha",
        gpu: pick(&gpu),
        sim: sim_out.as_deref().map(pick),
        reference: vec![o, lse],
        reason: Some(
            "the log-sum-exp takes the precise log on both sides, but cute-rs's `math::log` (fdlibm's algorithm) \
             and CUDA's `logf` round a few arguments differently",
        ),
        bound: None,
    }])
}

fn run_warp_named_barrier(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (stages, tiles): (usize, usize) = (case.param("stages"), case.param("num_tiles"));
    let src = case.input("src");
    // `run` passes zeros: the kernel adds into dst.
    let args = vec![src.arg(), KernelArg::f32(vec![0.0; warp_named_barrier::TILE]), KernelArg::ScalarI32(tiles as i32)];
    let x = src.f64s();
    let t = warp_named_barrier::TILE;
    let reference = vec![(0..t).map(|lane| (0..tiles).map(|k| x[k * t + lane]).sum()).collect()];
    let kernel = warp_named_barrier::build(stages, Arch::Sm90);
    Ok(vec![simple(
        "warp_named_barrier",
        launch(dev, &kernel, warp_named_barrier::launch(), &args, sim)?,
        &[1],
        reference,
    )])
}

/// `gen_pipes.py`'s `pipe.cp_async.data` (recorded on an sm_90 GPU: CuTe DSL builds
/// `PipelineCpAsync` for sm_90 and later only): `dst = 2 src + i` for tile `i`.
fn run_pipe_cp_async_data(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let n: usize = case.param("n");
    let src = case.input("src");
    let args = vec![src.arg(), sentinel_arg(case, "dst"), KernelArg::ScalarI32(n as i32)];
    let reference =
        vec![src.f64s().iter().enumerate().map(|(i, x)| 2.0 * x + (i / crate::pipes::CP_TILE) as f64).collect()];
    let kernel = crate::pipes::cp_async_data(n);
    let cfg = LaunchConfig::new([1, 1, 1], [64, 1, 1]);
    Ok(vec![simple("pipe.cp_async.data", launch(dev, &kernel, cfg, &args, sim)?, &[1], reference)])
}

fn run_pipeline_software_fill(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (stages, tiles): (usize, usize) = (case.param("stages"), case.param("num_tiles"));
    let src = case.input("src");
    let args = vec![src.arg(), sentinel_arg(case, "dst"), KernelArg::ScalarI32(tiles as i32)];
    let kernel = pipeline_software_fill::build(stages, Arch::Sm90);
    let cfg = pipeline_software_fill::launch();
    Ok(vec![simple("pipeline_software_fill", launch(dev, &kernel, cfg, &args, sim)?, &[1], vec![src.f64s()])])
}

fn run_cp_async_mbarrier_arrive(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let src = case.input("src");
    let x = src.f64s();
    if case.param::<String>("kind") == "cta" {
        let args = vec![src.arg(), sentinel_arg(case, "dst")];
        let kernel = cp_async_mbarrier_arrive::cta(Arch::Sm90);
        let cfg = cp_async_mbarrier_arrive::cta_launch();
        return Ok(vec![simple("cp_async_mbarrier_arrive", launch(dev, &kernel, cfg, &args, sim)?, &[1], vec![x])]);
    }
    // The cluster example writes the first 4 elements of each CTA's tile (CTA 0 reading CTA 1's
    // through distributed shared memory); the port writes each CTA's whole tile from its own
    // shared memory. Those 8 elements of the port's output are compared.
    let tile = cp_async_mbarrier_arrive::TILE;
    let args = vec![src.arg(), KernelArg::f32(vec![f32::from_bits(u32::MAX); x.len()])];
    let kernel = cp_async_mbarrier_arrive::cluster();
    let (gpu, sim_out) = launch(dev, &kernel, cp_async_mbarrier_arrive::cluster_launch(), &args, sim)?;
    let pick = |a: &[KernelArg]| {
        let d = bytes_of(&a[1]);
        vec![[&d[..16], &d[tile * 4..tile * 4 + 16]].concat()]
    };
    let reference = vec![[&x[..4], &x[tile..tile + 4]].concat()];
    Ok(vec![PortRun {
        port: "cp_async_mbarrier_arrive",
        gpu: pick(&gpu),
        sim: sim_out.as_deref().map(pick),
        reference,
        reason: None,
        bound: None,
    }])
}

fn run_tma_tutorial(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (m, n): (usize, usize) = (case.param("m"), case.param("n"));
    let src = case.input("src");
    let args =
        vec![KernelArg::ScalarI32(m as i32), KernelArg::ScalarI32(n as i32), src.arg(), sentinel_arg(case, "dst")];
    let x = src.f64s();
    let (port, kernel, cfg, reference) = if case.example == "tma_copy" {
        let k = tma_copy::Sm100SimpleCopyKernel::new();
        ("tma_copy", k.build(), k.launch(m, n), x)
    } else {
        let k = tma_transpose::Sm100MatrixTransposeKernelV1::new();
        let t = (0..n * m).map(|idx| x[(idx % m) * n + idx / m]).collect();
        ("tma_transpose", k.build(), k.launch(m, n), t)
    };
    Ok(vec![simple(port, launch(dev, &kernel, cfg, &args, sim)?, &[3], vec![reference])])
}

fn run_ts_copy_tma(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let (rows, cols): (usize, usize) = (case.param("rows"), case.param("cols"));
    let src = case.input("src");
    let args = vec![src.arg(), sentinel_arg(case, "dst")];
    let kernel = ts_copy_tma::build(rows, cols, false);
    Ok(vec![simple(
        "ts_copy_tma",
        launch(dev, &kernel, ts_copy_tma::launch(cols), &args, sim)?,
        &[1],
        vec![src.f64s()],
    )])
}

fn run_ts_merge_copy(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    let n: usize = case.param("n");
    let (a, b) = (case.input("a"), case.input("b"));
    let args = vec![a.arg(), b.arg(), sentinel_arg(case, "da"), sentinel_arg(case, "db")];
    let kernel = ts_merge_copy::build(n, case.param::<String>("tma_for_b") == "true");
    let reference = vec![a.f64s(), b.f64s()];
    Ok(vec![simple("ts_merge_copy", launch(dev, &kernel, ts_merge_copy::launch(), &args, sim)?, &[2, 3], reference)])
}

fn run_programmatic_dependent_launch(case: &Case, dev: &Device, sim: bool) -> Result<Vec<PortRun>, String> {
    use programmatic_dependent_launch as pdl;
    let (m, n): (usize, usize) = (case.param("m"), case.param("n"));
    let (u, v, x) = (case.input("u").f32s(), case.input("v").f32s(), case.input("x").f32s());
    let (first, second) = (pdl::build(true), pdl::build(false));
    let unset = vec![f32::from_bits(u32::MAX); m * n];
    let cfg = pdl::launch(m, n, true);
    // The two launches, each with `use_pdl`; w is copied back between them.
    let mut gpu = (vec![], vec![]);
    if let Some(ctx) = &dev.ctx {
        let mut a = (pdl::tensor(&u, m, n), pdl::tensor(&v, m, n), pdl::tensor(&unset, m, n));
        let opts = dev.options(first.kernel());
        first.run_cuda_with(ctx, &dev.toolchain, &opts, cfg, &mut a).map_err(|e| e.to_string())?;
        let w = a.2.data().to_f32();
        let mut b = (pdl::tensor(&w, m, n), pdl::tensor(&x, m, n), pdl::tensor(&unset, m, n));
        let opts = dev.options(second.kernel());
        second.run_cuda_with(ctx, &dev.toolchain, &opts, cfg, &mut b).map_err(|e| e.to_string())?;
        gpu = (bytes_of(a.2.data()), bytes_of(b.2.data()));
    }
    let sim = if sim {
        let mut a = (pdl::tensor(&u, m, n), pdl::tensor(&v, m, n), pdl::tensor(&unset, m, n));
        first.simulate(cfg, &mut a).map_err(|e| e.to_string())?;
        let w = a.2.data().to_f32();
        let mut b = (pdl::tensor(&w, m, n), pdl::tensor(&x, m, n), pdl::tensor(&unset, m, n));
        second.simulate(cfg, &mut b).map_err(|e| e.to_string())?;
        Some(vec![bytes_of(a.2.data()), bytes_of(b.2.data())])
    } else {
        None
    };
    // y = (u + v) + x, w rounded to Float32 first, as both kernels store it.
    let w: Vec<f64> = u.iter().zip(&v).map(|(&a, &b)| (a + b) as f64).collect();
    let y = w.iter().zip(&x).map(|(&a, &b)| a + b as f64).collect();
    Ok(vec![PortRun {
        port: "programmatic_dependent_launch",
        gpu: vec![gpu.0, gpu.1],
        sim,
        reference: vec![w, y],
        reason: None,
        bound: None,
    }])
}

/// How one output compares.
#[derive(Default)]
struct Diff {
    elements: usize,
    differ: usize,
    max_abs: f64,
    max_rel: f64,
    /// The largest error of each side against the reference, and the largest magnitude of the
    /// reference.
    dsl_err: f64,
    port_err: f64,
    ref_max: f64,
    /// With a bound: the largest ratio of either side's error to it.
    bound_ratio: f64,
}

fn compare(ty: Ty, dsl: &[u8], port: &[u8], reference: &[f64], bound: Option<&[f64]>) -> Diff {
    let n = dsl.len() / ty.bytes();
    let mut d = Diff { elements: n, ..Diff::default() };
    let w = ty.bytes();
    let err = |x: f64, r: f64| if x.is_nan() || r.is_nan() { f64::INFINITY } else { (x - r).abs() };
    for i in 0..n {
        let (x, y) = (ty.get(dsl, i), ty.get(port, i));
        let r = reference.get(i).copied().unwrap_or(f64::NAN);
        d.ref_max = d.ref_max.max(r.abs());
        d.dsl_err = d.dsl_err.max(err(x, r));
        d.port_err = d.port_err.max(err(y, r));
        if let Some(b) = bound {
            d.bound_ratio = d.bound_ratio.max(err(x, r).max(err(y, r)) / b[i]);
        }
        if dsl[i * w..(i + 1) * w] != port[i * w..(i + 1) * w] {
            d.differ += 1;
            let abs = if x.is_nan() || y.is_nan() { f64::INFINITY } else { (x - y).abs() };
            d.max_abs = d.max_abs.max(abs);
            let m = x.abs().max(y.abs());
            d.max_rel = d.max_rel.max(if m > 0.0 { abs / m } else { 0.0 });
        }
    }
    d
}

/// One line of the table.
struct Row {
    case: String,
    port: &'static str,
    verdict: &'static str,
    detail: String,
    /// The simulator against the GPU: "same", "N differ", or "-" where it was not run.
    sim: String,
    note: Option<String>,
}

fn run_case(case: &Case, dev: &Device, sim: bool) -> Vec<Row> {
    let row = |port, verdict, detail: String, note| Row {
        case: case.name.clone(),
        port,
        verdict,
        detail,
        sim: String::new(),
        note,
    };
    let Some(runner) = runner(&case.example) else {
        return vec![row("-", "error", String::new(), Some(format!("no port runner for `{}`", case.example)))];
    };
    let result = panic::catch_unwind(AssertUnwindSafe(|| runner(case, dev, sim)))
        .unwrap_or_else(|e| Err(crate::panic_text(e.as_ref())));
    let runs = match result {
        Ok(runs) => runs,
        Err(e) => return vec![row("-", "error", String::new(), Some(e))],
    };
    let mut rows = vec![];
    for mut run in runs {
        let suffix = if run.port == case.example { String::new() } else { format!(".{}", run.port) };
        let saved = |name: &str| case.dir.join(format!("{name}{suffix}.rs.bin"));
        if dev.ctx.is_none() {
            // `--sim-only`: the GPU's outputs are those an earlier run saved.
            for (i, out) in case.outputs.iter().enumerate() {
                match std::fs::read(saved(&out.name)) {
                    Ok(b) => run.gpu[i] = b,
                    Err(e) => {
                        return vec![row(
                            run.port,
                            "error",
                            String::new(),
                            Some(format!("{}: {e}", saved(&out.name).display())),
                        )];
                    }
                }
            }
        }
        let mut verdict = "identical";
        let mut details = vec![];
        let mut notes = vec![];
        for (i, out) in case.outputs.iter().enumerate() {
            let port = &run.gpu[i];
            if dev.ctx.is_some() {
                let _ = std::fs::write(saved(&out.name), port);
            }
            if port.len() != out.bytes.len() {
                verdict = "FAULT";
                notes.push(format!(
                    "{}: {} bytes from the port, {} from CuTe DSL",
                    out.name,
                    port.len(),
                    out.bytes.len()
                ));
                continue;
            }
            let d = compare(out.ty, &out.bytes, port, &run.reference[i], run.bound.as_deref());
            if d.differ == 0 {
                details.push(format!("{} of {} differ", 0, d.elements));
                continue;
            }
            let ulp = out.ty.ulp(d.ref_max);
            let rounding = out.ty.is_float()
                && match run.bound {
                    Some(_) => d.bound_ratio <= 1.0,
                    None => d.port_err <= (2.0 * d.dsl_err).max(ulp),
                };
            let explained = rounding && run.reason.is_some();
            if !explained {
                verdict = "FAULT";
            } else if verdict == "identical" {
                verdict = "rounding";
            }
            details.push(format!(
                "{} of {} differ, max abs {:.3e}, max rel {:.3e}",
                d.differ, d.elements, d.max_abs, d.max_rel
            ));
            notes.push(format!(
                "{}: largest error against float64: CuTe DSL {:.3e}, cute-rs {:.3e} (an ulp of {:?} at the largest result, {:.3e}, is {:.3e}{}){}",
                out.name,
                d.dsl_err,
                d.port_err,
                out.ty,
                d.ref_max,
                ulp,
                if run.bound.is_some() { format!("; the worst error is {:.2} of any order's bound", d.bound_ratio) } else { String::new() },
                match (explained, run.reason) {
                    (true, Some(r)) => format!("; {r}"),
                    (false, Some(r)) => format!("; beyond rounding, though {r}"),
                    (false, None) => "; no documented reason".to_string(),
                    _ => String::new(),
                }
            ));
        }
        if let Some(s) = &run.sim
            && *s != run.gpu
        {
            for (i, out) in case.outputs.iter().enumerate() {
                let d = compare(out.ty, &run.gpu[i], &s[i], &run.reference[i], None);
                if d.differ > 0 {
                    notes.push(format!(
                        "{}: the simulator differs from the GPU in {} of {} elements; largest error against float64: \
                         GPU {:.3e}, simulator {:.3e}",
                        out.name, d.differ, d.elements, d.dsl_err, d.port_err
                    ));
                }
            }
        }
        let sim = match &run.sim {
            None => "-".to_string(),
            Some(s) => {
                let differ: usize = case
                    .outputs
                    .iter()
                    .zip(s.iter().zip(&run.gpu))
                    .map(|(o, (s, g))| {
                        let w = o.ty.bytes();
                        s.chunks(w).zip(g.chunks(w)).filter(|(a, b)| a != b).count() + s.len().abs_diff(g.len()) / w
                    })
                    .sum();
                if differ == 0 { "same".to_string() } else { format!("{differ} differ") }
            }
        };
        rows.push(Row {
            case: case.name.clone(),
            port: run.port,
            verdict,
            detail: details.join("; "),
            sim,
            note: (!notes.is_empty()).then(|| notes.join("\n      ")),
        });
    }
    rows
}

/// Compares every case in `dir` (or those named in `only`). Returns whether none is a fault.
pub fn run(dir: &Path, args: &[String]) -> Result<bool, String> {
    let sim = !args.iter().any(|a| a == "--no-sim");
    let sim_only = args.iter().any(|a| a == "--sim-only");
    let contract = !args.iter().any(|a| a == "--no-fp-contract");
    let only: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let mut cases = vec![];
    let entries = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut dirs: Vec<PathBuf> =
        entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join("case.txt").exists()).collect();
    dirs.sort();
    for d in dirs {
        let name = d.file_name().and_then(|n| n.to_str()).unwrap_or_default().to_string();
        if only.is_empty() || only.iter().any(|o| name == **o || name.starts_with(&format!("{o}."))) {
            cases.push(Case::load(&d)?);
        }
    }
    if cases.is_empty() {
        return Err(format!("no cases in {}", dir.display()));
    }
    // The smallest case of each group is simulated.
    let group = |c: &Case| c.name.rsplit_once('.').map_or(c.name.clone(), |(g, _)| g.to_string());
    let size =
        |c: &Case| c.outputs.iter().map(|o| o.len()).sum::<usize>() + c.inputs.iter().map(|o| o.len()).sum::<usize>();
    let mut smallest: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for c in &cases {
        let e = smallest.entry(group(c)).or_insert((usize::MAX, String::new()));
        if size(c) < e.0 {
            *e = (size(c), c.name.clone());
        }
    }
    let toolchain = Toolchain::discover().ok_or("no mlir-opt found (set CUTE_MLIR_OPT)")?;
    // The GPU's compute capability and SM count are kept in DIR/device.txt for `--sim-only`.
    let device_file = dir.join("device.txt");
    let dev = if sim_only {
        let text = std::fs::read_to_string(&device_file)
            .map_err(|e| format!("{}: {e} (run on the GPU first)", device_file.display()))?;
        let f: Vec<&str> = text.split_whitespace().collect();
        let [name, sm_version, sm_count] = f.as_slice() else {
            return Err(format!("{}: cannot read `{text}`", device_file.display()));
        };
        println!("simulator only, against the outputs saved from {name} (sm_{sm_version})\n");
        let num = |v: &str| v.parse::<u32>().map_err(|e| format!("{}: {e}", device_file.display()));
        Device { ctx: None, toolchain, contract, sm_version: num(sm_version)?, sm_count: num(sm_count)? }
    } else {
        let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
        let (major, minor) = ctx.compute_capability();
        println!("{} (compute capability {major}.{minor})\n", ctx.name());
        let sm_count = cute_rs::cuda::HardwareInfo::new(0)
            .and_then(|h| h.get_device_multiprocessor_count())
            .map_err(|e| e.to_string())?;
        let sm_version = (major * 10 + minor) as u32;
        let name = ctx.name().replace(' ', "-");
        std::fs::write(&device_file, format!("{name} {sm_version} {sm_count}\n"))
            .map_err(|e| format!("{}: {e}", device_file.display()))?;
        Device { ctx: Some(ctx), toolchain, contract, sm_version, sm_count }
    };
    let mut rows = vec![];
    for c in &cases {
        let smallest_of_group = smallest.get(&group(c)).is_some_and(|(_, n)| *n == c.name);
        if sim_only && !smallest_of_group {
            continue;
        }
        let sim_this = sim && smallest_of_group;
        for r in run_case(c, &dev, sim_this) {
            println!("{:<40} {:<17} {:<9} sim {:<11} {}", r.case, r.port, r.verdict, r.sim, r.detail);
            if let Some(n) = &r.note {
                println!("      {n}");
            }
            rows.push(r);
        }
    }
    let count = |v: &str| rows.iter().filter(|r| r.verdict == v).count();
    println!(
        "\n{} runs: {} identical, {} rounding (explained), {} FAULT, {} error; simulator: {} same, {} differ",
        rows.len(),
        count("identical"),
        count("rounding"),
        count("FAULT"),
        count("error"),
        rows.iter().filter(|r| r.sim == "same").count(),
        rows.iter().filter(|r| r.sim.ends_with("differ")).count()
    );
    Ok(count("FAULT") == 0 && count("error") == 0)
}

#[cfg(test)]
mod tests {
    //! The new Blackwell cases through the ports' simulator at small sizes, from data made here
    //! and checked against a plain reference written here; every kernel also builds its PTX
    //! (`launch`). Needs `CUTE_MLIR_OPT`.

    use super::*;

    /// `n` integers in `[lo, hi)` from a fixed LCG.
    fn ints(n: usize, seed: u64, lo: i64, hi: i64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                (lo + ((s >> 33) % (hi - lo) as u64) as i64) as f64
            })
            .collect()
    }

    fn encode(ty: Ty, v: &[f64]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| match ty {
                Ty::F32 => (x as f32).to_le_bytes().to_vec(),
                Ty::F16 => F16::from_f32(x as f32).0.to_le_bytes().to_vec(),
                Ty::BF16 => BF16::from_f32(x as f32).0.to_le_bytes().to_vec(),
                Ty::I8 => vec![x as i8 as u8],
                Ty::U8 => vec![x as u8],
                t => panic!("{t:?}"),
            })
            .collect()
    }

    struct Builder(Case);

    impl Builder {
        fn new(example: &str, params: &[(&str, String)]) -> Builder {
            Builder(Case {
                name: "test".into(),
                dir: PathBuf::new(),
                example: example.into(),
                params: params.iter().map(|(k, v)| (k.to_string(), v.clone())).collect(),
                inputs: vec![],
                outputs: vec![],
            })
        }

        fn input(mut self, name: &str, ty: Ty, values: &[f64]) -> Builder {
            let shape = vec![values.len()];
            self.0.inputs.push(Data { name: name.into(), ty, shape, bytes: encode(ty, values) });
            self
        }

        fn input_bytes(mut self, name: &str, ty: Ty, bytes: Vec<u8>) -> Builder {
            let shape = vec![bytes.len() / ty.bytes()];
            self.0.inputs.push(Data { name: name.into(), ty, shape, bytes });
            self
        }

        /// An output of `len` elements, as CuTe DSL's started: all-ones bytes.
        fn output(mut self, name: &str, ty: Ty, len: usize) -> Builder {
            self.0.outputs.push(Data { name: name.into(), ty, shape: vec![len], bytes: vec![0xFF; len * ty.bytes()] });
            self
        }
    }

    fn device() -> Device {
        let toolchain = Toolchain::discover().expect("set CUTE_MLIR_OPT to mlir-opt");
        Device { ctx: None, toolchain, contract: true, sm_version: 100, sm_count: 148 }
    }

    /// Simulates `case` and checks each output against the runner's float64 reference to
    /// `ulps` units in the last place of the output's type plus `abs`.
    #[track_caller]
    fn check(case: Case, ulps: f64, abs: f64) {
        let runs = runner(&case.example).expect("a runner")(&case, &device(), true).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(runs.len(), 1);
        let run = &runs[0];
        let sim = run.sim.as_ref().expect("simulated");
        for (i, out) in case.outputs.iter().enumerate() {
            let want = &run.reference[i];
            assert_eq!(sim[i].len(), out.bytes.len(), "{}: size", out.name);
            let top = want.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
            for (j, &w) in want.iter().enumerate() {
                let got = out.ty.get(&sim[i], j);
                let tol = ulps * out.ty.ulp(w.abs().max(top / 1e3)) + abs;
                assert!((got - w).abs() <= tol, "{}[{j}] = {got}, the reference {w} (tolerance {tol})", out.name);
            }
        }
    }

    /// The new cases as `gen_outputs.py` writes them: every case folder of the directory in
    /// `CUTEDSL_CHECK_CASES` (those of the groups above; the outputs may be unwritten, as in a
    /// `--compile-only` run's folders), simulated and checked against the reference to 1e-3 of
    /// the largest result. It shows that the recorder's layouts, types and parameters are what
    /// the runners read. Run with `--ignored`.
    #[test]
    #[ignore]
    fn recorded_cases_simulate() {
        let dir = std::env::var("CUTEDSL_CHECK_CASES").expect("set CUTEDSL_CHECK_CASES to a folder of cases");
        let mut dirs: Vec<PathBuf> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok().map(|e| e.path())).collect();
        dirs.sort();
        let mut bad = vec![];
        for d in dirs.iter().filter(|d| d.join("case.txt").exists()) {
            let case = Case::load(d).unwrap();
            let result = panic::catch_unwind(AssertUnwindSafe(|| {
                let runs = runner(&case.example).expect("a runner")(&case, &device(), true)?;
                let sim = runs[0].sim.as_ref().ok_or("not simulated")?;
                for (i, out) in case.outputs.iter().enumerate() {
                    let want = &runs[0].reference[i];
                    let top = want.iter().fold(0.0f64, |a, &b| a.max(b.abs()));
                    for (j, &w) in want.iter().enumerate() {
                        let got = out.ty.get(&sim[i], j);
                        if (got - w).abs() > 1e-3 * top + 2.0 * out.ty.ulp(w.abs()) {
                            return Err(format!("{}[{j}] = {got}, the reference {w}", out.name));
                        }
                    }
                }
                Ok::<(), String>(())
            }));
            let verdict = match result {
                Ok(Ok(())) => "ok".to_string(),
                Ok(Err(e)) => e,
                Err(e) => crate::panic_text(e.as_ref()),
            };
            println!("{:<90} {}", case.name, verdict.lines().next().unwrap_or(""));
            if verdict != "ok" {
                bad.push(case.name.clone());
            }
        }
        assert!(bad.is_empty(), "{bad:?}");
    }

    fn params(list: &[(&str, &str)]) -> Vec<(&'static str, String)> {
        list.iter().map(|(k, v)| (Box::leak(k.to_string().into_boxed_str()) as &'static str, v.to_string())).collect()
    }

    #[test]
    fn nvfp4_ue8m0_matches_the_reference() {
        use blackwell_nvfp4_gemm::{NVFP4_GEMM_0, NVFP4_GEMM_0_UE8M0, Problem};
        for (cfg, sf) in [(NVFP4_GEMM_0_UE8M0, "ue8m0"), (NVFP4_GEMM_0, "e4m3")] {
            let (m, n, k) = (128, 256, 256);
            let p = Problem::new(&cfg, m, n, k);
            let pack = |c: &[u8]| c.chunks(2).map(|p| p[0] | p[1] << 4).collect::<Vec<u8>>();
            let case =
                Builder::new("blackwell_nvfp4_gemm", &params(&[("m", "128"), ("n", "256"), ("k", "256"), ("sf", sf)]))
                    .input_bytes("a", Ty::U8, pack(&p.a))
                    .input_bytes("b", Ty::U8, pack(&p.b))
                    .input_bytes("sfa", Ty::U8, p.sf_image(&p.sfa, m, 16))
                    .input_bytes("sfb", Ty::U8, p.sf_image(&p.sfb, n, 16))
                    .output("c", Ty::F16, m * n);
            check(case.0, 1.0, 0.0);
        }
    }

    fn mixed_case(
        mode: &str,
        a_major: &str,
        two: bool,
        tile: &str,
        cluster: &str,
        gk: usize,
        mnk: (usize, usize, usize),
    ) -> Case {
        let (m, n, k) = mnk;
        let scale = if mode == "scale" {
            let pow = ints(m * (k / gk), 7, -2, 3);
            pow.iter().enumerate().map(|(i, e)| if i % 3 == 0 { -(e.exp2()) } else { e.exp2() }).collect()
        } else {
            vec![1.0; m * (k / gk)]
        };
        Builder::new(
            "blackwell_mixed_input_gemm",
            &params(&[
                ("m", &m.to_string()),
                ("n", &n.to_string()),
                ("k", &k.to_string()),
                ("mode", mode),
                ("a_major", a_major),
                ("scale_k", &gk.to_string()),
                ("two_cta", if two { "true" } else { "false" }),
                ("tile", tile),
                ("cluster", cluster),
            ]),
        )
        .input("a", Ty::I8, &ints(m * k, 1, -8, 8))
        .input("scale", Ty::BF16, &scale)
        .input("b", Ty::BF16, &ints(n * k, 2, -2, 3))
        .output("c", Ty::F32, m * n)
        .0
    }

    #[test]
    fn mixed_input_one_cta() {
        for (mode, major) in [("scale", "k"), ("convert", "k"), ("scale", "m"), ("convert", "m")] {
            check(mixed_case(mode, major, false, "128x64x64", "1x1", 128, (128, 64, 256)), 0.0, 0.0);
        }
    }

    #[test]
    fn mixed_input_wider_tile_and_coarser_scales() {
        for major in ["k", "m"] {
            check(mixed_case("scale", major, false, "128x128x64", "1x1", 256, (128, 128, 512)), 0.0, 0.0);
        }
    }

    #[test]
    fn mixed_input_cta_pair() {
        for mode in ["scale", "convert"] {
            check(mixed_case(mode, "m", true, "256x64x64", "2x1", 128, (256, 64, 256)), 0.0, 0.0);
        }
        check(mixed_case("scale", "m", true, "256x128x64", "2x1", 256, (256, 128, 512)), 0.0, 0.0);
    }

    /// The case of an EFC GEMM: `tensors` are `(name, type, is input)`; the scalars are
    /// parameters. A and B are Float16 small integers, the inputs small integers of their type.
    fn efc_case(
        example: &str,
        extra: &[(&str, &str)],
        scalars: &[(&str, f64)],
        tensors: &[(&str, Ty, bool)],
        (m, n, k): (usize, usize, usize),
        cfg: &str,
        cd_major: &str,
    ) -> Case {
        let (tile, two, cluster) = match cfg {
            "1cta" => ("128x128", "false", "1x1"),
            "2cta" => ("256x128", "true", "2x1"),
            _ => ("256x128", "true", "2x2"),
        };
        let mut list: Vec<(&str, String)> = params(extra);
        for (k_, v) in [
            ("m", m.to_string()),
            ("n", n.to_string()),
            ("k", k.to_string()),
            ("tile", tile.to_string()),
            ("two_cta", two.to_string()),
            ("cluster", cluster.to_string()),
            ("cd_major", cd_major.to_string()),
            ("clusters", "2".to_string()),
        ] {
            list.push((k_, v));
        }
        for (name, v) in scalars {
            list.push((name, format!("{v:?}")));
        }
        let mut b = Builder::new(example, &list).input("a", Ty::F16, &ints(m * k, 11, -2, 3)).input(
            "b",
            Ty::F16,
            &ints(n * k, 12, -2, 3),
        );
        for (i, (name, ty, is_input)) in tensors.iter().enumerate() {
            b = if *is_input {
                b.input(name, *ty, &ints(m * n, 20 + i as u64, -3, 4))
            } else {
                b.output(name, *ty, m * n)
            };
        }
        b.0
    }

    #[test]
    fn custom_epilogue() {
        let t = |c, d, x, y| [("C", c, true), ("D", d, false), ("X", x, true), ("Y", y, false)];
        let scalars = [("alpha", 2.0), ("beta", 1.0), ("x_factor", 3.0)];
        let ty = |t: Ty| match t {
            Ty::F32 => "f32",
            Ty::F16 => "f16",
            _ => "bf16",
        };
        for (cfg, major, mnk, types) in [
            ("1cta", "n", (200, 136, 64), [Ty::F32; 4]),
            ("1cta", "n", (128, 128, 64), [Ty::F16; 4]),
            ("1cta", "m", (136, 128, 64), [Ty::F16; 4]),
            ("2cta", "n", (264, 136, 64), [Ty::BF16, Ty::F32, Ty::F16, Ty::BF16]),
            ("2cta_mc", "n", (264, 264, 64), [Ty::F32; 4]),
        ] {
            let tensors = t(types[0], types[1], types[2], types[3]);
            let extra =
                [("c_ty", ty(types[0])), ("d_ty", ty(types[1])), ("x_ty", ty(types[2])), ("y_ty", ty(types[3]))];
            let case = efc_case("custom_epilogue_dense_gemm", &extra, &scalars, &tensors, mnk, cfg, major);
            check(case, 0.5, 0.0);
        }
    }

    #[test]
    fn activation_epilogue() {
        let tensors = [("C", Ty::F16, true), ("Aux", Ty::F16, false), ("D", Ty::F16, false)];
        let scalars = [
            ("alpha", 0.0625),
            ("beta", 0.5),
            ("bias", 0.25),
            ("scale_a", 1.0),
            ("scale_b", 1.0),
            ("scale_c", 1.0),
            ("leaky_relu_alpha", 0.25),
        ];
        for act in ["identity", "relu", "leaky_relu", "tanh", "sigmoid", "silu", "hardswish", "gelu"] {
            let extra = [("activation", act), ("c_ty", "f16"), ("aux_ty", "f16"), ("d_ty", "f16")];
            let case = efc_case(
                "activation_custom_epilogue_dense_gemm",
                &extra,
                &scalars,
                &tensors,
                (128, 136, 64),
                "1cta",
                "n",
            );
            // Float32 formulas, the host's exact: one Float16 unit in the last place, and for
            // GELU's tanh approximation 1e-3 more.
            check(case, 2.0, if act == "gelu" { 1e-3 } else { 1e-6 });
        }
        let extra = [("activation", "relu"), ("c_ty", "bf16"), ("aux_ty", "f32"), ("d_ty", "f16")];
        let tensors = [("C", Ty::BF16, true), ("Aux", Ty::F32, false), ("D", Ty::F16, false)];
        let case =
            efc_case("activation_custom_epilogue_dense_gemm", &extra, &scalars, &tensors, (200, 136, 64), "2cta", "n");
        check(case, 0.5, 0.0);
        let tensors = [("C", Ty::F16, true), ("Aux", Ty::F16, false), ("D", Ty::F16, false)];
        let extra = [("activation", "leaky_relu"), ("c_ty", "f16"), ("aux_ty", "f16"), ("d_ty", "f16")];
        let case =
            efc_case("activation_custom_epilogue_dense_gemm", &extra, &scalars, &tensors, (136, 128, 64), "1cta", "m");
        check(case, 0.5, 0.0);
    }

    #[test]
    fn synthetic_epilogue() {
        for (reads, writes, ty, cfg, major, mnk) in [
            (0, 1, Ty::F32, "1cta", "n", (200, 136, 64)),
            (2, 3, Ty::F32, "1cta", "n", (200, 136, 64)),
            (1, 1, Ty::F32, "2cta", "n", (264, 136, 64)),
            (2, 1, Ty::F32, "2cta_mc", "n", (264, 264, 64)),
            (1, 2, Ty::F16, "1cta", "m", (136, 128, 64)),
            (2, 2, Ty::BF16, "1cta", "n", (128, 128, 64)),
        ] {
            let name = |p: &str, i: usize| format!("{p}_t{i}");
            let names: Vec<(String, bool)> = (0..reads)
                .map(|i| (name("read", i), true))
                .chain((0..writes).map(|i| (name("written", i), false)))
                .collect();
            let tensors: Vec<(&str, Ty, bool)> = names.iter().map(|(n, r)| (n.as_str(), ty, *r)).collect();
            let t = match ty {
                Ty::F32 => "f32",
                Ty::F16 => "f16",
                _ => "bf16",
            };
            let extra = [("reads", reads.to_string()), ("writes", writes.to_string()), ("t_ty", t.to_string())];
            let extra: Vec<(&str, &str)> = extra.iter().map(|(k, v)| (*k, v.as_str())).collect();
            let case = efc_case(
                "synthetic_custom_epilogue_dense_gemm",
                &extra,
                &[("alpha", 0.5), ("beta", 1.0)],
                &tensors,
                mnk,
                cfg,
                major,
            );
            check(case, 0.5, 0.0);
        }
    }
}
