// SPDX-License-Identifier: MIT OR Apache-2.0

//! The cute-rs side of the output comparison: each example port run on the GPU on the inputs
//! that `reference/gen_outputs.py` gave NVIDIA's kernel, and its outputs compared with NVIDIA's.
//!
//! ```text
//! cutedsl-check outputs DIR [--no-sim] [--no-fp-contract] [NAME...]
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

// The examples are included as modules: their `main`s and most of their helpers are unused here.
#![allow(dead_code, unexpected_cfgs, clippy::duplicate_mod, clippy::too_many_arguments, clippy::type_complexity)]

use std::collections::BTreeMap;
use std::panic::{self, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use cute::cuda::CudaContext;
use cute::prelude::*;

#[path = "../../examples/ampere_sgemm.rs"]
mod ampere_sgemm;
#[path = "../../examples/block_reduce.rs"]
mod block_reduce;
#[path = "../../examples/call_bypass_dlpack.rs"]
mod call_bypass_dlpack;
#[path = "../../examples/cta_norm.rs"]
mod cta_norm;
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
#[path = "../../examples/red.rs"]
mod red;
#[path = "../../examples/redux_sync.rs"]
mod redux_sync;
#[path = "../../examples/rmsnorm_cluster.rs"]
mod rmsnorm_cluster;
#[path = "../../examples/runtime_gemm.rs"]
mod runtime_gemm;
#[path = "../../examples/tensorop_gemm.rs"]
mod tensorop_gemm;
#[path = "../../examples/ts_copy_grid_stride.rs"]
mod ts_copy_grid_stride;

/// The element types of `case.txt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    F32,
    F16,
    BF16,
    I32,
    I16,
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
            Ty::U8 => DType::U8,
            Ty::E4M3 => DType::F8E4M3FN,
            Ty::E5M2 => DType::F8E5M2,
        }
    }

    fn bytes(self) -> usize {
        match self {
            Ty::F32 | Ty::I32 => 4,
            Ty::F16 | Ty::BF16 | Ty::I16 => 2,
            Ty::U8 | Ty::E4M3 | Ty::E5M2 => 1,
        }
    }

    fn is_float(self) -> bool {
        !matches!(self, Ty::I32 | Ty::I16 | Ty::U8)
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
            Ty::I32 | Ty::I16 | Ty::U8 => return 1.0,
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
    ctx: CudaContext,
    toolchain: Toolchain,
    /// Let LLVM contract multiplies and adds into FMAs (the default; `--no-fp-contract` turns it off).
    contract: bool,
}

impl Device {
    /// The options `kernel` is compiled with: as `ptx.rs` does, an LLVM older than the kernel
    /// needs gets the MMAs as inline PTX.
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
    kernel
        .run_cuda_with(&dev.ctx, &dev.toolchain, &dev.options(kernel), cfg, &mut gpu)
        .map_err(|e| format!("{}: {e}", kernel.name()))?;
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
    kernel.run_cuda_with(&dev.ctx, &dev.toolchain, &options, cfg, &mut host).map_err(|e| e.to_string())?;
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
    kernel.run_cuda_with(&dev.ctx, &dev.toolchain, &options, cfg.launch(m, n), &mut gpu).map_err(|e| e.to_string())?;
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
    kernel.run_cuda_with(&dev.ctx, &dev.toolchain, &options, cfg, &mut gpu).map_err(|e| e.to_string())?;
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
    let cfg = RMSNormConfig::new(ty.dtype(), n, true, 89);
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
    kernel
        .run_cuda_with(&dev.ctx, &dev.toolchain, &dev.options(kernel.kernel()), cfg, &mut gpu)
        .map_err(|e| e.to_string())?;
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
    kernel
        .run_cuda_with(&dev.ctx, &dev.toolchain, &dev.options(kernel.kernel()), cfg, &mut gpu)
        .map_err(|e| e.to_string())?;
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
    for run in runs {
        let mut verdict = "identical";
        let mut details = vec![];
        let mut notes = vec![];
        for (i, out) in case.outputs.iter().enumerate() {
            let port = &run.gpu[i];
            let suffix = if run.port == case.example { String::new() } else { format!(".{}", run.port) };
            let _ = std::fs::write(case.dir.join(format!("{}{suffix}.rs.bin", out.name)), port);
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
    let ctx = CudaContext::new(0).map_err(|e| e.to_string())?;
    let toolchain = Toolchain::discover().ok_or("no mlir-opt found (set CUTE_MLIR_OPT)")?;
    println!("{} (compute capability {}.{})\n", ctx.name(), ctx.compute_capability().0, ctx.compute_capability().1);
    let dev = Device { ctx, toolchain, contract };
    let mut rows = vec![];
    for c in &cases {
        let sim_this = sim && smallest.get(&group(c)).is_some_and(|(_, n)| *n == c.name);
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
