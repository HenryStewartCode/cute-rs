// SPDX-License-Identifier: Apache-2.0

//! `flashinfer::prefill_sm100` (the Blackwell ragged prefill) on the inputs of
//! `reference/cases_prefill_sm100.py`.
//!
//! The kernel runs only on a B200 (sm_100a). Without one, `fi-check --simulate <cases> prefill_sm100`
//! runs the small cases in cute-rs's simulator instead (see `main.rs`).

use flashinfer::prefill_sm100::{Config, Problem, execute};

use crate::case::{Case, Gpu, Res};

/// The problem of a case: FlashInfer's own inputs, held as the Float32 values of their type.
fn problem(case: &Case) -> Res<Problem> {
    let (hq, hkv, causal) = (case.int("hq"), case.int("hkv"), case.flag("causal"));
    if case.int("head_dim") != 128 {
        return Err("the Blackwell prefill has head dimension 128 only".into());
    }
    let bf16 = match case.str("dtype") {
        "f16" => false,
        "bf16" => true,
        other => return Err(format!("dtype {other}").into()),
    };
    let (qo_lens, kv_lens) = (case.ints("qo_lens"), case.ints("kv_lens"));
    let mut p = Problem::new(&qo_lens, &kv_lens, hq, hkv, causal, bf16, 0);
    (p.q, p.k, p.v) = (case.tensor("q").f32s(), case.tensor("k").f32s(), case.tensor("v").f32s());
    // The segment offsets are FlashInfer's own.
    (p.qo_indptr, p.kv_indptr) = (case.tensor("qo_indptr").i32s(), case.tensor("kv_indptr").i32s());
    if (p.q.len(), p.k.len()) != (p.total_q() * hq * 128, p.total_kv() * hkv * 128) {
        return Err("the saved tensors do not fit qo_lens and kv_lens".into());
    }
    Ok(p)
}

/// The simulated work of a case (query-key pairs over all heads), to pick the cases small enough for the
/// simulator.
pub fn work(case: &Case) -> usize {
    let pairs: usize = case.ints("qo_lens").iter().zip(case.ints("kv_lens")).map(|(q, k)| q * k).sum();
    pairs * case.int("hq")
}

/// On the simulator, over `num_ctas` persistent CTAs.
pub fn run_simulated(case: &Case, num_ctas: usize) -> Res<()> {
    let p = problem(case)?;
    let (o, lse) = execute(&p, num_ctas);
    case.write_f32("o", &o)?;
    case.write_f32("lse", &lse)?;
    case.write_f32("lse_f64", &lse)
}

/// On the device: a B200.
pub fn run(gpu: &'static Gpu, case: &Case) -> Res<()> {
    use cute_rs::cuda::DeviceArg;
    use cute_rs::prelude::*;
    use flashinfer::prefill_sm100::gpu::Kernels;
    use std::cell::RefCell;

    let (major, minor) = gpu.ctx.compute_capability();
    if major != 10 {
        return Err(format!("the Blackwell prefill needs an sm_100a GPU; this is sm_{major}{minor}").into());
    }
    let p = problem(case)?;
    // One compiled kernel per configuration, kept for the cases after.
    thread_local! {
        static KERNELS: RefCell<Vec<(Config, &'static Kernels<'static>)>> = const { RefCell::new(Vec::new()) };
    }
    let config = p.config();
    let cached = KERNELS.with(|k| k.borrow().iter().find(|(c, _)| *c == config).map(|(_, k)| *k));
    let ks: &'static Kernels<'static> = match cached {
        Some(k) => k,
        None => {
            let k: &'static Kernels<'static> = Box::leak(Box::new(Kernels::new(&gpu.ctx, &gpu.tc, config)?));
            KERNELS.with(|c| c.borrow_mut().push((config, k)));
            k
        }
    };
    let plan = p.plan(ks.num_ctas);
    let host = p.args(&plan);
    let mut bufs = Vec::new();
    for a in &host {
        if !matches!(a, KernelArg::ScalarI32(_) | KernelArg::ScalarF32(_)) {
            bufs.push(gpu.ctx.upload(a)?);
        }
    }
    let mut next = bufs.iter();
    let args: Vec<DeviceArg> = host
        .iter()
        .map(|a| match a {
            KernelArg::ScalarI32(_) | KernelArg::ScalarF32(_) => DeviceArg::Scalar(a.clone()),
            _ => DeviceArg::Buffer(next.next().unwrap()),
        })
        .collect();
    let stream = gpu.ctx.stream()?;
    let (k, f) = (&ks.kernel.0, &ks.kernel.1);
    gpu.ctx.launch_builder(k, f, p.launch(&plan)).stream(&stream).args(&args).submit()?;
    stream.synchronize()?;
    // The buffers are the scalar-free arguments, in order: q, k, v, o, lse, ...
    let o: Vec<u8> = bufs[3].to_vec::<u16>()?.into_iter().flat_map(u16::to_le_bytes).collect();
    case.write("o", &o)?;
    let lse = bufs[4].to_vec::<f32>()?;
    case.write_f32("lse", &lse)?;
    case.write_f32("lse_f64", &lse)
}
