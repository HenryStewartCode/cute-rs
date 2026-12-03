//! Multicast memory on two NVLink-connected GPUs, each result against the simulator and a
//! plain reference: a [`MulticastGroup`] over devices 0 and 1, `multimem.ld_reduce` of every
//! element type sm_90 has (Float16 and BFloat16 pairs, Float32) at every width (128, 64 and
//! 32 bits) with `multimem.st` of the sums, NaN and infinity sums, `multimem.red` of every order and scope from one
//! GPU and from both at once, the all-reduce example on both GPUs, and the misuse the binding
//! reports. Skipped (with a note) without two GPUs with multicast support or an `mlir-opt`:
//!
//! ```text
//! cargo test --release --features cuda --test gpu_multicast
//! ```

#![allow(dead_code)]

#[path = "../examples/all_reduce_two_shot_multimem.rs"]
mod all_reduce;

use cute_rs::cuda::{CudaContext, CudaFunction, DeviceArg, DevicePtr, MulticastGroup};
use cute_rs::ir::{DType, MultimemType};
use cute_rs::prelude::*;
use cute_rs::utils::distributed::*;

/// 32-bit words in each test buffer: 64 threads of up to 4 registers.
const WORDS: usize = 256;
const THREADS: u32 = 64;

fn devices() -> Option<(CudaContext, CudaContext, Toolchain)> {
    let count = CudaContext::device_count().map_err(|e| eprintln!("skipping: {e}")).ok()?;
    if count < 2 {
        eprintln!("skipping: multicast memory needs two GPUs, and there are {count}");
        return None;
    }
    let a = CudaContext::new(0).map_err(|e| eprintln!("skipping: {e}")).ok()?;
    let b = CudaContext::new(1).map_err(|e| eprintln!("skipping: {e}")).ok()?;
    for c in [&a, &b] {
        if !c.multicast_supported().unwrap_or(false) {
            eprintln!(
                "skipping: {} (device {}) has no multicast support (NVLink-connected sm_90 or newer GPUs)",
                c.name(),
                c.ordinal()
            );
            return None;
        }
    }
    let toolchain = Toolchain::discover();
    if toolchain.is_none() {
        eprintln!("skipping: no mlir-opt found (set CUTE_MLIR_OPT)");
    }
    Some((a, b, toolchain?))
}

fn load<'c>(ctx: &'c CudaContext, tc: &Toolchain, k: &Kernel) -> CudaFunction<'c> {
    let arch = ctx.best_target(tc).expect("a target");
    let compiled = k.compile_with(tc, &CompileOptions::new().gpu_arch(arch)).unwrap_or_else(|e| panic!("{e}"));
    ctx.load(&compiled).unwrap_or_else(|e| panic!("{e}"))
}

fn ptr(dtype: DType, address: u64, bytes: usize) -> DevicePtr {
    // SAFETY: the tests pass mappings of a live group, `bytes` long.
    unsafe { DevicePtr::from_raw(dtype, address, Some(16), Some(bytes)) }.unwrap()
}

/// Fill rank `r`'s unicast buffer of `g` with `words`.
fn write(ctx: &CudaContext, g: &MulticastGroup<'_>, r: usize, words: &[u32]) {
    // SAFETY: rank `r`'s own unicast mapping, idle.
    unsafe { ctx.write_raw(&ptr(DType::U32, g.unicast_ptr(r), g.size()), 0, words) }.unwrap();
}

fn read(ctx: &CudaContext, g: &MulticastGroup<'_>, r: usize, n: usize) -> Vec<u32> {
    // SAFETY: as in `write`, after the kernels finished.
    unsafe { ctx.read_raw::<u32>(&ptr(DType::U32, g.unicast_ptr(r), g.size()), 0, n) }.unwrap()
}

/// Each thread `t` load-reduces `regs` registers of type `ty` at word `regs * t` of `src`
/// and stores them with `multimem.st` at the same place of `dst`.
fn ld_reduce_st(ty: MultimemType, regs: usize) -> Kernel {
    Kernel::builder(format!("mm_{}_{regs}", ty.ptx())).block_dim([THREADS, 1, 1]).build(move || {
        let src = param_tensor_multicast::<u32>("src", Layout::col_major(WORDS));
        let dst = param_tensor_multicast::<u32>("dst", Layout::col_major(WORDS));
        let at = thread_idx().x * regs as i32;
        let r = match regs {
            4 => multimem_ld_reduce_128bit(&src.ptr().offset(at), ty).to_vec(),
            2 => multimem_ld_reduce_64bit(&src.ptr().offset(at), ty).to_vec(),
            _ => vec![multimem_ld_reduce_32bit(&src.ptr().offset(at), ty)],
        };
        multimem_st(&dst.ptr().offset(at), &r);
    })
}

/// A small xorshift generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

/// Random finite values of `ty` (subnormals, zeros of both signs and the largest finite
/// values included, so that some sums overflow), as 32-bit words.
fn inputs(ty: MultimemType, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    // The exponent field, its lowest bit, and the width.
    let (exp_mask, exp_one, bits) = match ty {
        MultimemType::F32 => (0x7f80_0000u32, 0x0080_0000u32, 32),
        MultimemType::F16x2 => (0x7c00, 0x400, 16),
        _ => (0x7f80, 0x80, 16),
    };
    let lane = |rng: &mut Rng, k: usize| -> u32 {
        let x = rng.next() & if bits == 32 { u32::MAX } else { 0xffff };
        let sign = x & (1 << (bits - 1));
        match k % 8 {
            // Subnormal (exponent 0).
            0 => x & !exp_mask,
            // Zero of either sign.
            1 => sign,
            // The largest finite magnitude.
            2 => sign | (exp_mask - exp_one) | (!exp_mask & ((1 << (bits - 1)) - 1)),
            // Not Inf or NaN.
            _ if x & exp_mask == exp_mask => x & !exp_one,
            _ => x,
        }
    };
    (0..WORDS)
        .map(|i| {
            if bits == 32 {
                lane(&mut rng, i)
            } else {
                {
                    let k = rng.next() as usize;
                    lane(&mut rng, k) | lane(&mut rng, k + 1) << 16
                }
            }
        })
        .collect()
}

/// A plain reference of one word: each element of `a` and `b` decoded, added in Float64
/// (exact) and rounded once to the element type.
fn reference(ty: MultimemType, a: u32, b: u32) -> u32 {
    match ty {
        MultimemType::F32 => (f32::from_bits(a) + f32::from_bits(b)).to_bits(),
        MultimemType::F16x2 => {
            let h = |w: u32, s: u32| F16((w >> s) as u16).to_f32() as f64;
            let r = |s: u32| F16::from_f32((h(a, s) + h(b, s)) as f32).0 as u32;
            r(0) | r(16) << 16
        }
        _ => {
            let h = |w: u32, s: u32| BF16((w >> s) as u16).to_f32() as f64;
            let r = |s: u32| BF16::from_f32((h(a, s) + h(b, s)) as f32).0 as u32;
            r(0) | r(16) << 16
        }
    }
}

#[test]
fn ld_reduce_and_st_of_every_type_and_width() {
    let Some((c0, c1, tc)) = devices() else { return };
    let ctxs = [&c0, &c1];
    let src = MulticastGroup::new(&ctxs, 4 * WORDS).unwrap_or_else(|e| panic!("{e}"));
    let dst = MulticastGroup::new(&ctxs, 4 * WORDS).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(src.devices(), 2);
    assert!(src.size() >= 4 * WORDS);
    let mut forms = 0;
    for ty in [MultimemType::F32, MultimemType::F16x2, MultimemType::Bf16x2] {
        for regs in [4usize, 2, 1] {
            let k = ld_reduce_st(ty, regs);
            // Alternate the rank that runs the kernel.
            let rank = forms % 2;
            forms += 1;
            let what = format!("{} x{regs} from rank {rank}", ty.ptx());
            let ins: Vec<Vec<u32>> = (0..2).map(|r| inputs(ty, 0x9e37_79b9 + 77 * forms as u64 + r as u64)).collect();
            for (r, ctx) in ctxs.iter().enumerate() {
                write(ctx, &src, r, &ins[r]);
                write(ctx, &dst, r, &[0xdead_beef; WORDS]);
            }
            let f = load(ctxs[rank], &tc, &k);
            let args = [
                DeviceArg::Ptr(ptr(DType::U32, src.multicast_ptr(rank), src.size())),
                DeviceArg::Ptr(ptr(DType::U32, dst.multicast_ptr(rank), dst.size())),
            ];
            let cfg = LaunchConfig::new([1, 1, 1], [THREADS, 1, 1]);
            ctxs[rank].launch_builder(&k, &f, cfg).args(&args).submit().unwrap_or_else(|e| panic!("{what}: {e}"));
            ctxs[rank].synchronize().unwrap_or_else(|e| panic!("{what}: {e}"));
            let gpu: Vec<Vec<u32>> = (0..2).map(|r| read(ctxs[r], &dst, r, WORDS)).collect();
            // The simulator, with the same replicas.
            let reps = |v: &[Vec<u32>]| v.iter().map(|w| KernelArg::buffer(w.as_slice())).collect::<Vec<_>>();
            let outs = vec![vec![0xdead_beefu32; WORDS]; 2];
            let mut args = vec![KernelArg::buffer(&ins[rank]), KernelArg::buffer(&outs[rank])];
            let mut groups =
                vec![MulticastReplicas::new("src", reps(&ins), rank), MulticastReplicas::new("dst", reps(&outs), rank)];
            k.simulate_multicast(cfg, &mut args, &mut groups, &SimOptions::default())
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let n = THREADS as usize * regs;
            for (r, gpu) in gpu.iter().enumerate() {
                let sim: Vec<u32> = groups[1].replicas[r].to_vec();
                for i in 0..WORDS {
                    let want = if i < n { reference(ty, ins[0][i], ins[1][i]) } else { 0xdead_beef };
                    assert_eq!(
                        gpu[i], sim[i],
                        "{what}: replica {r}, word {i} ({:#010x} + {:#010x}): GPU {:#010x}, simulator {:#010x}",
                        ins[0][i], ins[1][i], gpu[i], sim[i]
                    );
                    assert_eq!(gpu[i], want, "{what}: replica {r}, word {i}: GPU against the reference");
                }
            }
        }
    }
    assert_eq!(forms, 9);
}

/// NaN and infinity pairs `(a, b)` of one element type (bits of the element): quiet NaNs of
/// different payloads and signs on one replica and on both, NaN plus infinity, and the
/// infinities.
fn nan_cases(ty: MultimemType) -> Vec<(u32, u32)> {
    let (qnan, inf, sign) = match ty {
        MultimemType::F32 => (0x7fc0_0000u32, 0x7f80_0000u32, 0x8000_0000u32),
        MultimemType::F16x2 => (0x7e00, 0x7c00, 0x8000),
        _ => (0x7fc0, 0x7f80, 0x8000),
    };
    let one = match ty {
        MultimemType::F32 => 1.0f32.to_bits(),
        MultimemType::F16x2 => F16::from_f32(1.0).0 as u32,
        _ => BF16::from_f32(1.0).0 as u32,
    };
    let (p1, p2) = (qnan | 1, sign | qnan | 0x15);
    vec![
        (p1, one),
        (one, p2),
        (qnan, sign | one),
        (p1, p2),
        (p2, p1),
        (qnan, qnan),
        (sign | qnan, sign | qnan),
        (p1, inf),
        (sign | inf, p2),
        (inf, sign | inf),
        (sign | inf, inf),
        (inf, inf),
        (sign | inf, sign | inf),
    ]
}

#[test]
fn ld_reduce_of_nan_and_infinity() {
    let Some((c0, c1, tc)) = devices() else { return };
    let ctxs = [&c0, &c1];
    let src = MulticastGroup::new(&ctxs, 4 * WORDS).unwrap_or_else(|e| panic!("{e}"));
    let dst = MulticastGroup::new(&ctxs, 4 * WORDS).unwrap_or_else(|e| panic!("{e}"));
    for ty in [MultimemType::F32, MultimemType::F16x2, MultimemType::Bf16x2] {
        let cases = nan_cases(ty);
        // One case per element: the words of each replica.
        let lanes = if ty == MultimemType::F32 { 1 } else { 2 };
        let mut ins = vec![vec![0u32; WORDS]; 2];
        for i in 0..WORDS * lanes {
            let (a, b) = cases[i % cases.len()];
            let shift = 16 * (i % lanes) as u32;
            ins[0][i / lanes] |= a << shift;
            ins[1][i / lanes] |= b << shift;
        }
        let k = ld_reduce_st(ty, 4);
        for (r, ctx) in ctxs.iter().enumerate() {
            write(ctx, &src, r, &ins[r]);
        }
        let f = load(&c0, &tc, &k);
        let args = [
            DeviceArg::Ptr(ptr(DType::U32, src.multicast_ptr(0), src.size())),
            DeviceArg::Ptr(ptr(DType::U32, dst.multicast_ptr(0), dst.size())),
        ];
        let cfg = LaunchConfig::new([1, 1, 1], [THREADS, 1, 1]);
        c0.launch_builder(&k, &f, cfg).args(&args).submit().unwrap_or_else(|e| panic!("{e}"));
        c0.synchronize().unwrap_or_else(|e| panic!("{e}"));
        let gpu = read(&c0, &dst, 0, WORDS);
        let reps: Vec<KernelArg> = ins.iter().map(|w| KernelArg::buffer(w.as_slice())).collect();
        let mut sim_args = vec![reps[0].clone(), KernelArg::buffer(&[0u32; WORDS])];
        let outs = vec![KernelArg::buffer(&[0u32; WORDS]); 2];
        let mut groups = vec![MulticastReplicas::new("src", reps, 0), MulticastReplicas::new("dst", outs, 0)];
        k.simulate_multicast(cfg, &mut sim_args, &mut groups, &SimOptions::default()).unwrap();
        let sim: Vec<u32> = groups[1].replicas[0].to_vec();
        let mask = if lanes == 1 { u32::MAX } else { 0xffff };
        for (c, &(a, b)) in cases.iter().enumerate() {
            let (w, shift) = (c / lanes, 16 * (c % lanes) as u32);
            let (g, s) = ((gpu[w] >> shift) & mask, (sim[w] >> shift) & mask);
            eprintln!("{}: {a:#x} + {b:#x}: GPU {g:#x}, simulator {s:#x}", ty.ptx());
        }
        assert_eq!(gpu, sim, "{}: GPU against the simulator, bit for bit", ty.ptx());
    }
}

/// Each thread adds one to word `16 k + t % 16` with order and scope `k` of the four.
fn red_kernel() -> Kernel {
    Kernel::builder("mm_red_forms").block_dim([THREADS, 1, 1]).build(|| {
        let flags = param_tensor_multicast::<i32>("flags", Layout::col_major(64));
        let t = thread_idx().x;
        let slot = t % 16;
        multimem_red_release_sys_add1(&flags.ptr().offset(slot));
        multimem_red_release_gpu_add1(&flags.ptr().offset(slot + 16));
        multimem_red_relaxed_sys_add1(&flags.ptr().offset(slot + 32));
        multimem_red_relaxed_gpu_add1(&flags.ptr().offset(slot + 48));
    })
}

#[test]
fn red_of_every_order_and_scope_from_one_and_both_gpus() {
    let Some((c0, c1, tc)) = devices() else { return };
    let ctxs = [&c0, &c1];
    let g = MulticastGroup::new(&ctxs, 256).unwrap_or_else(|e| panic!("{e}"));
    let k = red_kernel();
    let fs = [load(&c0, &tc, &k), load(&c1, &tc, &k)];
    let cfg = LaunchConfig::new([1, 1, 1], [THREADS, 1, 1]);
    let start = |r: usize| (0..64).map(|i| (100 * r + i) as u32).collect::<Vec<u32>>();
    // From one GPU, against the simulator.
    for rank in 0..2 {
        for (r, ctx) in ctxs.iter().enumerate() {
            write(ctx, &g, r, &start(r));
        }
        let args = [DeviceArg::Ptr(ptr(DType::I32, g.multicast_ptr(rank), g.size()))];
        ctxs[rank].launch_builder(&k, &fs[rank], cfg).args(&args).submit().unwrap_or_else(|e| panic!("{e}"));
        ctxs[rank].synchronize().unwrap_or_else(|e| panic!("{e}"));
        let reps: Vec<KernelArg> =
            (0..2).map(|r| KernelArg::i32(start(r).iter().map(|&v| v as i32).collect())).collect();
        let mut sim_args = vec![reps[rank].clone()];
        let mut groups = vec![MulticastReplicas::new("flags", reps, rank)];
        k.simulate_multicast(cfg, &mut sim_args, &mut groups, &SimOptions::default()).unwrap();
        for (r, ctx) in ctxs.iter().enumerate() {
            let gpu = read(ctx, &g, r, 64);
            let sim: Vec<u32> = groups[0].replicas[r].as_i32().iter().map(|&v| v as u32).collect();
            assert_eq!(gpu, sim, "from rank {rank}: replica {r}");
            assert_eq!(gpu, start(r).iter().map(|v| v + 4).collect::<Vec<_>>(), "from rank {rank}: replica {r}");
        }
    }
    // From both GPUs at once, 100 times: every addition lands in both replicas.
    for (r, ctx) in ctxs.iter().enumerate() {
        write(ctx, &g, r, &start(r));
    }
    let streams = [c0.stream().unwrap(), c1.stream().unwrap()];
    let args: Vec<[DeviceArg; 1]> =
        (0..2).map(|r| [DeviceArg::Ptr(ptr(DType::I32, g.multicast_ptr(r), g.size()))]).collect();
    for _ in 0..100 {
        for (r, ctx) in ctxs.iter().enumerate() {
            ctx.launch_builder(&k, &fs[r], cfg).stream(&streams[r]).args(&args[r]).submit().unwrap();
        }
    }
    for s in &streams {
        s.synchronize().unwrap_or_else(|e| panic!("{e}"));
    }
    for (r, ctx) in ctxs.iter().enumerate() {
        assert_eq!(read(ctx, &g, r, 64), start(r).iter().map(|v| v + 800).collect::<Vec<_>>(), "replica {r}");
    }
}

#[test]
fn all_reduce_example_on_two_gpus() {
    if devices().is_none() {
        return;
    }
    for p in [
        all_reduce::Problem { m: 32, n: 256, rows_per_thread: 2, world_size: 2 },
        all_reduce::Problem { m: 1024, n: 1024, rows_per_thread: 32, world_size: 2 },
    ] {
        // With CUTE_RS_MULTICAST_PTX_DIR set, each rank's sm_90a PTX is written there (to
        // compare with CuTe DSL's).
        if let (Ok(dir), Some(tc)) = (std::env::var("CUTE_RS_MULTICAST_PTX_DIR"), Toolchain::discover()) {
            for rank in 0..2 {
                let ptx = all_reduce::all_reduce_kernel(p, rank).compile_ptx(&tc, Arch::Sm90a).unwrap();
                std::fs::write(format!("{dir}/all_reduce_{}x{}_rank{rank}.sm_90a.ptx", p.m, p.n), ptx).unwrap();
            }
        }
        let (outs, flags) = all_reduce::run_on_gpus(p).expect("two GPUs");
        let want = all_reduce::expected_all_reduce(p);
        for r in 0..2 {
            assert_eq!(outs[r], want, "{p:?}: rank {r}");
            assert!(flags[r].iter().all(|&f| f == 0), "{p:?}: rank {r}'s flags {:?}", flags[r]);
        }
        // The simulator, one rank's grid at a time, agrees on that rank's tiles (the small
        // problem only: the large one takes the simulator minutes).
        if p.m * p.n > 1 << 16 {
            continue;
        }
        for rank in 0..2 {
            let (sim, _) = all_reduce::simulate_rank(p, rank);
            let mine = all_reduce::expected_output(p, rank);
            for i in 0..p.m * p.n {
                if mine[i] != 0.0 {
                    assert_eq!(sim[0][i], outs[0][i], "{p:?}: rank {rank}'s tiles, element {i}");
                }
            }
        }
    }
}

#[test]
fn misuse_is_reported() {
    let Some((c0, c1, tc)) = devices() else { return };
    // No device, no bytes, one device.
    assert!(MulticastGroup::new(&[], 1024).is_err());
    let e = MulticastGroup::new(&[&c0, &c1], 0).err().expect("zero bytes");
    assert!(e.to_string().contains("one byte"), "{e}");
    let e = MulticastGroup::new(&[&c0], 1024).err().expect("one device");
    assert!(e.to_string().contains("needs at least two devices"), "{e}");
    // The same device twice.
    // The same device twice (the driver's cuMulticastAddDevice gives CUDA_ERROR_UNKNOWN on
    // an H100 pair with driver 595, so the binding refuses it first).
    let e = MulticastGroup::new(&[&c0, &c0], 1024).err().expect("a device twice");
    assert!(e.to_string().contains("twice"), "{e}");
    // Sizes are rounded up to the granularity, and the mappings are aligned to it.
    let g = MulticastGroup::new(&[&c0, &c1], 1).unwrap();
    assert!(g.size() >= 1 && g.size().is_power_of_two(), "{}", g.size());
    for r in 0..2 {
        assert_eq!(g.unicast_ptr(r) % g.size() as u64, 0);
        assert_eq!(g.multicast_ptr(r) % g.size() as u64, 0);
        assert_ne!(g.unicast_ptr(r), g.multicast_ptr(r));
    }
    eprintln!("granularity: {} bytes", g.size());
    // A launch whose multicast range is shorter than the parameter is refused before it runs.
    let k = ld_reduce_st(MultimemType::F32, 4);
    let f = load(&c0, &tc, &k);
    let short = [
        DeviceArg::Ptr(ptr(DType::U32, g.multicast_ptr(0), 64)),
        DeviceArg::Ptr(ptr(DType::U32, g.multicast_ptr(0), g.size())),
    ];
    let e = c0
        .launch_builder(&k, &f, LaunchConfig::new([1, 1, 1], [THREADS, 1, 1]))
        .args(&short)
        .submit()
        .expect_err("a range shorter than the parameter");
    assert!(e.to_string().contains("the pointer reaches 64"), "{e}");
    // Host buffers for multicast parameters: plain device memory, which multimem cannot use.
    let mut host = vec![KernelArg::buffer(&[0u32; WORDS]), KernelArg::buffer(&[0u32; WORDS])];
    let e = c0.launch(&k, &f, LaunchConfig::new([1, 1, 1], [THREADS, 1, 1]), &mut host).expect_err("host buffers");
    assert!(e.to_string().contains("multicast"), "{e}");
    // The context still works.
    c0.synchronize().unwrap();
}
