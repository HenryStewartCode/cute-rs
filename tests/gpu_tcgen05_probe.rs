// SPDX-License-Identifier: MIT OR Apache-2.0

//! Probes that only a Blackwell GPU (sm_100a) can answer, run by hand on one:
//!
//! * `sf_placement`: where a block-scaled `tcgen05.mma` reads each scale factor from in
//!   tensor memory. Every scale-factor byte of both CTAs, all 128 lanes and 8 columns is
//!   written separately (with `tcgen05.st`, not the broadcast copy), and over 13 runs bit `b`
//!   of each byte's slot number doubles that factor. A is `0.5, 1, 2, 4` in the four
//!   factor blocks of K and B is 1, so each output names, for each of its four factors, the
//!   slot it was read from.
//! * `d_lane_offset`: an M = 64 one-CTA MMA whose D address has lane 16, to see which lanes
//!   the device writes.
//! * `ws_block_scale_form` (written 2026-11-30, not yet run on a device): whether the driver's
//!   JIT and `ptxas` take a `.ws` (weight-stationary) block-scaled `tcgen05.mma` at all; no
//!   such form is known, so the scale factors of the `.ws` layouts have nothing to probe
//!   unless one of them does ([`cute_rs_has_no_ws_block_scaled_mma`] says why).
//!
//! ```text
//! CUTE_RS_PROBE_OUT=dir cargo test --release --features cuda --test gpu_tcgen05_probe -- --ignored --nocapture
//! ```
//!
//! On 2026-11-30 a B200 read each factor from the 32-lane sub-partition of the lane D's
//! element lands in, row `i` (SFA: of A in the CTA; SFB: of B, counted in its half of N for
//! a pair's M = 128) at lane `i % 32` and column `i / 32` of it, and wrote an M = 64 D at lane
//! 16 to lanes `32 q + 16` onwards. The tests without `--ignored` run the same kernels on the
//! simulator and check that it does the same.

#[cfg(feature = "cuda")]
#[path = "support/gpu_device.rs"]
mod gpu_device;

use cute_rs::prelude::*;
use cute_rs::tcgen05::{
    self, BlackwellMmaF16BF16Op, Field, Ld32x32bOp, MmaMXF4NVF4Op, MmaNumberOfBlocksInvolved,
    MmaSharedMemoryLayoutPattern, Repetition, St32x32bOp, TMEM_or_SMEM,
};

const LANE: usize = 1 << 16;
/// Scale-factor columns written per region.
const SFC: usize = 8;

fn rep(n: usize) -> Repetition {
    match n {
        4 => Repetition::X4,
        8 => Repetition::X8,
        16 => Repetition::X16,
        32 => Repetition::X32,
        64 => Repetition::X64,
        _ => Repetition::X128,
    }
}

/// Each warp's 32 lanes of `cols` columns at `tmem`.
fn quadrant(tmem: &Ptr<u32>, cols: usize) -> Tensor<u32> {
    let w = make_warp_uniform(warp_idx()) % 4;
    make_tensor(tmem.clone() + w * (32 * LANE) as i32, Layout::from_modes([Layout::new((cols, 32), (1, LANE))]))
}

fn sync(pair: bool) {
    if pair {
        cluster_arrive();
        cluster_wait();
    } else {
        sync_threads();
    }
}

fn fill(g: &Tensor<u8>, s: &Tensor<u8>, row0: Int32, mn: usize, kb: usize) {
    let t = thread_idx().x;
    for_range(0, (mn * kb / 128) as i32, 1, |j| {
        let idx = j * 128 + t;
        let (r, c) = (idx % mn as i32, idx / mn as i32);
        s.store((r, c), g.load((row0 + r, c)));
    });
}

fn operand_layout<T: Numeric>(kind: MmaSharedMemoryLayoutPattern, mn: usize, k: usize) -> ComposedLayout {
    tile_to_shape_swizzled(&tcgen05::make_smem_layout_atom::<T>(kind), (mn, k))
}

/// One NVF4 MMA (K = 64, four UE4M3 factors per row) of `(m, n)`, the factors written word by
/// word from `sfa`/`sfb` (`[cta][lane][column]`, `SFC` columns each).
fn sf_kernel(m: usize, n: usize, pair: bool) -> Kernel {
    sf_kernel_at(m, n, pair, (0, 0))
}

/// [`sf_kernel`] with the MMA's SFA and SFB addresses `off` columns past the written regions'
/// first columns (for `sf_column_offsets`).
fn sf_kernel_at(m: usize, n: usize, pair: bool, off: (usize, usize)) -> Kernel {
    let v = if pair { 2 } else { 1 };
    let (ma, nb, k, kb) = (m / v, n / v, 64usize, 32usize);
    let group = if pair { MmaNumberOfBlocksInvolved::TWO } else { MmaNumberOfBlocksInvolved::ONE };
    let op = MmaMXF4NVF4Op::new(DType::F8E4M3FN, (m, n), group, TMEM_or_SMEM::SMEM);
    let name = if off == (0, 0) {
        format!("sf_probe_{m}x{n}_{v}")
    } else {
        format!("sf_probe_{m}x{n}_{v}_{}_{}", off.0, off.1)
    };
    Kernel::builder(name).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let ga = global_parameter_tensor::<u8>("a", Layout::new((m, kb), (kb, 1)));
        let gb = global_parameter_tensor::<u8>("b", Layout::new((n, kb), (kb, 1)));
        let gsfa = global_parameter_tensor::<u32>("sfa", Layout::col_major(v * 128 * SFC));
        let gsfb = global_parameter_tensor::<u32>("sfb", Layout::col_major(v * 128 * SFC));
        let gc = global_parameter_tensor::<f32>("c", Layout::new((m, n), (n, 1)));
        let mut mma = make_tiled_mma(op, Layout::col_major((1, 1, 1)));
        let sa = make_smem_tensor_aligned::<F4E2M1FN>(
            operand_layout::<F4E2M1FN>(MmaSharedMemoryLayoutPattern::K_NO_SW_INTERLEAVED, ma, k),
            1024,
        );
        let sb = make_smem_tensor_aligned::<F4E2M1FN>(
            operand_layout::<F4E2M1FN>(MmaSharedMemoryLayoutPattern::K_NO_SW_INTERLEAVED, nb, k),
            1024,
        );
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        let warp = make_warp_uniform(warp_idx());
        let rank = if pair { block_idx_in_cluster() } else { Int32::from(0) };
        let acc_cols = if pair && m == 128 { n / 2 } else { n };
        let (sfa_col, sfb_col) = (acc_cols, acc_cols + SFC);
        let cols = (acc_cols + 2 * SFC).next_power_of_two().max(32) as i32;
        if_(warp.eq(0), || alloc_tmem(cols, &slot, pair.then_some(true), Arch::Sm100a));
        fill(&ga, &sa.recast::<u8>(), rank * ma as i32, ma, kb);
        fill(&gb, &sb.recast::<u8>(), rank * nb as i32, nb, kb);
        fence_view_async_shared();
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync(pair);
        let tmem = retrieve_tmem_ptr::<f32>(16, &slot);
        let tmem32 = retrieve_tmem_ptr::<u32>(16, &slot);
        let tmem_sf = retrieve_tmem_ptr::<F8E4M3FN>(16, &slot);
        // Every warp writes its 32 lanes of both factor regions.
        let lane = (warp % 4) * 32 + lane_idx();
        for (g, col) in [(&gsfa, sfa_col), (&gsfb, sfb_col)] {
            let frag = make_fragment::<u32>(SFC);
            for e in 0..SFC {
                frag.store(e, g.load((rank * 128 + lane) * SFC as i32 + e as i32));
            }
            copy(
                &make_copy_atom::<u32>(St32x32bOp::new(rep(SFC))),
                &frag,
                &quadrant(&(tmem32.clone() + col as i32), SFC),
            );
        }
        fence_view_async_tmem_store();
        sync(pair);
        let acc =
            make_tensor(tmem.clone(), mma.make_fragment_c::<f32>(&mma.partition_shape_c((m, n))).layout().clone());
        let fa = mma.make_fragment_a(&tiled_divide(&sa, (ma, k)));
        let fb = mma.make_fragment_b(&tiled_divide(&sb, (nb, k)));
        if_(warp.eq(0) & rank.eq(0), || {
            mma.set(Field::ACCUMULATE, false);
            let sfa = make_tensor(tmem_sf.clone() + (4 * (sfa_col + off.0)) as i32, Layout::col_major(1));
            let sfb = make_tensor(tmem_sf.clone() + (4 * (sfb_col + off.1)) as i32, Layout::col_major(1));
            gemm(&mma, &acc, (&fa.slice((.., .., 0)), &sfa), (&fb.slice((.., .., 0)), &sfb), &acc);
            let mask = pair.then(|| Int16::from(0b11i16));
            if_(elect_one(), || tcgen05::commit(&mbar, mask, group));
        });
        mbarrier_wait(&mbar, 0);
        let l = lane_idx();
        let tmem_lane = (warp % 4) * 32 + l;
        let (row, col0, chunks) = if !pair || m == 256 {
            (rank * 128 + tmem_lane, Int32::from(0), n / 32)
        } else {
            (rank * 64 + tmem_lane % 64, (tmem_lane / 64) * (n / 2) as i32, n / 64)
        };
        let ld = make_copy_atom::<f32>(Ld32x32bOp::new(Repetition::X32));
        for chunk in 0..chunks {
            let layout = Layout::from_modes([Layout::new((32, 32), (1, LANE))]);
            let view = make_tensor(tmem.clone() + (warp % 4) * (32 * LANE) as i32 + (32 * chunk) as i32, layout);
            let frag = make_fragment::<f32>(32);
            copy(&ld, &view, &frag);
            fence_view_async_tmem_load();
            for e in 0..32 {
                gc.store((row, col0 + (32 * chunk + e) as i32), frag.load(e));
            }
        }
        sync(pair);
        if_(warp.eq(0), || {
            relinquish_tmem_alloc_permit(pair.then_some(true));
            dealloc_tmem(&tmem, cols, pair.then_some(true), Arch::Sm100a);
        });
    })
}

fn decode(s: usize) -> (usize, usize, usize, usize) {
    (s / (128 * SFC * 4), s / (SFC * 4) % 128, s / 4 % SFC, s % 4)
}

/// Run the probe for one shape: for SFA and SFB, the slot each output's four factors came from.
fn sf_probe(launch: &dyn Fn(LaunchConfig, &mut [KernelArg]), m: usize, n: usize, pair: bool, out: Option<&str>) {
    let v = if pair { 2 } else { 1 };
    let cfg = if pair {
        LaunchConfig::new([2, 1, 1], [128, 1, 1]).with_cluster([2, 1, 1])
    } else {
        LaunchConfig::new([1, 1, 1], [128, 1, 1])
    };
    // A: 0.5, 1, 2, 4 in K blocks 0 to 3 (E2M1 codes 1, 2, 4, 6), packed two per byte; B: 1.0.
    let codes = [1u8, 2, 4, 6];
    let a: Vec<u8> = (0..m * 32).map(|i| codes[(i % 32) / 8] * 0x11).collect();
    let b = vec![0x22u8; n * 32];
    let words = v * 128 * SFC;
    let (one, two) = (0x38u8, 0x40u8);
    let make = |bit: Option<usize>, all: bool| -> Vec<u32> {
        (0..words)
            .map(|w| {
                (0..4).fold(0u32, |acc, byte| {
                    let s = w * 4 + byte;
                    let set = all || bit.is_some_and(|b| s >> b & 1 == 1);
                    acc | ((if set { two } else { one }) as u32) << (8 * byte)
                })
            })
            .collect()
    };
    let run = |sfa: Vec<u32>, sfb: Vec<u32>| -> Vec<f32> {
        let mut args = vec![
            KernelArg::buffer(&a),
            KernelArg::buffer(&b),
            KernelArg::buffer(&sfa),
            KernelArg::buffer(&sfb),
            KernelArg::buffer(&vec![0f32; m * n]),
        ];
        launch(cfg, &mut args);
        args[4].to_vec::<f32>()
    };
    let base = run(make(None, false), make(None, false));
    let bad = base.iter().filter(|&&x| x != 120.0).count();
    println!("sf_probe {m}x{n} pair={pair}: baseline {bad} of {} outputs differ from 120", m * n);
    assert_eq!(bad, 0);
    let mut wrong = 0;
    let mut file = String::new();
    for (which, is_a) in [("SFA", true), ("SFB", false)] {
        let pick = |bit: Option<usize>, all: bool| {
            if is_a { run(make(bit, all), make(None, false)) } else { run(make(None, false), make(bit, all)) }
        };
        let full = pick(None, true);
        let not_all = full.iter().filter(|&&x| x != 240.0).count();
        println!("  {which}: all doubled: {not_all} outputs differ from 240");
        let mut slots = vec![0usize; m * n * 4];
        let mut odd = 0;
        for bit in 0..13 {
            let got = pick(Some(bit), false);
            for (i, &x) in got.iter().enumerate() {
                let d = (x - 120.0) / 8.0;
                if d.fract() != 0.0 || !(0.0..16.0).contains(&d) {
                    odd += 1;
                    continue;
                }
                for s in 0..4 {
                    if (d as usize) >> s & 1 == 1 {
                        slots[i * 4 + s] |= 1 << bit;
                    }
                }
            }
        }
        println!("  {which}: {odd} outputs not of the form 120 + 8 d");
        assert_eq!((not_all, odd), (0, 0));
        for i in 0..m * n {
            for s in 0..4 {
                let got = decode(slots[i * 4 + s]);
                wrong += usize::from(got != rule(m, n, pair, is_a, i / n, i % n, s));
                let (cta, lane, col, byte) = got;
                file.push_str(&format!("{which} {} {} {s} {cta} {lane} {col} {byte}\n", i / n, i % n));
            }
        }
        for &(r, c) in &[(0, 0), (1, 1), (33, 40), (63, 63), (64, 64), (0, 64), (5, 100), (100, 5), (127, 127)] {
            if r < m && c < n {
                let i = r * n + c;
                let d: Vec<_> = (0..4).map(|s| decode(slots[i * 4 + s])).collect();
                println!("    {which} D({r},{c}) <- (cta, lane, col, byte) {d:?}");
            }
        }
    }
    if let Some(dir) = out {
        std::fs::write(format!("{dir}/sf_{m}x{n}_{v}.txt"), file).unwrap();
    }
    println!("  {wrong} of {} factor reads differ from the rule", 2 * m * n * 4);
    assert_eq!(wrong, 0, "sf_probe {m}x{n} pair={pair}");
}

/// The slot the B200 read factor `s` of D(`row`, `col`) from: in the CTA of the row, the
/// sub-partition of D's lane, the row of A in the CTA (SFA) or the column of B (SFB, modulo
/// N / 2 for a pair's M = 128) at lane `i % 32`, column `i / 32`, byte `s`.
fn rule(m: usize, n: usize, pair: bool, is_a: bool, row: usize, col: usize, s: usize) -> (usize, usize, usize, usize) {
    let mc = if pair { m / 2 } else { m };
    let (cta, r) = (row / mc, row % mc);
    let (lane, c) = if pair && m == 128 { (r + 64 * (col / (n / 2)), col % (n / 2)) } else { (r, col) };
    let i = if is_a { r } else { c };
    (cta, 32 * (lane / 32) + i % 32, i / 32, s)
}

fn simulate(kernel: &Kernel) -> impl Fn(LaunchConfig, &mut [KernelArg]) + '_ {
    move |cfg, args| {
        kernel.simulate(cfg, args).unwrap_or_else(|e| panic!("{}: {e}", kernel.name()));
    }
}

#[test]
fn the_simulator_reads_scale_factors_where_a_b200_does() {
    for (m, n, pair) in [(128, 128, false), (128, 128, true), (256, 128, true)] {
        let kernel = sf_kernel(m, n, pair);
        sf_probe(&simulate(&kernel), m, n, pair, None);
    }
}

/// What `sf_column_offsets` found on a B200 (2026-12-01): scale factors at an even column run,
/// at an odd one the device reports a misaligned address and the simulator refuses them.
#[test]
fn the_simulator_refuses_scale_factors_at_an_odd_column_as_a_b200_does() {
    for &(m, n, pair, off) in SF_OFFSET_CASES {
        let kernel = sf_kernel_at(m, n, pair, off);
        let launch = |cfg, args: &mut [KernelArg]| kernel.simulate(cfg, args).map(|_| ()).map_err(|e| e.to_string());
        let got = sf_offset_once(&launch, m, n, pair);
        if off.0 % 2 == 0 && off.1 % 2 == 0 {
            assert_eq!(got, "120 everywhere", "{m}x{n} pair={pair} {off:?}");
        } else {
            assert!(got.contains("even column") && got.contains("misaligned"), "{m}x{n} pair={pair} {off:?}: {got}");
        }
    }
}

#[test]
fn the_simulator_writes_an_m64_d_at_lane_16_where_a_b200_does() {
    assert_eq!(lane_map(&simulate(&lane_kernel(0))), (0..64).map(|r| 32 * (r / 16) + r % 16).collect::<Vec<_>>());
    assert_eq!(lane_map(&simulate(&lane_kernel(16))), (0..64).map(|r| 32 * (r / 16) + 16 + r % 16).collect::<Vec<_>>());
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "a probe for a B200, run by hand"]
fn sf_placement() {
    let Some(dev) = gpu_device::device(10, "sf_placement") else { return };
    let out = std::env::var("CUTE_RS_PROBE_OUT").ok();
    if let Some(d) = &out {
        std::fs::create_dir_all(d).unwrap();
    }
    for (m, n, pair) in [(128, 128, false), (256, 128, true), (128, 128, true), (128, 256, true), (128, 64, true)] {
        let kernel = sf_kernel(m, n, pair);
        let loaded = dev.load(&kernel);
        sf_probe(&|cfg, args| _ = loaded.launch(cfg, args), m, n, pair, out.as_deref());
    }
}

/// The cases of `sf_column_offsets`: `(m, n, pair, (SFA offset, SFB offset))`.
const SF_OFFSET_CASES: &[(usize, usize, bool, (usize, usize))] = &[
    (128, 64, true, (0, 0)),
    (128, 64, true, (0, 1)),
    (128, 64, true, (0, 2)),
    (128, 64, true, (0, 3)),
    (128, 64, true, (1, 0)),
    (128, 128, true, (0, 1)),
    (128, 128, true, (0, 2)),
    (128, 128, true, (1, 0)),
    (128, 256, true, (0, 1)),
    (128, 256, true, (0, 2)),
    (256, 128, true, (0, 1)),
    (128, 64, false, (0, 1)),
    (128, 128, false, (1, 1)),
];

/// One launch of `sf_kernel_at` with every factor 1.0: "120 everywhere" or what went wrong.
fn sf_offset_once(
    launch: &dyn Fn(LaunchConfig, &mut [KernelArg]) -> Result<(), String>,
    m: usize,
    n: usize,
    pair: bool,
) -> String {
    let v = if pair { 2 } else { 1 };
    let cfg = if pair {
        LaunchConfig::new([2, 1, 1], [128, 1, 1]).with_cluster([2, 1, 1])
    } else {
        LaunchConfig::new([1, 1, 1], [128, 1, 1])
    };
    let codes = [1u8, 2, 4, 6];
    let a: Vec<u8> = (0..m * 32).map(|i| codes[(i % 32) / 8] * 0x11).collect();
    let sf = vec![0x3838_3838u32; v * 128 * SFC];
    let mut args = vec![
        KernelArg::buffer(&a),
        KernelArg::buffer(&vec![0x22u8; n * 32]),
        KernelArg::buffer(&sf),
        KernelArg::buffer(&sf),
        KernelArg::buffer(&vec![0f32; m * n]),
    ];
    if let Err(e) = launch(cfg, &mut args) {
        return format!("faulted: {e}");
    }
    let bad = args[4].to_vec::<f32>().iter().filter(|&&x| x != 120.0).count();
    if bad == 0 { "120 everywhere".into() } else { format!("{bad} of {} outputs differ from 120", m * n) }
}

/// Whether a block-scaled MMA takes SFA and SFB addresses at any TMEM column (2026-12-01,
/// after a pair's M = 128, N = 64 GEMM with the library's layouts faulted with a misaligned
/// address). One case per process (`CUTE_RS_PROBE_CASE=m,n,pair,sfa_off,sfb_off`): a fault
/// spoils the context.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "a probe for a B200, run by hand"]
fn sf_column_offsets() {
    let Some(dev) = gpu_device::device(10, "sf_column_offsets") else { return };
    if let Ok(spec) = std::env::var("CUTE_RS_PROBE_CASE") {
        let f: Vec<usize> = spec.split(',').map(|x| x.parse().unwrap()).collect();
        let (m, n, pair, off) = (f[0], f[1], f[2] == 1, (f[3], f[4]));
        let kernel = sf_kernel_at(m, n, pair, off);
        let options = CompileOptions::new().gpu_arch(Arch::Sm100a);
        let compiled = kernel.compile_with(&dev.tc, &options).unwrap();
        let function = dev.ctx.load(&compiled).unwrap();
        let launch = |cfg, args: &mut [KernelArg]| {
            dev.ctx.launch(&kernel, &function, cfg, args).map(|_| ()).map_err(|e| e.to_string())
        };
        println!("SFCOL {spec} {}", sf_offset_once(&launch, m, n, pair));
        return;
    }
    let exe = std::env::current_exe().unwrap();
    for &(m, n, pair, (oa, ob)) in SF_OFFSET_CASES {
        let spec = format!("{m},{n},{},{oa},{ob}", u8::from(pair));
        let o = std::process::Command::new(&exe)
            .args(["sf_column_offsets", "--exact", "--ignored", "--nocapture", "--test-threads", "1"])
            .env("CUTE_RS_PROBE_CASE", &spec)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&o.stdout);
        let tag = format!("SFCOL {spec} ");
        let got = stdout.lines().find_map(|l| l.split_once(&tag).map(|(_, v)| v.to_string()));
        let got = got.unwrap_or_else(|| format!("no verdict: {}", String::from_utf8_lossy(&o.stderr).trim()));
        println!("M={m} N={n} pair={pair} SFA +{oa} SFB +{ob} columns: {got}");
    }
}

/// An M = 64, N = 64 Float16 MMA (K = 64, four instructions) into Float32 at TMEM lane `dl`,
/// column 0, after every warp filled its lanes' 64 columns with 0xffffffff; out is the whole
/// 128 x 64 TMEM block, lane by lane.
fn lane_kernel(dl: usize) -> Kernel {
    let (m, n, k) = (64usize, 64usize, 64usize);
    let op = BlackwellMmaF16BF16Op::new(
        DType::F16,
        DType::F32,
        (m, n),
        MmaNumberOfBlocksInvolved::ONE,
        TMEM_or_SMEM::SMEM,
        MN_Major_Or_K_Major::K_Major,
        MN_Major_Or_K_Major::K_Major,
    );
    Kernel::builder(format!("lane_probe_{dl}")).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let ga = param_tensor_aligned::<F16>("a", Layout::new((m, k), (k, 1)), 16);
        let gb = param_tensor_aligned::<F16>("b", Layout::new((n, k), (k, 1)), 16);
        let out = global_parameter_tensor::<u32>("out", Layout::col_major(128 * n));
        let mut mma = make_tiled_mma(op, Layout::col_major((1, 1, 1)));
        let sa =
            make_smem_tensor_aligned::<F16>(operand_layout::<F16>(MmaSharedMemoryLayoutPattern::K_SW128, m, k), 1024);
        let sb =
            make_smem_tensor_aligned::<F16>(operand_layout::<F16>(MmaSharedMemoryLayoutPattern::K_SW128, n, k), 1024);
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        let warp = make_warp_uniform(warp_idx());
        if_(warp.eq(0), || alloc_tmem(n as i32, &slot, None, Arch::Sm100a));
        for_range(0, (m * k / 128) as i32, 1, |j| {
            let idx = j * 128 + t;
            let (r, c) = (idx / k as i32, idx % k as i32);
            sa.store((r, c), ga.load((r, c)));
            sb.store((r, c), gb.load((r, c)));
        });
        fence_view_async_shared();
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync_threads();
        let tmem = retrieve_tmem_ptr::<f32>(16, &slot);
        let tmem32 = retrieve_tmem_ptr::<u32>(16, &slot);
        let frag = make_fragment::<u32>(n);
        for e in 0..n {
            frag.store(e, Uint32::from(u32::MAX));
        }
        copy(&make_copy_atom::<u32>(St32x32bOp::new(rep(n))), &frag, &quadrant(&tmem32, n));
        fence_view_async_tmem_store();
        sync_threads();
        let acc = make_tensor(
            tmem.clone() + (dl * LANE) as i32,
            mma.make_fragment_c::<f32>(&mma.partition_shape_c((m, n))).layout().clone(),
        );
        let thr = mma.create_mma_thread_view(0);
        let (fa, fb) =
            (mma.make_fragment_a(&thr.create_thread_view_a(&sa)), mma.make_fragment_b(&thr.create_thread_view_b(&sb)));
        if_(warp.eq(0), || {
            mma.set(Field::ACCUMULATE, false);
            for kb in 0..k / 16 {
                gemm(&mma, &acc, &fa.slice((.., .., kb)), &fb.slice((.., .., kb)), &acc);
                mma.set(Field::ACCUMULATE, true);
            }
            if_(elect_one(), || tcgen05::commit(&mbar, None, MmaNumberOfBlocksInvolved::ONE));
        });
        mbarrier_wait(&mbar, 0);
        let back = make_fragment::<u32>(n);
        copy(&make_copy_atom::<u32>(Ld32x32bOp::new(rep(n))), &quadrant(&tmem32, n), &back);
        fence_view_async_tmem_load();
        let lane = (warp % 4) * 32 + lane_idx();
        for e in 0..n {
            out.store(lane * n as i32 + e as i32, back.load(e));
        }
        sync_threads();
        if_(warp.eq(0), || {
            relinquish_tmem_alloc_permit(None);
            dealloc_tmem(&tmem, n as i32, None, Arch::Sm100a)
        });
    })
}

/// The lane each row of D was found in (`usize::MAX` for none), checking the row's values.
fn lane_map(launch: &dyn Fn(LaunchConfig, &mut [KernelArg])) -> Vec<usize> {
    let (m, n, k) = (64usize, 64usize, 64usize);
    // Row r of D is (r + 1) times (j % 7 + 1).
    let a: Vec<F16> = (0..m * k).map(|i| F16::from_f32(if i % k == 0 { (i / k + 1) as f32 } else { 0.0 })).collect();
    let b: Vec<F16> =
        (0..n * k).map(|i| F16::from_f32(if i % k == 0 { (i / k % 7 + 1) as f32 } else { 0.0 })).collect();
    let mut args = vec![KernelArg::buffer(&a), KernelArg::buffer(&b), KernelArg::buffer(&vec![0u32; 128 * n])];
    launch(LaunchConfig::new([1, 1, 1], [128, 1, 1]), &mut args);
    let got = args[2].to_vec::<u32>();
    let mut rows = vec![usize::MAX; m];
    for lane in 0..128 {
        let vals = &got[lane * n..][..n];
        if vals.iter().all(|&x| x == u32::MAX) {
            continue;
        }
        let r = f32::from_bits(vals[0]) as usize - 1;
        assert!((0..n).all(|j| f32::from_bits(vals[j]) == ((r + 1) * (j % 7 + 1)) as f32), "lane {lane}");
        assert_eq!(rows[r], usize::MAX, "row {r} twice");
        rows[r] = lane;
    }
    rows
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "a probe for a B200, run by hand"]
fn d_lane_offset() {
    let Some(dev) = gpu_device::device(10, "d_lane_offset") else { return };
    for dl in [0usize, 16] {
        let kernel = lane_kernel(dl);
        let rows = lane_map(&|cfg, args| _ = dev.run(&kernel, cfg, args));
        println!("d_lane_offset {dl}: row -> lane {rows:?}");
    }
}

/// An M = 64, N = 64, K = 16 Float16 MMA with A in tensor memory at lane `al` (columns 64
/// on) and D at lane `dl`: lanes `l % 32 < 16` of each warp hold A's row `16 w + l % 16` as
/// `row + 1` at K = 0 and lanes `16..32` hold `row + 101`, so D's values say which half of
/// each sub-partition A was read from. Out: the 128 x 64 D block, lane by lane.
fn ts_lane_kernel(al: usize, dl: usize) -> Kernel {
    let (m, n, k, words, a_col) = (64usize, 64usize, 16usize, 8usize, 64i32);
    let op = BlackwellMmaF16BF16Op::new(
        DType::F16,
        DType::F32,
        (m, n),
        MmaNumberOfBlocksInvolved::ONE,
        TMEM_or_SMEM::TMEM,
        MN_Major_Or_K_Major::K_Major,
        MN_Major_Or_K_Major::K_Major,
    );
    Kernel::builder(format!("ts_lane_probe_{al}_{dl}")).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let pa = global_parameter_tensor::<u32>("a", Layout::col_major(128 * words));
        let gb = param_tensor_aligned::<F16>("b", Layout::new((n, k), (k, 1)), 16);
        let out = global_parameter_tensor::<u32>("out", Layout::col_major(128 * n));
        let mma = make_tiled_mma(op, Layout::col_major((1, 1, 1)));
        let sb =
            make_smem_tensor_aligned::<F16>(operand_layout::<F16>(MmaSharedMemoryLayoutPattern::K_SW32, n, k), 1024);
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        let warp = make_warp_uniform(warp_idx());
        if_(warp.eq(0), || alloc_tmem(128, &slot, None, Arch::Sm100a));
        for_range(0, (n * k / 128) as i32, 1, |j| {
            let idx = j * 128 + t;
            let (r, c) = (idx / k as i32, idx % k as i32);
            sb.store((r, c), gb.load((r, c)));
        });
        fence_view_async_shared();
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync_threads();
        let tmem32 = retrieve_tmem_ptr::<u32>(16, &slot);
        let l = lane_idx();
        let lane = (warp % 4) * 32 + l;
        let frag = make_fragment::<u32>(words);
        for e in 0..words {
            frag.store(e, pa.load(lane * words as i32 + e as i32));
        }
        copy(&make_copy_atom::<u32>(St32x32bOp::new(rep(words))), &frag, &quadrant(&(tmem32.clone() + a_col), words));
        let zero = make_fragment::<u32>(n);
        for e in 0..n {
            zero.store(e, Uint32::from(u32::MAX));
        }
        copy(&make_copy_atom::<u32>(St32x32bOp::new(rep(n))), &zero, &quadrant(&tmem32, n));
        fence_view_async_tmem_store();
        sync_threads();
        let a_ptr = retrieve_tmem_ptr::<F16>(16, &slot) + (a_col * 2 + (al * LANE * 2) as i32);
        let ta = make_tensor(a_ptr, mma.make_tmem_fragment_a::<F16>(&mma.partition_shape_a((m, k))).layout().clone());
        let thr = mma.create_mma_thread_view(0);
        let fb = mma.make_fragment_b(&thr.create_thread_view_b(&sb));
        let tmem = retrieve_tmem_ptr::<f32>(16, &slot);
        let acc = make_tensor(
            tmem.clone() + (dl * LANE) as i32,
            mma.make_fragment_c::<f32>(&mma.partition_shape_c((m, n))).layout().clone(),
        );
        if_(warp.eq(0), || {
            let mut mma = mma.clone();
            mma.set(Field::ACCUMULATE, false);
            gemm(&mma, &acc, &ta.slice((.., .., 0)), &fb.slice((.., .., 0)), &acc);
            if_(elect_one(), || tcgen05::commit(&mbar, None, MmaNumberOfBlocksInvolved::ONE));
        });
        mbarrier_wait(&mbar, 0);
        let back = make_fragment::<u32>(n);
        copy(&make_copy_atom::<u32>(Ld32x32bOp::new(rep(n))), &quadrant(&tmem32, n), &back);
        fence_view_async_tmem_load();
        for e in 0..n {
            out.store(lane * n as i32 + e as i32, back.load(e));
        }
        sync_threads();
        if_(warp.eq(0), || {
            relinquish_tmem_alloc_permit(None);
            dealloc_tmem(&tmem, 128, None, Arch::Sm100a)
        });
    })
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "a probe for a B200, run by hand"]
fn a_in_tmem_lane_offset() {
    let Some(dev) = gpu_device::device(10, "a_in_tmem_lane_offset") else { return };
    let (n, k) = (64usize, 16usize);
    let b: Vec<F16> = (0..n * k).map(|i| F16::from_f32(if i % k == 0 { 1.0 } else { 0.0 })).collect();
    // One case per process (CUTE_RS_PROBE_CASE=al,dl): a refused one spoils the context.
    let cases = match std::env::var("CUTE_RS_PROBE_CASE") {
        Ok(c) => {
            let v: Vec<usize> = c.split(',').map(|x| x.parse().unwrap()).collect();
            vec![(v[0], v[1])]
        }
        Err(_) => vec![(0usize, 0usize), (0, 16), (16, 0), (16, 16)],
    };
    for (al, dl) in cases {
        let kernel = ts_lane_kernel(al, dl);
        let a: Vec<u32> = (0..128 * 8)
            .map(|i| {
                let (lane, e) = (i / 8, i % 8);
                let v = (16 * (lane / 32) + lane % 16 + 1 + if lane % 32 >= 16 { 100 } else { 0 }) as f32;
                if e == 0 { F16::from_f32(v).0 as u32 } else { 0 }
            })
            .collect();
        let mut args = vec![KernelArg::buffer(&a), KernelArg::buffer(&b), KernelArg::buffer(&vec![0u32; 128 * n])];
        dev.run(&kernel, LaunchConfig::new([1, 1, 1], [128, 1, 1]), &mut args);
        let got = args[2].to_vec::<u32>();
        let map: Vec<String> = (0..128)
            .filter(|&lane| got[lane * n] != u32::MAX)
            .map(|lane| format!("{lane}:{}", f32::from_bits(got[lane * n])))
            .collect();
        println!("a_in_tmem A lane {al}, D lane {dl}: {} lanes written: {}", map.len(), map.join(" "));
    }
}

/// What the B200 did with A in tensor memory and M = 64: A and D both at lane 16 read A from
/// lanes 16 to 31 and wrote D there; A and D at different lanes faulted.
#[test]
fn the_simulator_takes_an_m64_a_in_tmem_where_a_b200_does() {
    let (n, k) = (64usize, 16usize);
    let b: Vec<F16> = (0..n * k).map(|i| F16::from_f32(if i % k == 0 { 1.0 } else { 0.0 })).collect();
    let a: Vec<u32> = (0..128 * 8)
        .map(|i| {
            let (lane, e) = (i / 8, i % 8);
            let v = (16 * (lane / 32) + lane % 16 + 1 + if lane % 32 >= 16 { 100 } else { 0 }) as f32;
            if e == 0 { F16::from_f32(v).0 as u32 } else { 0 }
        })
        .collect();
    let cfg = LaunchConfig::new([1, 1, 1], [128, 1, 1]);
    for (al, dl) in [(0usize, 0usize), (16, 16), (0, 16), (16, 0)] {
        let mut args = vec![KernelArg::buffer(&a), KernelArg::buffer(&b), KernelArg::buffer(&vec![0u32; 128 * n])];
        let result = ts_lane_kernel(al, dl).simulate(cfg, &mut args);
        if al != dl {
            let Err(e) = result else { panic!("A at lane {al} and D at lane {dl} were not refused") };
            let e = e.to_string();
            assert!(e.contains("needs both at lane 0 or both at lane 16"), "{e}");
            continue;
        }
        result.unwrap();
        let got = args[2].to_vec::<u32>();
        for lane in 0..128 {
            let written = got[lane * n] != u32::MAX;
            assert_eq!(written, (lane % 32) / 16 == dl / 16, "A {al}, D {dl}: lane {lane}");
            if written {
                let want = 16 * (lane / 32) + lane % 16 + 1 + if dl == 16 { 100 } else { 0 };
                assert_eq!(f32::from_bits(got[lane * n]), want as f32, "lane {lane}");
            }
        }
    }
}

/// The `.ws` (weight-stationary) forms with block scaling, whose scale-factor placement the
/// `sf_placement` probe would otherwise have to cover for Layouts E (M = 64) and G (M = 32).
/// No such form is known: the PTX ISA's `tcgen05.mma.ws` takes `.kind::f16`, `tf32`, `f8f6f4`
/// and `i8` only (as cute-rs models it, `prims::tcgen05_mma_ws`), CUTLASS C++ 4.8.1 has no
/// weight-stationary block-scaled MMA, and the block-scaled instruction descriptor holds M as
/// `M >> 7` in two bits, so it cannot say M = 64 or 32. The simulator's `.ws` branches of the
/// scale-factor code (`sf_b_rows`, `sf_used` in src/sim/exec/umma.rs) are therefore never
/// reached: no kernel cute-rs builds has a `.ws` block-scaled MMA. This test checks that
/// cute-rs refuses one and that the descriptor cannot encode those M; [`ws_block_scale_form`]
/// asks a B200's JIT and `ptxas` whether they assemble the instruction at all.
#[test]
fn cute_rs_has_no_ws_block_scaled_mma() {
    use cute_rs::prims::*;
    for m in [32, 64] {
        let f = Tcgen05MxInstrDescFields { m, n: 64, ..Default::default() };
        assert!(Tcgen05MxInstrDesc::build(&f).is_err(), "M = {m} fits the block-scaled descriptor");
    }
    let idesc = Tcgen05MxInstrDesc::build(&Tcgen05MxInstrDescFields { m: 128, n: 64, ..Default::default() }).unwrap();
    for kind in [Tcgen05MmaKind::MXF8F6F4, Tcgen05MmaKind::MXF4, Tcgen05MmaKind::MXF4NVF4] {
        let built = std::panic::catch_unwind(|| {
            Kernel::builder("ws_block_scale").block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
                tcgen05_mma_ws(
                    kind,
                    Int32::from(0),
                    Uint64::from(0u64),
                    Uint64::from(0u64),
                    idesc,
                    false,
                    Default::default(),
                );
            })
        });
        let e = built.err().map(|e| e.downcast_ref::<String>().cloned().unwrap_or_default());
        assert!(e.as_deref().is_some_and(|e| e.contains("block-scaled")), "{kind:?}: {e:?}");
    }
}

/// The hand-written `.ws` block-scaled MMAs [`ws_block_scale_form`] tries: `(name, PTX)`.
fn ws_block_scale_templates() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            "kind::mxf8f6f4.block_scale",
            "{\n.reg .pred p;\nsetp.ne.b32 p, $4, 0;\ntcgen05.mma.ws.cta_group::1.kind::mxf8f6f4.block_scale [$0], $1, $2, \
             $3, [$5], [$6], p;\n}",
        ),
        (
            "kind::mxf4nvf4.block_scale.scale_vec::4X",
            "{\n.reg .pred p;\nsetp.ne.b32 p, $4, 0;\ntcgen05.mma.ws.cta_group::1.kind::mxf4nvf4.block_scale.scale_vec::\
             4X [$0], $1, $2, $3, [$5], [$6], p;\n}",
        ),
    ]
}

/// A kernel that holds one of [`ws_block_scale_templates`] (never launched: only compiled and
/// loaded). The descriptor is a block-scaled one of M = 128, N = 64.
fn ws_block_scale_kernel(name: &str, template: &'static str) -> Kernel {
    let name = format!("ws_block_scale_{}", name.replace(['.', ':'], "_"));
    Kernel::builder(name).block_dim([32, 1, 1]).target(Arch::Sm100a).build(move || {
        let x = global_parameter_tensor::<u32>("x", Layout::col_major(4));
        let (d, sfa, sfb) = (x.load(0), x.load(1), x.load(2));
        let desc = x.load(3).to::<u64>();
        let idesc = 0x0880_0000u32 | (64 >> 3) << 17;
        if_(elect_one(), || {
            inline_ptx_effect(
                template,
                &[
                    d.into(),
                    desc.into(),
                    desc.into(),
                    Uint32::from(idesc).into(),
                    Uint32::from(0u32).into(),
                    sfa.into(),
                    sfb.into(),
                ],
            )
        });
    })
}

/// Each hand-written `.ws` block-scaled MMA reaches the PTX (local `mlir-opt`). Where a `ptxas`
/// is on `PATH` or in `/usr/local/cuda/bin` its answer is printed, word for word: refusing the
/// form is the expected answer, so it is not an error here.
#[test]
fn ws_block_scale_ptx_is_made() {
    let Some(tc) = Toolchain::discover() else {
        return eprintln!("no mlir-opt found (set CUTE_MLIR_OPT): the PTX was not made");
    };
    let options = CompileOptions::new().gpu_arch(Arch::Sm100a);
    for (name, template) in ws_block_scale_templates() {
        let ptx = ws_block_scale_kernel(name, template).compile_with(&tc, &options).unwrap();
        assert!(ptx.ptx().contains(&format!("tcgen05.mma.ws.cta_group::1.{name} ")), "{name}");
        let dir = std::env::temp_dir().join(format!("cute-rs-ws-ptx-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("k.ptx");
        std::fs::write(&src, ptx.ptx()).unwrap();
        let out = ["ptxas", "/usr/local/cuda/bin/ptxas"].iter().find_map(|exe| {
            std::process::Command::new(exe)
                .args(["-arch=sm_100a", src.to_str().unwrap(), "-o", dir.join("k.cubin").to_str().unwrap()])
                .output()
                .ok()
        });
        if let Some(o) = out {
            let said = String::from_utf8_lossy(&o.stderr);
            let answer = if o.status.success() { "ptxas assembles it" } else { said.trim() };
            println!("PTXAS tcgen05.mma.ws {name}: {answer}");
        }
    }
}

/// Whether a B200's driver JIT and `ptxas` (from `PATH` or `/usr/local/cuda/bin`) take a
/// `.ws` block-scaled `tcgen05.mma`. Nothing is launched. Expected: both refuse it; if either
/// takes it, the form exists after all, and `sf_placement` needs a `.ws` version (M = 32, 64,
/// 128 with D in Layouts G, E and D) before the simulator's `.ws` branches can be trusted.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "a probe for a B200, run by hand"]
fn ws_block_scale_form() {
    let Some(dev) = gpu_device::device(10, "ws_block_scale_form") else { return };
    let options = CompileOptions::new().gpu_arch(Arch::Sm100a);
    for (name, template) in ws_block_scale_templates() {
        let kernel = ws_block_scale_kernel(name, template);
        let compiled = match kernel.compile_with(&dev.tc, &options) {
            Ok(c) => c,
            Err(e) => {
                println!("tcgen05.mma.ws {name}: refused by the toolchain: {e}");
                continue;
            }
        };
        let jit = match dev.ctx.load(&compiled) {
            Ok(_) => "the JIT loads it".to_string(),
            Err(e) => format!("the JIT refuses it: {e}"),
        };
        let dir = std::env::temp_dir().join(format!("cute-rs-ws-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("k.ptx");
        std::fs::write(&src, compiled.ptx()).unwrap();
        let ptxas = ["ptxas", "/usr/local/cuda/bin/ptxas"]
            .iter()
            .find_map(|exe| {
                std::process::Command::new(exe)
                    .args(["-arch=sm_100a", src.to_str().unwrap(), "-o", dir.join("k.cubin").to_str().unwrap()])
                    .output()
                    .ok()
            })
            .map_or("no ptxas".to_string(), |o| {
                if o.status.success() {
                    "ptxas assembles it".into()
                } else {
                    format!("ptxas refuses it: {}", String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or(""))
                }
            });
        println!("tcgen05.mma.ws {name}: {jit}; {ptxas}");
    }
}
