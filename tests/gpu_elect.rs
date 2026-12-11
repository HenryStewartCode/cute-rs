//! Which lane `elect_one` (`elect.sync` over the active lanes from sm_90) picks on a real GPU,
//! against the simulator: the whole warp, branches that only some lanes take (with and
//! without lane 0, a single lane), and blocks of fewer than 32 threads. Needs the `cuda`
//! feature; skipped (with a note) without an NVIDIA GPU of sm_90 or newer or an `mlir-opt`:
//!
//! ```text
//! cargo test --release --features cuda --test gpu_elect -- --nocapture
//! ```

use cute_rs::cuda::CudaContext;
use cute_rs::prelude::*;

/// One warp of `threads` lanes: the lanes whose bit of `mask` is set take a branch, call
/// `elect_one` in it, and the elected lane writes 1 to `out[lane]`.
fn elect_kernel(threads: u32) -> Kernel {
    Kernel::builder(format!("elect_in_{threads}_threads")).block_dim([threads, 1, 1]).build(|| {
        let mask = param_scalar::<i32>("mask");
        let out = global_parameter_tensor::<i32>("out", Layout::col_major((32,)));
        let lane = lane_idx();
        if_(((mask >> lane) & 1).ne(0), || {
            if_(elect_one(), || out.store(lane, Int32::from(1)));
        });
    })
}

/// The lanes that wrote.
fn elected(out: &[i32]) -> Vec<usize> {
    out.iter().enumerate().filter(|&(_, &v)| v != 0).map(|(l, _)| l).collect()
}

#[test]
fn elect_one_picks_the_lowest_active_lane_as_the_simulator_does() {
    let Ok(ctx) = CudaContext::new(0).map_err(|e| eprintln!("skipping: {e}")) else { return };
    let (major, minor) = ctx.compute_capability();
    if major < 9 {
        eprintln!("skipping: sm_{major}{minor} is older than sm_90, where elect_one is not elect.sync");
        return;
    }
    let Some(tc) = Toolchain::discover() else {
        eprintln!("skipping: no mlir-opt found (set CUTE_MLIR_OPT)");
        return;
    };
    let arch = ctx.best_target(&tc).expect("a target");
    let options = CompileOptions::new().gpu_arch(arch);
    let cases: &[(u32, u32)] = &[
        (32, 0xffff_ffff),
        (32, 0xffff_fffe),
        (32, 0xffff_0000),
        (32, 0x8000_0000),
        (32, 0x0000_0010),
        (32, 0xaaaa_aaaa),
        (32, 0x5555_5554),
        (32, 0x0f0f_0f00),
        (32, 0x8000_0001),
        (32, 0x0001_8000),
        (20, 0xffff_ffff),
        (20, 0x000f_fff0),
        (7, 0xffff_ffff),
        (7, 0x0000_0040),
        (1, 0xffff_ffff),
    ];
    let mut mismatches = Vec::new();
    for &(threads, mask) in cases {
        let kernel = elect_kernel(threads);
        let compiled = kernel.compile_with(&tc, &options).unwrap_or_else(|e| panic!("{e}"));
        assert!(compiled.ptx().contains("elect.sync"), "no elect.sync in the PTX for {arch}");
        let cfg = LaunchConfig::new([1, 1, 1], [threads, 1, 1]);
        let mut sim = vec![KernelArg::ScalarI32(mask as i32), KernelArg::i32(vec![0; 32])];
        kernel.simulate(cfg, &mut sim).unwrap_or_else(|e| panic!("{e}"));
        let mut gpu = vec![KernelArg::ScalarI32(mask as i32), KernelArg::i32(vec![0; 32])];
        kernel.run_cuda_with(&ctx, &tc, &options, cfg, &mut gpu).unwrap_or_else(|e| panic!("{e}"));
        let (s, g) = (elected(sim[1].as_i32()), elected(gpu[1].as_i32()));
        let active = (0..threads.min(32)).filter(|l| mask >> l & 1 == 1).collect::<Vec<_>>();
        eprintln!("{threads:2} threads, mask {mask:#010x} (active {active:?}): device {g:?}, simulator {s:?}");
        if s != g {
            mismatches.push(format!("{threads} threads, mask {mask:#010x}: device {g:?}, simulator {s:?}"));
        }
    }
    assert!(mismatches.is_empty(), "elect_one differs on {arch}:\n{}", mismatches.join("\n"));
}
