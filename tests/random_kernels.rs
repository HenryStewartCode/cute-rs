// SPDX-License-Identifier: MIT OR Apache-2.0

//! Random small kernels, generated from a seed, simulated, and (with the `cuda` feature and
//! `CUTE_RS_CROSSCHECK_GPU` set) run on GPU 0 and compared with the simulator.
//!
//! Each kernel is a deterministic function of the seed and its index. A plain `cargo test`
//! generates and simulates a small batch with a fixed seed and fails if the simulator refuses
//! one the generator considers well defined. Environment variables:
//!
//! * `CUTE_RS_RANDOM_SEED` (default 1), `CUTE_RS_RANDOM_START` (default 0) and
//!   `CUTE_RS_RANDOM_COUNT` (default 300): which kernels to run;
//! * `CUTE_RS_RANDOM_SHOW=<index>`: print kernel `index`'s listing (and run only it);
//! * `CUTE_RS_RANDOM_REPORT=<file>`: append the run's summary to a file;
//! * `CUTE_RS_RANDOM_TRIAGE=<directory>`: instead of running, read the buffers that
//!   `CUTE_RS_CROSSCHECK_DUMP` saved for the kernels that differed, regenerate each kernel,
//!   and print the instructions whose results differ while their operands agree;
//! * `CUTE_RS_RANDOM_MMA_SAMPLES=<directory>`: print every `mma.sync` of those kernels with
//!   its operands and both results, one line per warp, for fitting a tensor-core model;
//!   `CUTE_RS_RANDOM_WGMMA_SAMPLES=<directory>` the same for the warpgroup MMA kernels, one
//!   line per kernel (`CUTE_RS_CROSSCHECK_DUMP_ALL=1` saves the kernels that agree as well);
//!   `CUTE_RS_RANDOM_TCGEN05_SAMPLES=<directory>` for the tcgen05 MMA kernels;
//! * `CUTE_RS_RANDOM_ARCH`: `sm_89` (the default), `sm_90`, `sm_90a`, whose kernels are
//!   more than half warpgroup MMAs and FP8 `mma.sync`s on sparse operands, or `sm_100a`, whose
//!   kernels are 60 in 100 tcgen05 MMAs.
//!
//! The simulator's tensor cores are an RTX 2000 Ada's unless `CUTE_RS_SIM_MMA` names another
//! model (`hopper` for an H100's results, `blackwell` for a B200's, `sequential`), which the
//! triage of a run on that GPU needs.
//!
//! A kernel is named `rk_<seed>_<index>`, so a `DIFF` line of the cross-check log names
//! what to regenerate:
//!
//! ```text
//! CUTE_RS_RANDOM_SEED=7 CUTE_RS_RANDOM_SHOW=1234 cargo test --test random_kernels -- --nocapture
//! ```
//!
//! Kernels have no data races and nothing the hardware leaves undefined: integer divisors
//! of zero become one, `MIN / -1` becomes `MIN / 1`, shift amounts are masked to the width,
//! loops run at most a few times, and atomics only make results that do not depend on their
//! order. A few kernels end in a deliberately undefined instruction (a probe), which the
//! simulator is expected to refuse; those are counted apart.

#[path = "random_kernels/mod.rs"]
mod rk;

use std::collections::BTreeMap;

#[cfg(feature = "cuda")]
use rk::families;
use rk::families::{Case, generate};
use rk::triage;

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|s| s.parse().ok()).unwrap_or(default)
}

#[test]
fn random_kernels() {
    if std::env::var("CUTE_RS_RANDOM_TRIAGE").is_ok_and(|s| !s.is_empty()) {
        return;
    }
    let seed = env_u64("CUTE_RS_RANDOM_SEED", 1);
    let (start, count) = match std::env::var("CUTE_RS_RANDOM_SHOW").ok().and_then(|s| s.parse::<u64>().ok()) {
        Some(i) => (i, 1),
        None => (env_u64("CUTE_RS_RANDOM_START", 0), env_u64("CUTE_RS_RANDOM_COUNT", 300)),
    };
    let show = std::env::var("CUTE_RS_RANDOM_SHOW").is_ok();
    let mut families: BTreeMap<&str, usize> = BTreeMap::new();
    let mut classes: BTreeMap<String, usize> = BTreeMap::new();
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    let mut accepted_probes: Vec<String> = Vec::new();
    let mut failures: Vec<String> = Vec::new();
    for index in start..start + count {
        let mut case = generate(seed, index);
        if show {
            println!("{}", case.listing());
        }
        *families.entry(case.family).or_default() += 1;
        for o in &case.outs {
            for s in &o.slots {
                *classes.entry(s.class.clone()).or_default() += 1;
            }
        }
        let before = case.probe.map(|_| case.args.clone());
        let result = case.kernel.simulate(case.cfg, &mut case.args);
        match (result, case.probe) {
            (Ok(_), None) => {}
            (Ok(_), Some(probe)) => accepted_probes.push(format!("{} ({probe})", case.kernel.name())),
            (Err(e), Some(probe)) => {
                let _ = &before;
                *refused.entry(format!("{probe}: {}", first_words(&e.message))).or_default() += 1;
                #[cfg(feature = "cuda")]
                families::run_refused_on_device(&case, before.as_deref().unwrap_or_default(), probe);
            }
            (Err(e), None) => {
                failures.push(format!("{} (seed {seed}, index {index}): {}\n{}", case.kernel.name(), e, case.listing()))
            }
        }
    }
    let mut summary = format!("random kernels: seed {seed}, indices {start}..{}\n", start + count);
    summary.push_str(&format!("  families: {families:?}\n"));
    summary.push_str(&format!("  instructions stored: {}\n", classes.values().sum::<usize>()));
    for (class, n) in &classes {
        summary.push_str(&format!("    {n:6} {class}\n"));
    }
    summary.push_str(&format!("  probes refused: {refused:?}\n"));
    summary.push_str(&format!("  probes accepted: {accepted_probes:?}\n"));
    summary.push_str(&format!("  simulator errors on valid kernels: {}\n", failures.len()));
    if !show {
        eprintln!("{summary}");
    }
    if let Ok(path) = std::env::var("CUTE_RS_RANDOM_REPORT") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{summary}");
            for failure in &failures {
                let _ = writeln!(f, "FAILURE {failure}");
            }
        }
    }
    assert!(failures.is_empty(), "{} kernels the simulator refused:\n{}", failures.len(), failures.join("\n\n"));
}

/// The start of an error message, without the operands that vary from kernel to kernel.
fn first_words(message: &str) -> String {
    let words: String = message.split([':', '(']).next().unwrap_or("").trim().chars().take(80).collect();
    words.chars().map(|c| if c.is_ascii_digit() { 'N' } else { c }).collect::<String>().replace("NN", "N")
}

#[test]
fn triage_saved_differences() {
    let Ok(dir) = std::env::var("CUTE_RS_RANDOM_TRIAGE") else { return };
    if dir.is_empty() {
        return;
    }
    print!("{}", triage::triage(std::path::Path::new(&dir)));
}

/// With `CUTE_RS_RANDOM_MMA_SAMPLES=<dump directory>`, print every `mma.sync` of the saved
/// kernels with its operands and both results (see [`triage::mma_samples`]).
#[test]
fn mma_samples_of_saved_run() {
    let Ok(dir) = std::env::var("CUTE_RS_RANDOM_MMA_SAMPLES") else { return };
    if dir.is_empty() {
        return;
    }
    print!("{}", triage::mma_samples(std::path::Path::new(&dir)));
}

/// With `CUTE_RS_RANDOM_WGMMA_SAMPLES=<dump directory>`, print every warpgroup MMA kernel of
/// the saved runs with its operands and both results (see [`triage::wgmma_samples`]).
#[test]
fn wgmma_samples_of_saved_run() {
    let Ok(dir) = std::env::var("CUTE_RS_RANDOM_WGMMA_SAMPLES") else { return };
    if dir.is_empty() {
        return;
    }
    print!("{}", triage::wgmma_samples(std::path::Path::new(&dir)));
}

/// With `CUTE_RS_RANDOM_TCGEN05_SAMPLES=<dump directory>`, print every tcgen05 MMA kernel of
/// the saved runs with its operands and both results (see [`triage::tcgen05_samples`]).
#[test]
fn tcgen05_samples_of_saved_run() {
    let Ok(dir) = std::env::var("CUTE_RS_RANDOM_TCGEN05_SAMPLES") else { return };
    if dir.is_empty() {
        return;
    }
    print!("{}", triage::tcgen05_samples(std::path::Path::new(&dir)));
}

/// The tcgen05 MMA kernels compute `D = C + A B^T` of their row-major buffers: on small
/// integers, where every sum is exact, the simulator's D is the exact one.
#[test]
fn tcgen05_kernels_compute_their_tiles() {
    use cute::prelude::DType;
    let mut checked = 0;
    for index in 0..300 {
        let mut case = rk::families::generate_for(1, index, cute::prelude::Arch::Sm100a);
        let Some(tile) = case.umma else { continue };
        case.kernel.simulate(case.cfg, &mut case.args).unwrap_or_else(|e| panic!("{}: {e}", case.kernel.name()));
        if tile.values != "small integers" {
            continue;
        }
        let raw = |arg: usize, ty: DType, i: usize| -> u64 {
            let cute::sim::KernelArg::Bytes { data, .. } = &case.args[arg] else { unreachable!() };
            let w = ty.bytes();
            let mut b = [0u8; 8];
            b[..w].copy_from_slice(&data[i * w..(i + 1) * w]);
            u64::from_le_bytes(b)
        };
        let value = |arg: usize, ty: DType, i: usize| cute::host::decode_f64(ty, raw(arg, ty, i));
        let acc = |arg: usize, i: usize| {
            let bits = raw(arg, DType::U32, i);
            let bits = if tile.acc.bits() == 16 { bits & 0xffff } else { bits };
            cute::host::decode_f64(tile.acc, bits)
        };
        use rk::tcgen05::{ARG_A, ARG_B, ARG_C, ARG_D, mem_type};
        let (ta, tb) = (mem_type(tile.a), mem_type(tile.b));
        for r in 0..tile.m {
            for col in 0..tile.n {
                let c = if tile.accumulate { acc(ARG_C, r * tile.n + col) } else { 0.0 };
                let dot: f64 =
                    (0..tile.k).map(|k| value(ARG_A, ta, r * tile.k + k) * value(ARG_B, tb, col * tile.k + k)).sum();
                assert_eq!(acc(ARG_D, r * tile.n + col), c + dot, "{} D({r}, {col}) {tile:?}", case.kernel.name());
            }
        }
        checked += 1;
    }
    assert!(checked >= 15, "only {checked} kernels of small integers");
}

/// The warpgroup MMA kernels compute `D = C + A B^T` of their row-major buffers: on small
/// integers, where every sum is exact, the simulator's D is the exact one.
#[test]
fn wgmma_kernels_compute_their_tiles() {
    let mut checked = 0;
    for index in 0..400 {
        let mut case = rk::families::generate_for(1, index, cute::prelude::Arch::Sm90a);
        let Some(tile) = case.tile else { continue };
        case.kernel.simulate(case.cfg, &mut case.args).unwrap_or_else(|e| panic!("{}: {e}", case.kernel.name()));
        if tile.values != "small integers" {
            continue;
        }
        let value = |arg: usize, ty: cute::prelude::DType, i: usize| -> f64 {
            let cute::sim::KernelArg::Bytes { data, .. } = &case.args[arg] else { unreachable!() };
            let w = ty.bytes();
            let mut b = [0u8; 8];
            b[..w].copy_from_slice(&data[i * w..(i + 1) * w]);
            cute::host::decode_f64(ty, u64::from_le_bytes(b))
        };
        use rk::wgmma::{ARG_A, ARG_B, ARG_C, ARG_D};
        for r in 0..64 {
            for col in 0..tile.n {
                let c = if tile.accumulate { value(ARG_C, tile.acc, r * tile.n + col) } else { 0.0 };
                let dot: f64 = (0..tile.k)
                    .map(|k| value(ARG_A, tile.a, r * tile.k + k) * value(ARG_B, tile.b, col * tile.k + k))
                    .sum();
                assert_eq!(
                    value(ARG_D, tile.acc, r * tile.n + col),
                    c + dot,
                    "{} D({r}, {col}) {tile:?}",
                    case.kernel.name()
                );
            }
        }
        checked += 1;
    }
    assert!(checked >= 20, "only {checked} kernels of small integers");
}

/// The same seed and index give the same kernel, inputs and listing.
#[test]
fn generation_is_deterministic() {
    for index in 0..8 {
        let (a, b) = (generate(3, index), generate(3, index));
        assert_eq!(a.listing(), b.listing());
        assert_eq!(a.kernel.dump(), b.kernel.dump());
        let bytes = |c: &Case| c.args.iter().map(|x| format!("{x:?}")).collect::<Vec<_>>();
        assert_eq!(bytes(&a), bytes(&b));
    }
}

/// Instructions the random kernels found the simulator wrong on, with the values an RTX 2000
/// Ada (SM89), an H100 and a B200 gave written down.
#[test]
fn recorded_gpu_values() {
    rk::recorded::check_mma();
    rk::recorded::check_mma_models();
    rk::recorded::check_wgmma_model();
    rk::recorded::check_tcgen05_model();
    rk::recorded::check_if_128();
}
