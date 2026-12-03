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
//! * `CUTE_RS_RANDOM_PTX_DIR=<folder>`: write each kernel's PTX there (to assemble elsewhere);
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
//!   kernels are 60 in 100 tcgen05 MMAs;
//! * `CUTE_RS_RANDOM_TCGEN05_FORMS=all` (sm_100a only): 60 in 100 of those tcgen05 kernels
//!   are of the extended families instead (block-scaled kinds, FP6 and FP4 operands, A in
//!   tensor memory, CTA pairs: [`rk::tcgen05::generate_ext`]); the rest of a seed's kernels
//!   stay the ones it gives without the variable. The triage and the sample dumps of such a
//!   run need the variable too.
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
        if let Ok(dir) = std::env::var("CUTE_RS_RANDOM_PTX_DIR") {
            write_ptx(&dir, seed, index, &case);
        }
        for o in &case.outs {
            for s in &o.slots {
                *classes.entry(s.class.clone()).or_default() += 1;
            }
        }
        let before = case.probe.map(|_| case.args.clone());
        // A panic of the simulator is one failure, not the end of the run (on a device run the
        // batch's other kernels still go to the GPU).
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            case.kernel.simulate(case.cfg, &mut case.args)
        })) {
            Ok(r) => r,
            Err(p) => {
                let why =
                    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                failures.push(format!(
                    "{} (seed {seed}, index {index}): the simulator panicked: {}\n{}",
                    case.kernel.name(),
                    why.unwrap_or_default(),
                    case.listing()
                ));
                continue;
            }
        };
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

/// `CUTE_RS_RANDOM_PTX_DIR=<folder>`: write each kernel's PTX (for the run's architecture, no
/// `ptxas`) to `<folder>/<seed>_<index>_<form>.ptx`, to assemble it where there is a `ptxas`.
fn write_ptx(dir: &str, seed: u64, index: u64, case: &Case) {
    let tc = cute_rs::prelude::Toolchain::discover().expect("CUTE_RS_RANDOM_PTX_DIR needs mlir-opt (CUTE_MLIR_OPT)");
    let ptx = case
        .kernel
        .compile_with(
            &tc,
            &cute_rs::prelude::CompileOptions::new()
                .gpu_arch(rk::families::target())
                .fp_contract(false)
                .use_ptxas(false)
                .mma_inline_ptx(true),
        )
        .unwrap_or_else(|e| panic!("kernel {index}: {e}"))
        .ptx()
        .to_string();
    let form = match case.umma.and_then(|t| t.ext) {
        Some(e) if e.pair => "pair",
        Some(e) if e.a_tmem => "atmem",
        Some(e) if e.scale.is_some() => "blockscaled",
        Some(_) => "fp6fp4",
        None if case.umma.is_some() => "dense",
        None => "other",
    };
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(format!("{dir}/{seed}_{index}_{form}.ptx"), ptx).unwrap();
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
    use cute_rs::prelude::DType;
    let mut checked = 0;
    for index in 0..300 {
        let mut case = rk::families::generate_for(1, index, cute_rs::prelude::Arch::Sm100a);
        let Some(tile) = case.umma else { continue };
        case.kernel.simulate(case.cfg, &mut case.args).unwrap_or_else(|e| panic!("{}: {e}", case.kernel.name()));
        if tile.values != "small integers" {
            continue;
        }
        let raw = |arg: usize, ty: DType, i: usize| -> u64 {
            let cute_rs::sim::KernelArg::Bytes { data, .. } = &case.args[arg] else { unreachable!() };
            let w = ty.bytes();
            let mut b = [0u8; 8];
            b[..w].copy_from_slice(&data[i * w..(i + 1) * w]);
            u64::from_le_bytes(b)
        };
        let value = |arg: usize, ty: DType, i: usize| cute_rs::host::decode_f64(ty, raw(arg, ty, i));
        let acc = |arg: usize, i: usize| {
            let bits = raw(arg, DType::U32, i);
            let bits = if tile.acc.bits() == 16 { bits & 0xffff } else { bits };
            cute_rs::host::decode_f64(tile.acc, bits)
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

/// The extended tcgen05 kernels (`CUTE_RS_RANDOM_TCGEN05_FORMS=all`) compute `D = C + (A sfa)
/// (B sfb)^T` of their row-major buffers: on small integers (and powers of two near 1 as
/// scale factors), where every sum is exact, the simulator's D is the exact one, for each
/// family: block-scaled, FP6/FP4, A in tensor memory and CTA pairs. Without the variable a
/// seed's kernels are the ones it gave before.
#[test]
fn tcgen05_extended_kernels_compute_their_tiles() {
    use cute_rs::prelude::DType;
    use rk::tcgen05::{ARG_A, ARG_B, ARG_C, ARG_D, ARG_SFA, ARG_SFB, codes, encoding};
    let mut checked: BTreeMap<String, usize> = BTreeMap::new();
    let mut generated = 0;
    for index in 0..600 {
        let plain = rk::families::generate_with(1, index, cute_rs::prelude::Arch::Sm100a, false);
        let mut case = rk::families::generate_with(1, index, cute_rs::prelude::Arch::Sm100a, true);
        let Some(tile) = case.umma else { continue };
        let Some(ext) = tile.ext else {
            assert_eq!(case.kernel.dump(), plain.kernel.dump(), "{}", case.kernel.name());
            continue;
        };
        generated += 1;
        case.kernel
            .simulate(case.cfg, &mut case.args)
            .unwrap_or_else(|e| panic!("{}: {e}\n{tile:?}", case.kernel.name()));
        if tile.values != "small integers" {
            continue;
        }
        let bytes = |arg: usize| -> &Vec<u8> {
            let cute_rs::sim::KernelArg::Bytes { data, .. } = &case.args[arg] else { unreachable!() };
            data
        };
        let value = |ty: DType, code: u64| cute_rs::host::decode_f64(ty, code);
        let a = codes(encoding(tile.a, ext.packed()), bytes(ARG_A), tile.m * tile.k);
        let b = codes(encoding(tile.b, ext.packed()), bytes(ARG_B), tile.n * tile.k);
        let acc = |arg: usize, i: usize| {
            let w = &bytes(arg)[4 * i..4 * i + 4];
            let bits = u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as u64;
            let bits = if tile.acc.bits() == 16 { bits & 0xffff } else { bits };
            value(tile.acc, bits)
        };
        let (sf, vec) = ext.scale.unwrap_or((DType::F32, tile.k));
        let s_row = tile.k / vec;
        let scale = |arg: usize, row: usize, s: usize| {
            if ext.scale.is_none() { 1.0 } else { value(sf, u64::from(bytes(arg)[row * s_row + s])) }
        };
        for r in 0..tile.m {
            for col in 0..tile.n {
                let c = if tile.accumulate { acc(ARG_C, r * tile.n + col) } else { 0.0 };
                let dot: f64 = (0..tile.k)
                    .map(|k| {
                        value(tile.a, a[r * tile.k + k])
                            * scale(ARG_SFA, r, k / vec)
                            * value(tile.b, b[col * tile.k + k])
                            * scale(ARG_SFB, col, k / vec)
                    })
                    .sum();
                assert_eq!(acc(ARG_D, r * tile.n + col), c + dot, "{} D({r}, {col}) {tile:?}", case.kernel.name());
            }
        }
        let family = if ext.pair {
            "pair"
        } else if ext.a_tmem {
            "A in tensor memory"
        } else if ext.scale.is_some() {
            "block-scaled"
        } else {
            "FP6/FP4"
        };
        *checked.entry(family.into()).or_default() += 1;
        *checked.entry(ext.kind.into()).or_default() += 1;
    }
    eprintln!("{generated} extended kernels, checked on small integers: {checked:?}");
    for family in ["pair", "A in tensor memory", "block-scaled", "FP6/FP4", "mxf8f6f4", "mxf4", "mxf4nvf4"] {
        assert!(
            checked.get(family).is_some_and(|&n| n >= 2),
            "too few {family} kernels of small integers: {checked:?}"
        );
    }
}

/// The sample lines of a saved run of extended tcgen05 kernels hold every operand, scale factor
/// and result: buffers saved as `CUTE_RS_CROSSCHECK_DUMP` names them (the simulator's D standing
/// in for the device's), one kernel of each kind and form, read back by
/// [`triage::tcgen05_samples_of`].
#[test]
fn tcgen05_samples_carry_the_extended_operands() {
    use cute_rs::prelude::Arch;
    let dir = std::env::temp_dir().join(format!("cute-rs-tcgen05-samples-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let generate = |seed: u64, index: u64| rk::families::generate_with(seed, index, Arch::Sm100a, true);
    let mut forms = std::collections::BTreeSet::new();
    for index in 0..300 {
        let case = generate(1, index);
        let Some(ext) = case.umma.and_then(|t| t.ext) else { continue };
        if !forms.insert((ext.kind, ext.pair, ext.a_tmem, ext.scale.map(|s| s.0.name()))) {
            continue;
        }
        let mut args = case.args.clone();
        case.kernel.simulate(case.cfg, &mut args).unwrap_or_else(|e| panic!("{}: {e}", case.kernel.name()));
        for (i, (before, after)) in case.args.iter().zip(&args).enumerate() {
            let (cute_rs::sim::KernelArg::Bytes { data: b, .. }, cute_rs::sim::KernelArg::Bytes { data: a, .. }) =
                (before, after)
            else {
                unreachable!()
            };
            for (what, data) in [("in", b), ("gpu", a), ("sim", a)] {
                std::fs::write(dir.join(format!("0_0_rk_1_{index}.arg{i}.{what}.bin")), data).unwrap();
            }
        }
    }
    let text = triage::tcgen05_samples_of(&dir, &generate);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(text.lines().count(), forms.len(), "{forms:?}");
    assert!(forms.len() >= 8, "{forms:?}");
    for line in text.lines() {
        let f: BTreeMap<&str, &str> = line.split(' ').filter_map(|w| w.split_once('=')).collect();
        let num = |k: &str| f[k].parse::<usize>().unwrap();
        let count = |k: &str| f[k].split(',').count();
        let (m, n, k) = (num("m"), num("n"), num("k"));
        assert_eq!((count("A"), count("B")), (m * k, n * k), "{line:.200}");
        assert_eq!((count("C"), count("GPU"), count("SIM")), (m * n, m * n, m * n), "{line:.200}");
        assert_eq!(f["GPU"], f["SIM"]);
        for key in ["kind", "atmem", "pair", "amn", "bmn"] {
            assert!(f.contains_key(key), "{key}: {line:.200}");
        }
        if let Some(vec) = f.get("vec") {
            let vec: usize = vec.parse().unwrap();
            assert_eq!((count("SFA"), count("SFB")), (m * k / vec, n * k / vec), "{line:.200}");
        }
    }
}

/// The warpgroup MMA kernels compute `D = C + A B^T` of their row-major buffers: on small
/// integers, where every sum is exact, the simulator's D is the exact one.
#[test]
fn wgmma_kernels_compute_their_tiles() {
    let mut checked = 0;
    for index in 0..400 {
        let mut case = rk::families::generate_for(1, index, cute_rs::prelude::Arch::Sm90a);
        let Some(tile) = case.tile else { continue };
        case.kernel.simulate(case.cfg, &mut case.args).unwrap_or_else(|e| panic!("{}: {e}", case.kernel.name()));
        if tile.values != "small integers" {
            continue;
        }
        let value = |arg: usize, ty: cute_rs::prelude::DType, i: usize| -> f64 {
            let cute_rs::sim::KernelArg::Bytes { data, .. } = &case.args[arg] else { unreachable!() };
            let w = ty.bytes();
            let mut b = [0u8; 8];
            b[..w].copy_from_slice(&data[i * w..(i + 1) * w]);
            cute_rs::host::decode_f64(ty, u64::from_le_bytes(b))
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
