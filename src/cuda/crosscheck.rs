// SPDX-License-Identifier: MIT OR Apache-2.0

//! A differential check of the simulator against a real GPU.
//!
//! With the environment variable `CUTE_RS_CROSSCHECK_GPU` set to a file path, every successful
//! [`Kernel::simulate`](crate::Kernel::simulate) or `simulate_with` also compiles the kernel for
//! GPU 0, runs it there on a copy of the arguments as they were before the simulation, and
//! appends one line to that file:
//!
//! * `SAME`: every buffer the device wrote equals the simulator's, bit for bit;
//! * `DIFF`: some buffer differs, with the argument, how many elements differ, the first one
//!   and, for floating-point buffers, the largest absolute and relative difference;
//! * `SKIP`: the kernel did not run on the device, with the reason (the device cannot run the
//!   architecture the kernel was built for, or the compile or the load failed);
//! * `FAIL`: the launch itself failed;
//! * `HANG`: the device gave no answer within the time limit.
//!
//! Nothing here panics and the simulation's own result is returned unchanged, so a whole
//! simulator test suite can be run against a GPU:
//!
//! ```text
//! CUTE_RS_CROSSCHECK_GPU=/tmp/crosscheck.log cargo test --release --features cuda --no-fail-fast
//! ```
//!
//! A kernel can be correct under the schedule the simulator ran and still never return on the
//! device, and CUDA has no call that cancels a running kernel. So a launch that has not
//! returned after `CUTE_RS_CROSSCHECK_TIMEOUT` seconds (60 without the variable; 0 for no
//! limit) gets a `HANG` line and the process is ended, which ends that test binary. A later
//! run into the same log does not launch a kernel with a `HANG` line again (a `SKIP` line
//! says so), so running the same command a second time covers what the first one lost. A
//! `RUN` line is written before each launch, one launch at a time.
//!
//! `CUTE_RS_CROSSCHECK_DUMP=<directory>` also saves the buffers of every kernel that differs
//! (before the run, after the device and after the simulator), for looking at afterwards;
//! with `CUTE_RS_CROSSCHECK_DUMP_ALL=1` those of every kernel that ran, the same ones too.
//!
//! `CUTE_RS_CROSSCHECK_REPLAY=<directory>` uses such a directory in place of a device, on
//! any machine: a simulated kernel that has a saved run with the same inputs is compared with
//! what the device gave then (`SAME` or `DIFF`; `NONE` when its saved runs have other inputs).
//!
//! The kernel is compiled without floating-point contraction, as the simulator rounds every
//! operation. What can still differ:
//!
//! * results that depend on how threads interleave (atomics, a racy reduction);
//! * the hardware approximations (`ex2.approx`, `lg2.approx`, `sin.approx`, `cos.approx`,
//!   `rsqrt.approx`, `rcp.approx`, `tanh.approx`, `div.approx`, `div.full`, `sqrt.approx`, and
//!   the unary `exp2`, `log2`, `sin`, `cos`, `rsqrt` and Float32 `rcp`, which are emitted as
//!   them), which the simulator computes exactly and the device approximates: a few units in
//!   the last place, and far more outside the range the PTX ISA bounds the error in (`sin`
//!   and `cos` of large arguments);
//! * `mma.sync` on a GPU whose tensor cores the simulator's model
//!   ([`SimOptions::mma_model`](crate::sim::SimOptions::mma_model), or `CUTE_RS_SIM_MMA`) is
//!   not of: how products and partial sums are cut and rounded, and where an intermediate sum
//!   overflows (an infinity on one side can be a NaN or a finite value on the other). The
//!   default model reproduces an RTX 2000 Ada's results exactly, `CUTE_RS_SIM_MMA=hopper`
//!   an H100's (FP8 included, which `ptxas` expands for sm_90 into Float16 MMAs), and
//!   `CUTE_RS_SIM_MMA=blackwell` a B200's (whose `mma.sync` gives the H100's results);
//! * the same for `wgmma`, which the Hopper model sums as an H100 does and the other models in
//!   the order of K in Float32, and for `tcgen05.mma`, which the Blackwell model sums as a B200
//!   does (the block-scaled kinds excepted) and the other models in the order of K;
//! * which of two NaN operands a Float64 instruction returns, which follows the order the
//!   compiled code gives them;
//! * the payload of a NaN that LLVM computes when it compiles the kernel rather than the
//!   device running an instruction: an operation with a constant NaN operand, `min(x, x)`, a
//!   conversion followed by its inverse;
//! * values LLVM leaves undefined (poison): a float converted to an integer type whose range
//!   it is outside of, or NaN converted to an integer (the simulator gives the saturated
//!   value, and zero for NaN, as `cvt.rzi` does), the signed division of the most negative
//!   value by -1 (the simulator wraps; LLVM may drop the store of the result), and everything
//!   computed from such a value;
//! * code that the driver's compiler or LLVM compiles to something other than what its PTX
//!   or LLVM IR defines (`verdict` in `tests/random_kernels/triage.rs` lists the patterns
//!   seen, each a `toolchain:` class), such as `abs.f32` followed by `cvt.f64.f32`, where the
//!   device's NaN keeps its sign and payload.

use crate::diagnostics::ShownFile;
use std::cell::RefCell;
use std::collections::HashSet;
use std::io::Write;
use std::panic::Location;
use std::sync::{Mutex, OnceLock, mpsc};
use std::time::Duration;

use super::CudaContext;
use crate::ir::DType;
use crate::sim::{KernelArg, LaunchConfig};
use crate::{CompileOptions, Kernel, Toolchain};

/// The environment variable naming the log file; the check is off without it.
pub const ENV: &str = "CUTE_RS_CROSSCHECK_GPU";

fn log_path() -> Option<&'static str> {
    static PATH: OnceLock<Option<String>> = OnceLock::new();
    PATH.get_or_init(|| std::env::var(ENV).ok().filter(|s| !s.is_empty())).as_deref()
}

/// The arguments as they are now, if the check is on.
pub(crate) fn snapshot(args: &[KernelArg]) -> Option<Vec<KernelArg>> {
    log_path().map(|_| args.to_vec())
}

fn log(line: &str) {
    static LOCK: Mutex<()> = Mutex::new(());
    let Some(path) = log_path() else { return };
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{line}");
    }
}

fn toolchain() -> Option<&'static Toolchain> {
    static TOOLCHAIN: OnceLock<Option<Toolchain>> = OnceLock::new();
    TOOLCHAIN.get_or_init(Toolchain::discover).as_ref()
}

/// `CUTE_RS_CROSSCHECK_TIMEOUT`: the seconds a launch may take (60 without it; 0 for no limit).
fn time_limit() -> Option<Duration> {
    static LIMIT: OnceLock<Option<Duration>> = OnceLock::new();
    *LIMIT.get_or_init(|| {
        let seconds = std::env::var("CUTE_RS_CROSSCHECK_TIMEOUT").ok().and_then(|s| s.trim().parse::<f64>().ok());
        Some(seconds.unwrap_or(60.0)).filter(|s| *s > 0.0).and_then(|s| Duration::try_from_secs_f64(s).ok())
    })
}

/// Calls `late` from another thread unless it is dropped within `limit`.
struct Watch {
    _armed: mpsc::Sender<()>,
}

fn watch(limit: Option<Duration>, late: impl FnOnce() + Send + 'static) -> Option<Watch> {
    let limit = limit?;
    let (armed, dropped) = mpsc::channel::<()>();
    let waiting = move || {
        if dropped.recv_timeout(limit) == Err(mpsc::RecvTimeoutError::Timeout) {
            late()
        }
    };
    std::thread::Builder::new().name("crosscheck-watch".into()).spawn(waiting).ok()?;
    Some(Watch { _armed: armed })
}

/// The tags of the `HANG` lines of a log.
fn hung_tags(log: &str) -> HashSet<String> {
    log.lines()
        .filter_map(|l| l.strip_prefix("HANG ")?.split_once(HANG_SUFFIX))
        .map(|(tag, _)| tag.to_string())
        .collect()
}

const HANG_SUFFIX: &str = ": no answer";

/// The kernels an earlier run into this log got no answer from.
fn hung_before() -> &'static HashSet<String> {
    static HUNG: OnceLock<HashSet<String>> = OnceLock::new();
    HUNG.get_or_init(|| hung_tags(&log_path().and_then(|p| std::fs::read_to_string(p).ok()).unwrap_or_default()))
}

/// The device is still running `tag` after `limit`. A running kernel cannot be cancelled and
/// everything launched after it waits behind it, so the process ends.
fn give_up(tag: &str, limit: Duration) -> ! {
    let seconds = limit.as_secs_f64();
    log(&format!("HANG {tag}{HANG_SUFFIX} from the device in {seconds} s"));
    eprintln!(
        "cute-rs: the device gave no answer for {tag} in {seconds} s (CUTE_RS_CROSSCHECK_TIMEOUT). A running \
         kernel cannot be cancelled, so this process ends; a second run into the same log skips this kernel."
    );
    std::process::abort()
}

thread_local! {
    /// This thread's handle on device 0's primary context.
    static CONTEXT: RefCell<Option<Result<CudaContext, String>>> = const { RefCell::new(None) };
}

/// Run `kernel` on the device with `before` (the arguments before the simulation) and log how
/// its buffers compare with `sim` (the arguments after it).
pub(crate) fn run(kernel: &Kernel, cfg: LaunchConfig, before: Vec<KernelArg>, sim: &[KernelArg], at: &Location<'_>) {
    let thread = std::thread::current();
    let tag = format!("{} [{}] {}:{}", kernel.name(), thread.name().unwrap_or("?"), at.shown_file(), at.line());
    if let Some(dir) = replay_dir() {
        return replay(dir, kernel.name(), &tag, &before, sim);
    }
    if hung_before().contains(&tag) {
        return log(&format!("SKIP {tag}: no answer from the device in an earlier run (its HANG line in this log)"));
    }
    let Some(toolchain) = toolchain() else { return log(&format!("SKIP {tag}: no mlir-opt")) };
    CONTEXT.with(|slot| {
        let mut slot = slot.borrow_mut();
        let ctx = match slot.get_or_insert_with(|| CudaContext::new(0).map_err(|e| e.to_string())) {
            Ok(ctx) => ctx,
            Err(e) => return log(&format!("SKIP {tag}: no device: {e}")),
        };
        let Some(device) = ctx.arch() else { return log(&format!("SKIP {tag}: the device is older than sm_80")) };
        // A kernel with a target of its own is compiled for it, and the driver compiles that
        // PTX for this device at load time. An older baseline target runs on a newer device;
        // an architecture-specific one (`sm_90a`) runs on its own chip only.
        let arch = match kernel.target() {
            Some(target) if target == device || (!target.is_arch_specific() && target.sm() <= device.sm()) => target,
            Some(target) => return log(&format!("SKIP {tag}: built for {target}, the device is {device}")),
            None => device,
        };
        let options = CompileOptions::new().gpu_arch(arch).fp_contract(false);
        // An `mlir-opt` too old for the NVVM form of an instruction (the FP8 `mma.sync`)
        // compiles it as inline PTX instead.
        let compiled = match kernel
            .compile_with(toolchain, &options)
            .or_else(|e| kernel.compile_with(toolchain, &options.clone().mma_inline_ptx(true)).map_err(|_| e))
        {
            Ok(compiled) => compiled,
            Err(e) => return log(&format!("SKIP {tag}: compile for {arch}: {}", first_line(&e.to_string()))),
        };
        let function = match ctx.load(&compiled) {
            Ok(function) => function,
            Err(e) => return log(&format!("SKIP {tag}: load: {}", first_line(&e.to_string()))),
        };
        let inputs = dump_dir().map(|_| before.clone());
        let mut gpu = before;
        // One launch at a time (they queue on the device's default stream anyway), so the
        // kernel a time limit names is the one the device is running.
        static LAUNCH: Mutex<()> = Mutex::new(());
        let launched = {
            let _one = LAUNCH.lock().unwrap_or_else(|e| e.into_inner());
            log(&format!("RUN  {tag}"));
            let limit = time_limit();
            let late = tag.clone();
            let _watch = watch(limit, move || give_up(&late, limit.unwrap_or_default()));
            ctx.launch(kernel, &function, cfg, &mut gpu)
        };
        if let Err(e) = launched {
            return log(&format!("FAIL {tag}: launch: {}", first_line(&e.to_string())));
        }
        match compare(&gpu, sim) {
            None => {
                let saved = inputs.filter(|_| dump_all()).and_then(|inputs| dump(kernel.name(), &inputs, &gpu, sim));
                log(&format!("SAME {tag}{}", saved.map(|s| format!(" [saved {s}]")).unwrap_or_default()))
            }
            Some(diff) => {
                let saved = inputs.and_then(|inputs| dump(kernel.name(), &inputs, &gpu, sim));
                log(&format!("DIFF {tag}: {diff}{}", saved.map(|s| format!(" [saved {s}]")).unwrap_or_default()));
            }
        }
    });
}

/// `CUTE_RS_CROSSCHECK_DUMP`: a directory that receives, for each kernel that differs, the
/// buffers before the run (`in`), after the device (`gpu`) and after the simulator (`sim`), as
/// raw little-endian files `<n>_<kernel>.arg<i>.<in|gpu|sim>.bin`.
fn dump_dir() -> Option<&'static str> {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var("CUTE_RS_CROSSCHECK_DUMP").ok().filter(|s| !s.is_empty())).as_deref()
}

/// `CUTE_RS_CROSSCHECK_DUMP_ALL`: save the runs that gave the simulator's buffers as well.
fn dump_all() -> bool {
    static ALL: OnceLock<bool> = OnceLock::new();
    *ALL.get_or_init(|| std::env::var("CUTE_RS_CROSSCHECK_DUMP_ALL").is_ok_and(|s| !s.is_empty() && s != "0"))
}

fn dump(kernel: &str, inputs: &[KernelArg], gpu: &[KernelArg], sim: &[KernelArg]) -> Option<String> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = dump_dir()?;
    std::fs::create_dir_all(dir).ok()?;
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let stem = format!("{}_{n}_{kernel}", std::process::id());
    for (i, ((before, g), s)) in inputs.iter().zip(gpu).zip(sim).enumerate() {
        if s.buffer_type().is_none() {
            continue;
        }
        for (what, arg) in [("in", before), ("gpu", g), ("sim", s)] {
            std::fs::write(format!("{dir}/{stem}.arg{i}.{what}.bin"), arg.to_bytes()).ok()?;
        }
    }
    Some(stem)
}

/// `CUTE_RS_CROSSCHECK_REPLAY`: a directory of buffers saved by `CUTE_RS_CROSSCHECK_DUMP` on a
/// machine with a GPU. With it set no device is used: a simulated kernel that has a saved run
/// with the same inputs is compared with what the device gave then.
fn replay_dir() -> Option<&'static str> {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var("CUTE_RS_CROSSCHECK_REPLAY").ok().filter(|s| !s.is_empty())).as_deref()
}

/// The saved runs in `dir`, by kernel name: the stems `<pid>_<n>_<kernel>` of their files.
fn recorded(dir: &'static str) -> &'static std::collections::HashMap<String, Vec<String>> {
    static INDEX: OnceLock<std::collections::HashMap<String, Vec<String>>> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut index: std::collections::HashMap<String, Vec<String>> = Default::default();
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let file = entry.file_name().to_string_lossy().into_owned();
            let Some((stem, rest)) = file.split_once(".arg") else { continue };
            let mut parts = stem.splitn(3, '_');
            let (Some(_), Some(_), Some(kernel)) = (parts.next(), parts.next(), parts.next()) else { continue };
            if rest.ends_with(".gpu.bin") {
                let stems = index.entry(kernel.to_string()).or_default();
                if !stems.iter().any(|s| s == stem) {
                    stems.push(stem.to_string());
                }
            }
        }
        index
    })
}

/// Compare `sim` with the device's saved buffers of a run of `kernel` on the inputs `before`.
fn replay(dir: &'static str, kernel: &str, tag: &str, before: &[KernelArg], sim: &[KernelArg]) {
    let Some(stems) = recorded(dir).get(kernel) else { return };
    let read = |stem: &str, i: usize, what: &str| std::fs::read(format!("{dir}/{stem}.arg{i}.{what}.bin")).ok();
    let buffers: Vec<usize> = (0..sim.len()).filter(|&i| sim[i].buffer_type().is_some()).collect();
    let same_inputs =
        |stem: &str| buffers.iter().all(|&i| read(stem, i, "in").is_some_and(|b| b == before[i].to_bytes()));
    let Some(stem) = stems.iter().find(|stem| same_inputs(stem)) else {
        return log(&format!("NONE {tag}: {} saved runs, none with these inputs", stems.len()));
    };
    let mut gpu = sim.to_vec();
    for &i in &buffers {
        match read(stem, i, "gpu") {
            Some(bytes) if bytes.len() == sim[i].to_bytes().len() => gpu[i].set_from_bytes(&bytes),
            _ => return log(&format!("NONE {tag}: the saved run {stem} lacks argument {i}")),
        }
    }
    match compare(&gpu, sim) {
        None => log(&format!("SAME {tag} (saved {stem})")),
        Some(diff) => log(&format!("DIFF {tag} (saved {stem}): {diff}")),
    }
}

fn first_line(text: &str) -> String {
    text.lines().next().unwrap_or("").chars().take(300).collect()
}

/// A description of the first buffer that differs, or `None` if every buffer is the same.
fn compare(gpu: &[KernelArg], sim: &[KernelArg]) -> Option<String> {
    let mut out: Vec<String> = Vec::new();
    for (i, (g, s)) in gpu.iter().zip(sim).enumerate() {
        let Some((elem, len)) = s.buffer_type() else { continue };
        let (gb, sb) = (g.to_bytes(), s.to_bytes());
        if gb == sb {
            continue;
        }
        let width = (sb.len() / len.max(1)).max(1);
        let differing: Vec<usize> =
            (0..len).filter(|&e| gb.get(e * width..(e + 1) * width) != sb.get(e * width..(e + 1) * width)).collect();
        let first = differing.first().copied().unwrap_or(0);
        let hex = |b: &[u8]| b.iter().rev().map(|x| format!("{x:02x}")).collect::<String>();
        let slice = |b: &[u8]| b.get(first * width..(first + 1) * width).map(hex).unwrap_or_default();
        let mut text = format!(
            "arg {i} ({elem}): {} of {len} differ, first at {first}: gpu 0x{} sim 0x{}",
            differing.len(),
            slice(&gb),
            slice(&sb)
        );
        if let Some((abs, rel)) = float_gap(elem, &gb, &sb, &differing, width) {
            text.push_str(&format!(", max abs {abs:.3e} rel {rel:.3e}"));
        }
        out.push(text);
    }
    (!out.is_empty()).then(|| out.join("; "))
}

/// The largest absolute and relative difference over `differing`, for the float types read here.
fn float_gap(elem: DType, gpu: &[u8], sim: &[u8], differing: &[usize], width: usize) -> Option<(f64, f64)> {
    let read: fn(&[u8]) -> f64 = match (elem, width) {
        (DType::F32, 4) => |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64,
        (DType::F64, 8) => |b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        (DType::F16, 2) => |b| crate::F16(u16::from_le_bytes([b[0], b[1]])).to_f32() as f64,
        (DType::BF16, 2) => |b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16) as f64,
        _ => return None,
    };
    let (mut abs, mut rel) = (0.0f64, 0.0f64);
    for &e in differing {
        let (g, s) = (read(&gpu[e * width..(e + 1) * width]), read(&sim[e * width..(e + 1) * width]));
        let d = (g - s).abs();
        if d.is_nan() {
            // One side is NaN and the other is not (two NaNs with different payloads count too).
            return Some((f64::NAN, f64::NAN));
        }
        abs = abs.max(d);
        rel = rel.max(d / s.abs().max(f64::MIN_POSITIVE));
    }
    Some((abs, rel))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_watch_calls_only_after_its_limit() {
        let (tx, rx) = mpsc::channel();
        let late = tx.clone();
        let kept = watch(Some(Duration::from_millis(20)), move || late.send("late").unwrap());
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)), Ok("late"));
        drop(kept);
        // Dropped in time, the watching thread ends and drops its sender unused.
        drop(watch(Some(Duration::from_secs(3600)), move || tx.send("late").unwrap()));
        assert_eq!(rx.recv_timeout(Duration::from_secs(10)), Err(mpsc::RecvTimeoutError::Disconnected));
        assert!(watch(None, || unreachable!()).is_none());
    }

    #[test]
    fn hang_lines_name_the_kernels_to_skip() {
        let log = "RUN  a [t::one] tests/x.rs:3\nSAME a [t::one] tests/x.rs:3\nRUN  b [t::two] tests/x.rs:9\n\
                   HANG b [t::two] tests/x.rs:9: no answer from the device in 60 s\nSKIP c [t] tests/x.rs:12: load: x\n";
        assert_eq!(hung_tags(log), HashSet::from(["b [t::two] tests/x.rs:9".to_string()]));
    }
}
