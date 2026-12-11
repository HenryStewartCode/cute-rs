// SPDX-License-Identifier: MIT OR Apache-2.0

//! Which N a tcgen05 MMA takes, where the libraries disagree: a probe for a B200 (sm_100a).
//!
//! The instruction descriptor is a register operand, so whether a shape runs is the hardware's
//! answer, not the assembler's, and the libraries' static checks are their authors' reading of
//! it. cute-rs refuses some shapes when a kernel is built, so this probe issues each MMA as
//! hand-written PTX (`inline_ptx_effect`) with a hand-made instruction descriptor
//! (`prims::Tcgen05InstrDesc::build`, which checks only that the fields fit) and hand-made
//! shared-memory descriptors (the PTX ISA's canonical layouts without swizzle).
//!
//! Each case is one MMA (K of one instruction) with A's row `r` = `(1, 8, 0, ...)` and B's row
//! `j` = `(j % 8 + 1, j / 8 + 1, 0, ...)`, so column `j` of D is `j + 9` in every row. B has
//! 16 to 24 rows past N, holding the same pattern, and every TMEM column the probe reads (64)
//! starts as 0xffffffff in all 128 lanes. A shape the hardware takes as given writes columns
//! `0..N` of D's lanes with `j + 9` and nothing else; an N read as another value writes fewer
//! columns or more, with the values of those columns. Verdicts: **accepted** (exactly that),
//! **wrong result** (the columns written and the first difference are printed), **faulted**
//! (the launch failed; the message is printed), **refused by the JIT** or **by the toolchain**
//! (the PTX did not load or did not compile). With `ptxas` on `PATH` (or in
//! `/usr/local/cuda/bin`) each case is also assembled for sm_100a and `ptxas`'s answer printed.
//!
//! The disputed cases (one CTA, A K-major; "yes" takes the shape), with what a B200 did on
//! 2026-12-01:
//!
//! | Case | Form | N | CuTe DSL 4.8.1 | C++ CuTe 4.8.1 | B200 |
//! | --- | --- | --- | --- | --- | --- |
//! | `i8_m128_n24` | `.kind::i8`, B K-major, M = 128 | 24 | yes | no | runs |
//! | `i8_m64_n24` | the same, M = 64 | 24 | yes | no | runs |
//! | `i8_m128_n40` | the same, M = 128 | 40 | yes | no | faults |
//! | `i8_m128_n8_bmn` | `.kind::i8`, B MN-major | 8 | no | yes | faults |
//! | `f8f6f4_m128_n24_bmn` | `.kind::f8f6f4` E4M3, B MN-major | 24 | no | no | faults |
//! | `f16_ts_m128_n24` | `.kind::f16`, A in tensor memory, M = 128 | 24 | yes | no | runs |
//! | `f16_ts_m128_n8` | the same | 8 | yes | no | runs |
//! | `mxf8f6f4_m128_n24_bmn` | `.kind::mxf8f6f4.block_scale` E4M3, B MN-major, factors 1 | 24 | yes | yes | faults |
//!
//! "Faults" is `CUDA_ERROR_ILLEGAL_INSTRUCTION` at the launch (`ptxas` assembles every case:
//! the descriptor is a register). The neighbours, added to find the rules, are in [`CASES`].
//! The rules they give, each from the cases listed (one CTA, N up to 64, the D columns the
//! probe reads):
//!
//! * `.kind::i8`, B K-major: N of 8, 16, 24 or 32, and above 32 a multiple of 16 (M = 128:
//!   8, 16, 24, 32, 48 and 64 run, 40 and 56 fault; M = 64: 8, 24 and 48 run, 40 faults).
//! * An 8-bit MN-major B (`.kind::i8`, `f8f6f4`, `mxf8f6f4`): N a multiple of 16 (16, 32 and
//!   48 run; 8, 24 and 40 fault; M = 64 too, `f8f6f4_m64_n24_bmn`).
//! * Otherwise N in steps of 8: `.kind::f8f6f4` and `mxf8f6f4` with a K-major B (24, 40),
//!   `.kind::f16` with A in tensor memory (8, 24, 40) or a 16-bit MN-major B (8, 24).
//!
//! So the device sides with CuTe DSL on `i8_m128_n24`, `i8_m64_n24`, `i8_m128_n8_bmn` and both
//! `f16_ts` shapes, with C++ CuTe on `i8_m128_n40`, with both on `f8f6f4_m128_n24_bmn`, and
//! with neither on `mxf8f6f4_m128_n24_bmn`. The block-scaled reference is right: the same
//! hand-written `.kind::mxf8f6f4.block_scale` runs with a K-major B at N = 24 and an MN-major B
//! at N = 16. cute-rs's atom and `prims` take exactly the shapes the device ran
//! ([`cute_rs_takes_what_the_device_does`]); a CTA pair's steps (16, 32 with an 8-bit
//! MN-major B) have not run on a device.
//!
//! On the simulator, [`the_simulator_runs_the_cases_prims_take`] runs every case the device
//! ran (except the block-scaled ones) through `prims::tcgen05_mma` with the same descriptors
//! (so the hand-made encodings are the ones the simulator decodes) and gets "accepted"; the
//! shapes the device faults on are refused when the kernel is built. [`the_raw_kernels_compile`]
//! checks that each hand-written MMA reaches the PTX (made by the local `mlir-opt`; assembled
//! where a `ptxas` is on the machine).
//!
//! ```text
//! CUTE_RS_EXPECT_SM=100 CUTE_RS_PROBE_OUT=dir cargo test --release --features cuda \
//!     --test gpu_tcgen05_n_steps -- --ignored --nocapture
//! ```
//!
//! The device test runs each case in a process of its own (a fault leaves the CUDA context
//! unusable), the binary running itself with `CUTE_RS_PROBE_CASE=<case>`, prints one line per
//! case and fails if a verdict differs from [`CASES`]; with `CUTE_RS_PROBE_OUT` it also writes
//! them to `dir/n_steps.txt`.

#[cfg(feature = "cuda")]
#[path = "support/gpu_device.rs"]
mod gpu_device;

use cute_rs::prelude::*;
use cute_rs::prims::*;
use cute_rs::tcgen05::{
    self, BlackwellMmaF16BF16Op, Ld32x32bOp, MmaF8F6F4Op, MmaI8Op, MmaMXF8F6F4Op, MmaNumberOfBlocksInvolved,
    TMEM_or_SMEM,
};
use cute_rs::tcgen05::{Repetition, St32x32bOp};

const LANE: i32 = 1 << 16;
/// TMEM columns allocated (D from column 0, the staged image at `A_COL`).
const COLS: usize = 512;
/// TMEM columns: A (A in tensor memory, 8 words), then SFA and SFB (4 words each).
const A_COL: usize = 384;
const SFA_COL: usize = 392;
const SFB_COL: usize = 396;
/// Words per lane of the staged TMEM image (A, SFA, SFB).
const TIN: usize = 16;
/// Shared memory: A at 0, B at `B_OFF`.
const B_OFF: usize = 4096;
const SMEM: usize = 16384;
const SENTINEL: u32 = 0xffff_ffff;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    F16,
    I8,
    F8F6F4,
    Mxf8f6f4,
}

impl Kind {
    fn ptx(self) -> &'static str {
        match self {
            Kind::F16 => "f16",
            Kind::I8 => "i8",
            Kind::F8F6F4 => "f8f6f4",
            Kind::Mxf8f6f4 => "mxf8f6f4",
        }
    }
    /// Bytes per operand element.
    fn bytes(self) -> usize {
        if self == Kind::F16 { 2 } else { 1 }
    }
    /// K of one instruction (32 bytes).
    fn k(self) -> usize {
        32 / self.bytes()
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    name: &'static str,
    kind: Kind,
    m: usize,
    n: usize,
    a_tmem: bool,
    b_mn: bool,
    /// `cta_group::2` (M = 256: each CTA 128 rows of A and D, half of B's rows).
    pair: bool,
    /// A B200 ran it as given (2026-12-01); otherwise it faulted with an illegal instruction.
    /// cute-rs's atom and `prims` take exactly these shapes ([`cute_rs_takes_what_the_device_does`]).
    device: bool,
    /// A disputed case, or a neighbour (the device test's label).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    disputed: bool,
}

const fn case(name: &'static str, kind: Kind, m: usize, n: usize, a_tmem: bool, b_mn: bool, device: bool) -> Case {
    Case { name, kind, m, n, a_tmem, b_mn, pair: false, device, disputed: false }
}

/// A CTA pair's M = 256 case.
const fn pair(name: &'static str, kind: Kind, n: usize, b_mn: bool, device: bool) -> Case {
    Case { pair: true, ..case(name, kind, 256, n, false, b_mn, device) }
}

/// Whether B's pattern is inexact in the case's type (E4M3 past column 127).
fn inexact(c: &Case) -> bool {
    matches!(c.kind, Kind::F8F6F4 | Kind::Mxf8f6f4) && c.n > 128
}

/// The CTAs of the case.
fn ctas(c: &Case) -> usize {
    if c.pair { 2 } else { 1 }
}

/// The D columns written with the sentinel and read back: N and at least 8 more.
fn out_cols(c: &Case) -> usize {
    (c.n + 8).max(64)
}

const fn disputed(c: Case) -> Case {
    Case { disputed: true, ..c }
}

const CASES: &[Case] = &[
    disputed(case("i8_m128_n24", Kind::I8, 128, 24, false, false, true)),
    disputed(case("i8_m64_n24", Kind::I8, 64, 24, false, false, true)),
    disputed(case("i8_m128_n40", Kind::I8, 128, 40, false, false, false)),
    disputed(case("i8_m128_n8_bmn", Kind::I8, 128, 8, false, true, false)),
    disputed(case("f8f6f4_m128_n24_bmn", Kind::F8F6F4, 128, 24, false, true, false)),
    disputed(case("f16_ts_m128_n24", Kind::F16, 128, 24, true, false, true)),
    disputed(case("f16_ts_m128_n8", Kind::F16, 128, 8, true, false, true)),
    disputed(case("mxf8f6f4_m128_n24_bmn", Kind::Mxf8f6f4, 128, 24, false, true, false)),
    case("i8_m128_n16", Kind::I8, 128, 16, false, false, true),
    case("i8_m128_n48", Kind::I8, 128, 48, false, false, true),
    case("i8_m128_n16_bmn", Kind::I8, 128, 16, false, true, true),
    case("f8f6f4_m128_n16_bmn", Kind::F8F6F4, 128, 16, false, true, true),
    case("f16_ts_m128_n32", Kind::F16, 128, 32, true, false, true),
    case("f16_ss_m128_n24", Kind::F16, 128, 24, false, false, true),
    // Added on 2026-12-01 to find the rules.
    case("i8_m128_n8", Kind::I8, 128, 8, false, false, true),
    case("i8_m128_n32", Kind::I8, 128, 32, false, false, true),
    case("i8_m128_n56", Kind::I8, 128, 56, false, false, false),
    case("i8_m128_n64", Kind::I8, 128, 64, false, false, true),
    case("i8_m64_n8", Kind::I8, 64, 8, false, false, true),
    case("i8_m64_n40", Kind::I8, 64, 40, false, false, false),
    case("i8_m64_n48", Kind::I8, 64, 48, false, false, true),
    case("i8_m128_n24_bmn", Kind::I8, 128, 24, false, true, false),
    case("i8_m128_n32_bmn", Kind::I8, 128, 32, false, true, true),
    case("i8_m128_n48_bmn", Kind::I8, 128, 48, false, true, true),
    case("f8f6f4_m128_n24", Kind::F8F6F4, 128, 24, false, false, true),
    case("f8f6f4_m128_n40", Kind::F8F6F4, 128, 40, false, false, true),
    case("f8f6f4_m128_n8_bmn", Kind::F8F6F4, 128, 8, false, true, false),
    case("f8f6f4_m128_n32_bmn", Kind::F8F6F4, 128, 32, false, true, true),
    case("f8f6f4_m128_n40_bmn", Kind::F8F6F4, 128, 40, false, true, false),
    case("f8f6f4_m64_n24_bmn", Kind::F8F6F4, 64, 24, false, true, false),
    case("mxf8f6f4_m128_n24", Kind::Mxf8f6f4, 128, 24, false, false, true),
    case("mxf8f6f4_m128_n16_bmn", Kind::Mxf8f6f4, 128, 16, false, true, true),
    case("mxf8f6f4_m128_n40_bmn", Kind::Mxf8f6f4, 128, 40, false, true, false),
    case("f16_ss_m128_n8_bmn", Kind::F16, 128, 8, false, true, true),
    case("f16_ss_m128_n24_bmn", Kind::F16, 128, 24, false, true, true),
    case("f16_ts_m128_n40", Kind::F16, 128, 40, true, false, true),
    // N above 64 (2026-12-01, second run).
    case("i8_m128_n72", Kind::I8, 128, 72, false, false, false),
    case("i8_m128_n80", Kind::I8, 128, 80, false, false, true),
    case("i8_m128_n248", Kind::I8, 128, 248, false, false, false),
    case("i8_m128_n256", Kind::I8, 128, 256, false, false, true),
    case("i8_m64_n256", Kind::I8, 64, 256, false, false, true),
    case("i8_m128_n240_bmn", Kind::I8, 128, 240, false, true, true),
    case("i8_m128_n248_bmn", Kind::I8, 128, 248, false, true, false),
    case("f8f6f4_m128_n248", Kind::F8F6F4, 128, 248, false, false, true),
    case("f8f6f4_m128_n248_bmn", Kind::F8F6F4, 128, 248, false, true, false),
    case("f8f6f4_m128_n256_bmn", Kind::F8F6F4, 128, 256, false, true, true),
    case("mxf8f6f4_m128_n248", Kind::Mxf8f6f4, 128, 248, false, false, true),
    case("mxf8f6f4_m128_n240_bmn", Kind::Mxf8f6f4, 128, 240, false, true, true),
    case("mxf8f6f4_m128_n248_bmn", Kind::Mxf8f6f4, 128, 248, false, true, false),
    case("f16_ss_m128_n248", Kind::F16, 128, 248, false, false, true),
    case("f16_ss_m128_n256", Kind::F16, 128, 256, false, false, true),
    case("f16_ss_m128_n248_bmn", Kind::F16, 128, 248, false, true, true),
    case("f16_ts_m128_n248", Kind::F16, 128, 248, true, false, true),
    case("f16_ss_m64_n248", Kind::F16, 64, 248, false, false, true),
    // CTA pairs, M = 256 (2026-12-01, second run).
    pair("f16_pair_n16", Kind::F16, 16, false, true),
    pair("f16_pair_n24", Kind::F16, 24, false, false),
    pair("f16_pair_n40", Kind::F16, 40, false, false),
    pair("f16_pair_n248", Kind::F16, 248, false, false),
    pair("f16_pair_n256", Kind::F16, 256, false, true),
    pair("f16_pair_n24_bmn", Kind::F16, 24, true, false),
    pair("i8_pair_n16", Kind::I8, 16, false, true),
    pair("i8_pair_n24", Kind::I8, 24, false, false),
    pair("i8_pair_n32", Kind::I8, 32, false, true),
    pair("i8_pair_n40", Kind::I8, 40, false, false),
    pair("i8_pair_n48", Kind::I8, 48, false, true),
    pair("i8_pair_n16_bmn", Kind::I8, 16, true, false),
    pair("i8_pair_n32_bmn", Kind::I8, 32, true, true),
    pair("i8_pair_n48_bmn", Kind::I8, 48, true, false),
    pair("f8f6f4_pair_n24", Kind::F8F6F4, 24, false, false),
    pair("f8f6f4_pair_n16_bmn", Kind::F8F6F4, 16, true, false),
    pair("f8f6f4_pair_n32_bmn", Kind::F8F6F4, 32, true, true),
    pair("f8f6f4_pair_n48_bmn", Kind::F8F6F4, 48, true, false),
    pair("mxf8f6f4_pair_n24", Kind::Mxf8f6f4, 24, false, false),
    pair("mxf8f6f4_pair_n16_bmn", Kind::Mxf8f6f4, 16, true, false),
    pair("mxf8f6f4_pair_n32_bmn", Kind::Mxf8f6f4, 32, true, true),
    pair("mxf8f6f4_pair_n48_bmn", Kind::Mxf8f6f4, 48, true, false),
];

/// The rows of B in each CTA's shared memory: its N (half of N for a pair) and 16 to 24 more
/// (a multiple of 16).
fn b_rows(c: &Case) -> usize {
    (c.n / ctas(c) + 16).next_multiple_of(16)
}

/// The byte offset of `(row, kbyte)` in a K-major tile without swizzle (the PTX ISA's
/// `((8,m),(T,2k)):((1T,SBO),(1,LBO))`, T = 16 bytes): LBO 128, SBO 256.
fn k_major(row: usize, kbyte: usize) -> usize {
    (row % 8) * 16 + (row / 8) * 256 + kbyte % 16 + (kbyte / 16) * 128
}

/// The byte offset of element `(mn, k)` (of `bytes` bytes) in an MN-major tile of `rows` rows
/// without swizzle (`((T,1,m),(8,k)):((1,T,SBO),(1T,LBO))`, T = 16 bytes of elements): SBO 128,
/// LBO 128 rows / T.
fn mn_major(mn: usize, k: usize, rows: usize, bytes: usize) -> usize {
    let t = 16 / bytes;
    (mn % t) * bytes + (mn / t) * 128 + (k % 8) * 16 + (k / 8) * 128 * (rows / t)
}

/// The descriptor fields of A and of B.
fn desc_fields(c: &Case) -> (Tcgen05SmemDescFields, Tcgen05SmemDescFields) {
    let k = Tcgen05SmemDescFields { leading_byte_offset: 128, stride_byte_offset: 256, ..Default::default() };
    let b = if c.b_mn {
        Tcgen05SmemDescFields {
            leading_byte_offset: (128 * b_rows(c) / (16 / c.kind.bytes())) as u32,
            stride_byte_offset: 128,
            ..Default::default()
        }
    } else {
        k
    };
    (k, b)
}

/// The code of the small integer `x` in the case's operand type.
fn code(kind: Kind, x: u32) -> u32 {
    match kind {
        Kind::F16 => F16::from_f32(x as f32).0 as u32,
        Kind::I8 => x,
        Kind::F8F6F4 | Kind::Mxf8f6f4 => F8E4M3FN::from_f32(x as f32).0 as u32,
    }
}

/// The shared-memory image of CTA `rank`: A `(M, K)` (its rows) at 0 and B `(rows, K)` at
/// `B_OFF`, row `r` of B holding B's row `rank N / 2 + r`.
fn smem_image(c: &Case, rank: usize) -> Vec<u8> {
    let mut img = vec![0u8; SMEM];
    let (bytes, kk) = (c.kind.bytes(), c.kind.k());
    let mut put = |at: usize, v: u32| img[at..at + bytes].copy_from_slice(&v.to_le_bytes()[..bytes]);
    if !c.a_tmem {
        for r in 0..c.m / ctas(c) {
            for (k, v) in [(0, 1), (1, 8)] {
                put(k_major(r, k * bytes), code(c.kind, v));
            }
        }
    }
    let rows = b_rows(c);
    for j in 0..rows {
        let g = (rank * c.n / 2 + j) as u32;
        for (k, v) in [(0, g % 8 + 1), (1, g / 8 + 1)] {
            let at = if c.b_mn { mn_major(j, k, rows, bytes) } else { k_major(j, k * bytes) };
            assert!(B_OFF + at < SMEM && k < kk);
            put(B_OFF + at, code(c.kind, v));
        }
    }
    img
}

/// The TMEM image, `TIN` words per lane: A (row `r` in lane `r`, its first two Float16 values
/// in the first word), then the scale factors (UE8M0 1.0 in every byte).
fn tmem_image(c: &Case) -> Vec<u32> {
    let mut w = vec![0u32; 128 * TIN];
    for lane in 0..128 {
        if c.a_tmem && lane < c.m {
            w[lane * TIN] = code(Kind::F16, 1) | code(Kind::F16, 8) << 16;
        }
        for s in 8..16 {
            w[lane * TIN + s] = 0x7f7f_7f7f;
        }
    }
    w
}

/// The instruction descriptor (D Float32, or Int32 for `.kind::i8`).
fn idesc(c: &Case) -> u32 {
    let b_major = if c.b_mn { MN_Major_Or_K_Major::MN_Major } else { MN_Major_Or_K_Major::K_Major };
    let (m, n) = (c.m as u32, c.n as u32);
    if c.kind == Kind::Mxf8f6f4 {
        let f = Tcgen05MxInstrDescFields { b_major, m, n, ..Default::default() };
        return Tcgen05MxInstrDesc::build(&f).unwrap().bits().as_static().unwrap();
    }
    let (c_format, format) = match c.kind {
        Kind::F16 => (Tcgen05OutputFormat::F32, Tcgen05InputFormat::F16),
        Kind::I8 => (Tcgen05OutputFormat::S32, Tcgen05InputFormat::S8),
        _ => (Tcgen05OutputFormat::F32, Tcgen05InputFormat::E4M3),
    };
    let f =
        Tcgen05InstrDescFields { c_format, a_format: format, b_format: format, b_major, n, m, ..Default::default() };
    Tcgen05InstrDesc::build(&f).unwrap().bits().as_static().unwrap()
}

/// The hand-written MMA: `$0` D's TMEM address, `$1` A's descriptor (or TMEM address), `$2`
/// B's descriptor, `$3` the instruction descriptor, `$4` enable-input-d, then the four
/// disable-output-lane words (zero) or SFA's and SFB's TMEM addresses.
fn template(c: &Case) -> String {
    let a = if c.a_tmem { "[$1]" } else { "$1" };
    // (A pair's disable-output-lane vector has eight words: the pair form leaves it out.)
    let rest = match (c.kind == Kind::Mxf8f6f4, c.pair) {
        (true, _) => "[$5], [$6], ",
        (false, false) => "{$5, $6, $7, $8}, ",
        (false, true) => "",
    };
    let scale = if c.kind == Kind::Mxf8f6f4 { ".block_scale" } else { "" };
    format!(
        "{{\n.reg .pred p;\nsetp.ne.b32 p, $4, 0;\ntcgen05.mma.cta_group::{}.kind::{}{scale} [$0], {a}, $2, $3, {rest}\
         p;\n}}",
        ctas(c),
        c.kind.ptx()
    )
}

/// The probe kernel of `c`: the MMA as hand-written PTX (`raw`), or through
/// `prims::tcgen05_mma` with the same operands (for the simulator).
fn probe_kernel(c: Case, raw: bool) -> Kernel {
    let name = format!("n_step_{}{}", c.name, if raw { "" } else { "_prims" });
    Kernel::builder(name).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let (v, oc) = (ctas(&c), out_cols(&c));
        let group = if c.pair { MmaNumberOfBlocksInvolved::TWO } else { MmaNumberOfBlocksInvolved::ONE };
        let img = global_parameter_tensor::<u32>("smem", Layout::col_major(v * SMEM / 4));
        let tin = global_parameter_tensor::<u32>("tin", Layout::col_major(128 * TIN));
        let out = global_parameter_tensor::<u32>("out", Layout::col_major(v * 128 * oc));
        let rank = if c.pair { block_idx_in_cluster() } else { Int32::from(0) };
        let sync = || {
            if c.pair {
                cluster_arrive();
                cluster_wait()
            } else {
                sync_threads()
            }
        };
        let sm = make_smem_tensor_aligned::<u32>(Layout::col_major(SMEM / 4), 1024);
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        let img0 = rank * (SMEM / 4) as i32;
        for_range(0, (SMEM / 4 / 128) as i32, 1, |j| sm.store(j * 128 + t, img.load(img0 + j * 128 + t)));
        fence_view_async_shared();
        let warp = make_warp_uniform(warp_idx());
        if_(warp.eq(0), || alloc_tmem(COLS as i32, &slot, c.pair.then_some(true), Arch::Sm100a));
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync();
        let w = warp % 4;
        let lane = w * 32 + lane_idx();
        let tm = retrieve_tmem_ptr::<u32>(16, &slot);
        let at = |col: usize, cols: usize| {
            make_tensor(
                tm.clone() + w * (32 * LANE) + col as i32,
                Layout::from_modes([Layout::new((cols, 32), (1, LANE as usize))]),
            )
        };
        for j in 0..oc / 8 {
            let frag = make_fragment::<u32>(8);
            for e in 0..8 {
                frag.store(e, Uint32::from(SENTINEL));
            }
            copy(&make_copy_atom::<u32>(St32x32bOp::new(Repetition::X8)), &frag, &at(8 * j, 8));
        }
        let frag = make_fragment::<u32>(TIN);
        for e in 0..TIN {
            frag.store(e, tin.load(lane * TIN as i32 + e as i32));
        }
        copy(&make_copy_atom::<u32>(St32x32bOp::new(Repetition::X16)), &frag, &at(A_COL, TIN));
        fence_view_async_tmem_store();
        sync();
        let base = tm.toint_i32();
        let s8 = sm.recast::<u8>().ptr();
        let (fa, fb) = desc_fields(&c);
        let adesc = Tcgen05SmemDesc::build(&s8, &fa).unwrap();
        let bdesc = Tcgen05SmemDesc::build(&(s8.clone() + B_OFF as i32), &fb).unwrap();
        let id = idesc(&c);
        if_(warp.eq(0) & rank.eq(0), || {
            if_(elect_one(), || {
                let d = base.to::<u32>();
                let a: AnyValue =
                    if c.a_tmem { (base + A_COL as i32).to::<u32>().into() } else { adesc.value().into() };
                if raw {
                    let zero = Uint32::from(0u32);
                    let mut inputs: Vec<AnyValue> =
                        vec![d.into(), a, bdesc.value().into(), Uint32::from(id).into(), zero.into()];
                    if c.kind == Kind::Mxf8f6f4 {
                        inputs.push((base + SFA_COL as i32).to::<u32>().into());
                        inputs.push((base + SFB_COL as i32).to::<u32>().into());
                    } else {
                        inputs.extend((0..4).map(|_| AnyValue::from(zero)));
                    }
                    inline_ptx_effect(&template(&c), &inputs);
                } else {
                    let kind = match c.kind {
                        Kind::F16 => Tcgen05MmaKind::F16,
                        Kind::I8 => Tcgen05MmaKind::I8,
                        Kind::F8F6F4 => Tcgen05MmaKind::F8F6F4,
                        Kind::Mxf8f6f4 => unreachable!("no dense block-scaled prims MMA"),
                    };
                    let a: MmaOperandA = if c.a_tmem { (base + A_COL as i32).into() } else { adesc.into() };
                    tcgen05_mma(kind, group, base, a, bdesc, id, false, Tcgen05MmaOptions::default());
                }
                tcgen05::commit(&mbar, c.pair.then(|| Int16::from(0b11i16)), group);
            })
        });
        sync_threads();
        mbarrier_wait(&mbar, 0);
        let row = rank * 128 + lane;
        for j in 0..oc / 8 {
            let frag = make_fragment::<u32>(8);
            copy(&make_copy_atom::<u32>(Ld32x32bOp::new(Repetition::X8)), &at(8 * j, 8), &frag);
            fence_view_async_tmem_load();
            for e in 0..8 {
                out.store(row * oc as i32 + (8 * j + e) as i32, frag.load(e));
            }
        }
        sync();
        if_(warp.eq(0), || {
            relinquish_tmem_alloc_permit(c.pair.then_some(true));
            dealloc_tmem(&tm, COLS as i32, c.pair.then_some(true), Arch::Sm100a)
        });
    })
}

/// The arguments of `c`'s kernel.
fn args(c: &Case) -> Vec<KernelArg> {
    let img: Vec<u8> = (0..ctas(c)).flat_map(|rank| smem_image(c, rank)).collect();
    let words: Vec<u32> = img.chunks(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    let out = vec![0u32; ctas(c) * 128 * out_cols(c)];
    vec![KernelArg::buffer(&words), KernelArg::buffer(&tmem_image(c)), KernelArg::buffer(&out)]
}

/// The launch of `c`: one CTA, or a cluster of two.
fn launch_config(c: &Case) -> LaunchConfig {
    if c.pair {
        LaunchConfig::new([2, 1, 1], [128, 1, 1]).with_cluster([2, 1, 1])
    } else {
        LaunchConfig::new([1, 1, 1], [128, 1, 1])
    }
}

/// The lane of row `r` of D (Layout D, or F for M = 64), and whether `lane` holds a row.
fn holds_row(c: &Case, lane: usize) -> bool {
    if c.m == 64 { lane % 32 < 16 } else { c.pair || lane < c.m }
}

/// D's `j + 9` in the accumulator's bits.
fn want(c: &Case, j: usize) -> u32 {
    if c.kind == Kind::I8 { (j + 9) as u32 } else { ((j + 9) as f32).to_bits() }
}

/// The verdict on the read-back TMEM words (`[lane * OUT + column]`).
fn verdict(c: &Case, got: &[u32]) -> String {
    let (out_n, lanes) = (out_cols(c), ctas(c) * 128);
    let expect = |lane: usize, col: usize| if holds_row(c, lane) && col < c.n { want(c, col) } else { SENTINEL };
    let mut first = None;
    let mut wrong = 0;
    for lane in 0..lanes {
        for col in 0..out_n {
            let g = got[lane * out_n + col];
            if g != expect(lane, col) {
                wrong += 1;
                first.get_or_insert((lane, col, g, expect(lane, col)));
            }
        }
    }
    let Some((lane, col, g, w)) = first else {
        return format!("accepted: columns 0 to {} of D's lanes written, nothing else", c.n - 1);
    };
    // The columns written in some lane, and those holding j + 9 in every lane of D.
    let written: Vec<usize> = (0..out_n).filter(|&col| (0..lanes).any(|l| got[l * out_n + col] != SENTINEL)).collect();
    let right = (0..out_n)
        .take_while(|&col| (0..lanes).filter(|&l| holds_row(c, l)).all(|l| got[l * out_n + col] == want(c, col)))
        .count();
    let ranges = |cols: &[usize]| -> String {
        let mut out: Vec<String> = Vec::new();
        let mut i = 0;
        while i < cols.len() {
            let mut j = i;
            while j + 1 < cols.len() && cols[j + 1] == cols[j] + 1 {
                j += 1;
            }
            out.push(if i == j { format!("{}", cols[i]) } else { format!("{}-{}", cols[i], cols[j]) });
            i = j + 1;
        }
        if out.is_empty() { "none".into() } else { out.join(",") }
    };
    format!(
        "wrong result: {wrong} of {} TMEM words differ; columns written in some lane: {}; columns 0 to {} hold j + 9 in \
         every lane of D (N = {}); first difference lane {lane} column {col}: {g:#010x}, want {w:#010x}",
        lanes * out_n,
        ranges(&written),
        right as i64 - 1,
        c.n
    )
}

/// cute-rs's atom and `prims` take exactly the shapes a B200 ran, and refuse those it faulted on.
#[test]
fn cute_rs_takes_what_the_device_does() {
    use MN_Major_Or_K_Major::{K_Major, MN_Major};
    let takes = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_ok();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    for c in CASES {
        let one = if c.pair { MmaNumberOfBlocksInvolved::TWO } else { MmaNumberOfBlocksInvolved::ONE };
        let src = if c.a_tmem { TMEM_or_SMEM::TMEM } else { TMEM_or_SMEM::SMEM };
        let bm = if c.b_mn { MN_Major } else { K_Major };
        let shape = (c.m, c.n);
        let atom = takes(&|| match c.kind {
            Kind::I8 => _ = MmaI8Op::new(DType::I8, shape, one, src, K_Major, bm),
            Kind::F16 => _ = BlackwellMmaF16BF16Op::new(DType::F16, DType::F32, shape, one, src, K_Major, bm),
            Kind::F8F6F4 => {
                _ = MmaF8F6F4Op::new(DType::F8E4M3FN, DType::F8E4M3FN, DType::F32, shape, one, src, K_Major, bm)
            }
            Kind::Mxf8f6f4 => _ = MmaMXF8F6F4Op::new(DType::F8E4M3FN, DType::F8E4M3FN, shape, one, src, K_Major, bm),
        });
        // `prims` have no dense block-scaled MMA: their `.kind::mxf8f6f4` descriptor checks the shape.
        let prims = if c.kind == Kind::Mxf8f6f4 {
            let (e4, sf, mn) = (DType::F8E4M3FN, DType::F8E8M0FNU, (c.m as u32, c.n as u32));
            Tcgen05MxInstrDesc::for_mma(e4, e4, sf, mn, one, K_Major, bm).is_ok()
        } else {
            takes(&|| _ = probe_kernel(*c, false))
        };
        assert_eq!((atom, prims), (c.device, c.device), "{}: (atom, prims) against the device", c.name);
    }
    std::panic::set_hook(hook);
}

/// Every case `prims` take runs on the simulator and gets the full N: the descriptors are the
/// ones the simulator decodes, and what the device says is compared with this.
#[test]
fn the_simulator_runs_the_cases_prims_take() {
    for c in CASES.iter().filter(|c| c.device && c.kind != Kind::Mxf8f6f4 && !inexact(c)) {
        let kernel = probe_kernel(*c, false);
        let mut a = args(c);
        kernel.simulate(launch_config(c), &mut a).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        let v = verdict(c, &a[2].to_vec::<u32>());
        assert!(v.starts_with("accepted"), "{}: {v}", c.name);
    }
}

/// Each hand-written MMA compiles to PTX holding its instruction (with the local `mlir-opt`),
/// and, where there is a `ptxas` (`PATH` or `/usr/local/cuda/bin`), `ptxas -arch=sm_100a`
/// assembles it.
#[test]
fn the_raw_kernels_compile() {
    let Some(tc) = Toolchain::discover() else {
        return eprintln!("no mlir-opt found (set CUTE_MLIR_OPT): the PTX was not made");
    };
    let options = CompileOptions::new().gpu_arch(Arch::Sm100a).fp_contract(false);
    for c in CASES {
        let ptx = probe_kernel(*c, true).compile_with(&tc, &options).unwrap_or_else(|e| panic!("{}: {e}", c.name));
        let line = format!("tcgen05.mma.cta_group::{}.kind::{}", ctas(c), c.kind.ptx());
        assert!(ptx.ptx().contains(&line), "{}: no `{line}` in the PTX", c.name);
        if let Some(answer) = ptxas(ptx.ptx(), c.name) {
            println!("{}: {answer}", c.name);
            assert_eq!(answer, "ptxas assembles it", "{}", c.name);
        }
    }
}

/// `ptxas`'s answer on `ptx` for sm_100a, if there is a `ptxas`.
fn ptxas(ptx: &str, name: &str) -> Option<String> {
    let dir = std::env::temp_dir().join(format!("cute-rs-n-steps-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let src = dir.join(format!("{name}.ptx"));
    std::fs::write(&src, ptx).ok()?;
    for exe in ["ptxas", "/usr/local/cuda/bin/ptxas"] {
        if let Ok(o) =
            std::process::Command::new(exe).arg("-arch=sm_100a").arg(&src).arg("-o").arg(dir.join("k.cubin")).output()
        {
            return Some(if o.status.success() {
                "ptxas assembles it".into()
            } else {
                format!("ptxas refuses it: {}", String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or(""))
            });
        }
    }
    None
}

/// One case on GPU 0: the line the parent collects.
#[cfg(feature = "cuda")]
fn run_case(dev: &gpu_device::Device, c: &Case) -> String {
    let kernel = probe_kernel(*c, true);
    let options = CompileOptions::new().gpu_arch(Arch::Sm100a).fp_contract(false);
    let compiled = match kernel.compile_with(&dev.tc, &options) {
        Ok(k) => k,
        Err(e) => return format!("refused by the toolchain: {e}"),
    };
    let assembler = ptxas(compiled.ptx(), c.name).map(|s| format!(" [{s}]")).unwrap_or_default();
    let function = match dev.ctx.load(&compiled) {
        Ok(f) => f,
        Err(e) => return format!("refused by the JIT: {e}{assembler}"),
    };
    let mut a = args(c);
    if let Err(e) = dev.ctx.launch(&kernel, &function, launch_config(c), &mut a) {
        return format!("faulted: {e}{assembler}");
    }
    format!("{}{assembler}", verdict(c, &a[2].to_vec::<u32>()))
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "a probe for a B200, run by hand"]
fn n_steps_on_a_b200() {
    if let Ok(name) = std::env::var("CUTE_RS_PROBE_CASE") {
        let c = CASES.iter().find(|c| c.name == name).unwrap_or_else(|| panic!("no case {name}"));
        let Some(dev) = gpu_device::device(10, "n_steps_on_a_b200") else { return };
        println!("NSTEP {} {}", c.name, run_case(&dev, c));
        return;
    }
    // Skips (or fails under CUTE_RS_EXPECT_SM=100) here, before spawning anything.
    if gpu_device::device(10, "n_steps_on_a_b200").is_none() {
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let mut lines = Vec::new();
    let mut differ = Vec::new();
    for c in CASES {
        let o = std::process::Command::new(&exe)
            .args(["n_steps_on_a_b200", "--exact", "--ignored", "--nocapture", "--test-threads", "1"])
            .env("CUTE_RS_PROBE_CASE", c.name)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&o.stdout);
        // The harness prints `test n_steps_on_a_b200 ... ` on the same line, before the verdict.
        let tag = format!("NSTEP {} ", c.name);
        let line = match stdout.lines().find_map(|l| l.split_once(&tag).map(|(_, v)| v)) {
            Some(v) => v.to_string(),
            None => {
                let stderr = String::from_utf8_lossy(&o.stderr);
                let last: Vec<&str> = stderr.lines().filter(|l| !l.trim().is_empty()).collect();
                format!(
                    "faulted (the process ended without a verdict): {}",
                    last[last.len().saturating_sub(3)..].join(" | ")
                )
            }
        };
        let who = if c.disputed { "disputed" } else { "neighbour" };
        let line = format!(
            "{:<24} {who:<9} kind::{} M={} N={} A {} B {}: {line}",
            c.name,
            c.kind.ptx(),
            c.m,
            c.n,
            if c.a_tmem { "TMEM" } else { "SMEM K" },
            if c.b_mn { "MN" } else { "K" }
        );
        // Past column 127 B's `j / 8 + 1` (17 to 34) is not exact in E4M3, so an 8-bit float
        // case of N above 128 that runs gives a wrong result: that it runs is the answer there.
        let as_recorded = if c.device {
            line.contains(": accepted:") || (inexact(c) && line.contains(": wrong result:"))
        } else {
            line.contains(": faulted:") && line.contains("ILLEGAL_INSTRUCTION")
        };
        if !as_recorded {
            differ.push(c.name);
        }
        println!("{line}");
        lines.push(line);
    }
    if let Ok(dir) = std::env::var("CUTE_RS_PROBE_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/n_steps.txt"), lines.join("\n") + "\n").unwrap();
    }
    assert!(differ.is_empty(), "verdicts that differ from the table: {differ:?}");
}
