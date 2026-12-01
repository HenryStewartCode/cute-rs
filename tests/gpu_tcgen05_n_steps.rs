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
//! The disputed cases (one CTA, A K-major; "yes" takes the shape):
//!
//! | Case | Form | N | CuTe DSL 4.8.1 | C++ CuTe 4.8.1 | cute-rs atom | cute-rs `prims` |
//! | --- | --- | --- | --- | --- | --- | --- |
//! | `i8_m128_n24` | `.kind::i8`, B K-major, M = 128 | 24 | yes | no | yes | no |
//! | `i8_m64_n24` | the same, M = 64 | 24 | yes | no | yes | no |
//! | `i8_m128_n40` | the same, M = 128 | 40 | yes | no | no | no |
//! | `i8_m128_n8_bmn` | `.kind::i8`, B MN-major | 8 | no | yes | no | yes |
//! | `f8f6f4_m128_n24_bmn` | `.kind::f8f6f4` E4M3, B MN-major | 24 | no | no | no | yes |
//! | `f16_ts_m128_n24` | `.kind::f16`, A in tensor memory, M = 128 | 24 | yes | no | yes | yes |
//! | `f16_ts_m128_n8` | the same | 8 | yes | no | yes | yes |
//!
//! and the known-good neighbours, which all four take: `i8_m128_n16`, `i8_m128_n48`,
//! `i8_m128_n16_bmn`, `f8f6f4_m128_n16_bmn`, `f16_ts_m128_n32` and `f16_ss_m128_n24` (A in
//! shared memory, where every library takes N in steps of 8); with
//! `mxf8f6f4_m128_n24_bmn` (`.kind::mxf8f6f4.block_scale`, E4M3, B MN-major, N = 24, every
//! factor 1), which all three libraries take, as the block-scaled twin of
//! `f8f6f4_m128_n24_bmn`.
//!
//! Where the columns come from: CuTe DSL from its sweep of 2026-11-26
//! (`gpu-results/cutedsl-check-20261126/umma-sweep.tsv`, `MmaI8Op`, `MmaF8F6F4Op`,
//! `MmaMXF8F6F4Op` and `MmaF16BF16Op` with those shapes); C++ CuTe from the static assertions of
//! `SM100_MMA_S8_SS` (`N == 8 || N % 16 == 0`), `SM100_MMA_F8F6F4_SS`'s traits (N a multiple of
//! 16 with an MN-major B), `SM100_MMA_F16BF16_TS` (N a multiple of 16 for M = 128) and
//! `SM100_MMA_MXF8F6F4_SS` (a multiple of 8) in `include/cute/arch/mma_sm100_umma.hpp` and
//! `include/cute/atom/mma_traits_sm100.hpp`; cute-rs's two columns are checked by
//! [`cute_rs_takes_what_the_table_says`]. cute-rs's atom and its `prims` disagree with each
//! other on Int8 (the atom follows CuTe DSL's steps, `prims::check_shape` C++ CuTe's, and
//! neither looks at B's major mode the way the other does).
//!
//! Nothing here has run on a device. On the simulator, [`the_simulator_runs_the_cases_prims_take`]
//! runs every case the `prims` take through `prims::tcgen05_mma` with the same descriptors (so
//! the hand-made encodings are the ones the simulator decodes) and gets "accepted", and
//! [`the_raw_kernels_compile`] checks that each hand-written MMA reaches the PTX (made by the
//! local `mlir-opt`; assembled by `the_raw_kernels_compile` where a `ptxas` is on the machine).
//!
//! ```text
//! CUTE_RS_EXPECT_SM=100 CUTE_RS_PROBE_OUT=dir cargo test --release --features cuda \
//!     --test gpu_tcgen05_n_steps -- --ignored --nocapture
//! ```
//!
//! The device test runs each case in a process of its own (a fault leaves the CUDA context
//! unusable), the binary running itself with `CUTE_RS_PROBE_CASE=<case>`, and prints one line
//! per case; with `CUTE_RS_PROBE_OUT` it also writes them to `dir/n_steps.txt`.

#[cfg(feature = "cuda")]
#[path = "support/gpu_device.rs"]
mod gpu_device;

use cute::prelude::*;
use cute::prims::*;
use cute::tcgen05::{self, CtaGroup, Ld32x32bOp, MmaF8F6F4Op, MmaF16BF16Op, MmaI8Op, MmaMXF8F6F4Op, OperandSource};
use cute::tcgen05::{Repetition, St32x32bOp};

const LANE: i32 = 1 << 16;
/// The D columns written with the sentinel and read back.
const OUT: usize = 64;
/// TMEM columns: A (A in tensor memory, 8 words), then SFA and SFB (4 words each).
const A_COL: usize = 128;
const SFA_COL: usize = 136;
const SFB_COL: usize = 140;
/// Words per lane of the staged TMEM image (A, SFA, SFB).
const TIN: usize = 16;
/// Shared memory: A at 0, B at `B_OFF`.
const B_OFF: usize = 4096;
const SMEM: usize = 8192;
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
    /// cute-rs's atom and `prims` take the shape (checked by [`cute_rs_takes_what_the_table_says`]).
    atom: bool,
    prims: bool,
    /// A disputed case, or a known-good neighbour (the device test's label).
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    disputed: bool,
}

const fn case(name: &'static str, kind: Kind, m: usize, n: usize, a_tmem: bool, b_mn: bool) -> Case {
    Case { name, kind, m, n, a_tmem, b_mn, atom: true, prims: true, disputed: false }
}

const fn disputed(c: Case, atom: bool, prims: bool) -> Case {
    Case { atom, prims, disputed: true, ..c }
}

const CASES: &[Case] = &[
    disputed(case("i8_m128_n24", Kind::I8, 128, 24, false, false), true, false),
    disputed(case("i8_m64_n24", Kind::I8, 64, 24, false, false), true, false),
    disputed(case("i8_m128_n40", Kind::I8, 128, 40, false, false), false, false),
    disputed(case("i8_m128_n8_bmn", Kind::I8, 128, 8, false, true), false, true),
    disputed(case("f8f6f4_m128_n24_bmn", Kind::F8F6F4, 128, 24, false, true), false, true),
    disputed(case("f16_ts_m128_n24", Kind::F16, 128, 24, true, false), true, true),
    disputed(case("f16_ts_m128_n8", Kind::F16, 128, 8, true, false), true, true),
    case("i8_m128_n16", Kind::I8, 128, 16, false, false),
    case("i8_m128_n48", Kind::I8, 128, 48, false, false),
    case("i8_m128_n16_bmn", Kind::I8, 128, 16, false, true),
    case("f8f6f4_m128_n16_bmn", Kind::F8F6F4, 128, 16, false, true),
    case("f16_ts_m128_n32", Kind::F16, 128, 32, true, false),
    case("f16_ss_m128_n24", Kind::F16, 128, 24, false, false),
    Case { prims: false, ..case("mxf8f6f4_m128_n24_bmn", Kind::Mxf8f6f4, 128, 24, false, true) },
];

/// The rows of B in shared memory: N and 16 to 24 more (a multiple of 16).
fn b_rows(c: &Case) -> usize {
    (c.n + 16).next_multiple_of(16)
}

/// The byte offset of `(row, kbyte)` in a K-major tile without swizzle (the PTX ISA's
/// `((8,m),(T,2k)):((1T,SBO),(1,LBO))`, T = 16 bytes): LBO 128, SBO 256.
fn k_major(row: usize, kbyte: usize) -> usize {
    (row % 8) * 16 + (row / 8) * 256 + kbyte % 16 + (kbyte / 16) * 128
}

/// The byte offset of 8-bit element `(mn, k)` in an MN-major tile of `rows` rows without
/// swizzle (`((T,1,m),(8,k)):((1,T,SBO),(1T,LBO))`, T = 16 elements): SBO 128, LBO 128 rows / 16.
fn mn_major(mn: usize, k: usize, rows: usize) -> usize {
    mn % 16 + (mn / 16) * 128 + (k % 8) * 16 + (k / 8) * 128 * (rows / 16)
}

/// The descriptor fields of A and of B.
fn desc_fields(c: &Case) -> (Tcgen05SmemDescFields, Tcgen05SmemDescFields) {
    let k = Tcgen05SmemDescFields { leading_byte_offset: 128, stride_byte_offset: 256, ..Default::default() };
    let b = if c.b_mn {
        Tcgen05SmemDescFields {
            leading_byte_offset: (128 * b_rows(c) / 16) as u32,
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

/// The shared-memory image: A `(M, K)` at 0 and B `(rows, K)` at `B_OFF`.
fn smem_image(c: &Case) -> Vec<u8> {
    let mut img = vec![0u8; SMEM];
    let (bytes, kk) = (c.kind.bytes(), c.kind.k());
    let mut put = |at: usize, v: u32| img[at..at + bytes].copy_from_slice(&v.to_le_bytes()[..bytes]);
    if !c.a_tmem {
        for r in 0..c.m {
            for (k, v) in [(0, 1), (1, 8)] {
                put(k_major(r, k * bytes), code(c.kind, v));
            }
        }
    }
    let rows = b_rows(c);
    for j in 0..rows {
        for (k, v) in [(0, j as u32 % 8 + 1), (1, j as u32 / 8 + 1)] {
            let at = if c.b_mn { mn_major(j, k, rows) } else { k_major(j, k * bytes) };
            assert!(at < B_OFF && k < kk);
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
    let b_major = if c.b_mn { OperandMajorMode::MN } else { OperandMajorMode::K };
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
    let rest = if c.kind == Kind::Mxf8f6f4 { "[$5], [$6]" } else { "{$5, $6, $7, $8}" };
    let scale = if c.kind == Kind::Mxf8f6f4 { ".block_scale" } else { "" };
    format!(
        "{{\n.reg .pred p;\nsetp.ne.b32 p, $4, 0;\ntcgen05.mma.cta_group::1.kind::{}{scale} [$0], {a}, $2, $3, {rest}, \
         p;\n}}",
        c.kind.ptx()
    )
}

/// The probe kernel of `c`: the MMA as hand-written PTX (`raw`), or through
/// `prims::tcgen05_mma` with the same operands (for the simulator).
fn probe_kernel(c: Case, raw: bool) -> Kernel {
    let name = format!("n_step_{}{}", c.name, if raw { "" } else { "_prims" });
    Kernel::builder(name).block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let img = param_tensor::<u32>("smem", Layout::col_major(SMEM / 4));
        let tin = param_tensor::<u32>("tin", Layout::col_major(128 * TIN));
        let out = param_tensor::<u32>("out", Layout::col_major(128 * OUT));
        let sm = make_smem_tensor_aligned::<u32>(Layout::col_major(SMEM / 4), 1024);
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        for_range(0, (SMEM / 4 / 128) as i32, 1, |j| sm.store(j * 128 + t, img.load(j * 128 + t)));
        fence_view_async_shared();
        let warp = make_warp_uniform(warp_idx());
        if_(warp.eq(0), || alloc_tmem(256, &slot, None, Arch::Sm100a));
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync_threads();
        let w = warp % 4;
        let lane = w * 32 + lane_idx();
        let tm = retrieve_tmem_ptr::<u32>(16, &slot);
        let at = |col: usize, cols: usize| {
            make_tensor(
                tm.clone() + w * (32 * LANE) + col as i32,
                Layout::from_modes([Layout::new((cols, 32), (1, LANE as usize))]),
            )
        };
        for j in 0..OUT / 8 {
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
        sync_threads();
        let base = tm.toint_i32();
        let s8 = sm.recast::<u8>().ptr();
        let (fa, fb) = desc_fields(&c);
        let adesc = Tcgen05SmemDesc::build(&s8, &fa).unwrap();
        let bdesc = Tcgen05SmemDesc::build(&(s8.clone() + B_OFF as i32), &fb).unwrap();
        let id = idesc(&c);
        if_(warp.eq(0), || {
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
                    tcgen05_mma(kind, CtaGroup::ONE, base, a, bdesc, id, false, Tcgen05MmaOptions::default());
                }
                tcgen05::commit(&mbar, None, CtaGroup::ONE);
            })
        });
        sync_threads();
        mbarrier_wait(&mbar, 0);
        for j in 0..OUT / 8 {
            let frag = make_fragment::<u32>(8);
            copy(&make_copy_atom::<u32>(Ld32x32bOp::new(Repetition::X8)), &at(8 * j, 8), &frag);
            fence_view_async_tmem_load();
            for e in 0..8 {
                out.store(lane * OUT as i32 + (8 * j + e) as i32, frag.load(e));
            }
        }
        sync_threads();
        if_(warp.eq(0), || {
            relinquish_tmem_alloc_permit(None);
            dealloc_tmem(&tm, 256, None, Arch::Sm100a)
        });
    })
}

/// The arguments of `c`'s kernel.
fn args(c: &Case) -> Vec<KernelArg> {
    let img = smem_image(c);
    let words: Vec<u32> = img.chunks(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    vec![KernelArg::buffer(&words), KernelArg::buffer(&tmem_image(c)), KernelArg::buffer(&vec![0u32; 128 * OUT])]
}

/// The lane of row `r` of D (Layout D, or F for M = 64), and whether `lane` holds a row.
fn holds_row(c: &Case, lane: usize) -> bool {
    if c.m == 64 { lane % 32 < 16 } else { lane < c.m }
}

/// D's `j + 9` in the accumulator's bits.
fn want(c: &Case, j: usize) -> u32 {
    if c.kind == Kind::I8 { (j + 9) as u32 } else { ((j + 9) as f32).to_bits() }
}

/// The verdict on the read-back TMEM words (`[lane * OUT + column]`).
fn verdict(c: &Case, got: &[u32]) -> String {
    let expect = |lane: usize, col: usize| if holds_row(c, lane) && col < c.n { want(c, col) } else { SENTINEL };
    let mut first = None;
    let mut wrong = 0;
    for lane in 0..128 {
        for col in 0..OUT {
            let g = got[lane * OUT + col];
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
    let written: Vec<usize> = (0..OUT).filter(|&col| (0..128).any(|l| got[l * OUT + col] != SENTINEL)).collect();
    let right = (0..OUT)
        .take_while(|&col| (0..128).filter(|&l| holds_row(c, l)).all(|l| got[l * OUT + col] == want(c, col)))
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
        128 * OUT,
        ranges(&written),
        right as i64 - 1,
        c.n
    )
}

/// What cute-rs's atom and `prims` take, as the table in the documentation says.
#[test]
fn cute_rs_takes_what_the_table_says() {
    use OperandMajorMode::{K, MN};
    let takes = |f: &dyn Fn()| std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_ok();
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    for c in CASES {
        let (one, src) = (CtaGroup::ONE, if c.a_tmem { OperandSource::TMEM } else { OperandSource::SMEM });
        let bm = if c.b_mn { MN } else { K };
        let shape = (c.m, c.n);
        let atom = takes(&|| match c.kind {
            Kind::I8 => _ = MmaI8Op::new(DType::I8, shape, one, src, K, bm),
            Kind::F16 => _ = MmaF16BF16Op::new(DType::F16, DType::F32, shape, one, src, K, bm),
            Kind::F8F6F4 => _ = MmaF8F6F4Op::new(DType::F8E4M3FN, DType::F8E4M3FN, DType::F32, shape, one, src, K, bm),
            Kind::Mxf8f6f4 => _ = MmaMXF8F6F4Op::new(DType::F8E4M3FN, DType::F8E4M3FN, shape, one, src, K, bm),
        });
        let prims = c.kind != Kind::Mxf8f6f4 && takes(&|| _ = probe_kernel(*c, false));
        assert_eq!((atom, prims), (c.atom, c.prims), "{}: (atom, prims)", c.name);
    }
    std::panic::set_hook(hook);
}

/// Every case `prims` take runs on the simulator and gets the full N: the descriptors are the
/// ones the simulator decodes, and what the device says is compared with this.
#[test]
fn the_simulator_runs_the_cases_prims_take() {
    for c in CASES.iter().filter(|c| c.prims) {
        let kernel = probe_kernel(*c, false);
        let mut a = args(c);
        kernel
            .simulate(LaunchConfig::new([1, 1, 1], [128, 1, 1]), &mut a)
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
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
        let line = format!("tcgen05.mma.cta_group::1.kind::{}", c.kind.ptx());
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
    if let Err(e) = dev.ctx.launch(&kernel, &function, LaunchConfig::new([1, 1, 1], [128, 1, 1]), &mut a) {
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
    for c in CASES {
        let o = std::process::Command::new(&exe)
            .args(["n_steps_on_a_b200", "--exact", "--ignored", "--nocapture", "--test-threads", "1"])
            .env("CUTE_RS_PROBE_CASE", c.name)
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&o.stdout);
        let line = match stdout.lines().find_map(|l| l.strip_prefix(&format!("NSTEP {} ", c.name))) {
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
        println!("{line}");
        lines.push(line);
    }
    if let Ok(dir) = std::env::var("CUTE_RS_PROBE_OUT") {
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(format!("{dir}/n_steps.txt"), lines.join("\n") + "\n").unwrap();
    }
}
