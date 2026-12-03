// SPDX-License-Identifier: MIT OR Apache-2.0

//! The reproducers of `docs/toolchain-quirks.md`: kernels whose device result differed from
//! what their PTX (or, for one, their LLVM IR) defines, in the random-kernel runs on an RTX
//! 2000 Ada, an H100 and (pattern 10, a candidate seen once and not reduced) a B200. The PTX files in `scripts/toolchain-quirks/` are the ones that ran,
//! unchanged (apart from a comment line on top); this file loads each through cute-rs's CUDA
//! binding, launches it on the inputs of the run, and prints, per pattern, the defined value,
//! the device's value and whether this device and toolchain show the pattern. A pattern that
//! is absent is reported, not failed: a fixed toolchain is good news.
//!
//! ```text
//! cargo test --release --features cuda --test gpu_toolchain_quirks -- --ignored --nocapture
//! ```
//!
//! Without a GPU the tests that are not ignored check the reproducers' inputs and defined
//! values against the generator and the simulator. `llvm_int_through_half` (ignored, no GPU
//! needed) compiles the one LLVM pattern with the local toolchain and says whether the fold is
//! still made.

#[path = "random_kernels/mod.rs"]
#[allow(dead_code)]
mod rk;

use cute_rs::ir::*;
use cute_rs::prelude::*;
use rk::prog::{Prog, Slot, Tol};

/// The folder of the PTX files, for messages.
const DIR: &str = "scripts/toolchain-quirks";

type Build = fn(&mut Prog, &[ValueId]) -> ValueId;

/// How the pattern shows.
#[derive(Clone, Copy, PartialEq)]
enum Shows {
    /// The device's value differs from the defined one on some row.
    Differs,
    /// The device gives the recorded value on a row with no single defined value (the ISA
    /// leaves the NaN unspecified): the recorded value is what the run showed.
    AsRecorded,
    /// LLVM changed the program before the PTX: the PTX's value is the device's, and whether
    /// the toolchain still does it is seen by compiling the IR ([`llvm_int_through_half`]).
    InThePtx,
}

/// A small stand-alone kernel: one instruction sequence on per-thread inputs. Thread `i` of
/// the one 32-thread block takes row `i % rows.len()`.
struct Standalone {
    pattern: &'static str,
    file: &'static str,
    ptx: &'static str,
    /// The oldest target the PTX says it is for (`sm_89` or `sm_90`).
    sm: u32,
    inputs: &'static [DType],
    rows: &'static [&'static [u128]],
    build: Build,
    /// Per row: the value the PTX (or the IR, for [`Shows::InThePtx`]) defines, if one, and
    /// the value the device gave in the recorded run.
    defined: &'static [Option<u128>],
    recorded: &'static [u128],
    shows: Shows,
}

fn store(p: &mut Prog, v: ValueId) {
    p.store(Slot { value: v, label: String::new(), class: String::new(), operands: vec![], tol: Tol::Exact });
}

/// The kernel of `case` as it was built for the recorded run (the signature the PTX's
/// parameters follow), its launch and its arguments.
fn standalone_kernel(case: &Standalone) -> (Kernel, LaunchConfig, Vec<KernelArg>, usize, DType) {
    let name = case.file.trim_end_matches(".ptx");
    let mut p = Prog::new(name, 1, 32);
    let mut ops = Vec::new();
    for (k, &t) in case.inputs.iter().enumerate() {
        let mut data = Vec::new();
        for i in 0..32 {
            let row = case.rows[i % case.rows.len()];
            data.extend_from_slice(&row[k].to_le_bytes()[..t.bytes()]);
        }
        let (b, base, arg) = p.input(t, 1, data);
        ops.push(p.load(b, base, 0, 1, arg, 1)[0]);
    }
    let r = (case.build)(&mut p, &ops);
    store(&mut p, r);
    let ty = p.ty(r);
    let cfg = p.cfg();
    let (ir, f) = p.finish();
    let kernel = Kernel::from_ir(ir).unwrap_or_else(|e| panic!("{name}: {e}"));
    (kernel, cfg, f.args.clone(), f.outs[0].arg, ty)
}

fn element(arg: &KernelArg, ty: DType, i: usize) -> u128 {
    let KernelArg::Bytes { data, .. } = arg else { panic!("not a buffer") };
    let w = ty.bytes();
    let mut b = [0u8; 16];
    b[..w].copy_from_slice(&data[i * w..(i + 1) * w]);
    u128::from_le_bytes(b)
}

fn unary(p: &mut Prog, op: UnaryOp, x: ValueId) -> ValueId {
    let r = p.value(p.ty(x));
    p.push(Op::Unary { result: r, op, x });
    r
}

fn int_inst(p: &mut Prog, func: IntFn, args: Vec<ValueId>) -> ValueId {
    let r = p.value(DType::I32);
    p.push(Op::IntInst { result: r, func, args });
    r
}

fn abs_i16_sext(p: &mut Prog, o: &[ValueId]) -> ValueId {
    let a = unary(p, UnaryOp::Abs, o[0]);
    p.raw_cast(a, DType::I32)
}

fn add_then_sub_sat(p: &mut Prog, o: &[ValueId]) -> ValueId {
    let c = p.raw_binary(BinaryOp::Add, o[0], o[1]);
    int_inst(p, IntFn::SubSat, vec![c, o[1]])
}

fn lop3_or(p: &mut Prog, o: &[ValueId]) -> ValueId {
    let l = int_inst(p, IntFn::Lop3 { lut: 0x9c }, vec![o[0], o[1], o[0]]);
    p.raw_binary(BinaryOp::Or, l, o[1])
}

fn sin_approx_gt(p: &mut Prog, o: &[ValueId]) -> ValueId {
    let s = p.value(DType::F32);
    p.push(Op::FloatInst {
        result: s,
        func: FloatFn::Sin,
        args: vec![o[0]],
        mode: FloatMode::Approx,
        ftz: true,
        nan: false,
        xorsign_abs: false,
    });
    let c = p.konst(Literal::F32((-100.0f32).to_bits()));
    p.raw_cmp(CmpPred::Gt, s, c)
}

fn bf16_i32_f16_f32(p: &mut Prog, o: &[ValueId]) -> ValueId {
    let i = p.raw_cast(o[0], DType::I32);
    let h = p.raw_cast(i, DType::F16);
    p.raw_cast(h, DType::F32)
}

fn abs_f32_to_f64(p: &mut Prog, o: &[ValueId]) -> ValueId {
    let a = p.value(DType::F32);
    p.push(Op::FloatInst {
        result: a,
        func: FloatFn::Abs,
        args: vec![o[0]],
        mode: FloatMode::Exact,
        ftz: false,
        nan: false,
        xorsign_abs: false,
    });
    p.raw_cast(a, DType::F64)
}

const STANDALONE: &[Standalone] = &[
    Standalone {
        pattern: "1. abs.s16 of -32768, then cvt.s32.s16",
        file: "abs_i16_sext.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/abs_i16_sext.ptx"),
        sm: 89,
        inputs: &[DType::I16],
        rows: &[&[0x8000], &[0x7fff], &[0xffff], &[5]],
        build: abs_i16_sext,
        defined: &[Some(0xffff_8000), Some(0x7fff), Some(1), Some(5)],
        recorded: &[0x0000_8000, 0x7fff, 1, 5],
        shows: Shows::Differs,
    },
    Standalone {
        pattern: "2. add.s32 that wraps, then sub.sat.s32 of the same operand",
        file: "add_then_sub_sat.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/add_then_sub_sat.ptx"),
        sm: 89,
        inputs: &[DType::I32, DType::I32],
        rows: &[&[0x3fff_ff80, 0x7f00_0001], &[0x7fff_fff0, 0x20], &[3, 4]],
        build: add_then_sub_sat,
        defined: &[Some(0x8000_0000), Some(0x8000_0000), Some(3)],
        recorded: &[0x3fff_ff80, 0x7fff_fff0, 3],
        shows: Shows::Differs,
    },
    Standalone {
        pattern: "3. lop3.b32 with an operand given twice, then or.b32",
        file: "lop3_or.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/lop3_or.ptx"),
        sm: 89,
        inputs: &[DType::I32, DType::I32],
        rows: &[&[0xffff_fffd, 0xffff_ffe0], &[0x7fff_ffff, 0xffff_ffe1], &[0x1234_5678, 0x0f0f_0f0f]],
        build: lop3_or,
        defined: &[Some(0xffff_ffe0), Some(0xffff_ffe1), Some(0x0f0f_0f0f)],
        recorded: &[0xffff_fffd, 0xffff_ffff, 0x1f3f_5f7f],
        shows: Shows::Differs,
    },
    Standalone {
        pattern: "4. sin.approx.ftz.f32 of inf or NaN, compared with -100",
        file: "sin_approx_gt.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/sin_approx_gt.ptx"),
        sm: 89,
        inputs: &[DType::F32],
        rows: &[&[0x7f80_0000], &[0x7fc0_0000], &[0x3f80_0000]],
        build: sin_approx_gt,
        defined: &[Some(0), Some(0), Some(1)],
        recorded: &[1, 1, 1],
        shows: Shows::Differs,
    },
    Standalone {
        pattern: "6. (LLVM) Int32 to Float16 to Float32 folded into one conversion",
        file: "bf16_i32_f16_f32.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/bf16_i32_f16_f32.ptx"),
        sm: 89,
        inputs: &[DType::BF16],
        rows: &[&[0x4780], &[0x4700], &[0x3f80]],
        build: bf16_i32_f16_f32,
        defined: &[Some(0x7f80_0000), Some(0x4700_0000), Some(0x3f80_0000)],
        recorded: &[0x4780_0000, 0x4700_0000, 0x3f80_0000],
        shows: Shows::InThePtx,
    },
    Standalone {
        pattern: "8. abs.f32 of a NaN, then cvt.f64.f32",
        file: "abs_f32_to_f64.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/abs_f32_to_f64.ptx"),
        sm: 90,
        inputs: &[DType::F32],
        rows: &[&[0x7fa0_0001], &[0xffa0_0001], &[0x7fc0_0001], &[0xffc0_1234], &[0x7fff_ffff]],
        build: abs_f32_to_f64,
        defined: &[None, None, None, None, None],
        recorded: &[
            0x7ffc_0000_2000_0000,
            0xfffc_0000_2000_0000,
            0x7ff8_0000_2000_0000,
            0xfff8_0246_8000_0000,
            0x7fff_ffff_e000_0000,
        ],
        shows: Shows::AsRecorded,
    },
];

/// A kernel of the random-kernel generator, as it ran: the generator rebuilds its inputs and
/// signature, and the values at `positions` of output argument `arg` are checked.
struct Generated {
    pattern: &'static str,
    file: &'static str,
    ptx: &'static str,
    seed: u64,
    index: u64,
    arch: Arch,
    /// FNV-1a (64-bit) of the bytes of every argument before the launch, as the recorded
    /// run's dump has them.
    inputs_fnv: u64,
    arg: usize,
    ty: DType,
    /// `(element, defined, recorded device value)`.
    positions: &'static [(usize, u128, u128)],
}

const GENERATED: &[Generated] = &[
    Generated {
        pattern: "7. cvt.rzi.s16.bf16, then setp.lt/ge.s16 (sm_90)",
        file: "rk_4_2911.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/rk_4_2911.ptx"),
        seed: 4,
        index: 2911,
        arch: Arch::Sm89,
        inputs_fnv: 0x5d8e_2de1_02ef_344f,
        arg: 5,
        ty: DType::Bool,
        positions: &[
            (10, 1, 0),
            (24, 0, 1),
            (38, 1, 0),
            (59, 1, 0),
            (115, 0, 1),
            (129, 1, 0),
            (178, 1, 0),
            (199, 1, 0),
            (276, 1, 0),
            (283, 1, 0),
            (304, 1, 0),
            (360, 1, 0),
            (367, 1, 0),
            (437, 1, 0),
        ],
    },
    Generated {
        pattern: "9. bfe.u32 of a constant (sm_90)",
        file: "rk_11_1741.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/rk_11_1741.ptx"),
        seed: 11,
        index: 1741,
        arch: Arch::Sm90,
        inputs_fnv: 0x4c1c_6979_ee72_e399,
        arg: 10,
        ty: DType::U32,
        positions: BFE_POSITIONS,
    },
    Generated {
        pattern: "10. cvt.rzi.s32.f32 of a clamped value in a branch (sm_100a; seen once, not reduced)",
        file: "rk_4_909.ptx",
        ptx: include_str!("../scripts/toolchain-quirks/rk_4_909.ptx"),
        seed: 4,
        index: 909,
        arch: Arch::Sm100a,
        inputs_fnv: 0x09a2_3411_4376_6123,
        arg: 7,
        ty: DType::I32,
        // The first 20 of the 221 elements of argument 7 that the B200 wrote with another
        // value than the simulator (elements 14 t + 12 and 14 t + 13 of thread t: the stores
        // of the converted value at [%rd15+48] and [%rd15+52]).
        positions: &[
            (54, 0x2b, 0xffff_ffb4),
            (55, 0x2b, 0xffff_ffb4),
            (68, 0x7fff_ff80, 0),
            (69, 0x7fff_ff80, 0),
            (82, 0xffff_0000, 0),
            (83, 0xffff_0000, 0),
            (96, 0xffff_0010, 0),
            (97, 0xffff_0010, 0),
            (110, 0, 0x7fff_ff80),
            (111, 0, 0x7fff_ff80),
            (124, 0x8000_0000, 0xffff_fe30),
            (125, 0x8000_0000, 0xffff_fe30),
            (180, 0, 0x35),
            (181, 0, 0x35),
            (194, 0x64, 0x7fff_ff80),
            (195, 0x64, 0x7fff_ff80),
            (208, 0x7fff_ff80, 0xffff_0000),
            (209, 0x7fff_ff80, 0xffff_0000),
            (250, 0x2, 0x81),
            (251, 0x2, 0x81),
        ],
    },
];

/// Pattern 9's elements: element `3t` of argument 10 is thread `t`'s `bfe.u32` result. The
/// generated kernel and its reduction differ from the defined value at the same 30.
const BFE_POSITIONS: &[(usize, u128, u128)] = &[
    (15, 0, 1),
    (36, 0, 1),
    (51, 0, 1),
    (78, 0, 1),
    (90, 0, 1),
    (99, 1, 0),
    (120, 1, 0),
    (123, 1, 0),
    (126, 1, 0),
    (141, 1, 0),
    (159, 1, 0),
    (165, 1, 0),
    (180, 1, 0),
    (189, 1, 0),
    (198, 1, 0),
    (201, 1, 0),
    (204, 1, 0),
    (210, 1, 0),
    (222, 1, 0),
    (231, 1, 0),
    (240, 1, 0),
    (258, 1, 0),
    (276, 1, 0),
    (294, 1, 0),
    (303, 1, 0),
    (315, 1, 0),
    (351, 1, 0),
    (357, 1, 0),
    (360, 1, 0),
    (366, 1, 0),
];

/// The start of thread `t`'s `bfe.u32` in `rk_11_1741`, as the H100 computed it in the
/// recorded run (`cvt.rzi.s32.bf16` of a clamped value); the length is its bit reverse.
const BFE_STARTS: [u32; 128] = [
    0x0, 0x0, 0x44, 0x10000, 0x80000000, 0xffffffff, 0xff00, 0x7f800000, 0x80, 0x0, 0x80000000, 0x1, 0xffffffd0,
    0x80000000, 0x0, 0x45, 0x7f800000, 0xfffffffe, 0x2, 0x7f800000, 0x0, 0xf0, 0x80000000, 0x7f800000, 0x1, 0x68,
    0xfffffff3, 0x80000000, 0x0, 0x0, 0xffffffb3, 0x0, 0x29, 0x7f800000, 0xffffffff, 0x0, 0x0, 0xfffffffa, 0x1c0, 0x0,
    0x80000000, 0x7f800000, 0x7f800000, 0x0, 0x4a8, 0xfffffffe, 0x1c0, 0x80000000, 0x152, 0xf0, 0x1, 0x0, 0x0,
    0x80000000, 0x0, 0x9100000, 0x1, 0x69, 0x10000, 0x0, 0x80000000, 0x0, 0x0, 0x80000000, 0x2, 0xfffffffe, 0x7f800000,
    0x7f800000, 0x80000000, 0x0, 0x7f800000, 0x2, 0x0, 0xffffff97, 0x80000000, 0x0, 0x3d, 0x7f800000, 0x0, 0x1,
    0x7f800000, 0xffffffb5, 0xffffffe5, 0xfffffffd, 0x0, 0x0, 0x80000000, 0x0, 0x33, 0xfffffffe, 0xffffffc6, 0x2,
    0x7f800000, 0xffffffad, 0xff00, 0xf0, 0xffffff88, 0xfffffff7, 0x80000000, 0x42, 0x100, 0x80000000, 0x0, 0x1f, 0x0,
    0x7f800000, 0x80, 0x24, 0xffffffff, 0x2, 0x23, 0x0, 0xffffffff, 0x0, 0xffffff7f, 0x0, 0x0, 0x80000000, 0x100,
    0x80000000, 0x80000000, 0x0, 0x80000000, 0xfffffffe, 0x10000, 0x0, 0x80, 0xffffffa5,
];

/// A generated kernel reduced by deleting lines, with no register read before it is written.
/// It keeps the generated kernel's parameters and runs on that kernel's buffers, except that
/// word `stride * t` of argument `patch_arg` is `patch[t]`: the per-thread operand that the
/// reduction reads from memory instead of computing. Element `out_stride * t` of argument
/// `arg` is thread `t`'s result, and `build` computes it from `patch[t]` for the simulator.
struct Reduced {
    pattern: &'static str,
    file: &'static str,
    ptx: &'static str,
    seed: u64,
    index: u64,
    arch: Arch,
    inputs_fnv: u64,
    patch_arg: usize,
    stride: usize,
    patch: &'static [u32],
    build: Build,
    arg: usize,
    out_stride: usize,
    ty: DType,
    positions: &'static [(usize, u128, u128)],
}

/// `bfe.u32` of the constant 1 with the operand as start and its bit reverse as length.
fn bfe_of_one(p: &mut Prog, o: &[ValueId]) -> ValueId {
    let length = unary(p, UnaryOp::Brev, o[0]);
    let one = p.konst(Literal::U32(1));
    let r = p.value(DType::U32);
    p.push(Op::IntInst { result: r, func: IntFn::Bfe, args: vec![one, o[0], length] });
    r
}

const REDUCED: &[Reduced] = &[Reduced {
    pattern: "9. bfe.u32 of a constant (sm_90), reduced",
    file: "bfe_uniform.ptx",
    ptx: include_str!("../scripts/toolchain-quirks/bfe_uniform.ptx"),
    seed: 11,
    index: 1741,
    arch: Arch::Sm90,
    inputs_fnv: 0x4c1c_6979_ee72_e399,
    patch_arg: 1,
    stride: 4,
    patch: &BFE_STARTS,
    build: bfe_of_one,
    arg: 10,
    out_stride: 3,
    ty: DType::U32,
    positions: BFE_POSITIONS,
}];

/// The generated kernel of `case` (for its signature and launch) with its buffers patched.
fn reduced_case(case: &Reduced) -> rk::families::Case {
    let mut c = rk::families::generate_with(case.seed, case.index, case.arch, false);
    assert_eq!(fnv(&c.args), case.inputs_fnv, "{}: the generator's inputs changed", case.file);
    let KernelArg::Bytes { data, .. } = &mut c.args[case.patch_arg] else { panic!("not a buffer") };
    assert!(data.len() >= case.patch.len() * case.stride * 4, "{}", case.file);
    for (t, v) in case.patch.iter().enumerate() {
        data[t * case.stride * 4..][..4].copy_from_slice(&v.to_le_bytes());
    }
    c
}

/// The PTX ISA's `bfe.u32`: the low 8 bits of start and length, zero past bit 31.
fn isa_bfe_u32(a: u32, start: u32, length: u32) -> u32 {
    let (s, l) = (start & 255, length & 255);
    if l == 0 || s > 31 {
        return 0;
    }
    let l = l.min(32 - s);
    ((a as u64 >> s) & ((1u64 << l) - 1)) as u32
}

/// The target of a PTX file: its SM and whether it is architecture-specific (`sm_100a`).
fn ptx_target(ptx: &str) -> (u32, bool) {
    let target = ptx.lines().find_map(|l| l.strip_prefix(".target sm_")).expect("a .target line");
    let specific = target.ends_with('a');
    (target.trim_end_matches('a').parse().expect("an SM number"), specific)
}

/// Pattern 5 (`fma.rn.bf16x2` of constants) has no saved PTX: it was seen only inside
/// generated kernels whose PTX was not kept, and the stand-alone kernel with runtime operands
/// gave the defined value on the Ada.
const WITHOUT_PTX: &str = "5. fma.rn.bf16x2 of constant signed zeros";

fn fnv(args: &[KernelArg]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for a in args {
        let KernelArg::Bytes { data, .. } = a else { panic!("not a buffer") };
        for &b in data {
            h ^= b as u64;
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

/// Every PTX file of the folder is one of the reproducers, and each names its kernel.
#[test]
fn every_ptx_file_is_a_reproducer() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(DIR);
    let mut known: Vec<&str> = STANDALONE
        .iter()
        .map(|c| c.file)
        .chain(GENERATED.iter().map(|c| c.file))
        .chain(REDUCED.iter().map(|c| c.file))
        .collect();
    known.sort_unstable();
    let mut found: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.ends_with(".ptx"))
        .collect();
    found.sort_unstable();
    assert_eq!(found, known);
    for (file, ptx) in saved_ptx() {
        let entry = format!(".visible .entry {}(", file.trim_end_matches(".ptx"));
        assert!(ptx.starts_with("// ") && ptx.contains(&entry), "{file}");
    }
    for case in STANDALONE {
        assert!(case.ptx.contains(&format!(".target sm_{}\n", case.sm)), "{}", case.file);
        assert_eq!((case.defined.len(), case.recorded.len()), (case.rows.len(), case.rows.len()), "{}", case.pattern);
    }
    for case in GENERATED {
        assert!(ptx_target(case.ptx).0 >= 90 && !case.positions.is_empty(), "{}", case.pattern);
    }
    for case in REDUCED {
        assert!(ptx_target(case.ptx).0 >= 90 && !case.positions.is_empty(), "{}", case.pattern);
        assert!(
            case.positions.iter().all(|&(i, ..)| i % case.out_stride == 0 && i / case.out_stride < case.patch.len())
        );
        // No register of the reduction is read before it is written: each `%r` read is the
        // destination of some instruction.
        let body = &case.ptx[case.ptx.find('{').unwrap()..];
        let mut written = std::collections::HashSet::new();
        let mut read = std::collections::HashSet::new();
        // Virtual registers (`%r12`, `%rd3`, `%p1`, ...), not special ones (`%tid.x`).
        let regs = |s: &str| -> Vec<String> {
            s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '%'))
                .filter(|w| w.starts_with('%') && w.ends_with(|c: char| c.is_ascii_digit()))
                .map(str::to_string)
                .collect()
        };
        for line in body.lines().map(|l| l.split("//").next().unwrap().trim()) {
            // A guard `@%p3` or `@!%p3` is read.
            let line = match line.strip_prefix('@') {
                Some(guarded) => {
                    let (guard, inst) = guarded.split_once(char::is_whitespace).unwrap();
                    read.extend(regs(guard));
                    inst.trim()
                }
                None => line,
            };
            let Some((op, rest)) = line.split_once(char::is_whitespace) else { continue };
            let rest = rest.trim();
            if op.starts_with('.') || op.ends_with(':') {
                continue;
            }
            if op.starts_with("st.") || op.starts_with("bra") || op == "ret" {
                read.extend(regs(rest));
            } else if let Some(dests) = rest.strip_prefix('{') {
                let (d, r) = dests.split_once('}').unwrap();
                written.extend(regs(d));
                read.extend(regs(r));
            } else {
                let (d, r) = rest.split_once(',').unwrap_or((rest, ""));
                written.extend(regs(d));
                read.extend(regs(r));
            }
        }
        let unset: Vec<&String> = read.difference(&written).collect();
        assert!(unset.is_empty(), "{}: read before written: {unset:?}", case.file);
    }
    assert!(!WITHOUT_PTX.contains(".ptx"));
}

/// Every saved PTX file, with its name.
fn saved_ptx() -> impl Iterator<Item = (&'static str, &'static str)> {
    STANDALONE
        .iter()
        .map(|c| (c.file, c.ptx))
        .chain(GENERATED.iter().map(|c| (c.file, c.ptx)))
        .chain(REDUCED.iter().map(|c| (c.file, c.ptx)))
}

/// The simulator, which follows the PTX ISA, gives the defined values; and for pattern 6 the
/// IR's value (the PTX's is the recorded one).
#[test]
fn defined_values_are_the_simulators() {
    for case in STANDALONE {
        let (kernel, cfg, mut args, out, ty) = standalone_kernel(case);
        kernel.simulate(cfg, &mut args).unwrap_or_else(|e| panic!("{}: {e}", case.file));
        for (i, defined) in case.defined.iter().enumerate() {
            let sim = element(&args[out], ty, i);
            match defined {
                Some(d) => assert_eq!(sim, *d, "{} row {i}", case.file),
                // A NaN the ISA leaves unspecified: the simulator's canonical one.
                None => assert_eq!(sim, 0x7fff_ffff_e000_0000, "{} row {i}", case.file),
            }
        }
    }
}

/// The generator still makes the recorded runs' inputs, and the simulator the values the
/// recorded triage took as defined.
#[test]
fn generated_kernels_are_the_recorded_ones() {
    for case in GENERATED {
        let mut c = rk::families::generate_with(case.seed, case.index, case.arch, false);
        assert_eq!(fnv(&c.args), case.inputs_fnv, "{}: the generator's inputs changed", case.file);
        c.kernel.simulate(c.cfg, &mut c.args).unwrap_or_else(|e| panic!("{}: {e}", case.file));
        for &(i, defined, _) in case.positions {
            assert_eq!(element(&c.args[case.arg], case.ty, i), defined, "{} element {i}", case.file);
        }
    }
}

/// A reduced kernel's inputs are the generated kernel's with the patch, and the simulator,
/// running `build` on the patched operand per thread, gives the defined values (for the `bfe`
/// one, the ISA's value for every thread).
#[test]
fn reduced_kernels_defined_values_are_the_simulators() {
    for case in REDUCED {
        let c = reduced_case(case);
        let KernelArg::Bytes { data, .. } = &c.args[case.patch_arg] else { panic!("not a buffer") };
        for (t, &v) in case.patch.iter().enumerate() {
            assert_eq!(data[t * case.stride * 4..][..4], v.to_le_bytes(), "{}", case.file);
        }
        let KernelArg::Bytes { elem, data } = &c.args[case.arg] else { panic!("not a buffer") };
        let last = case.positions.iter().map(|&(i, ..)| i).max().unwrap();
        assert!(*elem == case.ty && data.len() > last * case.ty.bytes(), "{}: argument {}", case.file, case.arg);
        let sim = simulate_reduced(case);
        for &(i, defined, _) in case.positions {
            assert_eq!(sim[i / case.out_stride], defined, "{} element {i}", case.file);
        }
    }
    let case = REDUCED.iter().find(|c| c.file == "bfe_uniform.ptx").unwrap();
    for (t, (&s, v)) in BFE_STARTS.iter().zip(simulate_reduced(case)).enumerate() {
        assert_eq!(v, isa_bfe_u32(1, s, s.reverse_bits()) as u128, "thread {t}, start {s:#x}");
    }
}

/// Per thread, `case.build` of `patch[t]` on the simulator.
fn simulate_reduced(case: &Reduced) -> Vec<u128> {
    let n = case.patch.len() as u32;
    let mut p = Prog::new("reduced_sim", n / 32, 32);
    let data = case.patch.iter().flat_map(|v| v.to_le_bytes()).collect();
    // `bfe`'s start and length are i32 in the IR, as in PTX.
    let (b, base, arg) = p.input(DType::I32, 1, data);
    let x = p.load(b, base, 0, 1, arg, 1)[0];
    let r = (case.build)(&mut p, &[x]);
    store(&mut p, r);
    let ty = p.ty(r);
    let cfg = p.cfg();
    let (ir, f) = p.finish();
    let kernel = Kernel::from_ir(ir).unwrap_or_else(|e| panic!("{}: {e}", case.file));
    let mut args = f.args.clone();
    kernel.simulate(cfg, &mut args).unwrap_or_else(|e| panic!("{}: {e}", case.file));
    (0..case.patch.len()).map(|t| element(&args[f.outs[0].arg], ty, t)).collect()
}

/// Pattern 6 with the local toolchain: whether LLVM still folds the Int32 to Float16 to
/// Float32 conversions into one (the PTX then has no conversion to Float16). Reports only.
#[test]
#[ignore]
fn llvm_int_through_half() {
    let Some(tc) = Toolchain::discover() else {
        return println!("no mlir-opt found: nothing to check");
    };
    let case = STANDALONE.iter().find(|c| c.shows == Shows::InThePtx).unwrap();
    let (kernel, ..) = standalone_kernel(case);
    let options = CompileOptions::new().gpu_arch(Arch::Sm89).fp_contract(false);
    let ptx = kernel.compile_with(&tc, &options).unwrap_or_else(|e| panic!("{e}")).ptx().to_string();
    let to_half = ptx.lines().any(|l| l.contains("cvt.rn.f16.s32"));
    let saved = case.ptx.lines().any(|l| l.contains("cvt.rn.f16.s32"));
    println!("{}", case.pattern);
    println!("  the saved PTX (LLVM 22) converts to Float16: {saved}");
    println!(
        "  this toolchain's PTX converts to Float16: {to_half} -> {}",
        if to_half { "the fold is not made" } else { "the fold is made (the pattern shows)" }
    );
}

/// Where a `ptxas` is on `PATH` or in `/usr/local/cuda/bin`, every saved PTX file (the
/// stand-alone reproducers and the generated kernels, `rk_4_909.ptx` among them) assembles
/// for its own target, at `-O3` and `-O0`. Nothing runs, so no GPU is needed. A file that
/// `ptxas` refuses stops the test with its first message line.
#[test]
fn every_saved_ptx_assembles() {
    let have = ["ptxas", "/usr/local/cuda/bin/ptxas"]
        .iter()
        .any(|exe| std::process::Command::new(exe).arg("--version").output().is_ok_and(|o| o.status.success()));
    if !have {
        return eprintln!("no ptxas on PATH: the saved PTX files were not assembled");
    }
    for (file, ptx) in saved_ptx() {
        let (sm, _) = ptx_target(ptx);
        for level in [3, 0] {
            let answer = ptxas(ptx, sm, level);
            println!("{file}: ptxas -O{level}: {}", answer.as_ref().map_or_else(|e| e.as_str(), |_| "assembles"));
            assert!(answer.is_ok(), "{file} at -O{level}: {}", answer.unwrap_err());
        }
    }
}

/// How the PTX is turned into machine code: the driver's JIT (as the recorded runs did), or
/// `ptxas` (from `PATH`, or `/usr/local/cuda/bin`) at `-O3` and at `-O0`, for this device.
#[cfg(feature = "cuda")]
const WAYS: [&str; 3] = ["driver JIT", "ptxas -O3", "ptxas -O0"];

/// The machine code `ptxas` makes of `ptx` for `sm_<sm>` (an `a` target when the PTX's is) at
/// optimisation level `level`, or why it could not.
fn ptxas(ptx: &str, sm: u32, level: u32) -> Result<Vec<u8>, String> {
    let dir = std::env::temp_dir().join(format!("cute-rs-quirks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (src, out) = (dir.join(format!("k{level}.ptx")), dir.join(format!("k{level}.cubin")));
    std::fs::write(&src, ptx).map_err(|e| e.to_string())?;
    let arch = if ptx.contains(&format!(".target sm_{sm}a")) { format!("sm_{sm}a") } else { format!("sm_{sm}") };
    let mut last = String::from("ptxas not found");
    for exe in ["ptxas", "/usr/local/cuda/bin/ptxas"] {
        match std::process::Command::new(exe)
            .arg(format!("-arch={arch}"))
            .arg(format!("-O{level}"))
            .arg(&src)
            .arg("-o")
            .arg(&out)
            .output()
        {
            Ok(o) if o.status.success() => return std::fs::read(&out).map_err(|e| e.to_string()),
            Ok(o) => return Err(String::from_utf8_lossy(&o.stderr).lines().next().unwrap_or("").to_string()),
            Err(e) => last = e.to_string(),
        }
    }
    Err(last)
}

/// `ptx` loaded the `way`-th of [`WAYS`].
#[cfg(feature = "cuda")]
fn load_way<'c>(
    ctx: &'c cute_rs::cuda::CudaContext,
    ptx: &str,
    name: &str,
    sm: u32,
    way: usize,
) -> Result<cute_rs::cuda::CudaFunction<'c>, String> {
    match way {
        0 => ctx.load_ptx(ptx, name).map_err(|e| e.to_string()),
        _ => {
            let cubin = ptxas(ptx, sm, if way == 1 { 3 } else { 0 })?;
            ctx.load_cubin(&cubin, name).map_err(|e| e.to_string())
        }
    }
}

/// The runner: every reproducer on GPU 0, compiled each of the [`WAYS`], with what it shows.
#[cfg(feature = "cuda")]
#[test]
#[ignore]
fn toolchain_quirks_on_this_device() {
    use cute_rs::cuda::CudaContext;
    let ctx = match CudaContext::new(0) {
        Ok(ctx) => ctx,
        Err(e) => return println!("no CUDA device: {e}"),
    };
    let (major, minor) = ctx.compute_capability();
    let sm = (major * 10 + minor) as u32;
    let driver = ctx.driver_version().map_or("unknown".to_string(), |v| format!("{}.{}", v / 1000, v % 1000 / 10));
    println!("{} (sm_{sm}), CUDA driver {driver}; each PTX file compiled by: {}", ctx.name(), WAYS.join(", "));
    let mut summary: Vec<(&str, Vec<String>)> = Vec::new();
    for case in STANDALONE {
        println!("\n{} ({DIR}/{})", case.pattern, case.file);
        if sm < case.sm {
            println!("  not run: the PTX is for sm_{}", case.sm);
            summary.push((case.pattern, vec!["not run".into(); WAYS.len()]));
            continue;
        }
        let mut verdicts = Vec::new();
        for (way, how) in WAYS.iter().enumerate() {
            let (kernel, cfg, mut args, out, ty) = standalone_kernel(case);
            let name = case.file.trim_end_matches(".ptx");
            let result = load_way(&ctx, case.ptx, name, sm, way)
                .and_then(|f| ctx.launch(&kernel, &f, cfg, &mut args).map(|_| ()).map_err(|e| e.to_string()));
            if let Err(e) = result {
                println!("  {how}: failed to run: {e}");
                verdicts.push("failed to run".to_string());
                continue;
            }
            println!("  {how}:");
            let mut shown = false;
            for (i, row) in case.rows.iter().enumerate() {
                let device = element(&args[out], ty, i);
                let (defined, this) = match case.defined[i] {
                    Some(d) if case.shows == Shows::Differs => (format!("{d:#x}"), device != d),
                    Some(d) => (format!("{d:#x} by the IR, {:#x} by the PTX", case.recorded[i]), false),
                    None => {
                        let this = device == case.recorded[i] && device != 0x7fff_ffff_e000_0000;
                        ("a NaN (unspecified)".to_string(), this)
                    }
                };
                shown |= this;
                let inputs: Vec<String> = row.iter().map(|v| format!("{v:#x}")).collect();
                println!(
                    "    [{}] defined {defined}, device {device:#x} (recorded {:#x}){}",
                    inputs.join(", "),
                    case.recorded[i],
                    if this { "  <- the pattern" } else { "" }
                );
            }
            let verdict = match case.shows {
                Shows::InThePtx => "in the PTX (LLVM)",
                _ if shown => "shown",
                _ => "not shown",
            };
            println!("    {verdict}");
            verdicts.push(verdict.to_string());
        }
        summary.push((case.pattern, verdicts));
    }
    println!("\n{WITHOUT_PTX}\n  not run: no PTX was saved");
    summary.push((WITHOUT_PTX, vec!["not run".into(); WAYS.len()]));
    for case in GENERATED {
        println!("\n{} ({DIR}/{}, generated kernel rk_{}_{})", case.pattern, case.file, case.seed, case.index);
        let (target, specific) = ptx_target(case.ptx);
        if sm < target || (specific && sm != target) {
            println!("  not run: the PTX is for sm_{target}{}", if specific { "a" } else { "" });
            summary.push((case.pattern, vec!["not run".into(); WAYS.len()]));
            continue;
        }
        let mut verdicts = Vec::new();
        for (way, how) in WAYS.iter().enumerate() {
            let c = rk::families::generate_with(case.seed, case.index, case.arch, false);
            let mut args = c.args.clone();
            let name = case.file.trim_end_matches(".ptx");
            let result = load_way(&ctx, case.ptx, name, sm, way)
                .and_then(|f| ctx.launch(&c.kernel, &f, c.cfg, &mut args).map(|_| ()).map_err(|e| e.to_string()));
            if let Err(e) = result {
                println!("  {how}: failed to run: {e}");
                verdicts.push("failed to run".to_string());
                continue;
            }
            let differ: Vec<(usize, u128, u128)> = case
                .positions
                .iter()
                .map(|&(i, d, _)| (i, d, element(&args[case.arg], case.ty, i)))
                .filter(|&(_, d, g)| d != g)
                .collect();
            println!(
                "  {how}: argument {}: {} of the {} recorded elements differ from the defined value (recorded run: all)",
                case.arg,
                differ.len(),
                case.positions.len()
            );
            if let Some(&(i, d, g)) = differ.first() {
                println!("    first: element {i}, defined {d:#x}, device {g:#x}");
            }
            verdicts.push(if differ.is_empty() { "not shown" } else { "shown" }.to_string());
        }
        summary.push((case.pattern, verdicts));
    }
    for case in REDUCED {
        println!("\n{} ({DIR}/{}, reduced from rk_{}_{})", case.pattern, case.file, case.seed, case.index);
        let (target, specific) = ptx_target(case.ptx);
        if sm < target || (specific && sm != target) {
            println!("  not run: the PTX is for sm_{target}{}", if specific { "a" } else { "" });
            summary.push((case.pattern, vec!["not run".into(); WAYS.len()]));
            continue;
        }
        let mut verdicts = Vec::new();
        for (way, how) in WAYS.iter().enumerate() {
            let c = reduced_case(case);
            let mut args = c.args.clone();
            let name = case.file.trim_end_matches(".ptx");
            let result = load_way(&ctx, case.ptx, name, sm, way)
                .and_then(|f| ctx.launch(&c.kernel, &f, c.cfg, &mut args).map(|_| ()).map_err(|e| e.to_string()));
            if let Err(e) = result {
                println!("  {how}: failed to run: {e}");
                verdicts.push("failed to run".to_string());
                continue;
            }
            let device = |i: usize| element(&args[case.arg], case.ty, i);
            let differ: Vec<(usize, u128, u128)> =
                case.positions.iter().map(|&(i, d, _)| (i, d, device(i))).filter(|&(_, d, g)| d != g).collect();
            let as_recorded = case.positions.iter().all(|&(i, _, r)| device(i) == r);
            println!(
                "  {how}: argument {}: {} of the {} recorded elements differ from the defined value{}",
                case.arg,
                differ.len(),
                case.positions.len(),
                if as_recorded { " (all as recorded)" } else { "" }
            );
            if let Some(&(i, d, g)) = differ.first() {
                println!("    first: element {i}, defined {d:#x}, device {g:#x}");
            }
            verdicts.push(if differ.is_empty() { "not shown" } else { "shown" }.to_string());
        }
        summary.push((case.pattern, verdicts));
    }
    println!("\nsummary ({}):", WAYS.join(" / "));
    for (pattern, verdicts) in summary {
        println!("  {:<52} {pattern}", verdicts.join(" / "));
    }
}
