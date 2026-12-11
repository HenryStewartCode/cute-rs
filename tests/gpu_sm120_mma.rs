// SPDX-License-Identifier: MIT OR Apache-2.0

//! Probes of the SM120 warp-level sparse block-scaled MMA
//! (`mma.sp::ordered_metadata ... .block_scale`), run by hand on an sm_120 GPU:
//!
//! ```text
//! CUTE_RS_PROBE_OUT=file cargo test --release --features cuda --test gpu_sm120_mma -- --ignored --nocapture
//! ```
//!
//! Each probe isolates one thing: one nonzero element of A against a B whose every
//! element names its register slot, one scale factor of 2 among ones, one metadata
//! nibble changed. The tests without `--ignored` run the same inputs on the simulator and
//! check what the device answered.

#[cfg(feature = "cuda")]
#[path = "support/gpu_device.rs"]
mod gpu_device;

use cute_rs::prelude::*;
use cute_rs::prims::*;

#[derive(Clone, Copy, Debug)]
struct Case {
    kind: MmaBlockScaleKind,
    fp4: bool,
    sv: Tcgen05MmaScaleVec,
    ue4m3: bool,
    ids: (u8, u8, u8, u8),
}

impl Case {
    /// Elements per register and bits per element.
    fn per(self) -> (usize, usize) {
        if self.fp4 { (8, 4) } else { (4, 8) }
    }
    fn one(self) -> u32 {
        if self.fp4 { 0x2 } else { 0x38 }
    }
    fn sf_one(self) -> u32 {
        if self.ue4m3 { 0x38 } else { 127 }
    }
    fn sf_two(self) -> u32 {
        if self.ue4m3 { 0x40 } else { 128 }
    }
}

fn cases() -> [Case; 5] {
    use MmaBlockScaleKind::*;
    [
        Case { kind: MXF8F6F4, fp4: false, sv: Tcgen05MmaScaleVec::X1, ue4m3: false, ids: (3, 1, 1, 2) },
        Case { kind: MXF4, fp4: true, sv: Tcgen05MmaScaleVec::X2, ue4m3: false, ids: (2, 1, 0, 3) },
        Case { kind: MXF4NVF4, fp4: true, sv: Tcgen05MmaScaleVec::X4, ue4m3: true, ids: (0, 0, 0, 0) },
        Case { kind: MXF8F6F4, fp4: false, sv: Tcgen05MmaScaleVec::X1, ue4m3: false, ids: (0, 0, 0, 0) },
        Case { kind: MXF4, fp4: true, sv: Tcgen05MmaScaleVec::X2, ue4m3: false, ids: (0, 0, 0, 0) },
    ]
}

fn kernel(c: Case) -> Kernel {
    let name = format!("sm120_sp_probe_{:?}_{}{}{}{}", c.kind, c.ids.0, c.ids.1, c.ids.2, c.ids.3);
    Kernel::builder(name).block_dim([32, 1, 1]).target(Arch::Sm120a).build(move || {
        let regs = global_parameter_tensor::<u32>("regs", Layout::col_major(32 * 11));
        let out = global_parameter_tensor::<f32>("out", Layout::col_major(32 * 4));
        let l = lane_idx();
        let r = |i: i32| regs.load(l * 11 + i);
        let (k, dt) = if c.fp4 { (128, DType::F4E2M1FN) } else { (64, DType::F8E4M3FN) };
        let sf = if c.ue4m3 { DType::F8E4M3FN } else { DType::F8E8M0FNU };
        let zero = Value::constant(0f32);
        let d = mma_sp_block_scale(
            (16, 8, k),
            c.sv,
            sf,
            c.kind,
            (dt, dt),
            [r(0), r(1), r(2), r(3)],
            [r(4), r(5), r(6), r(7)],
            [zero, zero, zero, zero],
            r(8),
            0,
            ScaleOperand { reg: r(9), byte_id: c.ids.0, thread_id: c.ids.1 },
            ScaleOperand { reg: r(10), byte_id: c.ids.2, thread_id: c.ids.3 },
        );
        for (i, v) in d.into_iter().enumerate() {
            out.store(l * 4 + i as i32, v);
        }
    })
}

/// The registers of an input: `a[lane][reg]`, `b[lane][reg]`, metadata, SFA, SFB.
#[derive(Clone)]
struct Input {
    a: [[u32; 4]; 32],
    b: [[u32; 4]; 32],
    e: [u32; 32],
    sfa: [u32; 32],
    sfb: [u32; 32],
}

impl Input {
    fn words(&self) -> Vec<u32> {
        let mut w = vec![0u32; 32 * 11];
        for l in 0..32 {
            w[l * 11..l * 11 + 4].copy_from_slice(&self.a[l]);
            w[l * 11 + 4..l * 11 + 8].copy_from_slice(&self.b[l]);
            w[l * 11 + 8] = self.e[l];
            w[l * 11 + 9] = self.sfa[l];
            w[l * 11 + 10] = self.sfb[l];
        }
        w
    }
}

fn splat(c: Case, code: u32) -> u32 {
    let (per, bits) = c.per();
    (0..per).fold(0, |acc, j| acc | code << (bits * j))
}

/// All of A and B one, every metadata nibble `meta`, every scale factor one.
fn base(c: Case, meta: u32) -> Input {
    let sf = splat(Case { fp4: false, ..c }, c.sf_one());
    Input {
        a: [[splat(c, c.one()); 4]; 32],
        b: [[splat(c, c.one()); 4]; 32],
        e: [meta * 0x1111_1111; 32],
        sfa: [sf; 32],
        sfb: [sf; 32],
    }
}

/// The nonzero E2M1 / positive E4M3 code naming B slot `idx` (within its lane quad) in
/// encoding `digit` (FP4 needs two launches: base-14 digits).
fn b_code(c: Case, idx: usize, digit: usize) -> u32 {
    if c.fp4 {
        let d = if digit == 0 { idx % 14 } else { idx / 14 };
        if d < 7 { d as u32 + 1 } else { d as u32 + 2 }
    } else {
        0x30 + idx as u32
    }
}

fn b_digit(c: Case, bits: u32) -> Option<usize> {
    let v = f32::from_bits(bits);
    if c.fp4 {
        (1..16u32).filter(|&x| x != 8).find(|&x| F4E2M1FN(x as u8).to_f32() == v).map(|x| {
            let x = x as usize;
            if x < 8 { x - 1 } else { x - 2 }
        })
    } else {
        (0..64).find(|&i| F8E4M3FN(0x30 + i as u8).to_f32() == v).map(|i| i as usize)
    }
}

/// B with slot `(lane % 4, reg, j)` of every lane holding its own code.
fn encoded_b(c: Case, digit: usize) -> [[u32; 4]; 32] {
    let (per, bits) = c.per();
    let mut b = [[0u32; 4]; 32];
    for (l, regs) in b.iter_mut().enumerate() {
        for (r, w) in regs.iter_mut().enumerate() {
            for j in 0..per {
                *w |= b_code(c, (l % 4) * 4 * per + r * per + j, digit) << (bits * j);
            }
        }
    }
    b
}

type Runner<'r> = dyn FnMut(Case, &Input) -> Vec<u32> + 'r;

fn sim_runner() -> impl FnMut(Case, &Input) -> Vec<u32> {
    |c, input| {
        let k = kernel(c);
        let mut args = vec![KernelArg::buffer(&input.words()), KernelArg::buffer(&vec![0f32; 128])];
        k.simulate(LaunchConfig::new([1, 1, 1], [32, 1, 1]), &mut args).unwrap();
        args[1].to_vec::<f32>().iter().map(|x| x.to_bits()).collect()
    }
}

/// `(row, col)` of output `i` of lane `lane`.
fn d_place(lane: usize, i: usize) -> (usize, usize) {
    (lane / 4 + 8 * (i >> 1), 2 * (lane % 4) + (i & 1))
}

/// Probe 1: one nonzero element of A (slot `lane, reg, j`) with metadata `meta`
/// everywhere: the row it lands in and, for each column, the B slot (quad-lane, reg, j)
/// it multiplied.
fn a_probe(run: &mut Runner, c: Case, meta: u32, lane: usize, reg: usize, j: usize) -> Vec<(usize, usize, usize)> {
    let (_, bits) = c.per();
    let digits = if c.fp4 { 2 } else { 1 };
    let mut found: Vec<(usize, usize, usize)> = Vec::new();
    let mut got = Vec::new();
    for digit in 0..digits {
        let mut x = base(c, meta);
        x.a = [[0; 4]; 32];
        x.a[lane][reg] = c.one() << (bits * j);
        x.b = encoded_b(c, digit);
        got.push(run(c, &x));
    }
    for l in 0..32 {
        for i in 0..4 {
            if got[0][l * 4 + i] == 0 {
                continue;
            }
            let (row, col) = d_place(l, i);
            let d0 = b_digit(c, got[0][l * 4 + i]).unwrap_or(999);
            let idx = if c.fp4 { d0 + 14 * b_digit(c, got[1][l * 4 + i]).unwrap_or(999) } else { d0 };
            found.push((row, col, idx));
        }
    }
    found
}

/// Probe 2: SFA (or SFB) byte `byte` of lane `lane` two, all else one: `(row, col, D - base)`
/// of every output that changed, with A nonzero only in registers `regs`.
fn sf_probe(
    run: &mut Runner,
    c: Case,
    b_side: bool,
    lane: usize,
    byte: usize,
    regs: &[usize],
) -> Vec<(usize, usize, f32)> {
    let mut x = base(c, 0x4);
    for l in 0..32 {
        for r in 0..4 {
            if !regs.contains(&r) {
                x.a[l][r] = 0;
            }
        }
    }
    let b0 = run(c, &x);
    let w = if b_side { &mut x.sfb[lane] } else { &mut x.sfa[lane] };
    *w = (*w & !(0xff << (8 * byte))) | c.sf_two() << (8 * byte);
    let b1 = run(c, &x);
    let mut out = Vec::new();
    for l in 0..32 {
        for i in 0..4 {
            if b0[l * 4 + i] != b1[l * 4 + i] {
                let (row, col) = d_place(l, i);
                out.push((row, col, f32::from_bits(b1[l * 4 + i]) - f32::from_bits(b0[l * 4 + i])));
            }
        }
    }
    out
}

/// Probe 3: which metadata nibble (lane, nibble) moves A slot `(lane, reg, j)`: flip each
/// nibble from 0b0100 to 0b1110 and see whether the outputs change.
fn meta_probe(run: &mut Runner, c: Case, lane: usize, reg: usize, j: usize) -> Vec<(usize, usize)> {
    let (_, bits) = c.per();
    let mut x = base(c, 0x4);
    x.a = [[0; 4]; 32];
    x.a[lane][reg] = c.one() << (bits * j);
    x.b = encoded_b(c, 0);
    let b0 = run(c, &x);
    let mut hits = Vec::new();
    for l in 0..32 {
        let mut y = x.clone();
        y.e[l] = 0xEEEE_EEEE;
        if run(c, &y) == b0 {
            continue;
        }
        for q in 0..8 {
            let mut y = x.clone();
            y.e[l] = (0x4444_4444 & !(0xf << (4 * q))) | 0xE << (4 * q);
            if run(c, &y) != b0 {
                hits.push((l, q));
            }
        }
    }
    hits
}

/// Every probe of case `c`, one line each, given to `emit` as it is found (the most telling
/// first).
fn probe_lines(run: &mut Runner, c: Case, emit: &mut dyn FnMut(String)) {
    let (per, _) = c.per();
    let tag = format!("{:?} ids {:?}", c.kind, c.ids);
    let layouts = c.ids == (0, 0, 0, 0);
    let a_pass = |run: &mut Runner, emit: &mut dyn FnMut(String), meta: u32| {
        for lane in 0..32 {
            for reg in 0..4 {
                for j in 0..per {
                    let f = a_probe(run, c, meta, lane, reg, j);
                    emit(format!("A {tag} meta {meta:#x} slot {lane} {reg} {j} -> {f:?}"));
                }
            }
        }
    };
    let s_pass = |run: &mut Runner, emit: &mut dyn FnMut(String), sets: &[&[usize]]| {
        for b_side in [false, true] {
            for lane in 0..32 {
                for byte in 0..4 {
                    for regs in sets {
                        let d = sf_probe(run, c, b_side, lane, byte, regs);
                        if !d.is_empty() {
                            let side = if b_side { "SFB" } else { "SFA" };
                            emit(format!("S {tag} {side} lane {lane} byte {byte} a-regs {regs:?} -> {d:?}"));
                        }
                    }
                }
            }
        }
    };
    if layouts {
        a_pass(run, emit, 0x4);
    }
    s_pass(run, emit, &[&[0, 1, 2, 3]]);
    if layouts {
        a_pass(run, emit, 0xE);
        for lane in [0, 1, 2, 3, 4, 13] {
            for reg in 0..4 {
                for j in (0..per).step_by(if c.fp4 { 2 } else { 1 }) {
                    let h = meta_probe(run, c, lane, reg, j);
                    emit(format!("E {tag} slot {lane} {reg} {j} -> {h:?}"));
                }
            }
        }
    }
    s_pass(run, emit, &[&[0, 1], &[2, 3], &[0], &[1]]);
}

fn cases_in_order() -> Vec<Case> {
    let c = cases();
    vec![c[3], c[0], c[4], c[1], c[2]]
}

fn sink() -> impl FnMut(String) {
    use std::io::Write;
    let mut file = std::env::var("CUTE_RS_PROBE_OUT").ok().map(|p| std::fs::File::create(p).unwrap());
    move |line: String| match &mut file {
        Some(f) => {
            writeln!(f, "{line}").unwrap();
            f.flush().unwrap();
        }
        None => println!("{line}"),
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "run by hand on an sm_120 GPU"]
fn probe_device() {
    let Some(dev) = gpu_device::device(12, "gpu_sm120_mma") else { return };
    let mut emit = sink();
    for c in cases_in_order() {
        let k = kernel(c);
        let loaded = dev.load(&k);
        let mut run = |_: Case, input: &Input| -> Vec<u32> {
            let mut args = vec![KernelArg::buffer(&input.words()), KernelArg::buffer(&vec![0f32; 128])];
            loaded.launch(LaunchConfig::new([1, 1, 1], [32, 1, 1]), &mut args);
            args[1].to_vec::<f32>().iter().map(|x| x.to_bits()).collect()
        };
        probe_lines(&mut run, c, &mut emit);
    }
}

#[test]
#[ignore = "prints the simulator's answers to the probes"]
fn probe_simulator() {
    let mut run = sim_runner();
    let mut emit = sink();
    for c in cases_in_order() {
        probe_lines(&mut run, c, &mut emit);
    }
}

// ---------------------------------------------------------------------------------------
// What an RTX PRO 4000 Blackwell (sm_120) answered on 2026-12-01, checked on the simulator.
// ---------------------------------------------------------------------------------------

/// The metadata nibble the device read for A slot `(lane, reg, j)`: chunk `c` (of four
/// containers or eight FP4 values) of row `r` in lane `4 (r % 8) + r / 8 + 2 (c / 8)`, nibble
/// `c % 8`.
fn device_metadata_slot(c: Case, lane: usize, reg: usize, j: usize) -> (usize, usize) {
    let (g, t) = (lane / 4, lane % 4);
    let row = g + 8 * (reg & 1);
    let (col, per_chunk) = if c.fp4 { (8 * t + j + 32 * (reg >> 1), 4) } else { (4 * t + j + 16 * (reg >> 1), 2) };
    let chunk = col / per_chunk;
    (4 * (row % 8) + row / 8 + 2 * (chunk / 8), chunk % 8)
}

#[test]
fn metadata_is_read_as_the_device_reads_it() {
    let mut run = sim_runner();
    let [mxf8, _, nvf4, _, mxf4] = cases();
    // Every A slot of MXF8F6F4; for FP4 (pairs share a field) the even values of lanes 0 to 4
    // and 13, as probed on the device.
    for lane in 0..32 {
        for reg in 0..4 {
            for j in 0..4 {
                assert_eq!(meta_probe(&mut run, mxf8, lane, reg, j), [device_metadata_slot(mxf8, lane, reg, j)]);
            }
        }
    }
    for c in [mxf4, nvf4] {
        for lane in [0, 1, 2, 3, 4, 13] {
            for reg in 0..4 {
                for j in (0..8).step_by(2) {
                    assert_eq!(meta_probe(&mut run, c, lane, reg, j), [device_metadata_slot(c, lane, reg, j)]);
                }
            }
        }
    }
    // Lines of the device's log, verbatim: lane 0 holds row 0's first eight fields, lane 1
    // row 8's, lane 2 row 0's last eight (not the 16-bit m16n8k32 layout's nibbles 4 to 7
    // for row 8).
    assert_eq!(meta_probe(&mut run, mxf8, 0, 1, 0), [(1, 0)]);
    assert_eq!(meta_probe(&mut run, mxf8, 0, 2, 0), [(2, 0)]);
    assert_eq!(meta_probe(&mut run, mxf8, 1, 2, 0), [(2, 2)]);
    assert_eq!(meta_probe(&mut run, mxf4, 0, 0, 4), [(0, 1)]);
}

#[test]
fn operands_and_scales_land_where_the_device_put_them() {
    let mut run = sim_runner();
    let [mxf8_ids, mxf4_ids, nvf4, mxf8, mxf4] = cases();
    let row = |r: usize, idx: usize| (0..8).map(|n| (r, n, idx)).collect::<Vec<_>>();
    // One A element against B naming its slots: (row, column, B slot within the quad).
    assert_eq!(a_probe(&mut run, mxf8, 0x4, 0, 0, 2), row(0, 16));
    assert_eq!(a_probe(&mut run, mxf8, 0x4, 1, 3, 3), row(8, 57));
    assert_eq!(a_probe(&mut run, mxf8, 0xE, 0, 2, 1), row(0, 11));
    assert_eq!(a_probe(&mut run, mxf8, 0xE, 1, 0, 2), row(0, 50));
    assert_eq!(a_probe(&mut run, mxf4, 0xE, 5, 2, 3), row(1, 87));
    // One scale factor of 2: SFA row r from lane 4 (r % 8) + 2 tid + r / 8 at byte bid + j,
    // SFB column n from lane 4 n + tid; a 1X factor covers all 64 K of MXF8F6F4, a 2X one 64
    // of MXF4's 128 and a 4X one 32.
    let all = [0, 1, 2, 3];
    let d = |r: usize, delta: f32| (0..8).map(|n| (r, n, delta)).collect::<Vec<_>>();
    assert_eq!(sf_probe(&mut run, mxf8_ids, false, 2, 3, &all), d(0, 32.0));
    assert_eq!(sf_probe(&mut run, mxf8_ids, false, 15, 3, &all), d(11, 32.0));
    assert_eq!(sf_probe(&mut run, mxf8, false, 1, 0, &[0, 1]), d(8, 16.0));
    assert_eq!(sf_probe(&mut run, mxf4_ids, false, 2, 2, &all), d(0, 32.0));
    assert_eq!(sf_probe(&mut run, mxf4_ids, false, 3, 2, &all), d(8, 32.0));
    assert_eq!(sf_probe(&mut run, nvf4, false, 0, 1, &[0]), d(0, 16.0));
    assert_eq!(sf_probe(&mut run, nvf4, false, 4, 0, &[0]), d(1, 16.0));
    for n in 0..8 {
        let got = sf_probe(&mut run, mxf8_ids, true, 4 * n + 2, 1, &all);
        assert_eq!(got.len(), 16);
        assert!(got.iter().all(|&(_, c, delta)| c == n && delta == 32.0));
    }
}
