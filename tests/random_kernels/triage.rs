// SPDX-License-Identifier: MIT OR Apache-2.0

//! Triage of the kernels that differed: the buffers `CUTE_RS_CROSSCHECK_DUMP` saved from the
//! device are matched with the regenerated kernel, simulated again (so that a fix to the
//! simulator shows), and every value that differs is counted exactly once.
//!
//! A differing value is a *root* when nothing it depends on differs: no value it was computed
//! from, no condition or trip count of a branch or loop it is in, and (for values read from
//! other threads: shared memory, shuffles, votes, `mma.sync`) nothing those threads wrote. A
//! root is counted under its instruction's class, which [`verdict`] says the rule for. Every
//! other differing value is a *consequence* and is counted under the class of the earliest
//! root it depends on. Within a loop, where values depend on each other in a cycle, the
//! earliest value of the cycle is taken as the root.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;

use cute_rs::ir::{BufferId, DType, KernelIr, MemSpace, Op, Param, Region, ValueId};

use super::families::{Case, generate};
use super::prog::{Tol, show};
use super::values;

fn element(bytes: &[u8], ty: DType, i: usize) -> Option<u128> {
    let w = ty.bytes();
    let b = bytes.get(i * w..(i + 1) * w)?;
    let mut full = [0u8; 16];
    full[..w].copy_from_slice(b);
    Some(u128::from_le_bytes(full))
}

/// The distance in units in the last place between two floats of `ty` (for finite values of
/// one sign), or `None`.
pub fn ulps(ty: DType, a: u128, b: u128) -> Option<u128> {
    let order = |x: u128| -> Option<i128> {
        let w = ty.bits() as u32;
        let sign = x >> (w - 1) & 1 == 1;
        let mag = (x & ((1u128 << (w - 1)) - 1)) as i128;
        let (exp_bits, man_bits) = match ty {
            DType::F32 => (8, 23),
            DType::F64 => (11, 52),
            DType::F16 => (5, 10),
            DType::BF16 => (8, 7),
            _ => return None,
        };
        if (mag >> man_bits) == (1 << exp_bits) - 1 {
            return None;
        }
        Some(if sign { -mag } else { mag })
    };
    Some((order(a)? - order(b)?).unsigned_abs())
}

fn is_nan(ty: DType, bits: u128) -> bool {
    let (exp, man) = match ty {
        DType::F32 => (8, 23),
        DType::F64 => (11, 52),
        DType::F16 => (5, 10),
        DType::BF16 => (8, 7),
        _ => return false,
    };
    (bits >> man) & ((1 << exp) - 1) == (1 << exp) - 1 && bits & ((1 << man) - 1) != 0
}

/// What kind of value `bits` of type `ty` is, for summarising differences.
fn kind(ty: DType, bits: u128) -> &'static str {
    if !ty.is_float() {
        return "int";
    }
    let canonical = match ty {
        DType::F32 => 0x7fff_ffff,
        DType::F16 | DType::BF16 => 0x7fff,
        _ => u128::MAX,
    };
    if is_nan(ty, bits) {
        return if bits == canonical { "canonical NaN" } else { "NaN" };
    }
    let w = ty.bits() as u32;
    let mag = bits & ((1u128 << (w - 1)) - 1);
    let inf = match ty {
        DType::F32 => 0x7f80_0000,
        DType::F64 => 0x7ff0_0000_0000_0000,
        DType::F16 => 0x7c00,
        DType::BF16 => 0x7f80,
        _ => u128::MAX,
    };
    if mag == inf { "inf" } else { "finite" }
}

/// The pattern output buffers start with: a slot holding it was not written.
fn unwritten(ty: DType, bits: u128) -> bool {
    let w = ty.bytes();
    bits == u128::from_le_bytes([0xa5; 16]) & if w == 16 { u128::MAX } else { (1u128 << (8 * w)) - 1 }
}

/// The rule a class of root differences falls under, from its name.
pub fn verdict(key: &str) -> &'static str {
    let has = |s: &str| key.contains(s);
    if has("(approximation)") || has("(after an approximation in the same loop)") {
        "allowed: hardware approximation"
    } else if has("(tensor core)") {
        "allowed: tensor-core arithmetic"
    } else if has("[trip count after lop3]") {
        "toolchain: lop3 with a repeated operand, then or"
    } else if has("unclamped") && has("operand out of range or NaN") {
        "allowed: float to integer out of range (poison)"
    } else if has("(a widening of abs.f32)") {
        "toolchain: abs.f32 then cvt.f64.f32 (the device's NaN keeps its sign and payload)"
    } else if key.starts_with("probe") {
        "allowed: undefined (MIN / -1, the probe)"
    } else if has("i32 of Abs") || has("i32 of Neg") {
        "toolchain: abs.s16/neg.s16 of MIN, then a signed use"
    } else if has("[NaN payload]")
        && (has("(operands computed from constants)")
            || has("(a constant NaN operand)")
            || has("(a constant operand)")
            || has("(an operand used twice)")
            || has("(a conversion of a conversion)")
            || has("(a product with a Boolean)")
            || has("(the device's NaN is an operand, unchanged)"))
    {
        "allowed: NaN computed by LLVM at compile time"
    } else if has("[NaN payload]") && (has(" f64") || has(".f64") || has("f64->")) {
        "allowed: which NaN of several (Float64)"
    } else if has("[after lop3]") {
        "toolchain: lop3 with a repeated operand, then or"
    } else if has("[compare of sin/cos.approx]") {
        "toolchain: sin/cos.approx of inf or NaN compared as if in [-1, 1]"
    } else if has("[bfe of a constant]") {
        "toolchain: bfe.u32 of a constant with a position past the width (sm_90)"
    } else if has("[narrow integer converted from a float]") {
        "toolchain: cvt.rzi.s8/s16 result used without its sign extension (sm_90)"
    } else if key.starts_with("HalfInst")
        && !has("[NaN payload]")
        && (has("(operands computed from constants)")
            || has("(two constant operands)")
            || has("(an operand used twice)"))
    {
        "toolchain: fma.rn.bf16x2 of constants"
    } else if has("[sat after wrap]") {
        "toolchain: sub.sat(x + d, d) gives x"
    } else if has("[through f16]") {
        "toolchain: LLVM drops the f16 step of an int -> f16 -> float chain"
    } else {
        "CHECK"
    }
}

/// The values each value is computed from, and those that decide whether and how often the
/// instruction that computes it runs. `true` marks a dependence on other threads' values.
struct Deps {
    edges: HashMap<ValueId, Vec<(ValueId, bool)>>,
}

/// A stand-in node for a buffer the threads write together (atomic counters).
fn buffer_node(b: BufferId) -> ValueId {
    ValueId(u32::MAX - b.0)
}

impl Deps {
    fn new(ir: &KernelIr) -> Deps {
        let mut writes: HashMap<BufferId, Vec<ValueId>> = HashMap::new();
        fn collect(r: &Region, ctrl: &[ValueId], w: &mut HashMap<BufferId, Vec<ValueId>>) {
            for inst in &r.insts {
                let mut add = |b: BufferId, vs: Vec<ValueId>| {
                    w.entry(b).or_default().extend(vs.into_iter().chain(ctrl.iter().copied()))
                };
                match &inst.op {
                    Op::Store { buffer, .. } | Op::Atomic { buffer, .. } | Op::Red { buffer, .. } => {
                        add(*buffer, inst.op.operands())
                    }
                    Op::CpAsync { dst, .. } => add(*dst, inst.op.operands()),
                    // Each lane's registers go to rows other lanes give the addresses of.
                    Op::StMatrix { buffer, .. } => add(*buffer, inst.op.operands()),
                    Op::If { cond, then_region, else_region, .. } => {
                        let c: Vec<ValueId> = ctrl.iter().copied().chain([*cond]).collect();
                        collect(then_region, &c, w);
                        collect(else_region, &c, w);
                    }
                    Op::For { lower, upper, step, body, .. } => {
                        let c: Vec<ValueId> = ctrl.iter().copied().chain([*lower, *upper, *step]).collect();
                        collect(body, &c, w);
                    }
                    Op::While { cond, body, .. } => {
                        collect(cond, ctrl, w);
                        let c: Vec<ValueId> = ctrl.iter().copied().chain(cond.yields.iter().copied()).collect();
                        collect(body, &c, w);
                    }
                    _ => {}
                }
            }
        }
        collect(&ir.body, &[], &mut writes);
        let mut d = Deps { edges: HashMap::new() };
        d.walk(ir, &ir.body, &[], &writes);
        for (b, vs) in &writes {
            if ir.buffer(*b).space == MemSpace::Global {
                d.edges.insert(buffer_node(*b), vs.iter().map(|&v| (v, true)).collect());
            }
        }
        d
    }

    fn set(&mut self, r: ValueId, local: impl IntoIterator<Item = ValueId>, cross: impl IntoIterator<Item = ValueId>) {
        let e = self.edges.entry(r).or_default();
        e.extend(local.into_iter().map(|v| (v, false)));
        e.extend(cross.into_iter().map(|v| (v, true)));
    }

    fn walk(&mut self, ir: &KernelIr, r: &Region, ctrl: &[ValueId], writes: &HashMap<BufferId, Vec<ValueId>>) {
        for inst in &r.insts {
            let op = &inst.op;
            let c = ctrl.to_vec();
            match op {
                Op::If { cond, then_region, else_region, results } => {
                    let inner: Vec<ValueId> = ctrl.iter().copied().chain([*cond]).collect();
                    self.walk(ir, then_region, &inner, writes);
                    self.walk(ir, else_region, &inner, writes);
                    for (k, &res) in results.iter().enumerate() {
                        self.set(
                            res,
                            [*cond, then_region.yields[k], else_region.yields[k]].into_iter().chain(c.clone()),
                            [],
                        );
                    }
                }
                Op::For { iv, lower, upper, step, init, args, body, results, .. } => {
                    let bounds = [*lower, *upper, *step];
                    let inner: Vec<ValueId> = ctrl.iter().copied().chain(bounds).collect();
                    self.set(*iv, bounds.into_iter().chain(c.clone()), []);
                    for k in 0..args.len() {
                        let from = [init[k], body.yields[k]].into_iter().chain(bounds).chain(c.clone());
                        self.set(args[k], from.clone(), []);
                        self.set(results[k], from, []);
                    }
                    self.walk(ir, body, &inner, writes);
                }
                Op::While { init, cond_args, cond, body_args, body, results } => {
                    for k in 0..init.len() {
                        let from: Vec<ValueId> = [init[k], body.yields[k]]
                            .into_iter()
                            .chain(cond.yields.iter().copied())
                            .chain(c.clone())
                            .collect();
                        for r in [cond_args[k], body_args[k], results[k]] {
                            self.set(r, from.clone(), []);
                        }
                    }
                    self.walk(ir, cond, ctrl, writes);
                    let inner: Vec<ValueId> = ctrl.iter().copied().chain(cond.yields.iter().copied()).collect();
                    self.walk(ir, body, &inner, writes);
                }
                Op::Load { buffer, .. } if ir.buffer(*buffer).space == MemSpace::Shared => {
                    let w = writes.get(buffer).cloned().unwrap_or_default();
                    for res in op.results() {
                        self.set(res, op.operands().into_iter().chain(c.clone()), w.clone());
                    }
                }
                Op::LdMatrix { buffer, .. } => {
                    let w = writes.get(buffer).cloned().unwrap_or_default();
                    for res in op.results() {
                        self.set(res, c.clone(), op.operands().into_iter().chain(w.clone()));
                    }
                }
                Op::Shuffle { .. } | Op::Vote { .. } | Op::Match { .. } | Op::Redux { .. } | Op::Mma { .. } => {
                    for res in op.results() {
                        self.set(res, c.clone(), op.operands());
                    }
                }
                _ => {
                    for res in op.results() {
                        self.set(res, op.operands().into_iter().chain(c.clone()), []);
                    }
                }
            }
        }
    }

    /// Every value `v` depends on, through values of its own thread (`false`) or of others.
    fn cone(&self, v: ValueId) -> (HashSet<ValueId>, HashSet<ValueId>) {
        let (mut local, mut cross) = (HashSet::new(), HashSet::new());
        let mut stack: Vec<(ValueId, bool)> = self.edges.get(&v).into_iter().flatten().copied().collect();
        while let Some((u, crossed)) = stack.pop() {
            let fresh = if crossed { cross.insert(u) } else { local.insert(u) };
            if !fresh || (!crossed && cross.contains(&u)) {
                continue;
            }
            for &(w, c) in self.edges.get(&u).into_iter().flatten() {
                stack.push((w, crossed || c));
            }
        }
        (local, cross)
    }
}

/// A value of the kernel that differs in one thread (`thread` is `None` for a whole buffer).
#[derive(Clone)]
struct Diff {
    value: ValueId,
    thread: usize,
    /// The class it is counted under if it is a root, and an example of it.
    key: String,
    example: String,
    ulps: Option<u128>,
    pair: String,
}

#[derive(Default)]
struct Row {
    roots: usize,
    consequences: usize,
    kernels: BTreeSet<String>,
    max_ulps: Option<u128>,
    pairs: BTreeMap<String, usize>,
    examples: Vec<String>,
}

/// The class of a root difference of slot `slot` in thread `t`. `from_constants` says whether a
/// value is computed from constants alone (LLVM may then compute it when it compiles).
fn root_key(
    case: &Case,
    slot: &super::prog::Slot,
    ty: DType,
    g: u128,
    s: u128,
    sv: &dyn Fn(ValueId) -> Option<u128>,
    from_constants: &dyn Fn(ValueId) -> bool,
    approx_upstream: bool,
) -> String {
    let mut key = match slot.tol {
        Tol::Exact => slot.class.clone(),
        Tol::Approx => format!("{} (approximation)", slot.class),
        Tol::TensorCore => format!("{} (tensor core)", slot.class),
    };
    let ir = case.kernel.ir();
    let nan_result = ty.is_float() && is_nan(ty, g) && is_nan(ty, s);
    // A loop's carried value that the loop never changes is its initial value.
    let unchanged = loop_invariants(ir);
    let constant_nan = |x: &ValueId| {
        let x = resolve(&unchanged, *x);
        let t = ir.dtype(x);
        case.constants.get(&x).is_some_and(|c| t.is_float() && is_nan(t, c.bits128()))
    };
    let duplicate = slot.operands.iter().enumerate().any(|(i, x)| slot.operands[..i].contains(x));
    let defs = definitions(ir);
    // A float conversion of a float conversion, looking through an absolute value or negation
    // (LLVM merges the two conversions) and through a loop that leaves the value unchanged.
    let float_cast = |x: &ValueId| {
        let x = resolve(&unchanged, *x);
        matches!(defs.get(&x), Some(Op::Cast { x: y, .. }) if ir.dtype(*y).is_float() && ir.dtype(x).is_float())
    };
    let conversion_of_conversion = matches!(defs.get(&slot.value), Some(Op::Cast { x, .. }) if float_cast(x)
        || matches!(defs.get(x), Some(Op::FloatInst { func: cute_rs::ir::FloatFn::Abs, args, .. }) if float_cast(&args[0]))
        || matches!(defs.get(x), Some(Op::Unary { op: cute_rs::ir::UnaryOp::Abs | cute_rs::ir::UnaryOp::Neg, x: y, .. }) if float_cast(y)));
    // Operands that are one value: the same SSA value, the same value converted twice, or a
    // select of which one side is the other operand.
    let root_of = |x: ValueId| match defs.get(&x) {
        Some(Op::Bitcast { x: y, .. }) | Some(Op::Cast { x: y, .. }) => *y,
        _ => x,
    };
    let shares = slot.operands.iter().enumerate().any(|(i, a)| {
        slot.operands[..i].iter().any(|b| {
            root_of(*a) == root_of(*b)
                || matches!(defs.get(a), Some(Op::Select { on_true, on_false, .. }) if on_true == b || on_false == b)
                || matches!(defs.get(b), Some(Op::Select { on_true, on_false, .. }) if on_true == a || on_false == a)
        })
    });
    // A Float32 absolute value widened to Float64, after which the device's NaN keeps its sign
    // and payload, where the simulator's abs.f32 gives the canonical NaN.
    let widened_abs = matches!(defs.get(&slot.value), Some(Op::Cast { x, result }) if ir.dtype(*result) == DType::F64
        && matches!(defs.get(x), Some(Op::FloatInst { func: cute_rs::ir::FloatFn::Abs, .. })));
    // A product with a Boolean converted to a float, which LLVM turns into a select.
    let times_bool = matches!(defs.get(&slot.value), Some(Op::Binary { op: cute_rs::ir::BinaryOp::Mul, lhs, rhs, .. })
        if [lhs, rhs].iter().any(|x| matches!(defs.get(x), Some(Op::Cast { x: y, .. }) if ir.dtype(*y) == DType::Bool)));
    // The device's NaN is one of the operands, unchanged: Float16, BFloat16 and Float32
    // arithmetic on the device gives the canonical NaN, so the compiler passed it on.
    let gpu_is_operand = nan_result
        && matches!(ty, DType::F16 | DType::BF16 | DType::F32)
        && slot.operands.iter().any(|&x| sv(x) == Some(g));
    let constants_in = slot.operands.iter().filter(|&&x| from_constants(x)).count();
    if !slot.operands.is_empty() && slot.operands.iter().all(|&x| from_constants(x)) {
        key.push_str(" (operands computed from constants)");
    } else if slot.operands.iter().any(constant_nan) {
        key.push_str(" (a constant NaN operand)");
    } else if nan_result && slot.operands.iter().any(|&x| from_constants(x)) {
        key.push_str(" (a constant operand)");
    } else if duplicate || (nan_result && shares) {
        key.push_str(" (an operand used twice)");
    } else if nan_result && conversion_of_conversion {
        key.push_str(" (a conversion of a conversion)");
    } else if nan_result && widened_abs {
        key.push_str(" (a widening of abs.f32)");
    } else if nan_result && times_bool {
        key.push_str(" (a product with a Boolean)");
    } else if gpu_is_operand {
        key.push_str(" (the device's NaN is an operand, unchanged)");
    } else if constants_in >= 2 {
        key.push_str(" (two constant operands)");
    } else if approx_upstream
        && (["For ", "While ", "If "].iter().any(|c| slot.class.starts_with(c))
            || slot.operands.iter().any(|&x| sv(x).is_none() && !case.constants.contains_key(&x)))
    {
        key.push_str(" (after an approximation in the same loop)");
    }
    if slot.class.ends_with("unclamped") {
        let x = slot.operands[0];
        let fits = match sv(x) {
            Some(bits) => values::float_fits_int(ir.dtype(x), bits, ty),
            // Not stored (a loop's or branch's own value): out of range if the simulator
            // saturated it.
            // (A NaN gives 0 in the simulator; the device often gives the most negative value.)
            None => {
                let w = ty.bits() as u32;
                let (min, max) =
                    if ty.is_signed() { (1u128 << (w - 1), (1u128 << (w - 1)) - 1) } else { (0, (1u128 << w) - 1) };
                let sign = 1u128 << (w - 1);
                s != min && s != max && !(s == 0 && (g == min || g == max || g == sign))
            }
        };
        key.push_str(if fits { ", operand in range" } else { ", operand out of range or NaN" });
    }
    if nan_result {
        key.push_str(" [NaN payload]");
    }
    if unwritten(ty, g) || unwritten(ty, s) {
        key.push_str(" [one side not written]");
    }
    key.push_str(&special_pattern(case, slot, &defs));
    key
}

/// The loop-carried values that a loop never changes (its body yields them back), with the
/// loop's results for them: each mapped to the loop's initial value, which it always equals.
fn loop_invariants(ir: &KernelIr) -> HashMap<ValueId, ValueId> {
    fn walk(r: &Region, m: &mut HashMap<ValueId, ValueId>) {
        for i in &r.insts {
            match &i.op {
                Op::For { init, args, body, results, .. } => {
                    for k in 0..init.len() {
                        if body.yields.get(k) == Some(&args[k]) {
                            m.insert(args[k], init[k]);
                            m.insert(results[k], init[k]);
                        }
                    }
                }
                Op::While { init, cond_args, body_args, body, results, .. } => {
                    for k in 0..init.len() {
                        if body.yields.get(k) == Some(&body_args[k]) {
                            for x in [cond_args[k], body_args[k], results[k]] {
                                m.insert(x, init[k]);
                            }
                        }
                    }
                }
                _ => {}
            }
            for sub in i.op.regions() {
                walk(sub, m);
            }
        }
    }
    let mut m = HashMap::new();
    walk(&ir.body, &mut m);
    m
}

fn resolve(unchanged: &HashMap<ValueId, ValueId>, mut x: ValueId) -> ValueId {
    for _ in 0..64 {
        match unchanged.get(&x) {
            Some(&y) if y != x => x = y,
            _ => break,
        }
    }
    x
}

/// For each value computed in a loop's body, and each loop result: the trip counts or bounds
/// of the loops it is in or comes from (`For` upper bounds, the right-hand side of a `While`'s
/// comparison).
fn loop_bounds(ir: &KernelIr) -> HashMap<ValueId, Vec<ValueId>> {
    fn walk(r: &Region, outer: &[ValueId], m: &mut HashMap<ValueId, Vec<ValueId>>) {
        for i in &r.insts {
            let bound = match &i.op {
                Op::For { upper, .. } => Some(*upper),
                Op::While { cond, .. } => cond.insts.iter().find_map(|c| match &c.op {
                    Op::Cmp { result, rhs, .. } if cond.yields.first() == Some(result) => Some(*rhs),
                    _ => None,
                }),
                _ => None,
            };
            for res in i.op.results() {
                m.entry(res).or_default().extend(outer.iter().chain(&bound).copied());
            }
            let inner: Vec<ValueId> = outer.iter().chain(&bound).copied().collect();
            for sub in i.op.regions() {
                walk(sub, &inner, m);
            }
        }
    }
    let mut m = HashMap::new();
    walk(&ir.body, &[], &mut m);
    m
}

fn definitions(ir: &KernelIr) -> HashMap<ValueId, &Op> {
    fn index<'a>(r: &'a Region, defs: &mut HashMap<ValueId, &'a Op>) {
        for i in &r.insts {
            for res in i.op.results() {
                defs.insert(res, &i.op);
            }
            for sub in i.op.regions() {
                index(sub, defs);
            }
        }
    }
    let mut defs = HashMap::new();
    index(&ir.body, &mut defs);
    defs
}

/// Patterns the toolchain miscompiles, recognised from how the slot's operands were computed.
fn special_pattern(case: &Case, slot: &super::prog::Slot, defs: &HashMap<ValueId, &Op>) -> String {
    let ir = case.kernel.ir();
    use cute_rs::ir::{BinaryOp, FloatFn, IntFn, UnaryOp};
    // An approximate sine or cosine, perhaps converted to another float type.
    let sin_cos = |x: &ValueId| {
        let x = match defs.get(x) {
            Some(Op::Cast { x: y, .. }) if ir.dtype(*y).is_float() => y,
            _ => x,
        };
        matches!(defs.get(x), Some(Op::FloatInst { func: FloatFn::Sin | FloatFn::Cos, .. }))
            || matches!(defs.get(x), Some(Op::Unary { op: UnaryOp::Sin | UnaryOp::Cos, .. }))
    };
    let lop3_repeat = |x: &ValueId| {
        matches!(defs.get(x), Some(Op::IntInst { func: IntFn::Lop3 { .. }, args, .. })
            if args[0] == args[1] || args[0] == args[2] || args[1] == args[2])
    };
    // An Int8 or Int16 converted from a float (cvt.rzi.s8, cvt.rzi.s16), perhaps through
    // selects.
    fn narrow_cvt(ir: &KernelIr, defs: &HashMap<ValueId, &Op>, x: &ValueId, depth: usize) -> bool {
        matches!(ir.dtype(*x), DType::I8 | DType::I16)
            && depth < 8
            && match defs.get(x) {
                Some(Op::Cast { x: y, .. }) => ir.dtype(*y).is_float(),
                Some(Op::Select { on_true, on_false, .. }) => {
                    narrow_cvt(ir, defs, on_true, depth + 1) || narrow_cvt(ir, defs, on_false, depth + 1)
                }
                _ => false,
            }
    }
    let narrow_from_float = |x: &ValueId| narrow_cvt(ir, defs, x, 0);
    // A loop trip count `x & 7` with `x` (perhaps converted) the result of such a lop3.
    let lop3_count = |b: &ValueId| match defs.get(b) {
        Some(Op::Binary { op: BinaryOp::And, lhs, rhs, .. }) => [lhs, rhs]
            .iter()
            .any(|x| lop3_repeat(x) || matches!(defs.get(*x), Some(Op::Cast { x: y, .. }) if lop3_repeat(y))),
        _ => false,
    };
    if loop_bounds(ir).get(&slot.value).is_some_and(|bounds| bounds.iter().any(lop3_count)) {
        return " [trip count after lop3]".into();
    }
    match defs.get(&slot.value) {
        // A bit operation on the result of a lop3 with a repeated operand.
        Some(Op::Binary { op: BinaryOp::And | BinaryOp::Or | BinaryOp::Xor, lhs, rhs, .. })
            if lop3_repeat(lhs) || lop3_repeat(rhs) =>
        {
            " [after lop3]".into()
        }
        // A comparison of an approximate sine or cosine.
        Some(Op::Cmp { lhs, rhs, .. }) if sin_cos(lhs) || sin_cos(rhs) => " [compare of sin/cos.approx]".into(),
        // A comparison, mul.wide or widening of an 8- or 16-bit integer converted from a float
        // (through selects).
        Some(Op::Cmp { lhs, rhs, .. }) if narrow_from_float(lhs) || narrow_from_float(rhs) => {
            " [narrow integer converted from a float]".into()
        }
        Some(Op::IntInst { func: IntFn::MulWide, args, .. }) if args.iter().any(&narrow_from_float) => {
            " [narrow integer converted from a float]".into()
        }
        // bfe of a constant, which the sm_90 machine code expands into byte permutes and shifts.
        Some(Op::IntInst { func: IntFn::Bfe, args, .. }) if case.constants.contains_key(&args[0]) => {
            " [bfe of a constant]".into()
        }
        Some(Op::Cast { x, result }) if ir.dtype(*result).bits() > ir.dtype(*x).bits() && narrow_from_float(x) => {
            " [narrow integer converted from a float]".into()
        }
        // sub.sat(a, d) with a = x + d (or mad24 with d added), add.sat(a, d) with a = x - d.
        Some(Op::IntInst { func: IntFn::SubSat | IntFn::AddSat, args, .. }) => {
            let (a, d) = (args[0], args[1]);
            let wraps = match defs.get(&a) {
                Some(Op::Binary { op: BinaryOp::Add | BinaryOp::Sub, lhs, rhs, .. }) => *lhs == d || *rhs == d,
                Some(Op::IntInst { func: IntFn::Mad24 { .. }, args, .. }) => args[2] == d,
                _ => false,
            };
            if wraps { " [sat after wrap]".into() } else { String::new() }
        }
        // A widening of an f16 that was converted from an integer.
        Some(Op::Cast { result, x })
            if ir.dtype(*x) == DType::F16 && matches!(ir.dtype(*result), DType::F32 | DType::F64) =>
        {
            match defs.get(x) {
                Some(Op::Cast { x: y, .. }) if ir.dtype(*y).is_int() => " [through f16]".into(),
                _ => String::new(),
            }
        }
        _ => String::new(),
    }
}

/// The kernels a dump directory holds saved buffers for: (file stem, seed, index).
fn saved_kernels(dir: &Path) -> Vec<(String, u64, u64)> {
    let mut stems: BTreeSet<String> = BTreeSet::new();
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let file = entry.file_name().to_string_lossy().into_owned();
        if let Some((stem, rest)) = file.split_once(".arg")
            && rest.ends_with(".gpu.bin")
        {
            stems.insert(stem.to_string());
        }
    }
    stems
        .into_iter()
        .filter_map(|stem| {
            let (_, name) = stem.split_once("_rk_")?;
            let mut parts = name.split('_');
            let seed = parts.next()?.parse().ok()?;
            let index = parts.next()?.parse().ok()?;
            Some((stem, seed, index))
        })
        .collect()
}

/// Every `mma.sync` of the saved kernels, one line per warp: the kind, the kernel, the warp,
/// then the fragments of A, B, C (and the metadata E) and of D from the device and from the
/// simulator, each as lane-major hexadecimal bits (`lane * n + i`), for fitting a model of
/// the tensor cores outside the test.
pub fn mma_samples(dir: &Path) -> String {
    let mut out = String::new();
    for (stem, seed, index) in saved_kernels(dir) {
        let case = generate(seed, index);
        let load = |what: &str| -> Vec<Vec<u8>> {
            (0..case.args.len())
                .map(|i| std::fs::read(dir.join(format!("{stem}.arg{i}.{what}.bin"))).unwrap_or_default())
                .collect()
        };
        let (gpu, inputs) = (load("gpu"), load("in"));
        // A run saved by an older generator: its kernel is not the one regenerated now.
        let regenerated = case.args.iter().enumerate().all(|(i, a)| match a {
            cute_rs::sim::KernelArg::Bytes { data, .. } => {
                inputs[i].is_empty() || inputs[i] == *data || case.outs.iter().any(|o| o.arg == i)
            }
            _ => true,
        });
        if !regenerated {
            continue;
        }
        let mut args = case.args.clone();
        let sim: Vec<Vec<u8>> = match case.kernel.simulate(case.cfg, &mut args) {
            Ok(_) => args
                .iter()
                .map(|a| match a {
                    cute_rs::sim::KernelArg::Bytes { data, .. } => data.clone(),
                    _ => Vec::new(),
                })
                .collect(),
            Err(_) => load("sim"),
        };
        let ir = case.kernel.ir();
        let input = |v: ValueId, t: usize| -> Option<u128> {
            let place = case.places.get(&v)?;
            element(inputs.get(place.arg)?, ir.dtype(v), t * place.per + place.index)
        };
        let stored = |side: &[Vec<u8>], v: ValueId, t: usize| -> Option<u128> {
            case.outs.iter().find_map(|o| {
                let j = o.slots.iter().position(|s| s.value == v)?;
                element(side.get(o.arg)?, o.ty, t * o.slots.len() + j)
            })
        };
        fn mmas<'a>(r: &'a Region, found: &mut Vec<&'a Op>) {
            for i in &r.insts {
                if matches!(i.op, Op::Mma { .. }) {
                    found.push(&i.op);
                }
                for sub in i.op.regions() {
                    mmas(sub, found);
                }
            }
        }
        let mut found = Vec::new();
        mmas(&ir.body, &mut found);
        for op in found {
            let Op::Mma { kind, d, a, b, c, e } = op else { continue };
            for warp in 0..case.threads / 32 {
                let field = |vs: &[ValueId], f: &dyn Fn(ValueId, usize) -> Option<u128>| -> Option<String> {
                    let mut words = Vec::new();
                    for lane in 0..32 {
                        for &v in vs {
                            words.push(format!("{:x}", f(v, warp * 32 + lane)?));
                        }
                    }
                    Some(words.join(","))
                };
                let e: Vec<ValueId> = e.iter().copied().collect();
                let fields = [
                    field(a, &input),
                    field(b, &input),
                    field(c, &input),
                    field(&e, &input),
                    field(d, &|v, t| stored(&gpu, v, t)),
                    field(d, &|v, t| stored(&sim, v, t)),
                ];
                let [Some(fa), Some(fb), Some(fc), Some(fe), Some(fg), Some(fs)] = fields else { continue };
                out.push_str(&format!(
                    "{kind:?} rk_{seed}_{index} {warp} A={fa} B={fb} C={fc} E={fe} GPU={fg} SIM={fs}\n"
                ));
            }
        }
    }
    out
}

/// Every warpgroup MMA kernel ([`super::wgmma`]) of the saved runs, one line each: the types,
/// the kernel, N, K, the instruction's K, whether the first MMA adds C, whether A is in
/// registers, how the values were drawn, then A `(64, K)`, B `(N, K)`, C and D `(64, N)` from
/// the device and from the simulator, each row-major as hexadecimal bits.
pub fn wgmma_samples(dir: &Path) -> String {
    let mut out = String::new();
    for (stem, seed, index) in saved_kernels(dir) {
        let case = generate(seed, index);
        let Some(tile) = case.tile else { continue };
        let read = |i: usize, what: &str| std::fs::read(dir.join(format!("{stem}.arg{i}.{what}.bin"))).ok();
        use super::wgmma::{ARG_A, ARG_B, ARG_C, ARG_D};
        let (Some(a), Some(b), Some(c), Some(gpu)) =
            (read(ARG_A, "in"), read(ARG_B, "in"), read(ARG_C, "in"), read(ARG_D, "gpu"))
        else {
            continue;
        };
        let mut args = case.args.clone();
        let regenerated = [ARG_A, ARG_B, ARG_C].iter().zip([&a, &b, &c]).all(|(&i, saved)| match &args[i] {
            cute_rs::sim::KernelArg::Bytes { data, .. } => data == saved,
            _ => false,
        });
        if !regenerated {
            continue;
        }
        let sim = match case.kernel.simulate(case.cfg, &mut args) {
            Ok(_) => match &args[ARG_D] {
                cute_rs::sim::KernelArg::Bytes { data, .. } => data.clone(),
                _ => Vec::new(),
            },
            Err(_) => read(ARG_D, "sim").unwrap_or_default(),
        };
        let hex = |bytes: &[u8], ty: DType| -> String {
            let n = bytes.len() / ty.bytes();
            (0..n).map(|i| format!("{:x}", element(bytes, ty, i).unwrap_or(0))).collect::<Vec<_>>().join(",")
        };
        out.push_str(&format!(
            "WGMMA {} {} {} rk_{seed}_{index} n={} k={} kinst={} accumulate={} regs={} values={} A={} B={} C={} GPU={} \
             SIM={}\n",
            tile.a.name(),
            tile.b.name(),
            tile.acc.name(),
            tile.n,
            tile.k,
            tile.k_inst,
            tile.accumulate as u8,
            tile.a_regs as u8,
            tile.values.replace(' ', "_"),
            hex(&a, tile.a),
            hex(&b, tile.b),
            hex(&c, tile.acc),
            hex(&gpu, tile.acc),
            hex(&sim, tile.acc),
        ));
    }
    out
}

/// Every tcgen05 MMA kernel ([`super::tcgen05`]) of the saved runs, one line each, as
/// [`wgmma_samples`]: the types, the kernel, M, N, K, the instruction's K, whether the first MMA
/// adds C, how the values were drawn, then A `(M, K)`, B `(N, K)`, C and D `(M, N)` from the
/// device and from the simulator, row-major hexadecimal bits (C and D of the accumulator type).
///
/// A kernel of the extended families ([`super::tcgen05::generate_ext`]; the run and this
/// call both with `CUTE_RS_RANDOM_TCGEN05_FORMS=all`) has the same fields and, before `A=`,
/// `kind=` (the `.kind`), `atmem=` (A in tensor memory), `pair=` (a CTA pair), `amn=` and
/// `bmn=` (MN-major operands) and, for a block-scaled kind, `sf=` (the factors' type),
/// `vec=` (K elements per factor), `SFA=` `(M, K / vec)` and `SFB=` `(N, K / vec)` (factor
/// codes, row-major). A and B are always one code per element (FP6 and FP4 unpacked from the
/// padded image or from their packed bytes), so a line holds every operand, factor and
/// result of the kernel.
pub fn tcgen05_samples(dir: &Path) -> String {
    tcgen05_samples_of(dir, &generate)
}

/// [`tcgen05_samples`] with the kernels of `generate` (seed, index).
pub fn tcgen05_samples_of(dir: &Path, generate: &dyn Fn(u64, u64) -> Case) -> String {
    let mut out = String::new();
    for (stem, seed, index) in saved_kernels(dir) {
        let case = generate(seed, index);
        let Some(tile) = case.umma else { continue };
        let read = |i: usize, what: &str| std::fs::read(dir.join(format!("{stem}.arg{i}.{what}.bin"))).ok();
        use super::tcgen05::{ARG_A, ARG_B, ARG_C, ARG_D, mem_type};
        let (Some(a), Some(b), Some(c), Some(gpu)) =
            (read(ARG_A, "in"), read(ARG_B, "in"), read(ARG_C, "in"), read(ARG_D, "gpu"))
        else {
            continue;
        };
        let mut args = case.args.clone();
        // A block-scaled kernel's factors are compared and printed too.
        let mut saved = vec![(ARG_A, a.clone()), (ARG_B, b.clone()), (ARG_C, c.clone())];
        if tile.ext.is_some_and(|e| e.scale.is_some()) {
            use super::tcgen05::{ARG_SFA, ARG_SFB};
            let (Some(sfa), Some(sfb)) = (read(ARG_SFA, "in"), read(ARG_SFB, "in")) else { continue };
            saved.extend([(ARG_SFA, sfa), (ARG_SFB, sfb)]);
        }
        let regenerated = saved.iter().all(|(i, saved)| match &args[*i] {
            cute_rs::sim::KernelArg::Bytes { data, .. } => data == saved,
            _ => false,
        });
        if !regenerated {
            continue;
        }
        // The saved simulator buffer when the simulator now refuses the kernel or panics on it
        // (as on FP6 and FP4 operands under the `Blackwell` model).
        let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| case.kernel.simulate(case.cfg, &mut args)));
        let sim = match run {
            Ok(Ok(_)) => match &args[ARG_D] {
                cute_rs::sim::KernelArg::Bytes { data, .. } => data.clone(),
                _ => Vec::new(),
            },
            _ => read(ARG_D, "sim").unwrap_or_default(),
        };
        let hex = |bytes: &[u8], ty: DType| -> String {
            let n = bytes.len() / ty.bytes();
            (0..n).map(|i| format!("{:x}", element(bytes, ty, i).unwrap_or(0))).collect::<Vec<_>>().join(",")
        };
        let list = |v: &[u64]| v.iter().map(|x| format!("{x:x}")).collect::<Vec<_>>().join(",");
        if let Some(ext) = tile.ext {
            use super::tcgen05::{codes, encoding};
            let mut fields = format!(
                "kind={} atmem={} pair={} amn={} bmn={}",
                ext.kind, ext.a_tmem as u8, ext.pair as u8, ext.a_mn as u8, ext.b_mn as u8
            );
            if let Some((sf, vec)) = ext.scale {
                let bytes = |x: &[u8]| list(&x.iter().map(|&b| u64::from(b)).collect::<Vec<_>>());
                fields.push_str(&format!(
                    " sf={} vec={vec} SFA={} SFB={}",
                    sf.name(),
                    bytes(&saved[3].1),
                    bytes(&saved[4].1)
                ));
            }
            let (ea, eb) = (encoding(tile.a, ext.packed()), encoding(tile.b, ext.packed()));
            out.push_str(&format!(
                "TCGEN05 {} {} {} rk_{seed}_{index} m={} n={} k={} kinst={} accumulate={} values={} {fields} A={} B={} \
                 C={} GPU={} SIM={}\n",
                tile.a.name(),
                tile.b.name(),
                tile.acc.name(),
                tile.m,
                tile.n,
                tile.k,
                tile.k_inst,
                tile.accumulate as u8,
                tile.values.replace(' ', "_"),
                list(&codes(ea, &a, tile.m * tile.k)),
                list(&codes(eb, &b, tile.n * tile.k)),
                hex(&c, DType::U32),
                hex(&gpu, DType::U32),
                hex(&sim, DType::U32),
            ));
            continue;
        }
        out.push_str(&format!(
            "TCGEN05 {} {} {} rk_{seed}_{index} m={} n={} k={} kinst={} accumulate={} values={} A={} B={} C={} GPU={} \
             SIM={}\n",
            tile.a.name(),
            tile.b.name(),
            tile.acc.name(),
            tile.m,
            tile.n,
            tile.k,
            tile.k_inst,
            tile.accumulate as u8,
            tile.values.replace(' ', "_"),
            hex(&a, mem_type(tile.a)),
            hex(&b, mem_type(tile.b)),
            hex(&c, DType::U32),
            hex(&gpu, DType::U32),
            hex(&sim, DType::U32),
        ));
    }
    out
}

pub fn triage(dir: &Path) -> String {
    let mut rows: BTreeMap<String, Row> = BTreeMap::new();
    let mut notes: Vec<String> = Vec::new();
    let (mut kernels, mut total) = (0usize, 0usize);
    for (stem, seed, index) in saved_kernels(dir) {
        let stem = &stem;
        kernels += 1;
        let case = generate(seed, index);
        let kname = format!("rk_{seed}_{index}");
        let load = |what: &str| -> Vec<Vec<u8>> {
            (0..case.args.len())
                .map(|i| std::fs::read(dir.join(format!("{stem}.arg{i}.{what}.bin"))).unwrap_or_default())
                .collect()
        };
        let (gpu, inputs) = (load("gpu"), load("in"));
        // The simulator's side is simulated again here, so that the triage is of the simulator
        // as it is now (the saved `sim` buffers are of the one that ran).
        let mut args = case.args.clone();
        let sim: Vec<Vec<u8>> = match case.kernel.simulate(case.cfg, &mut args) {
            Ok(_) => args
                .iter()
                .map(|a| match a {
                    cute_rs::sim::KernelArg::Bytes { data, .. } => data.clone(),
                    _ => Vec::new(),
                })
                .collect(),
            Err(e) => {
                notes.push(format!("{stem}: the simulator now refuses it ({e}); the saved buffers are used"));
                load("sim")
            }
        };
        for (i, a) in case.args.iter().enumerate() {
            if let cute_rs::sim::KernelArg::Bytes { data, .. } = a
                && !inputs[i].is_empty()
                && inputs[i] != *data
                && case.outs.iter().all(|o| o.arg != i)
            {
                notes.push(format!("{stem}: argument {i} was saved with other inputs than {kname} has now"));
            }
        }
        let ir = case.kernel.ir();
        let read = |side: &[Vec<u8>], v: ValueId, t: usize| -> Option<u128> {
            if let Some(lit) = case.constants.get(&v) {
                return Some(lit.bits128());
            }
            let place = case.places.get(&v)?;
            element(side.get(place.arg)?, ir.dtype(v), t * place.per + place.index)
        };
        let deps = Deps::new(ir);
        // The values computed from constants alone: nothing they depend on is read from memory, a
        // special register or another thread.
        let mut sources: HashSet<ValueId> = HashSet::new();
        fn runtime(r: &Region, v: &mut HashSet<ValueId>) {
            for i in &r.insts {
                let computed = matches!(
                    i.op,
                    Op::Const { .. }
                        | Op::Unary { .. }
                        | Op::Binary { .. }
                        | Op::Fma { .. }
                        | Op::FloatInst { .. }
                        | Op::IntInst { .. }
                        | Op::HalfInst { .. }
                        | Op::Cvt { .. }
                        | Op::Cmp { .. }
                        | Op::Select { .. }
                        | Op::Cast { .. }
                        | Op::Bitcast { .. }
                        | Op::If { .. }
                        | Op::For { .. }
                        | Op::While { .. }
                );
                if !computed {
                    v.extend(i.op.results());
                }
                for sub in i.op.regions() {
                    runtime(sub, v);
                }
            }
        }
        runtime(&ir.body, &mut sources);
        let from_constants = |x: ValueId| {
            if sources.contains(&x) {
                return false;
            }
            let (local, cross) = deps.cone(x);
            cross.is_empty() && local.iter().all(|u| !sources.contains(u))
        };
        let approx_values: HashSet<ValueId> =
            case.outs.iter().flat_map(|o| &o.slots).filter(|s| s.tol == Tol::Approx).map(|s| s.value).collect();
        // Every differing value, with its class if it turns out to be a root.
        let mut diffs: Vec<Diff> = Vec::new();
        for o in &case.outs {
            let per = o.slots.len();
            for t in 0..case.threads {
                for (j, slot) in o.slots.iter().enumerate() {
                    let (Some(g), Some(s)) =
                        (element(&gpu[o.arg], o.ty, t * per + j), element(&sim[o.arg], o.ty, t * per + j))
                    else {
                        continue;
                    };
                    if g == s {
                        continue;
                    }
                    let sv = |x: ValueId| read(&sim, x, t);
                    let approx_upstream = {
                        let (local, _) = deps.cone(slot.value);
                        local.iter().any(|u| approx_values.contains(u))
                    };
                    let key = root_key(&case, slot, o.ty, g, s, &sv, &from_constants, approx_upstream);
                    let ops: Vec<String> = slot
                        .operands
                        .iter()
                        .map(|&x| {
                            let shown = sv(x).map_or("? (not stored)".into(), |b| show(ir.dtype(x), b));
                            format!("%{} = {shown}", x.0)
                        })
                        .collect();
                    let example = format!(
                        "{kname} thread {t}: {}\n        operands {}\n        gpu {}\n        sim {}",
                        slot.label.trim(),
                        ops.join(", "),
                        show(o.ty, g),
                        show(o.ty, s)
                    );
                    let pair = format!("gpu {} / sim {}", kind(o.ty, g), kind(o.ty, s));
                    diffs.push(Diff { value: slot.value, thread: t, key, example, ulps: ulps(o.ty, g, s), pair });
                }
            }
        }
        for e in &case.extras {
            let Some(Param::Buffer(b)) = ir.args.get(e.arg) else { continue };
            let n = sim[e.arg].len() / e.ty.bytes();
            for i in 0..n {
                let (Some(g), Some(s)) = (element(&gpu[e.arg], e.ty, i), element(&sim[e.arg], e.ty, i)) else {
                    continue;
                };
                if g != s {
                    diffs.push(Diff {
                        value: buffer_node(*b),
                        thread: usize::MAX,
                        key: format!("Buffer {}", e.label),
                        example: format!("{kname} element {i}: gpu {} sim {}", show(e.ty, g), show(e.ty, s)),
                        ulps: None,
                        pair: format!("gpu {} / sim {}", kind(e.ty, g), kind(e.ty, s)),
                    });
                }
            }
        }
        total += diffs.len();
        let mut cones: HashMap<ValueId, (HashSet<ValueId>, HashSet<ValueId>)> = HashMap::new();
        for d in &diffs {
            cones.entry(d.value).or_insert_with(|| deps.cone(d.value));
        }
        let differs: HashSet<(ValueId, usize)> = diffs.iter().map(|d| (d.value, d.thread)).collect();
        let anywhere: HashSet<ValueId> = diffs.iter().map(|d| d.value).collect();
        let differs_for = |u: ValueId, t: usize, crossed: bool| {
            if crossed || u.0 >= u32::MAX - 4096 { anywhere.contains(&u) } else { differs.contains(&(u, t)) }
        };
        // The differing values `d` depends on (in its thread, or in any for other threads' values).
        let upstream = |d: &Diff| -> Vec<(ValueId, bool)> {
            let (local, cross) = &cones[&d.value];
            let mut u: Vec<(ValueId, bool)> = local
                .iter()
                .filter(|&&u| u != d.value && differs_for(u, d.thread, false))
                .map(|&u| (u, false))
                .chain(cross.iter().filter(|&&u| differs_for(u, d.thread, true)).map(|&u| (u, true)))
                .collect();
            u.sort();
            u
        };
        // A root: nothing it depends on differs, except later values of its own cycle.
        let is_root = |d: &Diff| {
            upstream(d).iter().all(|&(u, _)| {
                u.0 > d.value.0 && cones.get(&u).is_some_and(|c| c.0.contains(&d.value) || c.1.contains(&d.value))
            })
        };
        let roots: Vec<bool> = diffs.iter().map(is_root).collect();
        let root_set: HashSet<(ValueId, usize)> =
            diffs.iter().zip(&roots).filter(|(_, r)| **r).map(|(d, _)| (d.value, d.thread)).collect();
        let root_any: HashMap<ValueId, &Diff> =
            diffs.iter().zip(&roots).filter(|(_, r)| **r).map(|(d, _)| (d.value, d)).collect();
        let key_of: HashMap<(ValueId, usize), &str> =
            diffs.iter().map(|d| ((d.value, d.thread), d.key.as_str())).collect();
        for (d, &root) in diffs.iter().zip(&roots) {
            let key = if root {
                d.key.clone()
            } else {
                // The earliest root it depends on.
                let found = upstream(d).into_iter().find_map(|(u, crossed)| {
                    if !crossed && root_set.contains(&(u, d.thread)) {
                        key_of.get(&(u, d.thread)).map(|k| k.to_string())
                    } else if crossed || u.0 >= u32::MAX - 4096 {
                        root_any.get(&u).map(|r| r.key.clone())
                    } else {
                        None
                    }
                });
                found.unwrap_or_else(|| "consequence with no root found".to_string())
            };
            let row = rows.entry(key).or_default();
            if root {
                row.roots += 1;
                if let Some(u) = d.ulps {
                    row.max_ulps = Some(row.max_ulps.unwrap_or(0).max(u));
                }
                *row.pairs.entry(d.pair.clone()).or_default() += 1;
                if row.examples.len() < 3 {
                    row.examples.push(d.example.clone());
                }
            } else {
                row.consequences += 1;
            }
            row.kernels.insert(kname.clone());
        }
    }
    let differing_now: BTreeSet<&String> = rows.values().flat_map(|r| r.kernels.iter()).collect();
    let mut out = format!(
        "{kernels} kernels with saved differences in {}; {} of them still differ, in {total} values\n",
        dir.display(),
        differing_now.len()
    );
    let mut sorted: Vec<(&String, &Row)> = rows.iter().collect();
    sorted.sort_by_key(|(k, r)| (verdict(k), std::cmp::Reverse(r.roots + r.consequences)));
    out.push_str("\nverdict | class | root values | consequences | kernels\n");
    let mut by_verdict: BTreeMap<&str, (usize, usize, BTreeSet<&String>)> = BTreeMap::new();
    for (key, r) in &sorted {
        let v = if key.as_str() == "consequence with no root found" { "UNEXPLAINED" } else { verdict(key) };
        out.push_str(&format!("{v} | {key} | {} | {} | {}\n", r.roots, r.consequences, r.kernels.len()));
        let e = by_verdict.entry(v).or_default();
        e.0 += r.roots;
        e.1 += r.consequences;
        e.2.extend(r.kernels.iter());
    }
    out.push_str("\nby verdict: verdict | root values | consequences | kernels\n");
    for (v, (a, b, k)) in &by_verdict {
        out.push_str(&format!("{v} | {a} | {b} | {}\n", k.len()));
    }
    out.push_str("\nexamples:\n");
    for (key, r) in sorted {
        out.push_str(&format!(
            "\n{key}: {} roots, {} consequences, {} kernels{}\n",
            r.roots,
            r.consequences,
            r.kernels.len(),
            r.max_ulps.map(|u| format!(", at most {u} ulp apart")).unwrap_or_default()
        ));
        if r.pairs.len() > 1 || r.pairs.keys().any(|k| k.contains("NaN") || k.contains("inf")) {
            let pairs: Vec<String> = r.pairs.iter().map(|(k, n)| format!("{n} {k}")).collect();
            out.push_str(&format!("    ({})\n", pairs.join(", ")));
        }
        for e in &r.examples {
            out.push_str(&format!("    {e}\n"));
        }
    }
    for n in &notes {
        out.push_str(&format!("\nNOTE {n}\n"));
    }
    out
}
