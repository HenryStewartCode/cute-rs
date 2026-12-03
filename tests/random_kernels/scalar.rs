// SPDX-License-Identifier: MIT OR Apache-2.0

//! Kernels of scalar instructions and structured control flow: arithmetic, bit operations,
//! comparisons, selects, conversions, the PTX float, integer and half instructions with their
//! modifiers, and `if`, `for` and `while` with data-dependent conditions and trip counts.
//! Every value an instruction produces is stored, so a difference names the instruction.

use cute_rs::ir::*;

use super::prog::{Prog, Slot, Tol};
use super::rng::Rng;
use super::values;

pub const INTS: [DType; 8] =
    [DType::I8, DType::I16, DType::I32, DType::I64, DType::U8, DType::U16, DType::U32, DType::U64];
pub const FLOATS: [DType; 4] = [DType::F16, DType::BF16, DType::F32, DType::F64];
const WIDE: [DType; 2] = [DType::I128, DType::U128];

/// What the generator deliberately leaves undefined, for the simulator to refuse.
pub const PROBES: [&str; 3] = ["shift by the width or more", "integer division by zero", "signed division overflow"];

pub struct Gen<'a> {
    pub p: Prog,
    pub rng: &'a mut Rng,
    pub scopes: Vec<Vec<ValueId>>,
    /// The kernel's own types, which most values have.
    pub types: Vec<DType>,
    left: usize,
    /// Whether statements may be `if`, `for` and `while` (warp-wide instructions need every
    /// lane of the warp converged, so their kernels have none).
    pub control: bool,
    pub probe: Option<&'static str>,
    /// Whether the kernel is for sm_90 and may use what sm_90 adds.
    pub sm90: bool,
}

fn v(x: ValueId) -> String {
    format!("%{}", x.0)
}

fn args(xs: &[ValueId]) -> String {
    xs.iter().map(|&x| v(x)).collect::<Vec<_>>().join(", ")
}

fn castable(from: DType, to: DType) -> bool {
    if to == DType::Bool || from == to {
        return false;
    }
    let wide = from.bits() == 128 || to.bits() == 128;
    !(wide && (from.is_float() || to.is_float()))
}

impl<'a> Gen<'a> {
    pub fn new(p: Prog, rng: &'a mut Rng) -> Gen<'a> {
        Gen { p, rng, scopes: vec![Vec::new()], types: Vec::new(), left: 0, control: true, probe: None, sm90: false }
    }

    pub fn add(&mut self, x: ValueId) {
        self.scopes.last_mut().unwrap().push(x);
    }

    fn candidates(&self, ty: DType, inner_only: bool) -> Vec<ValueId> {
        let scopes = if inner_only { &self.scopes[self.scopes.len() - 1..] } else { &self.scopes[..] };
        scopes.iter().flatten().copied().filter(|&x| self.p.ty(x) == ty).collect()
    }

    /// A value of type `ty`: one already computed, or a new constant or conversion.
    pub fn pick(&mut self, ty: DType) -> ValueId {
        let inner = self.candidates(ty, true);
        if self.scopes.len() > 1 && !inner.is_empty() && self.rng.chance(60) {
            return self.rng.pick(&inner);
        }
        let all = self.candidates(ty, false);
        if !all.is_empty() && !self.rng.chance(8) {
            return self.rng.pick(&all);
        }
        let sources: Vec<ValueId> =
            self.scopes.iter().flatten().copied().filter(|&x| castable(self.p.ty(x), ty)).collect();
        if ty != DType::Bool && !sources.is_empty() && self.rng.chance(60) {
            let x = self.rng.pick(&sources);
            return self.cast_to(x, ty);
        }
        if ty == DType::Bool
            && let Some(x) = self.any(|t| t != DType::Bool)
        {
            return self.cmp_of(x);
        }
        self.constant(ty)
    }

    /// Any visible value whose type passes `ok`.
    fn any(&mut self, ok: impl Fn(DType) -> bool) -> Option<ValueId> {
        let c: Vec<ValueId> = self.scopes.iter().flatten().copied().filter(|&x| ok(self.p.ty(x))).collect();
        (!c.is_empty()).then(|| self.rng.pick(&c))
    }

    /// Store `result` and make it visible.
    pub fn emit(&mut self, result: ValueId, label: String, class: String, operands: Vec<ValueId>, tol: Tol) {
        self.p.store(Slot { value: result, label, class, operands, tol });
        self.add(result);
    }

    fn constant(&mut self, ty: DType) -> ValueId {
        let bits = values::const_bits(ty, self.rng);
        let lit = Literal::from_bits128(ty, bits);
        let c = self.p.konst(lit);
        self.p.line(format!("{} {} = const {}", v(c), ty.name(), super::prog::show(ty, lit.bits128())));
        self.add(c);
        c
    }

    fn cast_to(&mut self, x: ValueId, to: DType) -> ValueId {
        let from = self.p.ty(x);
        if from.is_float() && to.is_int() {
            // LLVM's fptosi and fptoui give poison for NaN and values out of the target's
            // range, which would spread to everything computed from the result: the plain
            // conversion is stored but not used, and the value later instructions see is
            // converted from the operand clamped into range (NaN to the low end).
            let raw = self.p.raw_cast(x, to);
            let label =
                format!("{} {} = cast {} ({} -> {}, unclamped)", v(raw), to.name(), v(x), from.name(), to.name());
            self.p.store(Slot {
                value: raw,
                label,
                class: format!("Cast {}->{} unclamped", from.name(), to.name()),
                operands: vec![x],
                tol: Tol::Exact,
            });
            let (lo, hi) = values::int_range_in_float(to, from);
            let lo = self.p.konst(Literal::from_bits128(from, lo));
            let hi = self.p.konst(Literal::from_bits128(from, hi));
            let gt = self.p.raw_cmp(CmpPred::Gt, x, lo);
            let x1 = self.p.raw_select(gt, x, lo);
            let lt = self.p.raw_cmp(CmpPred::Lt, x1, hi);
            let x2 = self.p.raw_select(lt, x1, hi);
            let r = self.p.raw_cast(x2, to);
            let label = format!("{} {} = cast clamp({}) ({} -> {})", v(r), to.name(), v(x), from.name(), to.name());
            self.emit(r, label, format!("Cast {}->{} clamped", from.name(), to.name()), vec![x], Tol::Exact);
            return r;
        }
        let r = self.p.raw_cast(x, to);
        let label = format!("{} {} = cast {} ({} -> {})", v(r), to.name(), v(x), from.name(), to.name());
        self.emit(r, label, format!("Cast {}->{}", from.name(), to.name()), vec![x], Tol::Exact);
        r
    }

    fn cmp_of(&mut self, x: ValueId) -> ValueId {
        let ty = self.p.ty(x);
        let y = self.pick(ty);
        let preds: &[CmpPred] = if ty == DType::Bool {
            &[CmpPred::Eq, CmpPred::Ne]
        } else {
            &[CmpPred::Eq, CmpPred::Ne, CmpPred::Lt, CmpPred::Le, CmpPred::Gt, CmpPred::Ge]
        };
        let pred = self.rng.pick(preds);
        let r = self.p.raw_cmp(pred, x, y);
        let label = format!("{} i1 = cmp {pred:?} {}, {} ({})", v(r), v(x), v(y), ty.name());
        self.emit(r, label, format!("Cmp {pred:?} {}", ty.name()), vec![x, y], Tol::Exact);
        r
    }

    /// One of the kernel's types, now and then any other.
    fn some_type(&mut self) -> DType {
        if self.rng.chance(85) {
            self.rng.pick(&self.types.clone())
        } else if self.rng.chance(85) {
            let all: Vec<DType> = INTS.iter().chain(&FLOATS).copied().collect();
            self.rng.pick(&all)
        } else {
            self.rng.pick(&WIDE)
        }
    }

    pub fn run(&mut self, statements: usize, probes: bool) {
        let ntypes = self.rng.range(2, 5);
        let mut pool: Vec<DType> = INTS.iter().chain(&FLOATS).copied().collect();
        if self.rng.chance(10) {
            pool.extend(WIDE);
        }
        for _ in 0..ntypes {
            let t = self.rng.pick(&pool);
            if !self.types.contains(&t) {
                self.types.push(t);
            }
        }
        // The inputs: four values per thread of each type, read in one or more accesses.
        for &t in &self.types.clone() {
            let data = values::input_bytes(t, self.p.threads * 4, self.rng);
            let (buffer, base, arg) = self.p.input(t, 4, data);
            let width = if t.bytes() * 4 <= 16 && self.rng.chance(50) {
                4
            } else if t.bytes() * 2 <= 16 {
                2
            } else {
                1
            };
            for at in (0..4).step_by(width) {
                for x in self.p.load(buffer, base, at, width, arg, 4) {
                    self.add(x);
                }
            }
        }
        self.left = statements;
        while self.left > 0 {
            self.statement(0);
        }
        if probes && self.rng.chance(4) {
            self.add_probe();
        }
    }

    fn statement(&mut self, depth: usize) {
        self.left = self.left.saturating_sub(1);
        let weights: &[(u32, u8)] = &[
            (14, 0), // unary
            (24, 1), // binary
            (5, 2),  // fma
            (10, 3), // float instruction
            (8, 4),  // integer instruction
            (5, 5),  // half instruction
            (4, 6),  // cvt
            (8, 7),  // cmp
            (6, 8),  // select
            (14, 9), // cast
            (3, 10), // bitcast
            (2, 11), // const
            (4, 12), // if
            (4, 13), // for
            (2, 14), // while
        ];
        let total: u32 = weights.iter().map(|w| w.0).sum();
        let mut r = (self.rng.next() % total as u64) as u32;
        let mut kind = 0;
        for &(w, k) in weights {
            if r < w {
                kind = k;
                break;
            }
            r -= w;
        }
        match kind {
            0 => self.unary(),
            1 => self.binary(),
            2 => self.fma(),
            3 => self.float_inst(),
            4 => self.int_inst(),
            5 => self.half_inst(),
            6 => self.cvt(),
            7 => {
                let ty = self.some_type();
                let x = self.pick(ty);
                self.cmp_of(x);
            }
            8 => self.select(),
            9 => {
                let from = self.some_type();
                let mut to = self.some_type();
                if !castable(from, to) {
                    to = if from.is_float() || from.bits() == 128 { DType::I32 } else { DType::F32 };
                }
                let x = self.pick(from);
                self.cast_to(x, to);
            }
            10 => self.bitcast(),
            11 => {
                let ty = self.some_type();
                self.constant(ty);
            }
            12 if depth < 2 && self.control => self.if_(depth),
            13 if depth < 2 && self.control => self.for_(depth),
            14 if depth < 2 && self.control => self.while_(depth),
            _ => self.binary(),
        }
    }

    fn unary(&mut self) {
        let ty = self.some_type();
        let x = self.pick(ty);
        use UnaryOp::*;
        let ops: Vec<UnaryOp> = if ty.is_float() {
            let mut o = vec![Neg, Abs, Sqrt, Rsqrt, Rcp, Floor, Ceil, Trunc, Rint];
            if ty != DType::F64 {
                o.extend([Exp2, Log2, Sin, Cos]);
            }
            o
        } else {
            let mut o = vec![Neg, Not, Popc, Clz, Ctz, Brev];
            if ty.is_signed() {
                o.push(Abs);
            }
            o
        };
        let op = self.rng.pick(&ops);
        let approx = ty.is_float() && matches!(op, Rsqrt | Exp2 | Log2 | Sin | Cos) || (op == Rcp && ty != DType::F64);
        let r = self.p.value(ty);
        self.p.push(Op::Unary { result: r, op, x });
        let label = format!("{} {} = {op:?} {}", v(r), ty.name(), v(x));
        let tol = if approx { Tol::Approx } else { Tol::Exact };
        if matches!(op, Abs | Neg) && ty.is_int() && ty.bits() < 32 {
            // `abs.s16` and `neg.s16` of the most negative value leave +2^15 in the 32-bit
            // hardware register on an SM89 GPU (the driver's compiler), which later sign-sensitive
            // instructions read: the value is stored and widened, but not used further.
            self.p.store(Slot {
                value: r,
                label,
                class: format!("Unary {op:?} {}", ty.name()),
                operands: vec![x],
                tol,
            });
            let w = self.p.raw_cast(r, DType::I32);
            let label = format!("{} i32 = cast {} ({} -> i32)", v(w), v(r), ty.name());
            self.p.store(Slot {
                value: w,
                label,
                class: format!("Cast {}->i32 of {op:?}", ty.name()),
                operands: vec![r],
                tol,
            });
            return;
        }
        self.emit(r, label, format!("Unary {op:?} {}", ty.name()), vec![x], tol);
    }

    fn binary(&mut self) {
        let mut ty = self.some_type();
        if self.rng.chance(5) {
            ty = DType::Bool;
        }
        use BinaryOp::*;
        let ops: Vec<BinaryOp> = if ty == DType::Bool {
            vec![And, Or, Xor]
        } else if ty.is_float() {
            vec![Add, Sub, Mul, Div, Min, Max]
        } else {
            let mut o = vec![Add, Sub, Mul, Div, DivU, Rem, RemU, Min, Max, And, Or, Xor, Shl, ShrU, ShrS];
            if ty.bits() == 32 || ty.bits() == 64 {
                o.push(MulHi);
            }
            o
        };
        let op = self.rng.pick(&ops);
        let x = self.pick(ty);
        let y = self.pick(ty);
        let (mut lhs, mut rhs, mut note) = (x, y, "");
        if ty.is_int() && matches!(op, Shl | ShrU | ShrS) {
            let m = self.p.konst(Literal::from_i128(ty, ty.bits() as i128 - 1));
            rhs = self.p.raw_binary(And, y, m);
            note = " [amount & (width-1)]";
        }
        if ty.is_int() && matches!(op, Div | DivU | Rem | RemU) {
            let zero = self.p.konst(Literal::from_i128(ty, 0));
            let one = self.p.konst(Literal::from_i128(ty, 1));
            let z = self.p.raw_cmp(CmpPred::Eq, y, zero);
            rhs = self.p.raw_select(z, one, y);
            note = " [divisor 0 -> 1]";
            if ty.is_signed() && matches!(op, Div | Rem) {
                // MIN / -1 overflows: divide by 1 instead.
                let m1 = self.p.konst(Literal::from_i128(ty, -1));
                let min = self.p.konst(Literal::from_bits128(ty, 1u128 << (ty.bits() - 1)));
                let a = self.p.raw_cmp(CmpPred::Eq, rhs, m1);
                let b = self.p.raw_cmp(CmpPred::Eq, x, min);
                let bad = self.p.raw_binary(And, a, b);
                rhs = self.p.raw_select(bad, one, rhs);
                note = " [divisor 0 -> 1, MIN/-1 -> MIN/1]";
            }
            lhs = x;
        }
        let r = self.p.value(ty);
        self.p.push(Op::Binary { result: r, op, lhs, rhs });
        let label = format!("{} {} = {op:?} {}, {}{note}", v(r), ty.name(), v(x), v(y));
        self.emit(r, label, format!("Binary {op:?} {}", ty.name()), vec![x, y], Tol::Exact);
    }

    fn fma(&mut self) {
        let ty = self.rng.pick(&FLOATS);
        let (a, b, c) = (self.pick(ty), self.pick(ty), self.pick(ty));
        let r = self.p.value(ty);
        self.p.push(Op::Fma { result: r, a, b, c });
        let label = format!("{} {} = fma {}", v(r), ty.name(), args(&[a, b, c]));
        self.emit(r, label, format!("Fma {}", ty.name()), vec![a, b, c], Tol::Exact);
    }

    fn float_inst(&mut self) {
        let f32 = self.rng.chance(70);
        let ty = if f32 { DType::F32 } else { DType::F64 };
        use FloatFn::*;
        let funcs: &[FloatFn] = if f32 {
            &[Add, Mul, Fma, Div, Rcp, Sqrt, Rsqrt, Ex2, Lg2, Sin, Cos, Tanh, Abs, Min, Max]
        } else {
            &[Add, Mul, Fma, Div, Rcp, Sqrt, Rsqrt, Abs, Min, Max]
        };
        let func = self.rng.pick(funcs);
        let round = FloatMode::Round(self.rng.pick(&[
            RoundingMode::NearestEven,
            RoundingMode::Zero,
            RoundingMode::Up,
            RoundingMode::Down,
        ]));
        let mut ftz = f32 && self.rng.chance(40);
        let (mut nan, mut xorsign) = (false, false);
        let mode = match func {
            Add | Mul | Fma => round,
            Div if f32 && self.rng.chance(40) => {
                if self.rng.chance(50) {
                    FloatMode::Approx
                } else {
                    FloatMode::Full
                }
            }
            Div => round,
            Rcp if self.rng.chance(40) => {
                if !f32 {
                    ftz = true;
                }
                FloatMode::Approx
            }
            Rcp => round,
            Sqrt if f32 && self.rng.chance(40) => FloatMode::Approx,
            Sqrt => round,
            Rsqrt => {
                if !f32 && self.rng.chance(50) {
                    ftz = true;
                }
                FloatMode::Approx
            }
            Ex2 | Lg2 | Sin | Cos => FloatMode::Approx,
            Tanh => {
                ftz = false;
                FloatMode::Approx
            }
            Abs | Min | Max => {
                if f32 && func != Abs {
                    nan = self.rng.chance(40);
                    xorsign = self.rng.chance(30);
                }
                FloatMode::Exact
            }
        };
        let operands: Vec<ValueId> = (0..func.arity()).map(|_| self.pick(ty)).collect();
        let r = self.p.value(ty);
        self.p.push(Op::FloatInst { result: r, func, args: operands.clone(), mode, ftz, nan, xorsign_abs: xorsign });
        let name = float_inst_name(func, mode, ftz, nan, xorsign, ty);
        let label = format!("{} {} = {name} {}", v(r), ty.name(), args(&operands));
        let tol = if matches!(mode, FloatMode::Approx | FloatMode::Full) { Tol::Approx } else { Tol::Exact };
        let class = format!("FloatInst {name}");
        self.emit(r, label, class, operands, tol);
    }

    fn int_inst(&mut self) {
        use IntFn::*;
        let funcs = [
            Bfe,
            Bfi,
            Lop3 { lut: self.rng.next() as u8 },
            Shf { left: self.rng.chance(50), clamp: self.rng.chance(50) },
            Prmt {
                mode: self.rng.pick(&[
                    PrmtMode::Generic,
                    PrmtMode::F4e,
                    PrmtMode::B4e,
                    PrmtMode::Rc8,
                    PrmtMode::Ecl,
                    PrmtMode::Ecr,
                    PrmtMode::Rc16,
                ]),
            },
            MulWide,
            Mul24 { hi: self.rng.chance(50) },
            Mad24 { hi: self.rng.chance(50) },
            AddSat,
            SubSat,
            Dp4a,
        ];
        let func = self.rng.pick(&funcs);
        let ty = self.rng.pick(func.operand_types());
        let mut operands: Vec<ValueId> = (0..func.data_operands()).map(|_| self.pick(ty)).collect();
        for _ in func.data_operands()..func.arity() {
            let x = self.pick(DType::I32);
            operands.push(x);
        }
        let rt = func.result_type(ty);
        let r = self.p.value(rt);
        self.p.push(Op::IntInst { result: r, func, args: operands.clone() });
        let name = int_inst_name(func, ty);
        let extra = match func {
            Lop3 { lut } => format!(" lut=0x{lut:02x}"),
            _ => String::new(),
        };
        let label = format!("{} {} = {name}{extra} {}", v(r), rt.name(), args(&operands));
        self.emit(r, label, format!("IntInst {name}"), operands, Tol::Exact);
    }

    fn half_inst(&mut self) {
        let ty = self.rng.pick(&[HalfType::F16, HalfType::F16x2, HalfType::Bf16, HalfType::Bf16x2]);
        let bf16 = ty.elem() == DType::BF16;
        // Add, sub and ex2 on BFloat16 need sm_90. The scalar forms are fma only.
        let func = if ty == HalfType::Bf16x2 && self.sm90 {
            self.rng.pick(&[HalfFn::Add, HalfFn::Sub, HalfFn::Fma, HalfFn::Ex2])
        } else if bf16 || !ty.is_packed() {
            HalfFn::Fma
        } else {
            self.rng.pick(&[HalfFn::Add, HalfFn::Sub, HalfFn::Fma, HalfFn::Ex2])
        };
        let mut mods = HalfModifiers::default();
        if func != HalfFn::Ex2 {
            mods.rn = func == HalfFn::Fma || self.rng.chance(50);
            if !bf16 {
                mods.ftz = self.rng.chance(30);
                mods.sat = self.rng.chance(30);
            }
            mods.relu = !mods.sat && func == HalfFn::Fma && self.rng.chance(30);
        }
        let vt = ty.value_type();
        let operands: Vec<ValueId> = (0..func.arity()).map(|_| self.pick(vt)).collect();
        let r = self.p.value(vt);
        self.p.push(Op::HalfInst { result: r, func, ty, args: operands.clone(), mods, predicate: None });
        let name = half_inst_name(func, ty, mods);
        let label = format!("{} {} = {name} {}", v(r), vt.name(), args(&operands));
        let tol = if func == HalfFn::Ex2 { Tol::Approx } else { Tol::Exact };
        self.emit(r, label, format!("HalfInst {name}"), operands, tol);
    }

    fn cvt(&mut self) {
        let fp8 = |rng: &mut Rng| rng.pick(&[Fp8Kind::E4M3, Fp8Kind::E5M2]);
        // `cvt.rn.bf16.s8` needs sm_90.
        let func = match self.rng.below(if self.sm90 { 6 } else { 5 }) {
            5 => CvtFn::S8ToBf16,
            0 => CvtFn::F32x2ToBf16x2,
            1 => CvtFn::F32ToTf32,
            2 => CvtFn::F32x2ToF8x2 { to: fp8(self.rng), relu: self.rng.chance(30) },
            3 => CvtFn::F16x2ToF8x2 { to: fp8(self.rng), relu: self.rng.chance(30) },
            _ => CvtFn::F8x2ToF16x2 { from: fp8(self.rng), relu: self.rng.chance(30) },
        };
        let operands: Vec<ValueId> = func.operand_types().iter().map(|&t| self.pick(t)).collect();
        let rt = func.result_type();
        let r = self.p.value(rt);
        self.p.push(Op::Cvt { result: r, func, args: operands.clone() });
        let name = func.ptx();
        let label = format!("{} {} = {name} {}", v(r), rt.name(), args(&operands));
        self.emit(r, label, format!("Cvt {name}"), operands, Tol::Exact);
    }

    fn select(&mut self) {
        let ty = self.some_type();
        let c = self.pick(DType::Bool);
        let (a, b) = (self.pick(ty), self.pick(ty));
        let r = self.p.raw_select(c, a, b);
        let label = format!("{} {} = select {}, {}, {}", v(r), ty.name(), v(c), v(a), v(b));
        self.emit(r, label, format!("Select {}", ty.name()), vec![c, a, b], Tol::Exact);
    }

    fn bitcast(&mut self) {
        let pairs: &[(DType, DType)] = &[
            (DType::F32, DType::I32),
            (DType::I32, DType::F32),
            (DType::U32, DType::F32),
            (DType::F64, DType::I64),
            (DType::U64, DType::F64),
            (DType::F16, DType::I16),
            (DType::U16, DType::F16),
            (DType::BF16, DType::F16),
            (DType::F16, DType::BF16),
            (DType::U16, DType::BF16),
            (DType::I8, DType::U8),
            (DType::U32, DType::I32),
        ];
        let (from, to) = self.rng.pick(pairs);
        let x = self.pick(from);
        let r = self.p.value(to);
        self.p.push(Op::Bitcast { result: r, x });
        let label = format!("{} {} = bitcast {} ({} -> {})", v(r), to.name(), v(x), from.name(), to.name());
        self.emit(r, label, format!("Bitcast {}->{}", from.name(), to.name()), vec![x], Tol::Exact);
    }

    /// A trip count or bound from the data: some integer value, as Int32, and 7.
    fn small_count(&mut self) -> ValueId {
        let x = match self.any(|t| t.is_int() && t.bits() <= 64) {
            Some(x) => x,
            None => self.pick(DType::I32),
        };
        let x32 = self.p.raw_cast(x, DType::I32);
        let seven = self.p.i32c(7);
        let r = self.p.raw_binary(BinaryOp::And, x32, seven);
        self.p.line(format!("{} i32 = cast {} to i32, & 7", v(r), v(x)));
        r
    }

    fn region_types(&mut self) -> Vec<DType> {
        (0..self.rng.range(1, 2)).map(|_| self.some_type()).collect()
    }

    /// Statements in a new region, then the values it yields.
    fn region_body(&mut self, depth: usize, yields: &[DType], prefix: &[ValueId]) -> Vec<ValueId> {
        let n = self.rng.range(1, 4);
        for _ in 0..n {
            self.statement(depth + 1);
        }
        let mut out = prefix.to_vec();
        for &t in yields {
            let y = self.pick(t);
            out.push(y);
        }
        out
    }

    fn if_(&mut self, depth: usize) {
        let cond = self.pick(DType::Bool);
        let types = self.region_types();
        self.p.line(format!("if {} {{", v(cond)));
        self.p.open();
        self.scopes.push(Vec::new());
        let ty = self.region_body(depth, &types, &[]);
        self.p.line(format!("yield {}", args(&ty)));
        self.scopes.pop();
        let then_region = self.p.close(ty);
        self.p.line("} else {".into());
        self.p.open();
        self.scopes.push(Vec::new());
        let ey = self.region_body(depth, &types, &[]);
        self.p.line(format!("yield {}", args(&ey)));
        self.scopes.pop();
        let else_region = self.p.close(ey);
        let results: Vec<ValueId> = types.iter().map(|&t| self.p.value(t)).collect();
        self.p.push(Op::If { cond, then_region, else_region, results: results.clone() });
        self.p.line(format!("}} -> {}", args(&results)));
        for (&r, &t) in results.iter().zip(&types) {
            let label = format!("{} {} = result of the if on {}", v(r), t.name(), v(cond));
            self.emit(r, label, format!("If {}", t.name()), vec![cond], Tol::Exact);
        }
    }

    fn for_(&mut self, depth: usize) {
        let upper = self.small_count();
        let lower = self.p.i32c(self.rng.below(3) as i32);
        let step = self.p.i32c(self.rng.range(1, 2) as i32);
        let types = self.region_types();
        let init: Vec<ValueId> = types.iter().map(|&t| self.pick(t)).collect();
        let iv = self.p.value(DType::I32);
        let block_args: Vec<ValueId> = types.iter().map(|&t| self.p.value(t)).collect();
        self.p.line(format!(
            "for {} in {}..{} step {} iter({} = {}) {{",
            v(iv),
            v(lower),
            v(upper),
            v(step),
            args(&block_args),
            args(&init)
        ));
        self.p.open();
        self.scopes.push(vec![iv]);
        self.scopes.last_mut().unwrap().extend(&block_args);
        let yields = self.region_body(depth, &types, &[]);
        self.p.line(format!("yield {}", args(&yields)));
        self.scopes.pop();
        let body = self.p.close(yields);
        let results: Vec<ValueId> = types.iter().map(|&t| self.p.value(t)).collect();
        self.p.push(Op::For {
            iv,
            lower,
            upper,
            step,
            init: init.clone(),
            args: block_args,
            body,
            results: results.clone(),
            opts: LoopOptions::default(),
        });
        self.p.line(format!("}} -> {}", args(&results)));
        for (&r, &t) in results.iter().zip(&types) {
            let label = format!("{} {} = result of the for", v(r), t.name());
            self.emit(r, label, format!("For {}", t.name()), init.clone(), Tol::Exact);
        }
    }

    fn while_(&mut self, depth: usize) {
        let bound = self.small_count();
        let zero = self.p.i32c(0);
        let ty = self.some_type();
        let x0 = self.pick(ty);
        let init = vec![zero, x0];
        let cond_args = vec![self.p.value(DType::I32), self.p.value(ty)];
        self.p.line(format!("while ({}) = ({}): {} < {} {{", args(&cond_args), args(&init), v(cond_args[0]), v(bound)));
        self.p.open();
        let lt = self.p.raw_cmp(CmpPred::Lt, cond_args[0], bound);
        let cond = self.p.close(vec![lt]);
        let body_args = vec![self.p.value(DType::I32), self.p.value(ty)];
        self.p.open();
        let one = self.p.i32c(1);
        let next = self.p.raw_binary(BinaryOp::Add, body_args[0], one);
        self.scopes.push(vec![body_args[1]]);
        let yields = self.region_body(depth, &[ty], &[next]);
        self.p.line(format!("yield {}", args(&yields)));
        self.scopes.pop();
        let body = self.p.close(yields);
        let results = vec![self.p.value(DType::I32), self.p.value(ty)];
        self.p.push(Op::While { init, cond_args, cond, body_args, body, results: results.clone() });
        self.p.line(format!("}} -> {}", args(&results)));
        let label = format!("{} {} = result of the while", v(results[1]), ty.name());
        self.emit(results[1], label, format!("While {}", ty.name()), vec![x0], Tol::Exact);
    }

    /// An instruction the generator knows is undefined, which the simulator should refuse.
    fn add_probe(&mut self) {
        let k = self.rng.below(PROBES.len());
        let ty = self.rng.pick(&INTS);
        let x = self.pick(ty);
        let (op, y) = match k {
            0 => {
                let amount = ty.bits() as i128 + self.rng.below(3) as i128;
                (self.rng.pick(&[BinaryOp::Shl, BinaryOp::ShrU, BinaryOp::ShrS]), Literal::from_i128(ty, amount))
            }
            1 => (self.rng.pick(&[BinaryOp::Div, BinaryOp::Rem, BinaryOp::DivU]), Literal::from_i128(ty, 0)),
            _ => {
                let ty = self.rng.pick(&[DType::I8, DType::I16, DType::I32, DType::I64]);
                let min = self.p.konst(Literal::from_bits128(ty, 1u128 << (ty.bits() - 1)));
                let m1 = self.p.konst(Literal::from_i128(ty, -1));
                let r = self.p.value(ty);
                self.p.push(Op::Binary { result: r, op: BinaryOp::Div, lhs: min, rhs: m1 });
                let label = format!("{} {} = Div MIN, -1 (probe)", v(r), ty.name());
                self.emit(r, label, "probe".into(), vec![], Tol::Exact);
                self.probe = Some(PROBES[k]);
                return;
            }
        };
        let c = self.p.konst(y);
        let r = self.p.value(ty);
        self.p.push(Op::Binary { result: r, op, lhs: x, rhs: c });
        let label = format!("{} {} = {op:?} {}, {} (probe)", v(r), ty.name(), v(x), super::prog::show(ty, y.bits128()));
        self.emit(r, label, "probe".into(), vec![x], Tol::Exact);
        self.probe = Some(PROBES[k]);
    }
}
