// SPDX-License-Identifier: MIT OR Apache-2.0

//! Symbolic runs: statements about a kernel that hold for every value of its inputs, at one
//! launch configuration and one set of buffer sizes.
//!
//! [`Kernel::prove`] simulates the kernel as [`Kernel::simulate_with`] does, and beside each
//! value, register and byte of memory keeps a term saying how it was computed from the
//! input elements (`a[3]`, `a[3]*b[5] + c[0]`, ...). The values of the inputs are used to
//! run the kernel, but the result does not depend on them, because the run first
//! establishes three things:
//!
//! 1. **Data independence.** No branch condition, loop bound or step, address, predicate,
//!    warp mask, barrier id or count, divisor or shift amount has a term: each is the same
//!    for every value of the inputs. The run's path through the kernel, the addresses it
//!    touches and the order the simulator ran the warps in are then the same for every
//!    input, and so is every check the simulator makes along that path (bounds,
//!    alignment, races and missing waits under the simulated schedule, barriers). When a
//!    decision does depend on the inputs, [`Kernel::prove`] returns
//!    [`ProveError::DataDependent`] naming each such decision (source line, instruction,
//!    block and thread, and the input elements it depends on): the kernel is then outside
//!    what this method proves, and no [`Proof`] is returned.
//! 2. **Coverage.** For each buffer, how many times each element was written
//!    ([`Proof::written_exactly_once`], [`Proof::written_times`]) and whether the writes of
//!    an element written more than once agree ([`Proof::writes_agree`]).
//! 3. **The function computed.** The final term of each element, compared with a
//!    specification: exactly ([`Proof::equals`]) or as a real-number sum of products
//!    ([`Proof::is_sum_of_products`]).
//!
//! # What the terms mean
//!
//! A term records the operations in the order the kernel made them. Floating-point
//! additions, multiplications, negations and multiply-adds are recorded as such, with the
//! two operands of one addition or multiplication (and the two factors of a multiply-add)
//! put in a canonical order, which IEEE 754 arithmetic allows (`a + b` and `b + a` round
//! the same way; only the payload of a NaN result may differ). Associativity is not used: `(a + b) + c` and `a + (b + c)` are different
//! terms. A tensor-core MMA element (`mma.sync`, `wgmma`, `tcgen05.mma`) is one node holding the
//! accumulator's term and the products in the order of K, because the hardware's summation
//! order and internal precision are not specified. Conversions between floating-point
//! types (a Float16 input widened, an accumulator narrowed at the end, TFloat32 operands
//! truncated by the tensor core) are part of the term. Operations the terms do not model
//! (integer arithmetic on input values, comparisons, `min`, division, PTX helpers) are
//! opaque: such a term equals only the same operation applied to equal terms.
//!
//! [`Proof::equals`] compares terms exactly in this sense, which also fixes the rounding as
//! the IR and the simulator define each operation: it is the check for copies and
//! element-wise kernels.
//!
//! [`Proof::is_sum_of_products`] reads the final term as a real-number polynomial: every
//! addition, multiplication, multiply-add and MMA sum is taken as exact, and every
//! conversion between floating-point types as the identity (the conversions erased are
//! listed in the [`RealEquality`] it returns). It proves which products are summed into
//! each element, each the number of times given (once, for a GEMM), and that nothing else
//! is added; it does not prove anything about floating-point rounding, the order of
//! summation, overflow, infinities or NaNs, which a real-number reading ignores.
//!
//! # What is not proved
//!
//! A proof is about the launch configuration, the buffer sizes and the scalar arguments of
//! the run, under the schedule the simulator ran ([`Kernel::prove_all_orders`] runs the
//! ones [`Kernel::simulate_all_orders`] runs), and about the simulator's model of each
//! instruction. It says nothing of other sizes or other interleavings of the warps, of the
//! compiler and assembler that turn the IR into machine code (which may, for example,
//! contract a multiplication and an addition into a multiply-add), or of the hardware. See
//! `docs/verification.md`.
//!
//! The values of parameter buffers named in [`ProveOptions::fixed`] (index tables, say) are
//! taken as given: a proof with them holds for every value of the other inputs and those
//! values of these. Scalar parameters are always fixed.

pub(in crate::sim) mod term;

use crate::diagnostics::ShownFile;
use std::collections::BTreeMap;
use std::fmt;

use super::exec::sym::{ElemWrites, Finished, SymState, Violation, WriteRec};
use super::{AsyncCompletion, KernelArg, LaunchConfig, Schedule, SimError, SimOptions};
use crate::builder::Kernel;
use crate::ir::{DType, Loc};
use term::{Node, Poly, TermId, Terms};

/// Options of a symbolic run.
#[derive(Clone, Debug, Default)]
pub struct ProveOptions {
    /// Parameter buffers whose values are part of the hypothesis rather than inputs: their
    /// elements are constants of the run (an index table, a mask), and the proof holds for
    /// those values only.
    pub fixed: Vec<String>,
}

impl ProveOptions {
    /// These options with `buffer` fixed.
    pub fn fixed(mut self, buffer: &str) -> ProveOptions {
        self.fixed.push(buffer.to_string());
        self
    }
}

impl Kernel {
    /// A symbolic run of the kernel on `inputs` (one [`KernelArg`] per parameter, as for
    /// [`Kernel::simulate_with`]): their sizes and types fix the problem, and their values
    /// are only used to run it. See the [module documentation](crate::sim::symbolic) for
    /// what the returned [`Proof`] establishes and what it does not.
    ///
    /// Errors: the simulator's own error if the run fails ([`ProveError::Simulation`]),
    /// [`ProveError::Unsupported`] if it runs an instruction outside the method (a
    /// block-scaled or sparse `tcgen05.mma`, say), or [`ProveError::DataDependent`] if a
    /// branch, loop bound, address, mask or barrier depends on the inputs.
    pub fn prove(&self, cfg: LaunchConfig, inputs: &[KernelArg], opts: &SimOptions) -> Result<Proof, ProveError> {
        self.prove_with(cfg, inputs, opts, &ProveOptions::default())
    }

    /// [`Kernel::prove`] with options.
    pub fn prove_with(
        &self,
        cfg: LaunchConfig,
        inputs: &[KernelArg],
        opts: &SimOptions,
        prove: &ProveOptions,
    ) -> Result<Proof, ProveError> {
        let finished = self.symbolic_run(cfg, inputs, opts, prove, None)?;
        Ok(Proof::new(self, cfg, finished, vec![schedule_name(opts)]))
    }

    /// [`Kernel::prove`] under every schedule [`Kernel::simulate_all_orders`] runs (each
    /// built-in [`Schedule`] with late and early completion of asynchronous operations,
    /// `opts`'s own first): each run must be data-independent, and every buffer must end
    /// with the same term in every element and the same write counts under all of them.
    pub fn prove_all_orders(
        &self,
        cfg: LaunchConfig,
        inputs: &[KernelArg],
        opts: &SimOptions,
        prove: &ProveOptions,
    ) -> Result<Proof, ProveError> {
        let first = schedule_name(opts);
        let mut finished = self.symbolic_run(cfg, inputs, opts, prove, None)?;
        let mut names = vec![first.clone()];
        let orders = Schedule::ALL
            .into_iter()
            .flat_map(|s| [AsyncCompletion::Late, AsyncCompletion::Early].map(|c| (s, c)))
            .filter(|&o| o != (opts.schedule, opts.async_completion));
        for (schedule, async_completion) in orders {
            let other_opts = SimOptions { schedule, async_completion, ..opts.clone() };
            let name = schedule_name(&other_opts);
            // One arena for all the runs, so that their terms compare by id.
            let terms = std::mem::replace(&mut finished.terms, Terms::new(Vec::new()));
            let mut other =
                self.symbolic_run(cfg, inputs, &other_opts, prove, Some(terms)).map_err(|e| e.under(&name))?;
            finished.terms = std::mem::replace(&mut other.terms, Terms::new(Vec::new()));
            for ((p, a, wa), (_, b, wb)) in finished.buffers.iter().zip(&other.buffers) {
                let differs = (0..a.len()).find(|&i| a[i] != b[i] || wa[i].count != wb[i].count);
                if let Some(i) = differs {
                    let buffer = self.ir().buffer(param_buffer(self, *p)).name.clone();
                    return Err(ProveError::ScheduleDependent(format!(
                        "`{buffer}`[{i}] ends as {} (written {} times) under {first} but as {} (written {} times) \
                         under {name}: the kernel's results depend on how its warps interleave",
                        finished.terms.show(a[i], 300),
                        wa[i].count,
                        finished.terms.show(b[i], 300),
                        wb[i].count
                    )));
                }
            }
            names.push(name);
        }
        Ok(Proof::new(self, cfg, finished, names))
    }

    /// One symbolic run; with `terms`, in that arena (so that its terms compare with the
    /// arena's earlier ones).
    fn symbolic_run(
        &self,
        cfg: LaunchConfig,
        inputs: &[KernelArg],
        opts: &SimOptions,
        prove: &ProveOptions,
        terms: Option<Terms>,
    ) -> Result<Finished, ProveError> {
        let ir = self.ir();
        let names: Vec<String> = ir
            .args
            .iter()
            .map(|p| match p {
                crate::ir::Param::Buffer(b) | crate::ir::Param::ByValue { buffer: b, .. } => ir.buffer(*b).name.clone(),
                crate::ir::Param::Scalar { name, .. } => name.clone(),
            })
            .collect();
        for f in &prove.fixed {
            if !names.contains(f) {
                return Err(ProveError::Invalid(format!("ProveOptions::fixed names `{f}`, which is not a parameter")));
            }
        }
        let fixed: Vec<bool> = names.iter().map(|n| prove.fixed.contains(n)).collect();
        let mut args = inputs.to_vec();
        let mut module = self.sim_module();
        module.sym = Some(Box::new(SymState::new(ir, &args, &fixed, terms)));
        module.simulate_with(cfg, &mut args, opts).map_err(ProveError::Simulation)?;
        let state = module.sym.take().expect("the symbolic run's state");
        let finished = state.finish(ir, &args);
        if !finished.unsupported.is_empty() {
            let found = finished
                .unsupported
                .iter()
                .map(|(l, why)| format!("{}:{}:{}: {why}", l.shown_file(), l.line(), l.column()))
                .collect();
            return Err(ProveError::Unsupported(found));
        }
        if !finished.violations.is_empty() {
            let found = finished.violations.iter().map(|v| DataDependence::new(&finished.terms, v)).collect();
            return Err(ProveError::DataDependent(found));
        }
        Ok(finished)
    }
}

/// The buffer of parameter `p`.
fn param_buffer(kernel: &Kernel, p: usize) -> crate::ir::BufferId {
    match kernel.ir().args[p] {
        crate::ir::Param::Buffer(b) | crate::ir::Param::ByValue { buffer: b, .. } => b,
        _ => unreachable!("a buffer parameter"),
    }
}

/// How a report names a schedule.
fn schedule_name(o: &SimOptions) -> String {
    match o.schedule {
        Schedule::Random { seed } if o.async_completion == AsyncCompletion::Random(seed) => {
            format!("Schedule::Random {{ seed: {seed} }}")
        }
        s => format!("Schedule::{s:?} with AsyncCompletion::{:?}", o.async_completion),
    }
}

/// Why [`Kernel::prove`] gave no proof.
#[derive(Clone, Debug)]
pub enum ProveError {
    /// The simulation itself failed: the simulator's error, as [`Kernel::simulate_with`]
    /// reports it.
    Simulation(SimError),
    /// Decisions of the run depend on the input data, so the run does not stand for every
    /// input: the kernel is outside what a symbolic run can prove.
    DataDependent(Vec<DataDependence>),
    /// Under two schedules ([`Kernel::prove_all_orders`]) a buffer ends differently.
    ScheduleDependent(String),
    /// The kernel runs instructions outside what a symbolic run models (block-scaled and
    /// sparse `tcgen05.mma`, among others): each with its source location and why.
    Unsupported(Vec<String>),
    /// The options do not fit the kernel.
    Invalid(String),
}

impl ProveError {
    fn under(self, schedule: &str) -> ProveError {
        match self {
            ProveError::Simulation(e) => {
                ProveError::Simulation(SimError { message: format!("under {schedule}: {}", e.message), ..e })
            }
            other => other,
        }
    }
}

impl fmt::Display for ProveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ProveError::Simulation(e) => write!(f, "{e}"),
            ProveError::DataDependent(found) => {
                write!(
                    f,
                    "not proved: {} decision{} of the run depend{} on the input data, so the run does not stand for \
                     every input (the kernel is outside what a symbolic run can prove):",
                    found.len(),
                    if found.len() == 1 { "" } else { "s" },
                    if found.len() == 1 { "s" } else { "" }
                )?;
                for d in found {
                    write!(f, "\n  {d}")?;
                }
                Ok(())
            }
            ProveError::ScheduleDependent(m) | ProveError::Invalid(m) => write!(f, "not proved: {m}"),
            ProveError::Unsupported(found) => {
                write!(f, "not proved: the kernel runs instructions outside what a symbolic run models:")?;
                for d in found {
                    write!(f, "\n  {d}")?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for ProveError {}

/// A decision of a symbolic run that depends on the inputs (or on a value the run does not
/// model, which may).
#[derive(Clone, Debug)]
pub struct DataDependence {
    /// The instruction's source location.
    pub loc: Option<Loc>,
    /// The instruction (`if`, `load`, `shfl`, ...).
    pub instruction: &'static str,
    /// What the value decides: "the condition of an if", "the address", ...
    pub role: String,
    /// The first block and thread found deciding on such a value.
    pub block: [u32; 3],
    pub thread: Option<[u32; 3]>,
    /// The value's term.
    pub term: String,
    /// Input elements it depends on, as (buffer, element), a few at most.
    pub inputs: Vec<(String, usize)>,
    /// When the value comes from an instruction the run does not model: that instruction and
    /// where it is.
    pub unmodelled: Option<String>,
    /// How many more times (other threads, later executions) the same instruction decided
    /// the same thing on such a value.
    pub more: u64,
}

impl DataDependence {
    fn new(terms: &Terms, v: &Violation) -> DataDependence {
        let unmodelled = terms.unmodelled_in(v.term).map(|(what, loc)| match loc {
            Some(l) => format!("{what} at {}:{}", l.shown_file(), l.line()),
            None => what.to_string(),
        });
        DataDependence {
            loc: v.loc,
            instruction: v.what,
            role: v.role.clone(),
            block: v.block,
            thread: v.thread,
            term: terms.show(v.term, 200),
            inputs: terms.inputs_of(v.term, 4),
            unmodelled,
            more: v.more,
        }
    }
}

impl fmt::Display for DataDependence {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(l) = self.loc {
            write!(f, "{}:{}:{}: ", l.shown_file(), l.line(), l.column())?;
        }
        let [x, y, z] = self.block;
        write!(f, "block ({x},{y},{z})")?;
        if let Some([x, y, z]) = self.thread {
            write!(f, " thread ({x},{y},{z})")?;
        }
        match self.instruction {
            // Their roles name them.
            "if" | "for" | "while" => write!(f, ": {} is {}", self.role, self.term)?,
            i => write!(f, ": {} of `{i}` is {}", self.role, self.term)?,
        }
        match &self.unmodelled {
            Some(u) => write!(
                f,
                ", which may depend on the inputs (it comes from {u}, which the symbolic run does not model)"
            )?,
            None => {
                let inputs: Vec<String> = self.inputs.iter().map(|(b, i)| format!("`{b}`[{i}]")).collect();
                write!(f, ", which depends on {}", inputs.join(", "))?;
            }
        }
        if self.more > 0 {
            write!(f, " (and {} more time{})", self.more, if self.more == 1 { "" } else { "s" })?;
        }
        Ok(())
    }
}

/// A term a specification gives, built from input elements: `Expr::input("a", 3) *
/// Expr::input("b", 5) + Expr::input("c", 0)`.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// Element `index` of parameter buffer `name`, as the launch passed it.
    Input(String, usize),
    /// A constant of type `ty` with these bits.
    Const {
        ty: DType,
        bits: u128,
    },
    Add(Box<Expr>, Box<Expr>),
    Mul(Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    /// `a * b + c` with one rounding.
    Fma(Box<Expr>, Box<Expr>, Box<Expr>),
    /// A conversion between floating-point types.
    Convert {
        from: DType,
        to: DType,
        x: Box<Expr>,
    },
    /// An operation the terms do not model, by the name terms show it with
    /// ([`Proof::term`]).
    Op {
        name: String,
        args: Vec<Expr>,
    },
}

impl Expr {
    /// Element `index` of buffer `name`.
    pub fn input(name: &str, index: usize) -> Expr {
        Expr::Input(name.to_string(), index)
    }

    /// A Float32 constant.
    pub fn f32(x: f32) -> Expr {
        Expr::Const { ty: DType::F32, bits: x.to_bits() as u128 }
    }

    /// This value converted from `from` to `to`.
    pub fn convert(self, from: DType, to: DType) -> Expr {
        Expr::Convert { from, to, x: Box::new(self) }
    }

    /// `self * b + c` with one rounding.
    pub fn fma(self, b: Expr, c: Expr) -> Expr {
        Expr::Fma(Box::new(self), Box::new(b), Box::new(c))
    }
}

impl std::ops::Add for Expr {
    type Output = Expr;
    fn add(self, rhs: Expr) -> Expr {
        Expr::Add(Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Sub for Expr {
    type Output = Expr;
    fn sub(self, rhs: Expr) -> Expr {
        Expr::Add(Box::new(self), Box::new(Expr::Neg(Box::new(rhs))))
    }
}

impl std::ops::Mul for Expr {
    type Output = Expr;
    fn mul(self, rhs: Expr) -> Expr {
        Expr::Mul(Box::new(self), Box::new(rhs))
    }
}

impl std::ops::Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        Expr::Neg(Box::new(self))
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let paren = |e: &Expr, f: &mut fmt::Formatter<'_>| match e {
            Expr::Add(..) | Expr::Neg(_) => write!(f, "({e})"),
            _ => write!(f, "{e}"),
        };
        match self {
            Expr::Input(n, i) => write!(f, "{n}[{i}]"),
            Expr::Const { ty, bits } => write!(f, "{}", term::const_value(*ty, *bits)),
            Expr::Add(a, b) => write!(f, "{a} + {b}"),
            Expr::Mul(a, b) => {
                paren(a, f)?;
                f.write_str("*")?;
                paren(b, f)
            }
            Expr::Neg(a) => {
                f.write_str("-")?;
                paren(a, f)
            }
            Expr::Fma(a, b, c) => write!(f, "fma({a}, {b}, {c})"),
            Expr::Convert { to, x, .. } => write!(f, "{}({x})", to.cute_name()),
            Expr::Op { name, args } => {
                write!(f, "{name}(")?;
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{a}")?;
                }
                f.write_str(")")
            }
        }
    }
}

/// A check of a [`Proof`] that failed: the output element, what the kernel computes there
/// and what was expected, and the write that left it so.
#[derive(Clone, Debug)]
pub struct Counterexample {
    pub buffer: String,
    pub index: usize,
    /// What the run found (a term, or a write count).
    pub found: String,
    /// What the check expected.
    pub expected: String,
    /// The last write of the element: the instruction, its source location, block and
    /// thread; `None` if it was never written.
    pub writer: Option<String>,
}

impl fmt::Display for Counterexample {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "`{}`[{}]: expected {}", self.buffer, self.index, self.expected)?;
        writeln!(f, "  found {}", self.found)?;
        match &self.writer {
            Some(w) => write!(f, "  last written by {w}"),
            None => write!(f, "  never written by the kernel"),
        }
    }
}

impl std::error::Error for Counterexample {}

/// What [`Proof::is_sum_of_products`] established.
#[derive(Clone, Debug)]
pub struct RealEquality {
    pub buffer: String,
    pub elements: usize,
    /// The products summed into all elements together.
    pub products: usize,
    /// The floating-point conversions the real-number reading took as the identity, as
    /// (from, to) type names, each with whether it is exact (a widening) or a rounding.
    pub erased: Vec<(String, String, bool)>,
}

impl fmt::Display for RealEquality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "every element of `{}` ({}) is, read as a real number, the sum of exactly the products specified ({} in \
             all), each once, and nothing else; summation order and rounding are not part of this statement",
            self.buffer, self.elements, self.products
        )?;
        if !self.erased.is_empty() {
            let list: Vec<String> = self
                .erased
                .iter()
                .map(|(a, b, exact)| format!("{a} to {b} ({})", if *exact { "exact" } else { "a rounding" }))
                .collect();
            write!(f, "; conversions read as the identity: {}", list.join(", "))?;
        }
        Ok(())
    }
}

/// One parameter buffer's final state.
struct Buffer {
    name: String,
    elem: DType,
    finals: Vec<TermId>,
    writes: Vec<ElemWrites>,
}

/// The result of a data-independent symbolic run: for each parameter buffer, the final
/// term of each element and how often it was written. The checks hold for every value of
/// the inputs, at the run's launch configuration, sizes and scalar arguments, under the
/// schedules run ([`Proof::schedules`]), in the simulator's model of the instructions.
pub struct Proof {
    kernel: String,
    cfg: LaunchConfig,
    terms: Terms,
    buffers: Vec<Buffer>,
    schedules: Vec<String>,
    unmodelled: BTreeMap<&'static str, u64>,
}

impl Proof {
    fn new(kernel: &Kernel, cfg: LaunchConfig, f: Finished, schedules: Vec<String>) -> Proof {
        let ir = kernel.ir();
        let buffers = f
            .buffers
            .into_iter()
            .map(|(p, finals, writes)| {
                let d = ir.buffer(param_buffer(kernel, p));
                Buffer { name: d.name.clone(), elem: d.elem, finals, writes }
            })
            .collect();
        Proof { kernel: kernel.name().to_string(), cfg, terms: f.terms, buffers, schedules, unmodelled: f.unmodelled }
    }

    /// The schedules the run (or runs) used.
    pub fn schedules(&self) -> &[String] {
        &self.schedules
    }

    /// Instructions the run met that it does not model precisely, by name, with how many
    /// times one produced a value that may depend on the inputs (empty if none did).
    pub fn unmodelled(&self) -> Vec<(&'static str, u64)> {
        self.unmodelled.iter().map(|(k, v)| (*k, *v)).collect()
    }

    fn buffer(&self, name: &str) -> &Buffer {
        self.buffers.iter().find(|b| b.name == name).unwrap_or_else(|| {
            let names: Vec<&str> = self.buffers.iter().map(|b| b.name.as_str()).collect();
            panic!("kernel `{}` has no buffer parameter `{name}` (it has {})", self.kernel, names.join(", "))
        })
    }

    /// The number of elements of buffer `name`.
    pub fn elements(&self, name: &str) -> usize {
        self.buffer(name).finals.len()
    }

    /// The final term of element `index` of buffer `name`, as text.
    pub fn term(&self, name: &str, index: usize) -> String {
        self.terms.show(self.buffer(name).finals[index], 2000)
    }

    /// How many times the kernel wrote element `index` of buffer `name`.
    pub fn write_count(&self, name: &str, index: usize) -> u32 {
        self.buffer(name).writes.get(index).map_or(0, |w| w.count)
    }

    fn writer(&self, w: &ElemWrites) -> Option<String> {
        w.last.as_ref().map(|r| self.describe_write(r))
    }

    fn describe_write(&self, r: &WriteRec) -> String {
        let mut s = format!("`{}`", r.what);
        if let Some(l) = r.loc {
            s.push_str(&format!(" at {}:{}:{}", l.shown_file(), l.line(), l.column()));
        }
        let [x, y, z] = r.block;
        s.push_str(&format!(", block ({x},{y},{z})"));
        if let Some([x, y, z]) = r.thread {
            s.push_str(&format!(" thread ({x},{y},{z})"));
        }
        s
    }

    /// Every element of `name` is written exactly once.
    pub fn written_exactly_once(&self, name: &str) -> Result<(), Counterexample> {
        self.written_times(name, |_| 1)
    }

    /// Element `i` of `name` is written `expected(i)` times (0 for elements the kernel must
    /// leave alone). Two writes of one element by one thread in one step (the two halves
    /// of a 16-byte store) count as one.
    pub fn written_times(&self, name: &str, expected: impl Fn(usize) -> u32) -> Result<(), Counterexample> {
        let b = self.buffer(name);
        for (i, w) in b.writes.iter().enumerate() {
            let want = expected(i);
            if w.count != want {
                let found = match (w.count, &w.first, &w.differing) {
                    (0, _, _) => "no write".to_string(),
                    (n, Some(first), _) if n > 1 => {
                        format!("{n} writes, the first by {}", self.describe_write(first))
                    }
                    (n, _, _) => format!("{n} write{}", if n == 1 { "" } else { "s" }),
                };
                return Err(Counterexample {
                    buffer: name.to_string(),
                    index: i,
                    found,
                    expected: format!("{want} write{}", if want == 1 { "" } else { "s" }),
                    writer: self.writer(w),
                });
            }
        }
        Ok(())
    }

    /// No element of `name` is written twice with different terms, and every write's term is
    /// known (no unmodelled value).
    pub fn writes_agree(&self, name: &str) -> Result<(), Counterexample> {
        let b = self.buffer(name);
        for (i, w) in b.writes.iter().enumerate() {
            if let (Some(first), Some(other)) = (&w.first, &w.differing) {
                return Err(Counterexample {
                    buffer: name.to_string(),
                    index: i,
                    found: format!(
                        "{} written by {}, then {} written by {}",
                        self.terms.show(first.term, 200),
                        self.describe_write(first),
                        self.terms.show(other.term, 200),
                        self.describe_write(other)
                    ),
                    expected: "every write of an element to have the same term".into(),
                    writer: self.writer(w),
                });
            }
            if let Some(r) = w.first.as_ref().filter(|r| self.terms.has_unmodelled(r.term)) {
                return Err(Counterexample {
                    buffer: name.to_string(),
                    index: i,
                    found: format!("a value the run does not model, {}", self.terms.show(r.term, 200)),
                    expected: "a known term".into(),
                    writer: Some(self.describe_write(r)),
                });
            }
        }
        Ok(())
    }

    /// The final term of element `i` of `name` is exactly `expected(i)`: the same
    /// operations, in the same order, on the same input elements (with the operands of one
    /// addition or multiplication in either order). This fixes the floating-point result
    /// for every input.
    pub fn equals(&self, name: &str, expected: impl Fn(usize) -> Expr) -> Result<(), Counterexample> {
        let b = self.buffer(name);
        for (i, &found) in b.finals.iter().enumerate() {
            let want = expected(i);
            if find(&self.terms, &want) != Some(found) || self.terms.has_unmodelled(found) {
                return Err(Counterexample {
                    buffer: name.to_string(),
                    index: i,
                    found: self.terms.show(found, 400),
                    expected: want.to_string(),
                    writer: self.writer(&b.writes[i]),
                });
            }
        }
        Ok(())
    }

    /// Read as a real number, the final term of element `i` of `name` is the sum of the
    /// products `expected(i)` (each a list of factors: input elements, or other terms the
    /// kernel computes), each counted as often as it is listed, and of nothing else.
    ///
    /// This proves which products are summed, and how many times each, not the
    /// floating-point result: additions, multiply-adds and the sums of MMA instructions are
    /// taken as exact, in any order and grouping, and conversions between floating-point
    /// types as the identity (each listed in the result). A constant factor of 1 and a
    /// summand of 0 vanish; any other constant is a factor of its own.
    pub fn is_sum_of_products(
        &self,
        name: &str,
        expected: impl Fn(usize) -> Vec<Vec<Expr>>,
    ) -> Result<RealEquality, Counterexample> {
        let b = self.buffer(name);
        let mut erased = Vec::new();
        let mut products = 0;
        for (i, &found) in b.finals.iter().enumerate() {
            let fail = |found_text: String, expected_text: String| Counterexample {
                buffer: name.to_string(),
                index: i,
                found: found_text,
                expected: expected_text,
                writer: self.writer(&b.writes[i]),
            };
            let want = expected(i);
            if self.terms.has_unmodelled(found) {
                return Err(fail(self.terms.show(found, 400), "a sum of products of known terms".into()));
            }
            let got = self.terms.sop(found, &mut erased).map_err(|e| fail(e, "a sum of products".into()))?;
            let mut spec = Poly::new();
            let mut unknown: Option<String> = None;
            for factors in &want {
                let mut m = Vec::with_capacity(factors.len());
                for e in factors {
                    match find(&self.terms, e) {
                        Some(t) => m.push(t),
                        None => unknown = unknown.or_else(|| Some(e.to_string())),
                    }
                }
                m.sort_unstable();
                *spec.entry(m).or_insert(0) += 1;
            }
            if let Some(u) = unknown {
                return Err(fail(
                    self.show_poly(&got, 6),
                    format!("a sum including {u}, a term the kernel never computes ({} products)", want.len()),
                ));
            }
            if got != spec {
                return Err(fail(self.show_poly(&got, 6), self.difference(&spec, &got)));
            }
            products += want.len();
        }
        Ok(RealEquality {
            buffer: name.to_string(),
            elements: b.finals.len(),
            products,
            erased: erased
                .into_iter()
                .map(|(from, to)| (from.cute_name().to_string(), to.cute_name().to_string(), widening(from, to)))
                .collect(),
        })
    }

    /// The first `limit` products of `p`, and how many there are.
    fn show_poly(&self, p: &Poly, limit: usize) -> String {
        if p.is_empty() {
            return "0".into();
        }
        let shown: Vec<String> = p.iter().take(limit).map(|(m, c)| self.terms.show_monomial(m, *c)).collect();
        let more = p.len().saturating_sub(limit);
        let tail = if more > 0 { format!(" + ... ({} products in all)", p.len()) } else { String::new() };
        format!("{}{tail}", shown.join(" + "))
    }

    /// What `got` lacks of `want` and has besides, as the expectation of a counterexample.
    fn difference(&self, want: &Poly, got: &Poly) -> String {
        let list = |items: Vec<String>| {
            let n = items.len();
            let shown = items.into_iter().take(4).collect::<Vec<_>>().join(", ");
            if n > 4 { format!("{shown} and {} more", n - 4) } else { shown }
        };
        let missing: Vec<String> =
            want.keys().filter(|m| !got.contains_key(*m)).map(|m| self.terms.show_monomial(m, 1)).collect();
        let miscounted: Vec<String> = want
            .iter()
            .filter_map(|(m, c)| {
                let have = *got.get(m)?;
                (have != *c).then(|| format!("{} {have} times instead of {c}", self.terms.show_monomial(m, 1)))
            })
            .collect();
        let extra: Vec<String> =
            got.iter().filter(|(m, _)| !want.contains_key(*m)).map(|(m, c)| self.terms.show_monomial(m, *c)).collect();
        let mut s = format!("the sum of {} products", want.values().sum::<i64>());
        if !missing.is_empty() {
            s.push_str(&format!(
                ", but {} of them {} missing: {}",
                missing.len(),
                if missing.len() == 1 { "is" } else { "are" },
                list(missing)
            ));
        }
        if !miscounted.is_empty() {
            s.push_str(&format!(", but some are summed the wrong number of times: {}", list(miscounted)));
        }
        if !extra.is_empty() {
            s.push_str(&format!(", but it also adds {}", list(extra)));
        }
        s
    }
}

/// Whether a conversion from `from` to `to` is exact (every value of `from` is one of `to`).
fn widening(from: DType, to: DType) -> bool {
    match (from.float_format(), to.float_format()) {
        (Some(_), Some(_)) => {
            let exact_into_f32 = matches!(from, DType::F16 | DType::BF16 | DType::TF32) || from.is_narrow_float();
            match to {
                DType::F64 => from != DType::F64,
                DType::F32 => exact_into_f32,
                _ => false,
            }
        }
        _ => false,
    }
}

/// The term of `e` in `terms`, if the run computed it.
fn find(terms: &Terms, e: &Expr) -> Option<TermId> {
    let node = match e {
        Expr::Input(name, index) => {
            let p = terms.params.iter().position(|(n, _, _)| n == name)?;
            Node::Input { param: p as u16, index: *index as u32 }
        }
        Expr::Const { ty, bits } => Node::Const { ty: *ty, bits: *bits },
        Expr::Add(a, b) => {
            let (x, y) = (find(terms, a)?, find(terms, b)?);
            Node::Add(x.min(y), x.max(y))
        }
        Expr::Mul(a, b) => {
            let (x, y) = (find(terms, a)?, find(terms, b)?);
            Node::Mul(x.min(y), x.max(y))
        }
        Expr::Neg(a) => {
            let x = find(terms, a)?;
            if let Node::Neg(inner) = terms.node(x) {
                return Some(*inner);
            }
            Node::Neg(x)
        }
        Expr::Fma(a, b, c) => {
            let (x, y, z) = (find(terms, a)?, find(terms, b)?, find(terms, c)?);
            Node::Fma(x.min(y), x.max(y), z)
        }
        Expr::Convert { from, to, x } => {
            let x = find(terms, x)?;
            if from == to {
                return Some(x);
            }
            Node::Convert { from: *from, to: *to, x }
        }
        Expr::Op { name, args } => {
            let args: Option<Vec<TermId>> = args.iter().map(|a| find(terms, a)).collect();
            Node::Op { name: name.as_str().into(), args: args?.into() }
        }
    };
    terms.lookup(&node)
}

impl fmt::Display for Proof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let [gx, gy, gz] = self.cfg.grid;
        let [bx, by, bz] = self.cfg.block;
        writeln!(
            f,
            "kernel `{}`, grid ({gx},{gy},{gz}) x block ({bx},{by},{bz}), for every value of its inputs:",
            self.kernel
        )?;
        writeln!(f, "  schedules: {}", self.schedules.join("; "))?;
        writeln!(f, "  no branch, loop bound, address, mask or barrier depends on the input data")?;
        for b in &self.buffers {
            let counts: BTreeMap<u32, usize> = b.writes.iter().fold(BTreeMap::new(), |mut m, w| {
                *m.entry(w.count).or_insert(0) += 1;
                m
            });
            let summary: Vec<String> = counts
                .iter()
                .map(|(c, n)| match c {
                    0 => format!("{n} never written"),
                    1 => format!("{n} written once"),
                    c => format!("{n} written {c} times"),
                })
                .collect();
            writeln!(f, "  `{}` ({} {}): {}", b.name, b.finals.len(), b.elem.cute_name(), summary.join(", "))?;
        }
        if self.unmodelled.is_empty() {
            write!(f, "  every value the run computed from the inputs has a known term")
        } else {
            let list: Vec<String> = self.unmodelled.iter().map(|(k, v)| format!("{k} ({v})")).collect();
            write!(f, "  instructions whose results the run does not model: {}", list.join(", "))
        }
    }
}

impl fmt::Debug for Proof {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::term::{Cell, FREE, Terms};
    use crate::ir::DType;

    #[test]
    fn bytes_reassemble_into_their_term() {
        let mut t = Terms::new(vec![("a".into(), 4, DType::F32)]);
        let a = t.input(0, 0, 4);
        let lo = t.slice(a, 0, 2);
        let hi = t.slice(a, 2, 2);
        let parts = vec![
            super::term::Part::Slice { term: lo, off: 0, len: 2 },
            super::term::Part::Slice { term: hi, off: 0, len: 2 },
        ];
        assert_eq!(t.bytes_of(parts), a);
        let cells: Vec<Cell> = (0..4).map(|i| Cell { term: a, off: i }).collect();
        assert_eq!(t.assemble(&cells, &[0; 4]), a);
        assert_eq!(t.assemble(&[Cell::FREE; 4], &[1, 2, 3, 4]), FREE);
    }

    #[test]
    fn sums_compare_as_polynomials() {
        let mut t = Terms::new(vec![("a".into(), 4, DType::F32), ("b".into(), 4, DType::F32)]);
        let (a0, a1, b0, b1) = (t.input(0, 0, 4), t.input(0, 1, 4), t.input(1, 0, 4), t.input(1, 1, 4));
        let zero = t.konst(DType::F32, 0);
        let left = {
            let p = t.mul(a0, b0);
            let s = t.add(zero, p);
            t.fma(a1, b1, s)
        };
        let right = t.dot("mma", 4, zero, vec![(b1, a1), (a0, b0)]);
        let mut erased = Default::default();
        assert_eq!(t.sop(left, &mut erased).unwrap(), t.sop(right, &mut erased).unwrap());
        assert_ne!(left, right);
    }
}
