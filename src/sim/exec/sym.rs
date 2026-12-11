// SPDX-License-Identifier: MIT OR Apache-2.0

//! The shadow store of a symbolic run ([`crate::sim::symbolic`]): beside each register
//! value of each thread and each byte of global, shared and local memory, the term of how
//! it was computed from the inputs ([`super::super::symbolic::term`]), or [`FREE`] where it
//! does not depend on them. The concrete simulation runs unchanged; these hooks follow it.
//!
//! Every hook does nothing unless [`Machine::sym`] is set, which only
//! [`Kernel::prove`](crate::Kernel::prove) does.
//!
//! * After each instruction run through [`Machine::inst`], [`Machine::sym_after`] checks that
//!   its addresses, predicates, masks and other control operands are input-free, and gives
//!   its results (and the memory it wrote) their terms: by a transfer function for the
//!   modelled instructions, and otherwise by the rule that an instruction whose operands
//!   and memory reads are all input-free has input-free results, and an unmodelled value
//!   ([`Node::Fresh`](crate::sim::symbolic::term::Node::Fresh)) where they are not.
//! * Reads and writes of memory are logged as [`Machine::read_as`] and [`Machine::write_as`]
//!   make them, with the shadow bytes read; a write made outside an instruction's hook (by
//!   the scheduler) makes its bytes [`UNKNOWN`].
//! * Asynchronous copies capture the shadow bytes they write when they are issued, and
//!   land them when the concrete copy lands; a copy the hooks do not model lands
//!   [`UNKNOWN`] bytes.
//! * The scheduler's moves of values (loop carries, `if` results, operand fences) move
//!   their terms, and its branch conditions and loop bounds are checked.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::*;
use crate::ir::{Param, TmemCpShape, TmemShape, UmmaKind};
use crate::sim::KernelArg;
use crate::sim::symbolic::term::{Cell, FREE, TermId, Terms, UNKNOWN};

/// Where shadow bytes live.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(in crate::sim) enum MemKey {
    /// A global buffer.
    Global(u32),
    /// The shared storage of a home buffer in a block (by rank).
    Shared(usize, usize),
    /// A per-thread buffer (all threads, `per_thread` bytes each).
    Local(u32),
}

/// A logged access: `size` bytes at `at` of `key` by thread `t`; for a read, the shadow
/// bytes it saw (at `snap` in [`SymState::snaps`]) and its concrete bits.
#[derive(Clone, Copy)]
struct Access {
    write: bool,
    key: MemKey,
    at: usize,
    size: usize,
    t: usize,
    snap: usize,
    bits: u64,
}

/// One write of an output element.
#[derive(Clone, Debug)]
pub(in crate::sim) struct WriteRec {
    pub(in crate::sim) term: TermId,
    pub(in crate::sim) loc: Option<Loc>,
    pub(in crate::sim) what: &'static str,
    pub(in crate::sim) block: [u32; 3],
    pub(in crate::sim) thread: Option<[u32; 3]>,
}

/// The writes of one element of a global buffer.
#[derive(Clone, Default, Debug)]
pub(in crate::sim) struct ElemWrites {
    pub(in crate::sim) count: u32,
    pub(in crate::sim) first: Option<WriteRec>,
    /// The first write whose term differs from the first's.
    pub(in crate::sim) differing: Option<WriteRec>,
    pub(in crate::sim) last: Option<WriteRec>,
    /// The step and writer of the last write counted: the bytes one thread writes in one
    /// step (the two halves of a 16-byte value) are one write.
    epoch: (u64, u64),
}

/// A write of an element waiting for its term (the instruction's hook gives the bytes
/// theirs first).
struct Pending {
    buffer: u32,
    elem: usize,
    loc: Option<Loc>,
    what: &'static str,
    block: [u32; 3],
    thread: Option<[u32; 3]>,
}

/// A decision that depends on the inputs.
#[derive(Clone, Debug)]
pub(in crate::sim) struct Violation {
    pub(in crate::sim) loc: Option<Loc>,
    pub(in crate::sim) what: &'static str,
    pub(in crate::sim) role: String,
    pub(in crate::sim) block: [u32; 3],
    pub(in crate::sim) thread: Option<[u32; 3]>,
    pub(in crate::sim) term: TermId,
    /// Further threads (or later executions) that made the same decision on such a value.
    pub(in crate::sim) more: u64,
}

/// Global writes an asynchronous operation will land: their bytes, the instruction's
/// location and name, and the issuing block and thread.
type GlobalLanding = (Vec<Vec<Cell>>, Option<Loc>, &'static str, [u32; 3], [u32; 3]);

/// The shadow store.
pub(in crate::sim) struct SymState {
    pub(in crate::sim) terms: Terms,
    vals: Vec<Vec<TermId>>,
    nthreads: usize,
    mem: HashMap<MemKey, Vec<Cell>>,
    log: Vec<Access>,
    snaps: Vec<Cell>,
    /// Whether an instruction's hook will give the bytes it writes their terms.
    in_inst: bool,
    /// The instruction being run, for write records.
    cur: &'static str,
    staged: Option<Vec<Vec<Cell>>>,
    async_cells: HashMap<usize, Vec<Vec<Cell>>>,
    async_global: HashMap<usize, GlobalLanding>,
    /// The writes of each element of each parameter buffer, by buffer id.
    pub(in crate::sim) writes: HashMap<u32, Vec<ElemWrites>>,
    elem: HashMap<u32, DType>,
    pending: Vec<Pending>,
    pub(in crate::sim) violations: Vec<Violation>,
    seen: HashMap<(usize, String), usize>,
    /// Threads whose carry flag may hold an input-dependent bit.
    carry_dep: HashSet<usize>,
    /// Instructions the run met that it does not model precisely, by name.
    pub(in crate::sim) unmodelled: BTreeMap<&'static str, u64>,
    /// The shadow of each CTA's tensor memory (by block slot): four bytes per cell,
    /// [`TMEM_SHADOW_COLUMNS`] cells per lane, made at the first access.
    tmem: HashMap<usize, Vec<Cell>>,
    /// The step of a `tcgen05` allocation instruction the scheduler runs: its writes (the
    /// TMEM address it stores to shared memory) do not depend on the inputs.
    free_writes_step: Option<u64>,
    /// Instructions met that are outside what a symbolic run models, with why, by
    /// source location: the run gives no proof ([`ProveError::Unsupported`](crate::sim::symbolic::ProveError)).
    pub(in crate::sim) unsupported: Vec<(Loc, String)>,
}

/// Columns per lane of the tensor-memory shadow (sm_107's 576).
const TMEM_SHADOW_COLUMNS: usize = super::tmem::TMEM_COLUMNS;

/// The final state of a run, per parameter buffer: its id, and the final term and the
/// writes of each element.
pub(in crate::sim) struct Finished {
    pub(in crate::sim) terms: Terms,
    pub(in crate::sim) buffers: Vec<(usize, Vec<TermId>, Vec<ElemWrites>)>,
    pub(in crate::sim) violations: Vec<Violation>,
    pub(in crate::sim) unmodelled: BTreeMap<&'static str, u64>,
    pub(in crate::sim) unsupported: Vec<(Loc, String)>,
}

impl SymState {
    /// The shadow store of a launch of `ir` with `args`: every element of a parameter
    /// buffer not in `fixed` is an input.
    /// With `terms`, in that arena (whose parameters must be the same).
    pub(in crate::sim) fn new(ir: &KernelIr, args: &[KernelArg], fixed: &[bool], terms: Option<Terms>) -> SymState {
        let params = ir
            .args
            .iter()
            .map(|p| match p {
                Param::Buffer(b) | Param::ByValue { buffer: b, .. } => {
                    let d = ir.buffer(*b);
                    (d.name.clone(), d.elem.bytes() as u8, d.elem)
                }
                Param::Scalar { name, value, .. } => (name.clone(), ir.dtype(*value).bytes() as u8, ir.dtype(*value)),
            })
            .collect();
        let mut s = SymState {
            terms: terms.unwrap_or_else(|| Terms::new(params)),
            vals: Vec::new(),
            nthreads: 0,
            mem: HashMap::new(),
            log: Vec::new(),
            snaps: Vec::new(),
            in_inst: false,
            cur: "an operation",
            staged: None,
            async_cells: HashMap::new(),
            async_global: HashMap::new(),
            writes: HashMap::new(),
            elem: HashMap::new(),
            pending: Vec::new(),
            violations: Vec::new(),
            seen: HashMap::new(),
            carry_dep: HashSet::new(),
            unmodelled: BTreeMap::new(),
            tmem: HashMap::new(),
            free_writes_step: None,
            unsupported: Vec::new(),
        };
        for (p, (param, arg)) in ir.args.iter().zip(args).enumerate() {
            let Param::Buffer(b) = param else { continue };
            let d = ir.buffer(*b);
            let bytes = arg.to_bytes().len();
            let eb = d.elem.bytes().max(1);
            let mut cells = vec![Cell::FREE; bytes];
            if !fixed.get(p).copied().unwrap_or(false) {
                for i in 0..bytes / eb {
                    let id = s.terms.input(p, i, eb);
                    for j in 0..eb {
                        cells[i * eb + j] = Cell { term: id, off: j as u8 };
                    }
                }
            }
            s.mem.insert(MemKey::Global(b.0), cells);
            s.writes.insert(b.0, vec![ElemWrites::default(); bytes / eb]);
            s.elem.insert(b.0, d.elem);
        }
        s
    }

    fn val(&self, v: ValueId, t: usize) -> TermId {
        self.vals.get(v.0 as usize).and_then(|x| x.get(t)).copied().unwrap_or(FREE)
    }

    fn set_val(&mut self, v: ValueId, t: usize, x: TermId) {
        let n = self.nthreads;
        let Some(slot) = self.vals.get_mut(v.0 as usize) else { return };
        if slot.is_empty() {
            if x == FREE {
                return;
            }
            slot.resize(n, FREE);
        }
        if let Some(c) = slot.get_mut(t) {
            *c = x;
        }
    }

    fn cells(&mut self, key: MemKey, len: usize) -> &mut Vec<Cell> {
        let v = self.mem.entry(key).or_default();
        if v.len() < len {
            v.resize(len, Cell::FREE);
        }
        v
    }

    fn get_cells(&self, key: MemKey, range: std::ops::Range<usize>) -> Vec<Cell> {
        match self.mem.get(&key) {
            Some(v) => range.map(|i| v.get(i).copied().unwrap_or(Cell::FREE)).collect(),
            None => vec![Cell::FREE; range.len()],
        }
    }

    fn put(&mut self, key: MemKey, at: usize, cells: &[Cell]) {
        let v = self.cells(key, at + cells.len());
        v[at..at + cells.len()].copy_from_slice(cells);
    }

    /// The cells of `bytes` bytes of value term `x`, from byte `from` of it.
    fn value_cells(&self, x: TermId, from: usize, bytes: usize) -> Vec<Cell> {
        (0..bytes)
            .map(|i| match x {
                FREE => Cell::FREE,
                UNKNOWN => Cell::UNKNOWN,
                _ => Cell { term: x, off: (from + i) as u8 },
            })
            .collect()
    }

    fn fresh(&mut self, inst: &Inst, bytes: usize) -> TermId {
        self.terms.fresh(inst.op.name(), Some(inst.loc), bytes)
    }

    fn note_unmodelled(&mut self, what: &'static str) {
        *self.unmodelled.entry(what).or_insert(0) += 1;
    }

    /// The final state, with each parameter buffer's bytes after the run (`args`).
    pub(in crate::sim) fn finish(mut self, ir: &KernelIr, args: &[KernelArg]) -> Finished {
        let mut buffers = Vec::new();
        for (p, (param, arg)) in ir.args.iter().zip(args).enumerate() {
            let Param::Buffer(b) = param else { continue };
            let elem = ir.buffer(*b).elem;
            let eb = elem.bytes().max(1);
            let bytes = arg.to_bytes();
            let cells = self.mem.get(&MemKey::Global(b.0)).cloned().unwrap_or_default();
            let mut finals = Vec::with_capacity(bytes.len() / eb);
            for i in 0..bytes.len() / eb {
                let range = i * eb..(i + 1) * eb;
                let c: Vec<Cell> = range.clone().map(|k| cells.get(k).copied().unwrap_or(Cell::FREE)).collect();
                let mut term = self.terms.assemble(&c, &bytes[range.clone()]);
                if term == FREE {
                    term = self.terms.konst(elem, le_bits(&bytes[range]));
                }
                finals.push(term);
            }
            let writes = self.writes.remove(&b.0).unwrap_or_default();
            buffers.push((p, finals, writes));
        }
        Finished {
            terms: self.terms,
            buffers,
            violations: self.violations,
            unmodelled: self.unmodelled,
            unsupported: self.unsupported,
        }
    }
}

/// Little-endian bytes as bits.
fn le_bits(bytes: &[u8]) -> u128 {
    bytes.iter().rev().fold(0u128, |acc, &b| (acc << 8) | b as u128)
}

/// The log entries of `write`s (or reads), by thread, in order.
fn by_thread(log: &[Access], write: bool) -> BTreeMap<usize, Vec<usize>> {
    let mut m: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (i, a) in log.iter().enumerate().filter(|(_, a)| a.write == write) {
        m.entry(a.t).or_default().push(i);
    }
    m
}

/// The operands of `op` that decide control flow, addresses or which lanes take part, with
/// what each decides; an input-dependent one is reported.
fn control_operands(ir: &KernelIr, op: &Op) -> Vec<(ValueId, &'static str)> {
    let mut v: Vec<(ValueId, &'static str)> = Vec::new();
    match op {
        Op::Const { .. }
        | Op::Unary { .. }
        | Op::Fma { .. }
        | Op::FloatInst { .. }
        | Op::IntInst { .. }
        | Op::Cmp { .. }
        | Op::Select { .. }
        | Op::Cast { .. }
        | Op::Bitcast { .. }
        | Op::Special { .. }
        | Op::Pack { .. }
        | Op::Unpack { .. }
        | Op::HalfInst { .. }
        | Op::Cvt { .. }
        | Op::CarryInst { .. }
        | Op::WarpUniform { .. }
        | Op::InlinePtx { .. }
        | Op::MlirOp { .. }
        | Op::Printf { .. }
        | Op::WgmmaFence { .. }
        | Op::WgmmaWait { .. }
        | Op::WgmmaCommitGroup
        | Op::ActiveMask { .. }
        | Op::MmaBlockScaled { .. }
        | Op::MmaSpBlockScaled { .. } => {}
        Op::Binary { op: b, rhs, .. } => {
            let int = !ir.dtype(*rhs).is_float();
            match b {
                BinaryOp::Div | BinaryOp::DivU | BinaryOp::Rem | BinaryOp::RemU if int => v.push((*rhs, "the divisor")),
                BinaryOp::Shl | BinaryOp::ShrU | BinaryOp::ShrS if int => v.push((*rhs, "the shift amount")),
                _ => {}
            }
        }
        Op::Load { index, attrs, pred, .. } | Op::Store { index, attrs, pred, .. } => {
            v.push((*index, "the address"));
            v.extend(attrs.cache_policy.map(|p| (p, "the cache policy")));
            v.extend(attrs.peer.map(|p| (p, "the CTA rank")));
            v.extend(pred.map(|p| (p, "the predicate")));
        }
        Op::CpAsync { src_index, dst_index, pred, .. } => {
            v.push((*src_index, "the source address"));
            v.push((*dst_index, "the destination address"));
            v.extend(pred.map(|p| (p, "the predicate")));
        }
        Op::LdMatrix { index, .. } | Op::StMatrix { index, .. } => v.push((*index, "the row address")),
        Op::Mma { e, .. } => v.extend(e.map(|e| (e, "the sparsity metadata"))),
        Op::Shuffle { offset, mask, clamp, .. } => {
            v.push((*offset, "the source lane"));
            v.push((*mask, "the member mask"));
            v.push((*clamp, "the clamp"));
        }
        Op::Vote { mask, .. }
        | Op::Match { mask, .. }
        | Op::Redux { mask, .. }
        | Op::ElectOne { mask, .. }
        | Op::WarpBarrier { mask } => v.push((*mask, "the member mask")),
        Op::Atomic { index, peer, .. } | Op::Red { index, peer, .. } => {
            v.push((*index, "the address"));
            v.extend(peer.map(|p| (p, "the CTA rank")));
        }
        Op::Assume { x, .. } => v.push((*x, "a value promised (assume) to be a multiple or a power of two")),
        Op::Assert { cond, .. } => v.push((*cond, "the condition of a device assertion")),
        Op::PtrToInt { index, .. } => v.push((*index, "the address")),
        Op::CvtAddr { x, .. } => v.push((*x, "the address")),
        Op::StAsync { index, mbar_index, peer, .. } => {
            v.push((*index, "the address"));
            v.push((*mbar_index, "the mbarrier address"));
            v.push((*peer, "the CTA rank"));
        }
        Op::Tcgen05St { taddr, .. } => v.push((*taddr, "the tensor-memory address")),
        Op::Multimem { index, .. } => v.push((*index, "the address")),
        other => v.extend(other.operands().into_iter().map(|x| (x, "an operand"))),
    }
    v
}

impl<'a> Machine<'a> {
    /// Start (or stop) a symbolic run's shadow store.
    pub(in crate::sim) fn set_sym(&mut self, s: Option<Box<SymState>>) {
        self.sym = s;
    }

    /// The shadow store, every write recorded.
    pub(in crate::sim) fn take_sym(&mut self) -> Option<Box<SymState>> {
        let mut s = self.sym.take()?;
        self.sym_resolve(&mut s);
        Some(s)
    }

    /// The shadow location of byte `byte` of buffer `b` for thread `t`, and the bytes there.
    fn sym_key(&self, b: BufferId, byte: usize, t: usize) -> (MemKey, usize, usize) {
        let k = b.0 as usize;
        match self.ir.buffer(b).space {
            MemSpace::Shared => {
                let home = self.home[k];
                let block = self.smem_block(t);
                (MemKey::Shared(home, block), byte, self.shared[home][block].data.len())
            }
            MemSpace::Local => {
                let mem = self.locals[k].as_ref().expect("local buffers are allocated");
                (MemKey::Local(b.0), t * mem.per_thread + byte, mem.data.len())
            }
            _ => (MemKey::Global(b.0), byte, self.globals[k].as_ref().map_or(0, Vec::len)),
        }
    }

    /// A read by [`Self::read_as`].
    pub(super) fn sym_note_read(&mut self, b: BufferId, byte: usize, size: usize, t: usize, bits: u64) {
        let (key, at, _) = self.sym_key(b, byte, t);
        let Some(s) = self.sym.as_deref_mut() else { return };
        let snap = s.snaps.len();
        let cells = s.get_cells(key, at..at + size);
        s.snaps.extend(cells);
        s.log.push(Access { write: false, key, at, size, t, snap, bits });
    }

    /// A write by [`Self::write_as`]: logged for the instruction's hook, or, outside one,
    /// its bytes made unknown. A write of a parameter buffer is counted.
    pub(super) fn sym_note_write(&mut self, b: BufferId, byte: usize, size: usize, t: usize) {
        let (key, at, len) = self.sym_key(b, byte, t);
        let (steps, loc, block, thread) = (self.steps, self.loc, self.block_of(t), self.thread_coord(t));
        let Some(s) = self.sym.as_deref_mut() else { return };
        s.cells(key, len);
        if s.in_inst {
            s.log.push(Access { write: true, key, at, size, t, snap: 0, bits: 0 });
        } else if s.free_writes_step == Some(steps) {
            // A tcgen05.alloc storing the TMEM address: input-free.
            s.put(key, at, &vec![Cell::FREE; size]);
        } else {
            s.note_unmodelled("a memory write outside an instruction's model");
            s.put(key, at, &vec![Cell::UNKNOWN; size]);
        }
        if let MemKey::Global(bid) = key {
            let what = s.cur;
            s.count_write(bid, byte, size, (steps, t as u64), loc, what, block, Some(thread));
        }
    }

    /// Run an instruction with the shadow store following it.
    pub(super) fn sym_inst(&mut self, inst: &'a Inst, active: &[usize]) -> R {
        let mut s = self.sym.take().expect("a symbolic run");
        self.sym_resolve(&mut s);
        s.log.clear();
        s.snaps.clear();
        s.staged = None;
        s.cur = inst.op.name();
        // A tcgen05.mma's terms are made from the state before it runs (it overwrites its
        // accumulator's concrete bits).
        if let Op::Tcgen05Mma { .. } = &inst.op
            && !active.is_empty()
        {
            self.sym_umma(&mut s, inst, active);
        }
        s.in_inst = true;
        self.sym = Some(s);
        let result = self.inst_plain(inst, active);
        let mut s = self.sym.take().expect("a symbolic run");
        s.in_inst = false;
        if result.is_ok() && !active.is_empty() {
            self.sym_after(&mut s, inst, active);
        }
        self.sym_resolve(&mut s);
        s.staged = None;
        s.cur = "an operation";
        self.sym = Some(s);
        result
    }

    /// Give the writes of output elements waiting for their terms the terms their bytes
    /// hold now.
    fn sym_resolve(&self, s: &mut SymState) {
        let pending = std::mem::take(&mut s.pending);
        for p in pending {
            let Some(&elem) = s.elem.get(&p.buffer) else { continue };
            let eb = elem.bytes().max(1);
            let range = p.elem * eb..(p.elem + 1) * eb;
            let cells = s.get_cells(MemKey::Global(p.buffer), range.clone());
            let bytes = self.globals[p.buffer as usize]
                .as_ref()
                .and_then(|g| g.get(range.clone()))
                .map(<[u8]>::to_vec)
                .unwrap_or_default();
            let mut term = s.terms.assemble(&cells, &bytes);
            if term == FREE {
                term = s.terms.konst(elem, le_bits(&bytes));
            }
            let rec = WriteRec { term, loc: p.loc, what: p.what, block: p.block, thread: p.thread };
            let Some(w) = s.writes.get_mut(&p.buffer).and_then(|v| v.get_mut(p.elem)) else { continue };
            match &w.first {
                None => w.first = Some(rec.clone()),
                Some(f) if f.term != term && w.differing.is_none() => w.differing = Some(rec.clone()),
                _ => {}
            }
            w.last = Some(rec);
        }
    }

    /// The term of value `v` in thread `t`, or its constant if it is input-free.
    fn sym_tv(&self, s: &mut SymState, v: ValueId, t: usize) -> TermId {
        let x = s.val(v, t);
        if x != FREE {
            return x;
        }
        // A pending result (of a warpgroup MMA or a tcgen05.ld) holds a placeholder until it
        // lands: its constant is the result it will hold.
        let bits = match self.pending_results.get(&(v, t)) {
            Some(&id) => match self.wgmma.bits.get(&(v, t)) {
                Some(&b) => b as u128,
                None => self.ops[id].results.iter().find(|r| r.0 == v && r.1 == t).map_or(0, |r| r.2 as u128),
            },
            None => self.get128(v, t),
        };
        s.terms.konst(self.ir.dtype(v), bits)
    }

    /// Report the first of `lanes` in which `v` (deciding `role` of `inst`) depends on the
    /// inputs.
    fn sym_ctl(&self, s: &mut SymState, inst: &Inst, v: ValueId, lanes: &[usize], role: &str) {
        let Some(&t) = lanes.iter().find(|&&t| s.val(v, t) != FREE) else { return };
        let term = s.val(v, t);
        let count = lanes.iter().filter(|&&t| s.val(v, t) != FREE).count() as u64;
        let key = (inst.loc as *const _ as usize, role.to_string());
        if let Some(&i) = s.seen.get(&key) {
            s.violations[i].more += count;
            return;
        }
        s.seen.insert(key, s.violations.len());
        s.violations.push(Violation {
            loc: Some(inst.loc),
            what: inst.op.name(),
            role: role.to_string(),
            block: self.block_of(t),
            thread: Some(self.thread_coord(t)),
            term,
            more: count - 1,
        });
    }

    /// Check that `v`, deciding `role` of the structured or scheduler instruction `inst`,
    /// is input-free in `lanes`.
    pub(super) fn sym_check(&mut self, inst: &Inst, v: ValueId, lanes: &[usize], role: &str) {
        let Some(mut s) = self.sym.take() else { return };
        self.sym_ctl(&mut s, inst, v, lanes, role);
        self.sym = Some(s);
    }

    /// The checks of an instruction the scheduler runs itself (barriers, `tcgen05`
    /// collectives): its operands decide which threads take part.
    pub(super) fn sym_scheduler_op(&mut self, inst: &Inst, group: &[usize]) {
        let Some(mut s) = self.sym.take() else { return };
        let lanes: Vec<usize> = group.iter().flat_map(|&k| self.warp_lanes(k).to_vec()).collect();
        match &inst.op {
            Op::NamedBarrier { id, threads, .. } => {
                self.sym_ctl(&mut s, inst, *id, &lanes, "the barrier id");
                if let Some(n) = threads {
                    self.sym_ctl(&mut s, inst, *n, &lanes, "the barrier's thread count");
                }
            }
            Op::BarrierRed { pred, id, threads, .. } => {
                self.sym_ctl(&mut s, inst, *id, &lanes, "the barrier id");
                self.sym_ctl(&mut s, inst, *pred, &lanes, "the predicate a bar.red reduces");
                if let Some(n) = threads {
                    self.sym_ctl(&mut s, inst, *n, &lanes, "the barrier's thread count");
                }
            }
            // Allocation, freeing, the permit and the waits: no results; an allocation's
            // store of the TMEM address (made by the scheduler during this step) is
            // input-free.
            Op::Tcgen05 { .. } => {
                s.free_writes_step = Some(self.steps);
                for v in inst.op.operands() {
                    self.sym_ctl(&mut s, inst, v, &lanes, "an operand");
                }
            }
            _ => {}
        }
        self.sym = Some(s);
    }

    /// `to[i]` takes `from[i]`'s term in thread `t`, all at once (a loop carry, the
    /// results of an `if`, an operand fence).
    pub(super) fn sym_moves(&mut self, from: &[ValueId], to: &[ValueId], t: usize) {
        let Some(s) = self.sym.as_deref_mut() else { return };
        let terms: Vec<TermId> = from.iter().map(|&v| s.val(v, t)).collect();
        for (&v, x) in to.iter().zip(terms) {
            s.set_val(v, t, x);
        }
    }

    /// The term of `v` in thread `t` (input-free when not in a symbolic run).
    pub(super) fn sym_val(&self, v: ValueId, t: usize) -> TermId {
        self.sym.as_deref().map_or(FREE, |s| s.val(v, t))
    }

    pub(super) fn sym_set_val(&mut self, v: ValueId, t: usize, x: TermId) {
        if let Some(s) = self.sym.as_deref_mut() {
            s.set_val(v, t, x);
        }
    }

    /// A new launch's state.
    pub(super) fn sym_allocate(&mut self) {
        let (values, n) = (self.ir.value_types.len(), self.nthreads);
        let Some(s) = self.sym.as_deref_mut() else { return };
        s.vals = vec![Vec::new(); values];
        s.nthreads = n;
        s.mem.retain(|k, _| matches!(k, MemKey::Global(_)));
        s.carry_dep.clear();
        s.tmem.clear();
    }

    /// A cluster starts on these blocks and threads: fresh shared and local memory.
    pub(super) fn sym_start_cluster(
        &mut self,
        blocks: std::ops::Range<usize>,
        threads: std::ops::Range<usize>,
        others_done: bool,
    ) {
        let per_thread: Vec<(u32, usize)> =
            self.locals.iter().enumerate().filter_map(|(b, m)| m.as_ref().map(|m| (b as u32, m.per_thread))).collect();
        let Some(s) = self.sym.as_deref_mut() else { return };
        s.mem.retain(|k, _| !matches!(k, MemKey::Shared(_, block) if blocks.contains(block)));
        s.tmem.retain(|block, _| !blocks.contains(block));
        for (b, per) in per_thread {
            if let Some(v) = s.mem.get_mut(&MemKey::Local(b)) {
                let range = (per * threads.start).min(v.len())..(per * threads.end).min(v.len());
                v[range].fill(Cell::FREE);
            }
        }
        for t in threads {
            s.carry_dep.remove(&t);
        }
        if others_done {
            s.async_cells.clear();
            s.async_global.clear();
        }
    }

    // ---- Asynchronous copies ----

    /// The shadow bytes `range` of global buffer `b`.
    fn sym_global_cells(&self, s: &SymState, b: BufferId, range: std::ops::Range<usize>) -> Vec<Cell> {
        s.get_cells(MemKey::Global(b.0), range)
    }

    /// The shadow bytes `range` of shared buffer `b` of `block`.
    fn sym_shared_cells(&self, s: &SymState, b: BufferId, block: usize, range: std::ops::Range<usize>) -> Vec<Cell> {
        s.get_cells(MemKey::Shared(self.home[b.0 as usize], block), range)
    }

    /// The bytes the next [`Self::issue_to_mbarrier`] writes: `count` bytes of global
    /// buffer `src` from `byte`.
    pub(super) fn sym_stage_global(&mut self, src: BufferId, byte: usize, count: usize) {
        let Some(mut s) = self.sym.take() else { return };
        s.staged = Some(vec![self.sym_global_cells(&s, src, byte..byte + count)]);
        self.sym = Some(s);
    }

    /// The same from shared buffer `src` of `block`.
    pub(super) fn sym_stage_shared(&mut self, src: BufferId, block: usize, byte: usize, count: usize) {
        let Some(mut s) = self.sym.take() else { return };
        s.staged = Some(vec![self.sym_shared_cells(&s, src, block, byte..byte + count)]);
        self.sym = Some(s);
    }

    /// The same from the 32-bit `values` of thread `t` (`st.async`).
    pub(super) fn sym_stage_values(&mut self, values: &[ValueId], t: usize) {
        let Some(s) = self.sym.as_deref_mut() else { return };
        let cells = values.iter().flat_map(|&v| s.value_cells(s.val(v, t), 0, 4)).collect();
        s.staged = Some(vec![cells]);
    }

    /// Asynchronous operation `id` (just issued) writes the staged bytes.
    pub(super) fn sym_attach(&mut self, id: usize) {
        let Some(s) = self.sym.as_deref_mut() else { return };
        let Some(staged) = s.staged.clone() else { return };
        let fits = staged.len() == self.ops[id].writes.len()
            && staged.iter().zip(&self.ops[id].writes).all(|(c, w)| c.len() == w.data.len());
        if fits {
            s.async_cells.insert(id, staged);
        }
    }

    /// `cp.async` `id` writes `bytes` bytes of global buffer `src` from `byte`, or zeros.
    pub(super) fn sym_attach_cp_async(&mut self, id: usize, src: BufferId, byte: usize, bytes: usize, fill: bool) {
        let Some(mut s) = self.sym.take() else { return };
        let cells = if fill { vec![Cell::FREE; bytes] } else { self.sym_global_cells(&s, src, byte..byte + bytes) };
        s.async_cells.insert(id, vec![cells]);
        self.sym = Some(s);
    }

    /// Bulk copy `id` to global memory writes `count` bytes of shared buffer `src` of `block`
    /// from `byte` (unless a byte mask picks some of them, which is not modelled).
    pub(super) fn sym_attach_bulk_store(
        &mut self,
        id: usize,
        (src, block, byte, count): (BufferId, usize, usize, usize),
        whole: bool,
        t: usize,
    ) {
        let Some(mut s) = self.sym.take() else { return };
        if whole {
            let cells = self.sym_shared_cells(&s, src, block, byte..byte + count);
            let what = "cp.async.bulk.global.shared::cta";
            s.async_global.insert(id, (vec![cells], self.loc, what, self.block_of(t), self.thread_coord(t)));
        } else {
            s.note_unmodelled("cp.async.bulk with .cp_mask");
        }
        self.sym = Some(s);
    }

    /// The bytes a TMA load lands: its elements' shadow bytes placed in the box image as the
    /// concrete load places their bits, then cut into the runs it writes.
    pub(super) fn sym_stage_tma_load(
        &mut self,
        d: &crate::tma::TmaDesc,
        elements: &[crate::tma::TmaElement],
        (abs, base, box_bytes): (u64, u64, usize),
    ) {
        let Some(mut s) = self.sym.take() else { return };
        let bits = d.data_type.bit_width() as usize;
        s.staged = None;
        if bits.is_multiple_of(8) && !d.data_type.is_packed() && !d.data_type.is_padded() {
            let nb = bits / 8;
            let mut image = vec![Cell::FREE; box_bytes];
            let mut written = vec![false; box_bytes];
            let mut ok = true;
            for e in elements {
                let at = (e.smem_bit / 8) as usize;
                if !e.smem_bit.is_multiple_of(8) || at + nb > box_bytes {
                    ok = false;
                    break;
                }
                let cells = match e.global_bit {
                    Some(g) if g.is_multiple_of(8) => match self.resolve(AddressSpace::Gmem, g / 8) {
                        Ok((gb, gbyte)) => self.sym_global_cells(&s, gb, gbyte..gbyte + nb),
                        Err(_) => vec![Cell::UNKNOWN; nb],
                    },
                    Some(_) => vec![Cell::UNKNOWN; nb],
                    None => vec![Cell::FREE; nb],
                };
                image[at..at + nb].copy_from_slice(&cells);
                written[at..at + nb].fill(true);
            }
            if ok {
                let mut chunks: Vec<(usize, usize)> = (0..box_bytes / 16)
                    .map(|c| ((d.smem_address(abs, 16 * c as u64) - base) as usize, 16 * c))
                    .collect();
                chunks.sort_unstable();
                let mut runs: Vec<(usize, Vec<Cell>)> = Vec::new();
                for (to, from) in chunks {
                    for k in 0..16 {
                        if !written[from + k] {
                            continue;
                        }
                        match runs.last_mut() {
                            Some((st, data)) if *st + data.len() == to + k => data.push(image[from + k]),
                            _ => runs.push((to + k, vec![image[from + k]])),
                        }
                    }
                }
                s.staged = Some(runs.into_iter().map(|(_, c)| c).collect());
            }
        }
        if s.staged.is_none() {
            s.note_unmodelled("cp.async.bulk.tensor of sub-byte elements");
        }
        self.sym = Some(s);
    }

    /// The global bytes TMA store `id` lands: the box read from shared memory where the
    /// swizzle put each chunk, its elements merged into runs as the concrete store merges
    /// them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn sym_attach_tma_store(
        &mut self,
        id: usize,
        d: &crate::tma::TmaDesc,
        elements: &[crate::tma::TmaElement],
        (abs, base, box_bytes): (u64, u64, usize),
        (src, block): (BufferId, usize),
        reduce: bool,
        t: usize,
    ) {
        let Some(mut s) = self.sym.take() else { return };
        let bits = d.data_type.bit_width() as usize;
        if !bits.is_multiple_of(8) || reduce {
            s.note_unmodelled(if reduce { "cp.reduce.async.bulk.tensor" } else { "TMA store of sub-byte elements" });
            self.sym = Some(s);
            return;
        }
        let nb = bits / 8;
        let mut image = vec![Cell::FREE; box_bytes];
        for c in 0..box_bytes / 16 {
            let at = (d.smem_address(abs, 16 * c as u64) - base) as usize;
            let cells = self.sym_shared_cells(&s, src, block, at..at + 16);
            image[16 * c..16 * c + 16].copy_from_slice(&cells);
        }
        let mut runs: Vec<(BufferId, usize, Vec<Cell>)> = Vec::new();
        for e in elements {
            let Some(gbit) = e.global_bit else { continue };
            let Ok((gb, gbyte)) = self.resolve(AddressSpace::Gmem, gbit / 8) else { continue };
            let at = (e.smem_bit / 8) as usize;
            let cells = &image[at.min(box_bytes)..(at + nb).min(box_bytes)];
            match runs.last_mut() {
                Some((b, st, run)) if *b == gb && *st + run.len() == gbyte => run.extend_from_slice(cells),
                _ => runs.push((gb, gbyte, cells.to_vec())),
            }
        }
        let what = "cp.async.bulk.tensor (a TMA store)";
        let cells = runs.into_iter().map(|(_, _, c)| c).collect();
        s.async_global.insert(id, (cells, self.loc, what, self.block_of(t), self.thread_coord(t)));
        self.sym = Some(s);
    }

    /// Write `i` of asynchronous operation `id` has landed in `range` of shared buffer `dst`
    /// of `block`.
    pub(super) fn sym_land(&mut self, id: usize, i: usize, dst: BufferId, block: usize, range: std::ops::Range<usize>) {
        let home = self.home[dst.0 as usize];
        let len = self.shared[home][block].data.len();
        let Some(s) = self.sym.as_deref_mut() else { return };
        let attached = s.async_cells.get(&id).and_then(|v| v.get(i)).filter(|c| c.len() == range.len()).cloned();
        let cells = attached.unwrap_or_else(|| {
            s.note_unmodelled("an asynchronous write the symbolic run does not model");
            vec![Cell::UNKNOWN; range.len()]
        });
        s.cells(MemKey::Shared(home, block), len);
        s.put(MemKey::Shared(home, block), range.start, &cells);
    }

    /// Global write `i` (`len` bytes at `byte` of `dst`) of asynchronous operation `id` has
    /// landed.
    pub(super) fn sym_land_global(&mut self, id: usize, i: usize, dst: BufferId, byte: usize, len: usize) {
        let steps = self.steps;
        let Some(mut s) = self.sym.take() else { return };
        let landing = s.async_global.get(&id).cloned();
        let landing = landing.as_ref();
        let attached = landing.and_then(|l| l.0.get(i)).filter(|c| c.len() == len).cloned();
        let (loc, what, block, thread) =
            landing.map_or((None, "an asynchronous copy", [0; 3], None), |l| (l.1, l.2, l.3, Some(l.4)));
        let cells = attached.unwrap_or_else(|| {
            s.note_unmodelled("an asynchronous write the symbolic run does not model");
            vec![Cell::UNKNOWN; len]
        });
        let total = self.globals[dst.0 as usize].as_ref().map_or(0, Vec::len);
        s.cells(MemKey::Global(dst.0), total);
        s.put(MemKey::Global(dst.0), byte, &cells);
        s.count_write(dst.0, byte, len, (steps, (1 << 40) | id as u64), loc, what, block, thread);
        self.sym_resolve(&mut s);
        self.sym = Some(s);
    }

    // ---- Warpgroup MMAs ----

    /// The terms of a `wgmma.mma_async`'s accumulators, from its operands' terms: `ab` holds
    /// the bytes each element of A (when in shared memory) and B was read from, in the
    /// order the concrete run read them.
    pub(super) fn sym_wgmma(&mut self, inst: &Inst, block: usize, wg: usize, scale: bool, ab: Option<SymOperands>) {
        let Some(mut s) = self.sym.take() else { return };
        let Op::Wgmma { kind, d, c, a: a_op, desc_b, scale_d } = &inst.op else { unreachable!("a wgmma") };
        let first = block * self.threads_per_block + 128 * wg;
        let threads: Vec<usize> = (first..first + 128).collect();
        self.sym_ctl(&mut s, inst, *desc_b, &threads, "the B descriptor");
        self.sym_ctl(&mut s, inst, *scale_d, &threads, "scale-d");
        if !kind.a_regs {
            self.sym_ctl(&mut s, inst, a_op[0], &threads, "the A descriptor");
        }
        let (a_ranges, b_ranges) = ab.unwrap_or_default();
        let kk = kind.k();
        let n = kind.n as usize;
        let operand = |m: &Self, s: &mut SymState, ty: DType, ranges: &[(BufferId, std::ops::Range<usize>)]| {
            ranges
                .iter()
                .map(|(b, r)| {
                    let cells = m.sym_shared_cells(s, *b, block, r.clone());
                    let bytes = &m.shared[m.home[b.0 as usize]][block].data[r.clone()];
                    let x = s.terms.assemble(&cells, bytes);
                    if x == FREE { (s.terms.konst(ty, le_bits(bytes)), false) } else { (x, true) }
                })
                .collect::<Vec<(TermId, bool)>>()
        };
        let a: Vec<(TermId, bool)> = if kind.a_regs {
            let mut a = vec![(FREE, false); 64 * kk];
            for q in 0..4 {
                for lane in 0..32 {
                    let t = first + 32 * q + lane;
                    for (i, &v) in a_op.iter().enumerate() {
                        let (row, col) = wgmma::a_coord(q, lane, i, kind.a.bits());
                        let dep = s.val(v, t) != FREE;
                        a[row * kk + col] = (self.sym_tv(&mut s, v, t), dep);
                    }
                }
            }
            a
        } else {
            operand(self, &mut s, kind.a, &a_ranges)
        };
        let b = operand(self, &mut s, kind.b, &b_ranges);
        if a.len() != 64 * kk || b.len() != n * kk {
            s.note_unmodelled("wgmma.mma_async");
            for &t in &threads {
                for &v in d {
                    let x = s.fresh(inst, kind.acc.bytes());
                    s.set_val(v, t, x);
                }
            }
            self.sym = Some(s);
            return;
        }
        let name = format!("wgmma.m64n{n}k{kk}.{}.{}.{}", kind.acc.cute_name(), kind.a.cute_name(), kind.b.cute_name());
        for q in 0..4 {
            for lane in 0..32 {
                let t = first + 32 * q + lane;
                for (i, (&dv, &cv)) in d.iter().zip(c).enumerate() {
                    let (row, col) = wgmma::d_coord(q, lane, i);
                    let (ct, cdep) = if scale {
                        (self.sym_tv(&mut s, cv, t), s.val(cv, t) != FREE)
                    } else {
                        (s.terms.konst(kind.acc, 0), false)
                    };
                    let (ar, bc) = (&a[row * kk..][..kk], &b[col * kk..][..kk]);
                    let dep = cdep || ar.iter().any(|x| x.1) || bc.iter().any(|x| x.1);
                    let x = if dep {
                        let prods = ar.iter().zip(bc).map(|(x, y)| (x.0, y.0)).collect();
                        s.terms.dot(&name, kind.acc.bytes(), ct, prods)
                    } else {
                        FREE
                    };
                    s.set_val(dv, t, x);
                }
            }
        }
        self.sym = Some(s);
    }

    // ---- The instruction hooks ----

    /// Check `inst`'s control operands and give its results and writes their terms.
    fn sym_after(&self, s: &mut SymState, inst: &'a Inst, active: &[usize]) {
        let ir = self.ir;
        let op = &inst.op;
        for (v, role) in control_operands(ir, op) {
            self.sym_ctl(s, inst, v, active, role);
        }
        let bytes = |v: ValueId| ir.dtype(v).bytes();
        match op {
            Op::Const { .. } | Op::Special { .. } | Op::PtrToInt { .. } | Op::CvtAddr { .. } => {
                for r in op.results() {
                    for &t in active {
                        s.set_val(r, t, FREE);
                    }
                }
            }
            Op::Unary { result, op: u, x } => {
                let ty = ir.dtype(*x);
                for &t in active {
                    let term = match s.val(*x, t) {
                        FREE => FREE,
                        xt if *u == UnaryOp::Neg && ty.is_float() => s.terms.neg(xt),
                        xt => s.terms.op(format!("{u:?}.{}", ty.cute_name()), bytes(*result), vec![xt]),
                    };
                    s.set_val(*result, t, term);
                }
            }
            // With SimOptions::fp_contract, an addition the toolchain fuses is a multiply-add.
            Op::Binary { result, .. } if self.fused.contains_key(result) => {
                let f = self.fused[result];
                for &t in active {
                    let term = if [f.x, f.y, f.z].iter().all(|&v| s.val(v, t) == FREE) {
                        FREE
                    } else {
                        let (mut x, y, mut z) =
                            (self.sym_tv(s, f.x, t), self.sym_tv(s, f.y, t), self.sym_tv(s, f.z, t));
                        if f.neg_xy {
                            x = s.terms.neg(x);
                        }
                        if f.neg_z {
                            z = s.terms.neg(z);
                        }
                        s.terms.fma(x, y, z)
                    };
                    s.set_val(*result, t, term);
                }
            }
            Op::Binary { result, op: b, lhs, rhs } => {
                let ty = ir.dtype(*lhs);
                for &t in active {
                    let term = if s.val(*lhs, t) == FREE && s.val(*rhs, t) == FREE {
                        FREE
                    } else {
                        let (x, y) = (self.sym_tv(s, *lhs, t), self.sym_tv(s, *rhs, t));
                        match b {
                            BinaryOp::Add if ty.is_float() => s.terms.add(x, y),
                            BinaryOp::Sub if ty.is_float() => {
                                let ny = s.terms.neg(y);
                                s.terms.add(x, ny)
                            }
                            BinaryOp::Mul if ty.is_float() => s.terms.mul(x, y),
                            _ => s.terms.op(format!("{b:?}.{}", ty.cute_name()), bytes(*result), vec![x, y]),
                        }
                    };
                    s.set_val(*result, t, term);
                }
            }
            Op::Fma { result, a, b, c } => {
                let ty = ir.dtype(*a);
                for &t in active {
                    let term = if [a, b, c].iter().all(|v| s.val(**v, t) == FREE) {
                        FREE
                    } else {
                        let (x, y, z) = (self.sym_tv(s, *a, t), self.sym_tv(s, *b, t), self.sym_tv(s, *c, t));
                        if ty.is_float() {
                            s.terms.fma(x, y, z)
                        } else {
                            s.terms.op(format!("fma.{}", ty.cute_name()), bytes(*result), vec![x, y, z])
                        }
                    };
                    s.set_val(*result, t, term);
                }
            }
            Op::Cmp { result, pred, lhs, rhs } => {
                let name = format!("cmp.{pred:?}.{}", ir.dtype(*lhs).cute_name());
                self.sym_pure(s, inst, active, &[*lhs, *rhs], &[*result], &name);
            }
            Op::Select { result, cond, on_true, on_false } => {
                // Picking a value a masked load left undefined is reported by the simulator
                // when it happens: which side is picked must then not depend on the inputs.
                if !self.undefined.is_empty() {
                    let undefined = |t: usize| {
                        self.undefined.contains_key(&(*on_true, t)) || self.undefined.contains_key(&(*on_false, t))
                    };
                    let lanes: Vec<usize> = active.iter().copied().filter(|&t| undefined(t)).collect();
                    self.sym_ctl(s, inst, *cond, &lanes, "the condition of a select with an undefined operand");
                }
                for &t in active {
                    let term = if s.val(*cond, t) != FREE {
                        let args =
                            vec![self.sym_tv(s, *cond, t), self.sym_tv(s, *on_true, t), self.sym_tv(s, *on_false, t)];
                        s.terms.op("select".into(), bytes(*result), args)
                    } else if self.get(*cond, t) != 0 {
                        s.val(*on_true, t)
                    } else {
                        s.val(*on_false, t)
                    };
                    s.set_val(*result, t, term);
                }
            }
            Op::Cast { result, x } => {
                let (from, to) = (ir.dtype(*x), ir.dtype(*result));
                for &t in active {
                    let term = match s.val(*x, t) {
                        FREE => FREE,
                        xt if from.is_float() && to.is_float() => s.terms.convert(from, to, xt),
                        xt => s.terms.op(format!("cast.{}.{}", from.cute_name(), to.cute_name()), to.bytes(), vec![xt]),
                    };
                    s.set_val(*result, t, term);
                }
            }
            Op::Bitcast { result, x } | Op::WarpUniform { result, value: x } | Op::Assume { result, x, .. } => {
                if let Op::WarpUniform { .. } = op {
                    self.sym_uniform(s, inst, active, *x);
                }
                for &t in active {
                    let term = s.val(*x, t);
                    s.set_val(*result, t, term);
                }
            }
            Op::Pack { result, parts } => {
                let sub_byte = !ir.dtype(parts[0]).bits().is_multiple_of(8);
                for &t in active {
                    let term = if parts.iter().all(|&p| s.val(p, t) == FREE) {
                        FREE
                    } else if sub_byte {
                        let args = parts.iter().map(|&p| self.sym_tv(s, p, t)).collect();
                        s.terms.op(format!("pack.{}", ir.dtype(*result).cute_name()), bytes(*result), args)
                    } else {
                        let pieces = parts
                            .iter()
                            .map(|&p| {
                                let n = bytes(p);
                                match s.val(p, t) {
                                    FREE => {
                                        let bits = self.get128(p, t);
                                        let bits = if n >= 16 { bits } else { bits & ((1u128 << (8 * n)) - 1) };
                                        crate::sim::symbolic::term::Part::Lit { bits, len: n as u8 }
                                    }
                                    x => crate::sim::symbolic::term::Part::Slice { term: x, off: 0, len: n as u8 },
                                }
                            })
                            .collect();
                        s.terms.bytes_of(pieces)
                    };
                    s.set_val(*result, t, term);
                }
            }
            Op::Unpack { results, x } => {
                let size = bytes(results[0]);
                let sub_byte = !ir.dtype(results[0]).bits().is_multiple_of(8);
                for &t in active {
                    let xt = s.val(*x, t);
                    for (i, &r) in results.iter().enumerate() {
                        let term = match xt {
                            FREE => FREE,
                            _ if sub_byte => {
                                s.terms.op(format!("unpack{i}.{}", ir.dtype(r).cute_name()), size, vec![xt])
                            }
                            _ => s.terms.slice(xt, i * size, size),
                        };
                        s.set_val(r, t, term);
                    }
                }
            }
            Op::FloatInst { result, func, args, mode, ftz, nan, xorsign_abs } => {
                let name = format!(
                    "{func:?}.{mode:?}{}{}{}.{}",
                    if *ftz { ".ftz" } else { "" },
                    if *nan { ".nan" } else { "" },
                    if *xorsign_abs { ".xorsign.abs" } else { "" },
                    ir.dtype(args[0]).cute_name()
                );
                self.sym_pure(s, inst, active, args, &[*result], &name);
            }
            Op::IntInst { result, func, args } => {
                let name = format!("{func:?}.{}", ir.dtype(args[0]).cute_name());
                self.sym_pure(s, inst, active, args, &[*result], &name);
            }
            Op::HalfInst { result, func, ty, args, mods, predicate } => {
                let name = format!("{func:?}.{ty:?}.{mods:?}");
                let mut all = args.clone();
                all.extend(predicate);
                self.sym_pure(s, inst, active, &all, &[*result], &name);
            }
            Op::Cvt { result, func, args } => {
                self.sym_pure(s, inst, active, args, &[*result], &format!("{func:?}"));
            }
            Op::InlinePtx { template, outputs, constraints, predicated, .. } => {
                let name = format!("ptx[{template}|{constraints}|{predicated}]");
                self.sym_pure(s, inst, active, &op.operands(), outputs, &name);
            }
            Op::MlirOp { text, results, .. } => {
                self.sym_pure(s, inst, active, &op.operands(), results, &format!("mlir[{text}]"));
            }
            Op::CarryInst { result, args, .. } => {
                for &t in active {
                    let dep = args.iter().any(|&a| s.val(a, t) != FREE) || s.carry_dep.contains(&t);
                    let term = if dep {
                        s.carry_dep.insert(t);
                        s.note_unmodelled(op.name());
                        s.fresh(inst, bytes(*result))
                    } else {
                        FREE
                    };
                    s.set_val(*result, t, term);
                }
            }
            Op::Load { results, pred, pass_thru, .. } => self.sym_load(s, inst, active, results, *pred, pass_thru),
            Op::Store { values, .. } => self.sym_store(s, values),
            Op::Atomic { result, kind, ty, value, compare, .. } => {
                self.sym_atomic(s, inst, Some(*result), &format!("atom.{kind:?}.{ty:?}"), *value, *compare)
            }
            Op::Red { kind, ty, value, .. } => {
                self.sym_atomic(s, inst, None, &format!("atom.{kind:?}.{ty:?}"), *value, None)
            }
            Op::LdMatrix { results, num, trans, form, .. } => {
                self.sym_ldmatrix(s, inst, active, results, *num as usize, *trans, *form)
            }
            Op::StMatrix { values, num, trans, form, .. } => {
                self.sym_stmatrix(s, active, values, *num as usize, *trans, *form)
            }
            Op::Mma { kind, d, a, b, c, e: None } => self.sym_mma(s, active, *kind, d, a, b, c),
            Op::Shuffle { result, kind, value, offset, clamp, .. } => {
                for (base, lanes) in self.warps_of(active) {
                    for &lane in &lanes {
                        let t = base + lane;
                        let src = shuffle_source(*kind, lane, self.get(*offset, t) as u32, self.get(*clamp, t) as u32);
                        let term = s.val(*value, src.map_or(t, |l| base + l));
                        s.set_val(*result, t, term);
                    }
                }
            }
            // Their copies' bytes are captured where they are issued.
            Op::CpAsync { .. }
            | Op::CpAsyncBulk { .. }
            | Op::TmaLoad { .. }
            | Op::TmaStore { .. }
            | Op::StAsync { .. } => {}
            // Their results are moved where the operand fence runs.
            Op::WgmmaFence { .. } | Op::WgmmaWait { .. } | Op::WgmmaCommitGroup => {}
            // Tensor memory: loads and stores move terms (not the reducing and compressing
            // loads); tcgen05.mma's terms were made before it ran; a commit has no results.
            Op::Tcgen05Ld { results, taddr, shape, num, pack, red: None, sp: None } => {
                self.sym_tmem_ld(s, active, results, *taddr, *shape, *num, *pack)
            }
            Op::Tcgen05St { values, taddr, shape, num, unpack } => {
                self.sym_tmem_st(s, active, values, *taddr, *shape, *num, *unpack)
            }
            Op::Tcgen05Cp { shape, two_cta, taddr, desc, .. } => {
                self.sym_tmem_cp(s, active, *shape, *two_cta, *taddr, *desc)
            }
            Op::Tcgen05Mma { .. } | Op::Tcgen05Commit { .. } => {}
            // retrieve_tmem_ptr (the other `tcgen05` instructions run in the scheduler):
            // no results.
            Op::Tcgen05 { .. } => self.sym_generic(s, inst, active, false),
            // Instructions on multicast memory, external calls and cluster launch control,
            // and the reducing and compressing TMEM loads: what they compute is not
            // followed.
            Op::Tcgen05Ld { .. }
            | Op::Tcgen05Shift { .. }
            | Op::Multimem { .. }
            | Op::Call { .. }
            | Op::ClcTryCancel { .. }
            | Op::ClcQueryCancel { .. }
            | Op::TensormapReplace { .. }
            | Op::TensormapCpFenceproxy { .. } => self.sym_generic(s, inst, active, true),
            _ => self.sym_generic(s, inst, active, false),
        }
    }

    /// A per-thread pure instruction the terms do not model: its results are `name` of its
    /// operands' terms, input-free where they all are.
    fn sym_pure(
        &self,
        s: &mut SymState,
        _inst: &Inst,
        active: &[usize],
        args: &[ValueId],
        results: &[ValueId],
        name: &str,
    ) {
        for &t in active {
            let dep = args.iter().any(|&a| s.val(a, t) != FREE);
            let terms: Vec<TermId> =
                if dep { args.iter().map(|&a| self.sym_tv(s, a, t)).collect() } else { Vec::new() };
            for (i, &r) in results.iter().enumerate() {
                let x = if dep {
                    let name = if results.len() > 1 { format!("{name}#{i}") } else { name.to_string() };
                    s.terms.op(name, self.ir.dtype(r).bytes(), terms.clone())
                } else {
                    FREE
                };
                s.set_val(r, t, x);
            }
        }
    }

    /// Any other instruction: input-free results and writes if every operand (in every
    /// active lane) and every byte it read is input-free, else unmodelled values. With
    /// `opaque`, the instruction reads state the shadow store does not follow (tensor
    /// memory, multicast replicas, an external function), so its results are unmodelled
    /// whatever its operands.
    fn sym_generic(&self, s: &mut SymState, inst: &Inst, active: &[usize], opaque: bool) {
        let op = &inst.op;
        let dep = opaque
            || op.operands().iter().any(|&v| active.iter().any(|&t| s.val(v, t) != FREE))
            || s.log
                .iter()
                .filter(|a| !a.write)
                .any(|a| s.snaps[a.snap..a.snap + a.size].iter().any(|c| c.term != FREE));
        let results = op.results();
        if dep {
            s.note_unmodelled(op.name());
        }
        for r in results {
            for &t in active {
                let x = if dep { s.fresh(inst, self.ir.dtype(r).bytes()) } else { FREE };
                s.set_val(r, t, x);
            }
        }
        let fill = if dep { Cell::UNKNOWN } else { Cell::FREE };
        let writes: Vec<Access> = s.log.iter().filter(|a| a.write).copied().collect();
        for a in writes {
            s.put(a.key, a.at, &vec![fill; a.size]);
        }
    }

    /// `make_warp_uniform`: the value must be the same term in every lane of each warp.
    fn sym_uniform(&self, s: &mut SymState, inst: &Inst, active: &[usize], v: ValueId) {
        for (base, lanes) in self.warps_of(active) {
            let terms: Vec<TermId> = lanes.iter().map(|&l| s.val(v, base + l)).collect();
            if terms.iter().any(|&x| x != FREE) && terms.iter().any(|&x| x != terms[0]) {
                let ts: Vec<usize> = lanes.iter().map(|&l| base + l).collect();
                self.sym_ctl(s, inst, v, &ts, "a value promised to be warp-uniform (make_warp_uniform)");
            }
        }
    }

    /// The cells read by log entry `i`.
    fn snap(s: &SymState, i: usize) -> (&[Cell], u64) {
        let a = &s.log[i];
        (&s.snaps[a.snap..a.snap + a.size], a.bits)
    }

    fn sym_load(
        &self,
        s: &mut SymState,
        inst: &Inst,
        active: &[usize],
        results: &[ValueId],
        pred: Option<ValueId>,
        pass_thru: &[ValueId],
    ) {
        let size = self.ir.dtype(results[0]).bytes();
        let per = if size == 16 { 2 } else { 1 };
        let reads = by_thread(&s.log, false);
        for &t in active {
            if pred.is_some_and(|p| self.get(p, t) == 0) {
                for (k, &r) in results.iter().enumerate() {
                    let x = pass_thru.get(k).map_or(FREE, |&v| s.val(v, t));
                    s.set_val(r, t, x);
                }
                continue;
            }
            let mine = reads.get(&t).map(Vec::as_slice).unwrap_or(&[]);
            for (k, &r) in results.iter().enumerate() {
                let x = if mine.len() == per * results.len() {
                    let mut cells = Vec::with_capacity(size);
                    for j in 0..per {
                        cells.extend_from_slice(Self::snap(s, mine[k * per + j]).0);
                    }
                    let concrete = self.get128(r, t).to_le_bytes();
                    s.terms.assemble(&cells, &concrete[..cells.len().min(16)])
                } else {
                    s.note_unmodelled("ld");
                    s.fresh(inst, size)
                };
                s.set_val(r, t, x);
            }
        }
    }

    fn sym_store(&self, s: &mut SymState, values: &[ValueId]) {
        let size = self.ir.dtype(values[0]).bytes();
        let per = if size == 16 { 2 } else { 1 };
        for (t, idx) in by_thread(&s.log, true) {
            if idx.len() != per * values.len() {
                for &i in &idx {
                    let a = s.log[i];
                    s.put(a.key, a.at, &vec![Cell::UNKNOWN; a.size]);
                }
                continue;
            }
            for (k, &v) in values.iter().enumerate() {
                let x = s.val(v, t);
                let x = if x != FREE && s.terms.size(x) != size { UNKNOWN } else { x };
                let mut from = 0;
                for j in 0..per {
                    let a = s.log[idx[k * per + j]];
                    let cells = s.value_cells(x, from, a.size);
                    from += a.size;
                    s.put(a.key, a.at, &cells);
                }
            }
        }
    }

    /// Atomics and reductions, one read-modify-write after another as the concrete run
    /// made them: each new value is `name` of the old value and the operands.
    fn sym_atomic(
        &self,
        s: &mut SymState,
        inst: &Inst,
        result: Option<ValueId>,
        name: &str,
        value: ValueId,
        compare: Option<ValueId>,
    ) {
        // The bytes this instruction has written so far, which later reads see.
        let mut overlay: HashMap<(MemKey, usize), Cell> = HashMap::new();
        let mut last_read: HashMap<usize, (Vec<Cell>, u64)> = HashMap::new();
        let mut olds: HashMap<usize, Vec<TermId>> = HashMap::new();
        for li in 0..s.log.len() {
            let a = s.log[li];
            if !a.write {
                let (snap, bits) = Self::snap(s, li);
                let cells: Vec<Cell> = snap
                    .iter()
                    .enumerate()
                    .map(|(i, c)| overlay.get(&(a.key, a.at + i)).copied().unwrap_or(*c))
                    .collect();
                last_read.insert(a.t, (cells, bits));
                continue;
            }
            let Some((cells, bits)) = last_read.remove(&a.t) else {
                for i in 0..a.size {
                    overlay.insert((a.key, a.at + i), Cell::UNKNOWN);
                }
                continue;
            };
            let concrete = bits.to_le_bytes();
            let old = s.terms.assemble(&cells, &concrete[..cells.len().min(8)]);
            let n = olds.entry(a.t).or_default();
            let j = n.len();
            n.push(old);
            let operands_free = s.val(value, a.t) == FREE && compare.is_none_or(|c| s.val(c, a.t) == FREE);
            let new = if old == FREE && operands_free {
                FREE
            } else {
                let ty = match a.size {
                    1 => DType::U8,
                    2 => DType::U16,
                    4 => DType::U32,
                    _ => DType::U64,
                };
                let ot = if old == FREE { s.terms.konst(ty, bits as u128) } else { old };
                let mut args = vec![ot, self.sym_tv(s, value, a.t)];
                if let Some(c) = compare {
                    args.push(self.sym_tv(s, c, a.t));
                }
                s.terms.op(format!("{name}#{j}"), a.size, args)
            };
            let cells = s.value_cells(new, 0, a.size);
            for (i, c) in cells.iter().enumerate() {
                overlay.insert((a.key, a.at + i), *c);
            }
            s.put(a.key, a.at, &cells);
        }
        if let Some(r) = result {
            for (t, old) in olds {
                let x = match old[..] {
                    [one] => one,
                    _ if old.iter().all(|&o| o == FREE) => FREE,
                    _ => s.fresh(inst, self.ir.dtype(r).bytes()),
                };
                s.set_val(r, t, x);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sym_ldmatrix(
        &self,
        s: &mut SymState,
        inst: &Inst,
        active: &[usize],
        results: &[ValueId],
        num: usize,
        trans: bool,
        form: LdMatrixForm,
    ) {
        let reads = by_thread(&s.log, false);
        for (base, lanes) in self.warps_of(active) {
            if lanes.len() != 32 {
                continue;
            }
            if form == LdMatrixForm::M8n8B16 {
                // Each supplying lane's row: eight 2-byte elements.
                let mut rows = vec![[FREE; 8]; 8 * num];
                for (l, row) in rows.iter_mut().enumerate() {
                    let mine = reads.get(&(base + l)).map(Vec::as_slice).unwrap_or(&[]);
                    for (k, slot) in row.iter_mut().enumerate() {
                        *slot = match mine.get(k) {
                            Some(&i) => {
                                let (cells, bits) = {
                                    let (c, b) = Self::snap(s, i);
                                    (c.to_vec(), b)
                                };
                                s.terms.assemble(&cells, &bits.to_le_bytes()[..2])
                            }
                            None => UNKNOWN,
                        };
                    }
                }
                for lane in 0..32 {
                    for r in 0..num {
                        for j in 0..2 {
                            let x = if trans {
                                rows[r * 8 + 2 * (lane % 4) + j][lane / 4]
                            } else {
                                rows[r * 8 + lane / 4][2 * (lane % 4) + j]
                            };
                            s.set_val(results[2 * r + j], base + lane, x);
                        }
                    }
                }
                continue;
            }
            if form.unpack().is_some() {
                s.note_unmodelled("ldmatrix with unpacking");
                for lane in 0..32 {
                    for &r in results {
                        let x = s.fresh(inst, 4);
                        s.set_val(r, base + lane, x);
                    }
                }
                continue;
            }
            let rows_per = form.rows() as usize;
            let mut rows: Vec<(Vec<Cell>, [u8; 16])> = Vec::with_capacity(rows_per * num);
            for l in 0..rows_per * num {
                let mine = reads.get(&(base + l)).map(Vec::as_slice).unwrap_or(&[]);
                let mut cells = Vec::with_capacity(16);
                let mut bytes = [0u8; 16];
                for (h, &i) in mine.iter().take(2).enumerate() {
                    let (c, bits) = Self::snap(s, i);
                    cells.extend_from_slice(c);
                    bytes[8 * h..8 * h + 8].copy_from_slice(&bits.to_le_bytes());
                }
                cells.resize(16, Cell::UNKNOWN);
                rows.push((cells, bytes));
            }
            for lane in 0..32 {
                for (r, &result) in results.iter().enumerate() {
                    let mut cells = Vec::with_capacity(4);
                    let mut bytes = [0u8; 4];
                    for (j, byte) in bytes.iter_mut().enumerate() {
                        let (row, col) = match form {
                            LdMatrixForm::M16n16B8 { .. } => {
                                (16 * (r / 2) + 4 * (lane % 4) + j, lane / 4 + 8 * (r % 2))
                            }
                            _ => (8 * r + lane / 4, 4 * (lane % 4) + j),
                        };
                        cells.push(rows[row].0[col]);
                        *byte = rows[row].1[col];
                    }
                    let x = s.terms.assemble(&cells, &bytes);
                    s.set_val(result, base + lane, x);
                }
            }
        }
    }

    fn sym_stmatrix(
        &self,
        s: &mut SymState,
        active: &[usize],
        values: &[ValueId],
        num: usize,
        trans: bool,
        form: StMatrixForm,
    ) {
        let writes = by_thread(&s.log, true);
        for (base, lanes) in self.warps_of(active) {
            if lanes.len() != 32 {
                continue;
            }
            let mut rows = vec![[Cell::FREE; 16]; 8 * num];
            for lane in 0..32 {
                for (m, &v) in values.iter().enumerate() {
                    let x = s.val(v, base + lane);
                    let cell = |q: usize| match x {
                        FREE => Cell::FREE,
                        UNKNOWN => Cell::UNKNOWN,
                        _ => Cell { term: x, off: q as u8 },
                    };
                    match form {
                        StMatrixForm::M8n8B16 => {
                            for j in 0..2 {
                                let (r, c) = (lane / 4, 2 * (lane % 4) + j);
                                let (mr, mc) = if trans { (c, r) } else { (r, c) };
                                rows[8 * m + mr][2 * mc] = cell(2 * j);
                                rows[8 * m + mr][2 * mc + 1] = cell(2 * j + 1);
                            }
                        }
                        StMatrixForm::M16n8B8 => {
                            for q in 0..4 {
                                let (r, c) = (lane / 4 + 8 * (q / 2), 2 * (lane % 4) + q % 2);
                                rows[8 * m + c][r] = cell(q);
                            }
                        }
                    }
                }
            }
            for (l, row) in rows.iter().enumerate() {
                let Some(mine) = writes.get(&(base + l)) else { continue };
                let mut from = 0;
                for &i in mine.iter().take(2) {
                    let a = s.log[i];
                    let end = (from + a.size).min(16);
                    s.put(a.key, a.at, &row[from..end]);
                    from = end;
                }
            }
        }
    }

    /// `mma.sync` (dense): each element of D is `c` plus the K products of its row of A and
    /// column of B, read through the PTX ISA's fragment layouts as the concrete run reads
    /// them.
    #[allow(clippy::too_many_arguments)]
    fn sym_mma(
        &self,
        s: &mut SymState,
        active: &[usize],
        kind: PreHopperMmaKind,
        d: &[ValueId],
        a: &[ValueId],
        b: &[ValueId],
        c: &[ValueId],
    ) {
        let (m, n, k) = kind.shape_mnk();
        let (ta, tb, tc) = kind.dtypes();
        let tf32 = kind.is_tf32();
        let name = kind.ptx();
        for (base, lanes) in self.warps_of(active) {
            if lanes.len() != 32 {
                continue;
            }
            let mut am = vec![(FREE, false); m * k];
            let mut bm = vec![(FREE, false); k * n];
            let mut cm = vec![(FREE, false); m * n];
            for lane in 0..32 {
                let t = base + lane;
                for (i, &v) in a.iter().enumerate() {
                    let (r, col) = mma_a_coord(kind, lane, i);
                    let mut x = self.sym_tv(s, v, t);
                    if tf32 {
                        x = s.terms.convert(ta, DType::TF32, x);
                    }
                    am[r * k + col] = (x, s.val(v, t) != FREE);
                }
                for (i, &v) in b.iter().enumerate() {
                    let (kk, col) = mma_b_coord(kind, lane, i);
                    let mut x = self.sym_tv(s, v, t);
                    if tf32 {
                        x = s.terms.convert(tb, DType::TF32, x);
                    }
                    bm[kk * n + col] = (x, s.val(v, t) != FREE);
                }
                for (i, &v) in c.iter().enumerate() {
                    let (r, col) = mma_c_coord(kind, lane, i);
                    cm[r * n + col] = (self.sym_tv(s, v, t), s.val(v, t) != FREE);
                }
            }
            for lane in 0..32 {
                for (i, &v) in d.iter().enumerate() {
                    let (r, col) = mma_c_coord(kind, lane, i);
                    let dep = cm[r * n + col].1 || (0..k).any(|kk| am[r * k + kk].1 || bm[kk * n + col].1);
                    let x = if dep {
                        let prods = (0..k).map(|kk| (am[r * k + kk].0, bm[kk * n + col].0)).collect();
                        s.terms.dot(&name, tc.bytes(), cm[r * n + col].0, prods)
                    } else {
                        FREE
                    };
                    s.set_val(v, base + lane, x);
                }
            }
        }
    }
}

// ---- Tensor memory (tcgen05) ----

impl SymState {
    /// The shadow bytes of TMEM cell (`lane`, `col`) of `block`.
    fn tmem_cell(&self, block: usize, lane: usize, col: usize) -> [Cell; 4] {
        let at = 4 * (lane * TMEM_SHADOW_COLUMNS + col);
        match self.tmem.get(&block).and_then(|v| v.get(at..at + 4)) {
            Some(c) => [c[0], c[1], c[2], c[3]],
            None => [Cell::FREE; 4],
        }
    }

    fn set_tmem_cell(&mut self, block: usize, lane: usize, col: usize, cells: [Cell; 4]) {
        let at = 4 * (lane * TMEM_SHADOW_COLUMNS + col);
        let v = self.tmem.entry(block).or_default();
        if v.is_empty() {
            if cells == [Cell::FREE; 4] {
                return;
            }
            v.resize(4 * super::tmem::TMEM_LANES * TMEM_SHADOW_COLUMNS, Cell::FREE);
        }
        if let Some(c) = v.get_mut(at..at + 4) {
            c.copy_from_slice(&cells);
        }
    }

    /// Note an instruction outside what the run models (once per source location).
    fn refuse(&mut self, loc: Loc, why: String) {
        if !self.unsupported.iter().any(|(l, _)| *l == loc) {
            self.unsupported.push((loc, why));
        }
    }
}

/// Why the symbolic run does not model a `tcgen05.mma` of `kind`, if it does not.
fn umma_unsupported(kind: &UmmaKind) -> Option<String> {
    use crate::ir::CollectorOp;
    let name = kind.ptx();
    let why = if kind.scale.is_some() {
        "a block-scaled MMA multiplies each product by two scale factors decoded from tensor memory, and the run \
         keeps no term for the scale factors' decoding"
    } else if kind.sparse {
        "a sparse MMA picks A's K positions by metadata in tensor memory, which the run does not follow"
    } else if kind.prims.ws {
        "the weight-stationary (.ws) forms are not modelled"
    } else if kind.prims.ashift || kind.prims.scale_input_d.is_some() {
        ".ashift and scale-input-d are not modelled"
    } else if kind.prims.collector_a != CollectorOp::DISCARD
        || kind.prims.collector_b.is_some()
        || kind.sm107.is_some_and(|r| r.collector_a != CollectorOp::DISCARD || r.collector_b != CollectorOp::DISCARD)
    {
        "collector-buffer reuse is not modelled"
    } else if !kind.a.bits().is_multiple_of(8)
        || !kind.b.bits().is_multiple_of(8)
        || kind.kind.smem_bits(kind.a) != kind.a.bits()
        || kind.kind.smem_bits(kind.b) != kind.b.bits()
    {
        "FP6 and FP4 operands (sub-byte elements) are not modelled"
    } else {
        return None;
    };
    Some(format!("{name}: {why}"))
}

impl<'a> Machine<'a> {
    /// The term of an MMA operand element of type `ty` held in `cells`, whose concrete
    /// bytes are `bytes`, and whether it depends on the inputs. A TF32 MMA's operand is
    /// the Float32 value truncated to TFloat32 (as the concrete run truncates it).
    fn sym_operand(s: &mut SymState, kind: &UmmaKind, ty: DType, cells: &[Cell], bytes: &[u8]) -> (TermId, bool) {
        let x = s.terms.assemble(cells, bytes);
        let (x, dep) = if x == FREE { (s.terms.konst(ty, le_bits(bytes)), false) } else { (x, true) };
        if kind.kind == crate::ir::UmmaDataKind::Tf32 {
            let from = if ty == DType::TF32 { DType::F32 } else { ty };
            return (s.terms.convert(from, DType::TF32, x), dep);
        }
        (x, dep)
    }

    /// The terms of the accumulators a `tcgen05.mma` writes, made before it runs and
    /// written to the tensor-memory shadow: each element of D is one MMA node holding D's
    /// term (when accumulating; else 0) and the K products of its row of A and column of
    /// B, in order of K, read through the same descriptors, data-path layouts and CTA pair
    /// as the concrete run (`umma.rs`). Kinds outside the model are refused.
    pub(super) fn sym_umma(&self, s: &mut SymState, inst: &Inst, active: &[usize]) {
        let Op::Tcgen05Mma { kind, taddr, desc_a, desc_b, enable_input_d, idesc, disable_lane, .. } = &inst.op else {
            return;
        };
        let kind = *kind;
        if let Some(why) = umma_unsupported(&kind) {
            s.refuse(inst.loc, why);
            return;
        }
        use crate::nvgpu::MN_Major_Or_K_Major;
        use crate::nvgpu::tcgen05::{UmmaDescEncoding, UmmaOperandMap};
        let issuers: Vec<usize> = if kind.prims.thread_issue {
            active.to_vec()
        } else {
            self.warps_of(active).into_iter().map(|(base, _)| base).collect()
        };
        let (m, n, kk) = (kind.m as usize, kind.n as usize, kind.k());
        let name = format!(
            "tcgen05.mma.kind::{}.m{m}n{n}k{kk}.{}.{}.{}",
            kind.kind.ptx(),
            kind.acc.cute_name(),
            kind.a.cute_name(),
            kind.b.cute_name()
        );
        let enc = if kind.sm107.is_some() { UmmaDescEncoding::Sm107 } else { UmmaDescEncoding::Sm100 };
        let major = |t: bool| if t { MN_Major_Or_K_Major::MN_Major } else { MN_Major_Or_K_Major::K_Major };
        let acc_bytes = kind.acc.bytes();
        // Cells this hook wrote (by an earlier issuer of the same step), whose concrete
        // bits are not yet the new ones.
        let mut written: HashSet<(usize, usize, usize)> = HashSet::new();
        for base in issuers {
            let block = self.clock_index(base) / self.warps_per_block;
            let pair: Vec<usize> = if kind.two_cta { vec![block, block + 1] } else { vec![block] };
            let v = pair.len();
            let addr = self.get(*taddr, base) as u32;
            let (lane0, col0) = ((addr >> 16) as usize, (addr & 0xffff) as usize);
            // A shared-memory operand of `mn` rows per CTA: its elements' terms, row-major.
            let smem_operand = |s: &mut SymState, desc: u64, ty: DType, trans: bool, mn: usize| {
                let mut out: Vec<(TermId, bool)> = Vec::with_capacity(mn * v * kk);
                let nb = ty.bytes();
                for &blk in &pair {
                    let Ok(map) = UmmaOperandMap::new(desc, enc, major(trans), 8 * nb, mn, kk) else { return None };
                    for row in 0..mn {
                        for c in 0..kk {
                            let at = map.bit_address(row, c) / 8;
                            let (b, byte) = self.resolve(AddressSpace::Smem, at).ok()?;
                            let data = &self.shared[self.home[b.0 as usize]][blk].data;
                            let bytes = data.get(byte..byte + nb)?.to_vec();
                            let cells = self.sym_shared_cells(s, b, blk, byte..byte + nb);
                            out.push(Self::sym_operand(s, &kind, ty, &cells, &bytes));
                        }
                    }
                }
                Some(out)
            };
            let a = if kind.a_tmem {
                let a_addr = self.get(*desc_a, base) as u32;
                let (al, ac) = ((a_addr >> 16) as usize, (a_addr & 0xffff) as usize);
                let nb = kind.a.bytes();
                let per = 4 / nb;
                let tmem = self.tmem.blocks.get(&block);
                let mut out = Vec::with_capacity(m * kk);
                for row in 0..m {
                    let lane = super::umma::d_lane(kind.m, row) + al;
                    for c in 0..kk {
                        let col = ac + c / per;
                        let off = nb * (c % per);
                        let word = tmem.map_or(0, |t| t.bits(lane, col)).to_le_bytes();
                        let cells = s.tmem_cell(block, lane, col);
                        out.push(Self::sym_operand(s, &kind, kind.a, &cells[off..off + nb], &word[off..off + nb]));
                    }
                }
                Some(out)
            } else {
                smem_operand(s, self.get(*desc_a, base), kind.a, kind.trans_a, m / v)
            };
            let b = smem_operand(s, self.get(*desc_b, base), kind.b, kind.trans_b, n / v);
            let (Some(mut a), Some(mut b)) = (a, b) else {
                // The concrete run reports what made the operands unreadable.
                continue;
            };
            let desc_bits = idesc.map(|x| self.get(x, base) as u32).unwrap_or_else(|| kind.idesc());
            for (bit, ops) in [(UmmaKind::NEGATE_A_BIT, &mut a), (UmmaKind::NEGATE_B_BIT, &mut b)] {
                if desc_bits >> bit & 1 == 1 {
                    for x in ops.iter_mut() {
                        x.0 = s.terms.neg(x.0);
                    }
                }
            }
            let words: Vec<u32> = disable_lane.iter().map(|&x| self.get(x, base) as u32).collect();
            let masked = |cta: usize, lane: usize| {
                let lane = 128 * cta + lane;
                words.get(lane / 32).is_some_and(|w| w >> (lane % 32) & 1 == 1)
            };
            let accumulate = self.get(*enable_input_d, base) != 0;
            let mut out: Vec<(usize, usize, usize, [Cell; 4])> = Vec::with_capacity(m * n);
            for row in 0..m {
                for j in 0..n {
                    let (cta, lane, dc) = super::umma::d_place(kind, row, j);
                    let lane = lane + lane0;
                    if masked(cta, lane) {
                        continue;
                    }
                    let (blk, col) = (pair[cta], col0 + dc);
                    let (c, cdep) = if accumulate {
                        let cells = s.tmem_cell(blk, lane, col);
                        let word = self.tmem.blocks.get(&blk).map_or(0, |t| t.bits(lane, col)).to_le_bytes();
                        let x = s.terms.assemble(&cells[..acc_bytes], &word[..acc_bytes]);
                        if x != FREE {
                            (x, true)
                        } else if written.contains(&(blk, lane, col)) {
                            // Input-free, but its concrete bits are not this run's yet.
                            s.note_unmodelled("tcgen05.mma");
                            (s.terms.fresh(inst.op.name(), Some(inst.loc), acc_bytes), true)
                        } else {
                            (s.terms.konst(kind.acc, le_bits(&word[..acc_bytes])), false)
                        }
                    } else {
                        (s.terms.konst(kind.acc, 0), false)
                    };
                    let (ar, bc) = (&a[row * kk..][..kk], &b[j * kk..][..kk]);
                    let dep = cdep || ar.iter().any(|x| x.1) || bc.iter().any(|x| x.1);
                    let mut cells = [Cell::FREE; 4];
                    if dep {
                        let prods = ar.iter().zip(bc).map(|(x, y)| (x.0, y.0)).collect();
                        let x = s.terms.dot(&name, acc_bytes, c, prods);
                        for (i, cell) in cells.iter_mut().take(acc_bytes).enumerate() {
                            *cell = Cell { term: x, off: i as u8 };
                        }
                    }
                    out.push((blk, lane, col, cells));
                }
            }
            for (blk, lane, col, cells) in out {
                s.set_tmem_cell(blk, lane, col, cells);
                written.insert((blk, lane, col));
            }
        }
    }

    /// The TMEM cells (absolute lane, column) of register `reg` of each lane of a warp's
    /// `tcgen05.ld` or `st` at `addr`, as the concrete run computes them.
    fn tmem_ldst_cells(
        addr: u32,
        shape: TmemShape,
        num: u32,
        packed: bool,
        lane: u32,
        reg: u32,
    ) -> Vec<(usize, usize)> {
        let (lane0, col0) = ((addr >> 16) as usize, (addr & 0xffff) as usize);
        shape.cells(lane, reg, num, packed).into_iter().map(|(l, c)| (lane0 + l as usize, col0 + c as usize)).collect()
    }

    /// `tcgen05.ld` (without reduction or compression): each result element takes the
    /// term of the bytes of the TMEM cells it was loaded from (the low halves of two cells
    /// per register with `.pack::16b`).
    #[allow(clippy::too_many_arguments)]
    fn sym_tmem_ld(
        &self,
        s: &mut SymState,
        active: &[usize],
        results: &[ValueId],
        taddr: ValueId,
        shape: TmemShape,
        num: u32,
        packed: bool,
    ) {
        let nregs = shape.registers(num) as usize;
        let epr = results.len() / nregs.max(1);
        let eb = 4 / epr.max(1);
        let sub_byte = epr > 4 || epr * nregs != results.len();
        for (base, _) in self.warps_of(active) {
            let block = self.clock_index(base) / self.warps_per_block;
            let addr = self.get(taddr, base) as u32;
            let tmem = self.tmem.blocks.get(&block);
            for i in 0..32 {
                let t = base + i;
                for r in 0..nregs {
                    let mut cells: Vec<Cell> = Vec::with_capacity(4);
                    let mut bytes: Vec<u8> = Vec::with_capacity(4);
                    for (l, c) in Self::tmem_ldst_cells(addr, shape, num, packed, i as u32, r as u32) {
                        let word = tmem.map_or(0, |x| x.bits(l, c)).to_le_bytes();
                        let shadow = s.tmem_cell(block, l, c);
                        let take = if packed { 2 } else { 4 };
                        cells.extend_from_slice(&shadow[..take]);
                        bytes.extend_from_slice(&word[..take]);
                    }
                    for j in 0..epr {
                        let Some(&res) = results.get(r * epr + j) else { continue };
                        let x = if sub_byte {
                            if cells.iter().any(|c| c.term != FREE) {
                                s.note_unmodelled("tcgen05.ld of sub-byte elements");
                                s.terms.fresh("tcgen05.ld", None, self.ir.dtype(res).bytes())
                            } else {
                                FREE
                            }
                        } else {
                            s.terms.assemble(&cells[eb * j..eb * (j + 1)], &bytes[eb * j..eb * (j + 1)])
                        };
                        s.set_val(res, t, x);
                    }
                }
            }
        }
    }

    /// `tcgen05.st`: the TMEM cells take the bytes of the registers' terms (with
    /// `.unpack::16b` each half in the low half of a cell, the high half input-free zeros).
    #[allow(clippy::too_many_arguments)]
    fn sym_tmem_st(
        &self,
        s: &mut SymState,
        active: &[usize],
        values: &[ValueId],
        taddr: ValueId,
        shape: TmemShape,
        num: u32,
        packed: bool,
    ) {
        let nregs = shape.registers(num) as usize;
        let epr = values.len() / nregs.max(1);
        let eb = 4 / epr.max(1);
        let sub_byte = epr > 4 || epr * nregs != values.len();
        for (base, _) in self.warps_of(active) {
            let block = self.clock_index(base) / self.warps_per_block;
            let addr = self.get(taddr, base) as u32;
            for i in 0..32 {
                let t = base + i;
                for r in 0..nregs {
                    let mut reg: Vec<Cell> = Vec::with_capacity(4);
                    for j in 0..epr {
                        let x = values.get(r * epr + j).map_or(FREE, |&v| s.val(v, t));
                        let x = if x != FREE && (sub_byte || s.terms.size(x) != eb) { UNKNOWN } else { x };
                        reg.extend(s.value_cells(x, 0, eb.max(1)));
                    }
                    reg.resize(4, if sub_byte { Cell::UNKNOWN } else { Cell::FREE });
                    for (h, (l, c)) in
                        Self::tmem_ldst_cells(addr, shape, num, packed, i as u32, r as u32).into_iter().enumerate()
                    {
                        let cells = if packed {
                            [reg[2 * h], reg[2 * h + 1], Cell::FREE, Cell::FREE]
                        } else {
                            [reg[0], reg[1], reg[2], reg[3]]
                        };
                        s.set_tmem_cell(block, l, c, cells);
                    }
                }
            }
        }
    }

    /// `tcgen05.cp` from shared memory: each TMEM cell takes the shadow bytes of the 32-bit
    /// word of the source row it is copied from (to every lane the shape broadcasts it to,
    /// in each CTA of a pair), the words found through the descriptor as the concrete run
    /// finds them (`tmem_cp.rs`).
    fn sym_tmem_cp(
        &self,
        s: &mut SymState,
        active: &[usize],
        shape: TmemCpShape,
        two_cta: bool,
        taddr: ValueId,
        desc: ValueId,
    ) {
        use crate::nvgpu::MN_Major_Or_K_Major;
        use crate::nvgpu::tcgen05::{UmmaDescEncoding, UmmaOperandMap};
        let words = shape.row_bits() / 32;
        for (base, _) in self.warps_of(active) {
            let block = self.clock_index(base) / self.warps_per_block;
            let pair: Vec<usize> = if two_cta { vec![block, block + 1] } else { vec![block] };
            let addr = self.get(taddr, base) as u32;
            let (lane0, col0) = ((addr >> 16) as usize, (addr & 0xffff) as usize);
            let d = self.get(desc, base);
            let Ok(map) =
                UmmaOperandMap::new(d, UmmaDescEncoding::Sm100, MN_Major_Or_K_Major::K_Major, 32, shape.rows(), words)
            else {
                continue;
            };
            for &blk in &pair {
                for row in 0..shape.rows() {
                    for word in 0..words {
                        let Ok((b, byte)) = self.resolve(AddressSpace::Smem, map.byte_address(row, word)) else {
                            continue;
                        };
                        let c = self.sym_shared_cells(s, b, blk, byte..byte + 4);
                        for l in shape.lanes_of_row(row) {
                            s.set_tmem_cell(blk, lane0 + l, col0 + word, [c[0], c[1], c[2], c[3]]);
                        }
                    }
                }
            }
        }
    }
}

/// The bytes each element of a warpgroup MMA's shared-memory A (if any) and B was read from.
pub(super) type SymOperands = (Vec<(BufferId, std::ops::Range<usize>)>, Vec<(BufferId, std::ops::Range<usize>)>);

impl SymState {
    /// Count a write of bytes `byte..byte + size` of parameter buffer `b`, by the writer
    /// `epoch` names.
    #[allow(clippy::too_many_arguments)]
    fn count_write(
        &mut self,
        b: u32,
        byte: usize,
        size: usize,
        epoch: (u64, u64),
        loc: Option<Loc>,
        what: &'static str,
        block: [u32; 3],
        thread: Option<[u32; 3]>,
    ) {
        let Some(&elem) = self.elem.get(&b) else { return };
        let eb = elem.bytes().max(1);
        let Some(w) = self.writes.get_mut(&b) else { return };
        if size == 0 {
            return;
        }
        for e in byte / eb..=(byte + size - 1) / eb {
            let Some(ew) = w.get_mut(e) else { continue };
            if ew.epoch == epoch && ew.count > 0 {
                continue;
            }
            ew.epoch = epoch;
            ew.count += 1;
            self.pending.push(Pending { buffer: b, elem: e, loc, what, block, thread });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::umma_unsupported;
    use crate::ir::{DType, UmmaDataKind, UmmaKind, UmmaPrims};

    fn kind(kind: UmmaDataKind, a: DType, b: DType) -> UmmaKind {
        UmmaKind {
            kind,
            m: 128,
            n: 64,
            a,
            b,
            acc: DType::F32,
            trans_a: false,
            trans_b: false,
            two_cta: false,
            a_tmem: false,
            scale: None,
            sparse: false,
            sm107: None,
            prims: UmmaPrims::default(),
        }
    }

    /// The dense kinds of byte-sized operands are modelled; sparse MMAs and FP6/FP4 operands
    /// are refused, with why.
    #[test]
    fn which_mmas_are_modelled() {
        assert_eq!(umma_unsupported(&kind(UmmaDataKind::F16, DType::F16, DType::F16)), None);
        assert_eq!(umma_unsupported(&kind(UmmaDataKind::F8F6F4, DType::F8E4M3FN, DType::F8E5M2)), None);
        let sparse = UmmaKind { sparse: true, ..kind(UmmaDataKind::F16, DType::F16, DType::F16) };
        assert!(umma_unsupported(&sparse).unwrap().contains("a sparse MMA picks A's K positions by metadata"));
        let fp4 = kind(UmmaDataKind::F8F6F4, DType::F4E2M1FN, DType::F8E4M3FN);
        assert!(umma_unsupported(&fp4).unwrap().contains("FP6 and FP4 operands"));
    }
}
