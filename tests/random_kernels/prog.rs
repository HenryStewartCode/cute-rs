// SPDX-License-Identifier: MIT OR Apache-2.0

//! A small builder of kernel IR for the generator: SSA values, regions, buffers laid out one
//! row per thread, and a readable listing of what was built.
//!
//! Every input buffer holds `per_thread` values for each thread of the grid and every output
//! buffer one slot per stored value, at `thread * per_thread + slot`, so an element of a
//! buffer the device and the simulator disagree on names its thread and the value.

use std::collections::{BTreeSet, HashMap};
use std::panic::Location;

use cute_rs::ir::*;
use cute_rs::sim::KernelArg;

/// How strictly a slot's value is compared when the device and the simulator disagree.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tol {
    /// The instruction is defined to the bit.
    Exact,
    /// A hardware approximation (`ex2.approx`, `sin.approx`, ...): the simulator computes the
    /// exact function, the device its approximation.
    Approx,
    /// Tensor-core arithmetic, whose internal rounding the PTX ISA leaves open.
    TensorCore,
}

/// A stored value: what computed it, for the listing and for triage.
#[derive(Clone, Debug)]
pub struct Slot {
    pub value: ValueId,
    /// The instruction, as the listing shows it.
    pub label: String,
    /// The class a difference is counted under (`Cast f32->i8`, `Unary Exp2 f32`).
    pub class: String,
    /// The values the instruction read.
    pub operands: Vec<ValueId>,
    pub tol: Tol,
}

/// Where a value can be read back from for one thread: element `thread * per + index` of
/// kernel argument `arg`.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub arg: usize,
    pub per: usize,
    pub index: usize,
}

/// A buffer the threads write together (atomic counters), compared as a whole.
#[derive(Clone, Debug)]
pub struct Extra {
    pub arg: usize,
    pub ty: DType,
    pub label: String,
}

pub struct OutBuf {
    pub arg: usize,
    pub ty: DType,
    buffer: BufferId,
    base: ValueId,
    /// Where in the body the constant `per_thread` is (patched when the kernel is finished).
    per_const: usize,
    pub slots: Vec<Slot>,
}

/// What a finished kernel's triage needs besides its IR.
pub struct Finished {
    pub args: Vec<KernelArg>,
    pub outs: Vec<OutBuf>,
    pub extras: Vec<Extra>,
    pub lines: Vec<String>,
    pub places: HashMap<ValueId, Place>,
    pub constants: HashMap<ValueId, Literal>,
    pub threads: usize,
}

pub struct Prog {
    pub name: String,
    pub threads: usize,
    types: Vec<DType>,
    buffers: Vec<BufferDecl>,
    params: Vec<Param>,
    regions: Vec<Vec<Inst>>,
    /// Instructions at the start of the body that later buffers' row offsets go after.
    prologue: usize,
    pub listing: Vec<String>,
    depth: usize,
    pub args: Vec<KernelArg>,
    pub outs: Vec<OutBuf>,
    pub extras: Vec<Extra>,
    /// The thread's index in the grid.
    pub gtid: ValueId,
    pub tid: ValueId,
    /// Where each value loaded or stored can be read back.
    pub places: HashMap<ValueId, Place>,
    pub constants: HashMap<ValueId, Literal>,
    block: [u32; 3],
    grid: [u32; 3],
}

#[track_caller]
fn here() -> Loc {
    Location::caller()
}

impl Prog {
    pub fn new(name: &str, grid: u32, block: u32) -> Prog {
        let mut p = Prog {
            name: name.to_string(),
            threads: (grid * block) as usize,
            types: Vec::new(),
            buffers: Vec::new(),
            params: Vec::new(),
            regions: vec![Vec::new()],
            prologue: 0,
            listing: Vec::new(),
            depth: 0,
            args: Vec::new(),
            outs: Vec::new(),
            extras: Vec::new(),
            gtid: ValueId(0),
            tid: ValueId(0),
            places: HashMap::new(),
            constants: HashMap::new(),
            block: [block, 1, 1],
            grid: [grid, 1, 1],
        };
        let tid = p.special(SpecialReg::ThreadIdx(Dim::X));
        let bid = p.special(SpecialReg::BlockIdx(Dim::X));
        let bdim = p.special(SpecialReg::BlockDim(Dim::X));
        let base = p.raw_binary(BinaryOp::Mul, bid, bdim);
        p.gtid = p.raw_binary(BinaryOp::Add, base, tid);
        p.tid = tid;
        p.prologue = p.regions[0].len();
        p.line(format!("grid {grid} x block {block}; %{} = thread index in the grid", p.gtid.0));
        p
    }

    pub fn cfg(&self) -> cute_rs::sim::LaunchConfig {
        cute_rs::sim::LaunchConfig::new(self.grid, self.block)
    }

    pub fn block_threads(&self) -> usize {
        self.block[0] as usize
    }

    pub fn ty(&self, v: ValueId) -> DType {
        self.types[v.0 as usize]
    }

    pub fn value(&mut self, ty: DType) -> ValueId {
        self.types.push(ty);
        ValueId(self.types.len() as u32 - 1)
    }

    pub fn push(&mut self, op: Op) {
        self.regions.last_mut().unwrap().push(Inst { op, loc: here(), scope: None });
    }

    pub fn line(&mut self, text: String) {
        self.listing.push(format!("{}{}", "  ".repeat(self.depth + 1), text));
    }

    pub fn open(&mut self) {
        self.regions.push(Vec::new());
        self.depth += 1;
    }

    pub fn close(&mut self, yields: Vec<ValueId>) -> Region {
        self.depth -= 1;
        Region { insts: self.regions.pop().unwrap(), yields }
    }

    pub fn special(&mut self, reg: SpecialReg) -> ValueId {
        let result = self.value(reg.dtype());
        self.push(Op::Special { result, reg });
        result
    }

    pub fn konst(&mut self, value: Literal) -> ValueId {
        let result = self.value(value.dtype());
        self.push(Op::Const { result, value });
        self.constants.insert(result, value);
        result
    }

    pub fn i32c(&mut self, v: i32) -> ValueId {
        self.konst(Literal::I32(v))
    }

    pub fn raw_binary(&mut self, op: BinaryOp, lhs: ValueId, rhs: ValueId) -> ValueId {
        let result = self.value(self.ty(lhs));
        self.push(Op::Binary { result, op, lhs, rhs });
        result
    }

    pub fn raw_cmp(&mut self, pred: CmpPred, lhs: ValueId, rhs: ValueId) -> ValueId {
        let result = self.value(DType::Bool);
        self.push(Op::Cmp { result, pred, lhs, rhs });
        result
    }

    pub fn raw_select(&mut self, cond: ValueId, on_true: ValueId, on_false: ValueId) -> ValueId {
        let result = self.value(self.ty(on_true));
        self.push(Op::Select { result, cond, on_true, on_false });
        result
    }

    pub fn raw_cast(&mut self, x: ValueId, to: DType) -> ValueId {
        if self.ty(x) == to {
            return x;
        }
        let result = self.value(to);
        self.push(Op::Cast { result, x });
        result
    }

    /// Add a buffer parameter, its argument and (for global buffers) its row offset.
    fn add_buffer(&mut self, name: String, elem: DType, len: usize, space: MemSpace, align: usize) -> BufferId {
        let id = BufferId(self.buffers.len() as u32);
        self.buffers.push(BufferDecl {
            name,
            elem,
            len: Some(len),
            space,
            align,
            fields: Vec::new(),
            partition: SmemPartition::User,
        });
        if space == MemSpace::Global {
            self.params.push(Param::Buffer(id));
        }
        id
    }

    /// Insert instructions at the end of the prologue (where every region can see them).
    fn prologue_value(&mut self, op: Op) {
        let at = self.prologue;
        self.regions[0].insert(at, Inst { op, loc: here(), scope: None });
        self.prologue += 1;
    }

    /// An input buffer of `per` values per thread, with the bytes `data`; its row offset.
    pub fn input(&mut self, ty: DType, per: usize, data: Vec<u8>) -> (BufferId, ValueId, usize) {
        assert_eq!(data.len(), self.threads * per * ty.bytes());
        let arg = self.args.len();
        let buffer = self.add_buffer(
            format!("in{}_{}", self.buffers.len(), ty.name()),
            ty,
            self.threads * per,
            MemSpace::Global,
            16,
        );
        self.args.push(KernelArg::Bytes { elem: ty, data });
        let c = self.value(DType::I32);
        self.prologue_value(Op::Const { result: c, value: Literal::I32(per as i32) });
        let base = self.value(DType::I32);
        self.prologue_value(Op::Binary { result: base, op: BinaryOp::Mul, lhs: self.gtid, rhs: c });
        (buffer, base, arg)
    }

    /// Load `n` consecutive values (one vector access) at `base + at` of an input buffer.
    pub fn load(
        &mut self,
        buffer: BufferId,
        base: ValueId,
        at: usize,
        n: usize,
        arg: usize,
        per: usize,
    ) -> Vec<ValueId> {
        let ty = self.buffers[buffer.0 as usize].elem;
        let off = self.i32c(at as i32);
        let index = self.raw_binary(BinaryOp::Add, base, off);
        let results: Vec<ValueId> = (0..n).map(|_| self.value(ty)).collect();
        self.push(Op::Load {
            results: results.clone(),
            buffer,
            index,
            attrs: MemAttrs::default(),
            pred: None,
            pass_thru: vec![],
        });
        for (k, &r) in results.iter().enumerate() {
            self.places.insert(r, Place { arg, per, index: at + k });
        }
        let names: Vec<String> = results.iter().map(|r| format!("%{}", r.0)).collect();
        self.line(format!(
            "{} {} = load {}[t*{per}+{at}]",
            names.join(", "),
            ty.name(),
            self.buffers[buffer.0 as usize].name
        ));
        results
    }

    /// Load `n` consecutive elements of `buffer` at `index` (one access).
    pub fn load_at(&mut self, buffer: BufferId, index: ValueId, n: usize) -> Vec<ValueId> {
        let ty = self.buffers[buffer.0 as usize].elem;
        let results: Vec<ValueId> = (0..n).map(|_| self.value(ty)).collect();
        self.push(Op::Load {
            results: results.clone(),
            buffer,
            index,
            attrs: MemAttrs::default(),
            pred: None,
            pass_thru: vec![],
        });
        results
    }

    /// Store `values` to consecutive elements of `buffer` at `index` (one access).
    pub fn store_at(&mut self, buffer: BufferId, index: ValueId, values: Vec<ValueId>) {
        self.push(Op::Store { values, buffer, index, attrs: MemAttrs::default(), pred: None });
    }

    pub fn ty_of_buffer(&self, b: BufferId) -> DType {
        self.buffers[b.0 as usize].elem
    }

    pub fn buffer_name(&self, b: BufferId) -> String {
        self.buffers[b.0 as usize].name.clone()
    }

    /// The output buffer for `ty`.
    fn out(&mut self, ty: DType) -> usize {
        if let Some(i) = self.outs.iter().position(|o| o.ty == ty) {
            return i;
        }
        let arg = self.args.len();
        // The length is set when the kernel is finished.
        let buffer = self.add_buffer(format!("out_{}", ty.name()), ty, 0, MemSpace::Global, 16);
        self.args.push(KernelArg::Bytes { elem: ty, data: Vec::new() });
        let c = self.value(DType::I32);
        let per_const = self.prologue;
        self.prologue_value(Op::Const { result: c, value: Literal::I32(0) });
        let base = self.value(DType::I32);
        self.prologue_value(Op::Binary { result: base, op: BinaryOp::Mul, lhs: self.gtid, rhs: c });
        // (Later prologue instructions go after these, so `per_const` stays where it is.)
        self.outs.push(OutBuf { arg, ty, buffer, base, per_const, slots: Vec::new() });
        self.outs.len() - 1
    }

    /// Store `slot.value` to the next slot of its type's output buffer.
    pub fn store(&mut self, slot: Slot) {
        let ty = self.ty(slot.value);
        let o = self.out(ty);
        let j = self.outs[o].slots.len();
        let (base, buffer, arg) = (self.outs[o].base, self.outs[o].buffer, self.outs[o].arg);
        let off = self.i32c(j as i32);
        let index = self.raw_binary(BinaryOp::Add, base, off);
        self.push(Op::Store { values: vec![slot.value], buffer, index, attrs: MemAttrs::default(), pred: None });
        self.places.insert(slot.value, Place { arg, per: 0, index: j });
        self.line(format!("{:<56} -> out_{}[{j}]", slot.label, ty.name()));
        self.outs[o].slots.push(slot);
    }

    /// Declare a shared buffer.
    pub fn shared(&mut self, ty: DType, len: usize, align: usize) -> BufferId {
        let id = self.add_buffer(format!("smem_{}", self.buffers.len()), ty, len, MemSpace::Shared, align);
        self.line(format!("shared smem_{} : {len} x {}", id.0, ty.name()));
        id
    }

    /// A global buffer the kernel reads and writes as a whole (atomic counters), with its
    /// initial bytes.
    pub fn global(&mut self, name: &str, ty: DType, data: Vec<u8>) -> (BufferId, usize) {
        let len = data.len() / ty.bytes();
        let arg = self.args.len();
        let id = self.add_buffer(format!("{name}{}", self.buffers.len()), ty, len, MemSpace::Global, 16);
        self.args.push(KernelArg::Bytes { elem: ty, data });
        self.extras.push(Extra { arg, ty, label: name.to_string() });
        self.line(format!("global {name}{} : {len} x {}", id.0, ty.name()));
        (id, arg)
    }

    /// The finished kernel IR, with every output's row length and arguments sized.
    pub fn finish(mut self) -> (KernelIr, Finished) {
        assert_eq!(self.regions.len(), 1);
        for o in &self.outs {
            let per = o.slots.len();
            match &mut self.regions[0][o.per_const].op {
                Op::Const { value, .. } => *value = Literal::I32(per as i32),
                other => panic!("not the row-length constant: {other:?}"),
            }
            self.buffers[o.buffer.0 as usize].len = Some(per * self.threads);
            // A pattern that no instruction is likely to produce: slots a thread never wrote
            // keep it on both sides.
            self.args[o.arg] = KernelArg::Bytes { elem: o.ty, data: vec![0xa5; per * self.threads * o.ty.bytes()] };
        }
        for (v, place) in self.places.iter_mut() {
            if place.per == 0 {
                let o = self.outs.iter().find(|o| o.slots.iter().any(|s| s.value == *v)).unwrap();
                place.per = o.slots.len();
            }
        }
        let ir = KernelIr {
            name: self.name.clone(),
            args: self.params,
            tensor_maps: Vec::new(),
            buffers: self.buffers,
            value_types: self.types,
            body: Region { insts: self.regions.pop().unwrap(), yields: Vec::new() },
            block_dim: Some(self.block),
            max_threads: None,
            min_blocks_per_sm: None,
            globals: Vec::new(),
            overlays: Vec::new(),
            loc: here(),
            externs: Vec::new(),
            link_libraries: Vec::new(),
            function: None,
            multicast: Vec::new(),
            scopes: Vec::new(),
            workspace: None,
            exact_float: BTreeSet::new(),
        };
        let threads = self.threads;
        (
            ir,
            Finished {
                args: self.args,
                outs: self.outs,
                extras: self.extras,
                lines: self.listing,
                places: self.places,
                constants: self.constants,
                threads,
            },
        )
    }
}

/// A value's bits as the listing shows them: the hex encoding, and the number for floats.
pub fn show(ty: DType, bits: u128) -> String {
    let hex = format!("0x{:0w$x}", bits, w = ty.bits().div_ceil(4));
    match ty {
        DType::F32 => format!("{hex} ({:e})", f32::from_bits(bits as u32)),
        DType::F64 => format!("{hex} ({:e})", f64::from_bits(bits as u64)),
        DType::F16 => format!("{hex} ({:e})", cute_rs::F16(bits as u16).to_f32()),
        DType::BF16 => format!("{hex} ({:e})", f32::from_bits((bits as u32) << 16)),
        DType::Bool => format!("{}", bits & 1 != 0),
        t if t.is_signed() => {
            let w = t.bits() as u32;
            format!("{hex} ({})", ((bits << (128 - w)) as i128) >> (128 - w))
        }
        t if t.is_int() => format!("{hex} ({bits})"),
        _ => hex,
    }
}
