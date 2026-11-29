// SPDX-License-Identifier: MIT OR Apache-2.0

//! Memory: values exchanged between threads through shared memory with vector stores and
//! loads of every width and a barrier, `cp.async` copies (with zero-filling predicates), and
//! atomics whose results do not depend on the order the threads run in (sums of integers or
//! of small integral floats, minimum, maximum and bit operations, exchanges and
//! compare-and-swaps on a thread's own element).

use cute::ir::*;

use super::prog::{Slot, Tol};
use super::scalar::{FLOATS, Gen, INTS};
use super::values;

fn v(x: ValueId) -> String {
    format!("%{}", x.0)
}

impl Gen<'_> {
    /// `(tid * a + b) mod block` for random `a` (odd) and `b`: another thread of the block.
    fn other_thread(&mut self) -> (ValueId, String) {
        let block = self.p.block_threads();
        let (ka, kb) = (2 * self.rng.below(16) as i32 + 1, self.rng.below(block) as i32);
        let ca = self.p.i32c(ka);
        let cb = self.p.i32c(kb);
        let cm = self.p.i32c(block as i32);
        let t1 = self.p.raw_binary(BinaryOp::Mul, self.p.tid, ca);
        let t2 = self.p.raw_binary(BinaryOp::Add, t1, cb);
        (self.p.raw_binary(BinaryOp::Rem, t2, cm), format!("(t*{ka}+{kb}) mod {block}"))
    }

    fn vector_width(&mut self, ty: DType) -> usize {
        let widths: Vec<usize> = [1, 2, 4].into_iter().filter(|w| w * ty.bytes() <= 16).collect();
        self.rng.pick(&widths)
    }

    /// Read back `k` values per thread of `smem` from another thread's row, in vector loads.
    fn read_row(&mut self, smem: BufferId, k: usize, what: &str) {
        let ty = self.p.ty_of_buffer(smem);
        let (src, text) = self.other_thread();
        let ck = self.p.i32c(k as i32);
        let base = self.p.raw_binary(BinaryOp::Mul, src, ck);
        let w = self.vector_width(ty);
        for at in (0..k).step_by(w) {
            let off = self.p.i32c(at as i32);
            let index = self.p.raw_binary(BinaryOp::Add, base, off);
            let xs = self.p.load_at(smem, index, w.min(k - at));
            for (i, &x) in xs.iter().enumerate() {
                let label = format!(
                    "{} {} = {}[row {text}, {}] (ld.shared.v{w})",
                    v(x),
                    ty.name(),
                    self.p.buffer_name(smem),
                    at + i
                );
                self.emit(x, label, format!("{what} {} v{w}", ty.name()), vec![], Tol::Exact);
            }
        }
    }

    /// Each thread stores four values in its row of shared memory, the block synchronises,
    /// and each thread reads another's row.
    pub fn smem_exchange(&mut self) {
        let types: Vec<DType> = INTS.iter().chain(&FLOATS).copied().collect();
        let ty = self.rng.pick(&types);
        let block = self.p.block_threads();
        let k = 4;
        let smem = self.p.shared(ty, block * k, 16);
        let vals: Vec<ValueId> = (0..k).map(|_| self.pick(ty)).collect();
        let ck = self.p.i32c(k as i32);
        let mine = self.p.raw_binary(BinaryOp::Mul, self.p.tid, ck);
        let w = self.vector_width(ty);
        for at in (0..k).step_by(w) {
            let off = self.p.i32c(at as i32);
            let index = self.p.raw_binary(BinaryOp::Add, mine, off);
            self.p.store_at(smem, index, vals[at..at + w].to_vec());
        }
        let names: Vec<String> = vals.iter().map(|&x| v(x)).collect();
        self.p.line(format!("{}[row t] = {} (st.shared.v{w}); bar.sync", self.p.buffer_name(smem), names.join(", ")));
        self.p.push(Op::Barrier);
        self.read_row(smem, k, "Shared exchange");
    }

    /// `cp.async` of each thread's row of an input into shared memory, some chunks zero-filled
    /// by a false predicate, then a wait, a barrier and a read of another thread's row.
    pub fn cp_async(&mut self) {
        let ty = self.rng.pick(&[DType::I8, DType::U16, DType::I32, DType::F32, DType::F16, DType::F64, DType::U64]);
        let chunk_bytes: Vec<usize> = [4, 8, 16].into_iter().filter(|&b| b >= ty.bytes()).collect();
        let bytes = self.rng.pick(&chunk_bytes);
        let elems = bytes / ty.bytes();
        let chunks = self.rng.range(1, 2);
        let k = elems * chunks;
        let block = self.p.block_threads();
        let data = values::input_bytes(ty, self.p.threads * k, self.rng);
        let (input, base, _) = self.p.input(ty, k, data);
        let smem = self.p.shared(ty, block * k, 16);
        let ck = self.p.i32c(k as i32);
        let mine = self.p.raw_binary(BinaryOp::Mul, self.p.tid, ck);
        let bypass = bytes == 16 && self.rng.chance(50);
        for c in 0..chunks {
            let off = self.p.i32c((c * elems) as i32);
            let src_index = self.p.raw_binary(BinaryOp::Add, base, off);
            let dst_index = self.p.raw_binary(BinaryOp::Add, mine, off);
            let pred = self.rng.chance(40).then(|| self.pick(DType::Bool));
            self.p.push(Op::CpAsync {
                src: input,
                src_index,
                dst: smem,
                dst_index,
                elem: ty,
                elems: elems as u32,
                bypass_l1: bypass,
                pred,
            });
            self.p.line(format!(
                "cp.async{} {bytes} bytes: in row t + {} -> {} row t{}",
                if bypass { ".cg" } else { ".ca" },
                c * elems,
                self.p.buffer_name(smem),
                pred.map(|p| format!(" (zero-filled where !{})", v(p))).unwrap_or_default()
            ));
        }
        self.p.push(Op::CpAsyncCommitGroup);
        self.p.push(Op::CpAsyncWaitGroup { pending: 0 });
        self.p.push(Op::Barrier);
        self.p.line("cp.async.commit_group; cp.async.wait_group 0; bar.sync".into());
        self.read_row(smem, k, "CpAsync");
    }

    /// A value for an atomic of type `aty`: for the float sums small integers, so that every
    /// order of the additions gives the same result.
    fn atomic_operand(&mut self, aty: AtomicType, ty: DType) -> ValueId {
        if !aty.is_float() {
            return self.pick(ty);
        }
        let x = self.pick(DType::I32);
        let mask = self.p.i32c(if ty == DType::F16 { 3 } else { 15 });
        let small = self.p.raw_binary(BinaryOp::And, x, mask);
        let r = self.p.raw_cast(small, ty);
        self.p.line(format!("{} {} = ({} & {}) as {}", v(r), ty.name(), v(x), v(mask), ty.name()));
        r
    }

    pub fn atomics(&mut self) {
        use AtomicKind::*;
        use AtomicType::*;
        let choices: &[(AtomicType, DType, &[AtomicKind])] = &[
            (U32, DType::U32, &[Add, Min, Max]),
            (S32, DType::I32, &[Add, Min, Max]),
            (B32, DType::U32, &[And, Or, Xor]),
            (U64, DType::U64, &[Add, Min, Max]),
            (S64, DType::I64, &[Min, Max]),
            (B64, DType::I64, &[And, Or, Xor]),
            (F32, DType::F32, &[Add]),
            (F64, DType::F64, &[Add]),
            (F16, DType::F16, &[Add]),
        ];
        let (aty, ty, kinds) = self.rng.pick(choices);
        let kind = self.rng.pick(kinds);
        let shared = self.rng.chance(40);
        let counters = self.rng.range(1, 4);
        let init: Vec<u128> = (0..counters)
            .map(|_| {
                if aty.is_float() {
                    let k = self.rng.below(16) as f64;
                    match ty {
                        DType::F32 => (k as f32).to_bits() as u128,
                        DType::F64 => k.to_bits() as u128,
                        _ => cute::F16::from_f32(k as f32).0 as u128,
                    }
                } else {
                    values::input_bits(ty, self.rng)
                }
            })
            .collect();
        let use_red = self.rng.chance(50);
        let value = self.atomic_operand(aty, ty);
        let cc = self.p.i32c(counters as i32);
        if shared {
            // Shared counters: the first threads set them, every thread adds, and every thread
            // reads one back.
            let smem = self.p.shared(ty, counters, 16);
            let first = self.p.raw_cmp(CmpPred::Lt, self.p.tid, cc);
            let idx = self.p.raw_binary(BinaryOp::Rem, self.p.tid, cc);
            let table: Vec<ValueId> = init.iter().map(|&b| self.p.konst(Literal::from_bits128(ty, b))).collect();
            // The initial value of counter `tid` for the first threads: a chain of selects.
            let mut start = table[0];
            for (i, &c) in table.iter().enumerate().skip(1) {
                let ci = self.p.i32c(i as i32);
                let is = self.p.raw_cmp(CmpPred::Eq, idx, ci);
                start = self.p.raw_select(is, c, start);
            }
            self.p.push(Op::Store {
                values: vec![start],
                buffer: smem,
                index: idx,
                attrs: MemAttrs::default(),
                pred: Some(first),
            });
            self.p.push(Op::Barrier);
            self.atomic_op(use_red, kind, aty, smem, idx, value, FenceScope::Cta);
            self.p.push(Op::Barrier);
            let x = self.p.load_at(smem, idx, 1)[0];
            self.p.line(format!(
                "{} counters {:?}; {}.{}.shared [t mod {counters}] {}; bar.sync",
                self.p.buffer_name(smem),
                init,
                if use_red { "red" } else { "atom" },
                aty.op_suffix(kind),
                v(value)
            ));
            let label = format!("{} {} = shared counter [t mod {counters}] after the atomics", v(x), ty.name());
            self.emit(x, label, format!("Atomic shared {}", aty.op_suffix(kind)), vec![], Tol::Exact);
        } else {
            let mut data = Vec::new();
            for &b in &init {
                data.extend_from_slice(&b.to_le_bytes()[..ty.bytes()]);
            }
            let (counters_buf, _) = self.p.global(&format!("counters_{}", aty.op_suffix(kind)), ty, data);
            let idx = self.p.raw_binary(BinaryOp::Rem, self.p.gtid, cc);
            self.atomic_op(use_red, kind, aty, counters_buf, idx, value, FenceScope::Gpu);
            self.p.line(format!(
                "{}.{}.global counters[t mod {counters}] (initially {:?}) {}",
                if use_red { "red" } else { "atom" },
                aty.op_suffix(kind),
                init,
                v(value)
            ));
        }
        if !aty.is_float() && self.rng.chance(60) {
            self.own_element_atomic(aty, ty);
        }
    }

    fn atomic_op(
        &mut self,
        red: bool,
        kind: AtomicKind,
        ty: AtomicType,
        buffer: BufferId,
        index: ValueId,
        value: ValueId,
        scope: FenceScope,
    ) {
        if red {
            self.p.push(Op::Red { kind, ty, buffer, index, value, sem: MemoryOrder::Relaxed, scope, peer: None });
        } else {
            // The old value depends on the order of the threads: not stored.
            let result = self.p.value(self.p.ty(value));
            self.p.push(Op::Atomic {
                result,
                kind,
                ty,
                buffer,
                index,
                value,
                compare: None,
                sem: MemoryOrder::Relaxed,
                scope,
                peer: None,
            });
        }
    }

    /// An exchange or compare-and-swap on the thread's own element of a buffer: its old value
    /// is the initial one.
    fn own_element_atomic(&mut self, aty: AtomicType, ty: DType) {
        let (bty, vty) = if aty.bits() == 64 { (AtomicType::B64, DType::U64) } else { (AtomicType::B32, DType::U32) };
        let _ = ty;
        let data = values::input_bytes(vty, self.p.threads, self.rng);
        let (buf, _) = self.p.global("own", vty, data);
        let current = self.p.load_at(buf, self.p.gtid, 1)[0];
        let value = self.pick(vty);
        let cas = self.rng.chance(50);
        let compare = cas.then(|| if self.rng.chance(50) { current } else { self.pick(vty) });
        let result = self.p.value(vty);
        let kind = if cas { AtomicKind::CompareExchange } else { AtomicKind::Exchange };
        self.p.push(Op::Atomic {
            result,
            kind,
            ty: bty,
            buffer: buf,
            index: self.p.gtid,
            value,
            compare,
            sem: MemoryOrder::Relaxed,
            scope: FenceScope::Gpu,
            peer: None,
        });
        let label = format!(
            "{} {} = atom.{} own[t] {}{} (old value)",
            v(result),
            vty.name(),
            bty.op_suffix(kind),
            v(value),
            compare.map(|c| format!(", compare {}", v(c))).unwrap_or_default()
        );
        let mut ops = vec![value];
        ops.extend(compare);
        self.p.store(Slot {
            value: result,
            label,
            class: format!("Atomic {}", bty.op_suffix(kind)),
            operands: ops,
            tol: Tol::Exact,
        });
        self.add(result);
    }
}
