// SPDX-License-Identifier: MIT OR Apache-2.0

//! Terms: how a value of a symbolic run was computed from the inputs.
//!
//! Terms are hash-consed in an arena ([`Terms`]), so two terms are equal exactly when their
//! ids are. Id 0 ([`FREE`]) is not a term: it marks a value that does not depend on the
//! inputs at all, whose concrete bits are its meaning. Every other term contains an input
//! element or an unmodelled value ([`Node::Fresh`], [`UNKNOWN`]).
//!
//! The nodes keep the floating-point structure of the computation (an addition of two
//! terms, a multiply-add, the products an MMA instruction sums), with the operands of a
//! single commutative operation put in a canonical order. [`Terms::sop`] reads a term as a
//! real-number polynomial instead: a sum of products with integer coefficients.

use crate::diagnostics::ShownFile;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use crate::ir::{DType, Loc};

/// A term's id in its arena.
pub(in crate::sim) type TermId = u32;

/// Not a term: a value that does not depend on the inputs.
pub(in crate::sim) const FREE: TermId = 0;

/// A value written by something the symbolic run does not model, whose term is not known.
pub(in crate::sim) const UNKNOWN: TermId = 1;

/// One byte of memory in the shadow store: byte `off` of term `term`, or an input-free
/// byte ([`FREE`]).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub(in crate::sim) struct Cell {
    pub(in crate::sim) term: TermId,
    pub(in crate::sim) off: u8,
}

impl Cell {
    pub(in crate::sim) const FREE: Cell = Cell { term: FREE, off: 0 };
    pub(in crate::sim) const UNKNOWN: Cell = Cell { term: UNKNOWN, off: 0 };
}

/// A piece of a value assembled from bytes: bytes `off..off + len` of a term, or `len`
/// input-free bytes (little-endian `bits`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(in crate::sim) enum Part {
    Slice { term: TermId, off: u8, len: u8 },
    Lit { bits: u128, len: u8 },
}

impl Part {
    fn len(&self) -> usize {
        match *self {
            Part::Slice { len, .. } | Part::Lit { len, .. } => len as usize,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(in crate::sim) enum Node {
    /// The placeholder at id 0.
    Free,
    /// [`UNKNOWN`].
    Unknown,
    /// Element `index` of the buffer of kernel parameter `param`, as the launch passed it.
    Input { param: u16, index: u32 },
    /// An input-free operand of a term, with its type and bits.
    Const { ty: DType, bits: u128 },
    /// A floating-point addition, its operands in canonical order.
    Add(TermId, TermId),
    /// A floating-point multiplication, its operands in canonical order.
    Mul(TermId, TermId),
    /// A floating-point negation (a sign flip, exact).
    Neg(TermId),
    /// `a * b + c` with one rounding, `a` and `b` in canonical order.
    Fma(TermId, TermId, TermId),
    /// An MMA instruction's element: `c` plus the products `prods` (each pair in canonical
    /// order, the pairs in the order of K), in the instruction's own summation order and
    /// rounding, which the term does not fix: two `Dot`s are equal only when their
    /// instruction, `c` and products are.
    Dot { name: Box<str>, c: TermId, prods: Box<[(TermId, TermId)]> },
    /// A conversion between floating-point types.
    Convert { from: DType, to: DType, x: TermId },
    /// Bytes put together from pieces of terms and input-free bytes (a reinterpretation:
    /// a load of bytes that several stores wrote, a pack, a slice of an unpack).
    Bytes(Box<[Part]>),
    /// An operation the terms do not model: equal only to the same operation of equal
    /// operands. The name says which operation, with its types and modifiers.
    Op { name: Box<str>, args: Box<[TermId]> },
    /// A value the run does not model at all (a register an unmodelled instruction wrote,
    /// that may depend on the inputs): equal only to itself.
    Fresh(u32),
}

/// A real-number polynomial: each product's factors (atoms, sorted) and its coefficient.
pub(in crate::sim) type Poly = BTreeMap<Vec<TermId>, i64>;

/// The arena.
pub(in crate::sim) struct Terms {
    nodes: Vec<(Node, u8)>,
    index: HashMap<Node, TermId>,
    /// Each kernel parameter's name and element bytes (by parameter index).
    pub(in crate::sim) params: Vec<(String, u8, DType)>,
    /// Where each [`Node::Fresh`] value came from: the instruction and its location.
    fresh: Vec<(&'static str, Option<Loc>)>,
}

/// Monomials past this many make [`Terms::sop`] give up.
const MAX_MONOMIALS: usize = 1 << 22;

impl Terms {
    pub(in crate::sim) fn new(params: Vec<(String, u8, DType)>) -> Terms {
        let mut t = Terms { nodes: Vec::new(), index: HashMap::new(), params, fresh: Vec::new() };
        t.intern(Node::Free, 0);
        t.intern(Node::Unknown, 0);
        t
    }

    fn intern(&mut self, node: Node, bytes: u8) -> TermId {
        if let Some(&id) = self.index.get(&node) {
            return id;
        }
        let id = self.nodes.len() as TermId;
        self.nodes.push((node.clone(), bytes));
        self.index.insert(node, id);
        id
    }

    /// The id of `node`, if the arena holds it.
    pub(in crate::sim) fn lookup(&self, node: &Node) -> Option<TermId> {
        self.index.get(node).copied()
    }

    pub(in crate::sim) fn node(&self, t: TermId) -> &Node {
        &self.nodes[t as usize].0
    }

    /// The bytes of a term's value.
    pub(in crate::sim) fn size(&self, t: TermId) -> usize {
        self.nodes[t as usize].1 as usize
    }

    pub(in crate::sim) fn input(&mut self, param: usize, index: usize, bytes: usize) -> TermId {
        self.intern(Node::Input { param: param as u16, index: index as u32 }, bytes as u8)
    }

    pub(in crate::sim) fn konst(&mut self, ty: DType, bits: u128) -> TermId {
        let width = ty.bytes() * 8;
        let bits = if width >= 128 { bits } else { bits & ((1u128 << width) - 1) };
        self.intern(Node::Const { ty, bits }, ty.bytes() as u8)
    }

    pub(in crate::sim) fn add(&mut self, a: TermId, b: TermId) -> TermId {
        let size = self.size(a).max(self.size(b)) as u8;
        self.intern(Node::Add(a.min(b), a.max(b)), size)
    }

    pub(in crate::sim) fn mul(&mut self, a: TermId, b: TermId) -> TermId {
        let size = self.size(a).max(self.size(b)) as u8;
        self.intern(Node::Mul(a.min(b), a.max(b)), size)
    }

    pub(in crate::sim) fn neg(&mut self, a: TermId) -> TermId {
        if let Node::Neg(x) = *self.node(a) {
            return x;
        }
        let size = self.size(a) as u8;
        self.intern(Node::Neg(a), size)
    }

    pub(in crate::sim) fn fma(&mut self, a: TermId, b: TermId, c: TermId) -> TermId {
        let size = self.size(c) as u8;
        self.intern(Node::Fma(a.min(b), a.max(b), c), size)
    }

    pub(in crate::sim) fn dot(&mut self, name: &str, bytes: usize, c: TermId, prods: Vec<(TermId, TermId)>) -> TermId {
        let prods: Box<[(TermId, TermId)]> = prods.into_iter().map(|(a, b)| (a.min(b), a.max(b))).collect();
        self.intern(Node::Dot { name: name.into(), c, prods }, bytes as u8)
    }

    pub(in crate::sim) fn convert(&mut self, from: DType, to: DType, x: TermId) -> TermId {
        if from == to {
            return x;
        }
        self.intern(Node::Convert { from, to, x }, to.bytes() as u8)
    }

    pub(in crate::sim) fn op(&mut self, name: String, bytes: usize, args: Vec<TermId>) -> TermId {
        if args.contains(&UNKNOWN) {
            return UNKNOWN;
        }
        self.intern(Node::Op { name: name.into(), args: args.into() }, bytes as u8)
    }

    /// A new unmodelled value of `bytes` bytes, from instruction `what` at `loc`.
    pub(in crate::sim) fn fresh(&mut self, what: &'static str, loc: Option<Loc>, bytes: usize) -> TermId {
        let id = self.fresh.len() as u32;
        self.fresh.push((what, loc));
        self.intern(Node::Fresh(id), bytes as u8)
    }

    /// Bytes `off..off + len` of term `t`.
    pub(in crate::sim) fn slice(&mut self, t: TermId, off: usize, len: usize) -> TermId {
        if t == FREE || t == UNKNOWN {
            return t;
        }
        if off == 0 && len == self.size(t) {
            return t;
        }
        self.bytes_of(vec![Part::Slice { term: t, off: off as u8, len: len as u8 }])
    }

    /// The value made of `parts`, in canonical form: pieces of byte terms replaced by what
    /// they hold, neighbouring pieces of one term merged, a term put back together from all
    /// its bytes in order the term itself.
    pub(in crate::sim) fn bytes_of(&mut self, parts: Vec<Part>) -> TermId {
        let mut flat: Vec<Part> = Vec::with_capacity(parts.len());
        for p in parts {
            match p {
                Part::Slice { term: UNKNOWN, .. } => return UNKNOWN,
                Part::Slice { term, off, len } => match self.node(term) {
                    Node::Bytes(inner) => {
                        let (lo, hi) = (off as usize, off as usize + len as usize);
                        let mut at = 0;
                        for q in inner.iter() {
                            let (s, e) = (at, at + q.len());
                            at = e;
                            let (a, b) = (s.max(lo), e.min(hi));
                            if a >= b {
                                continue;
                            }
                            flat.push(match *q {
                                Part::Slice { term, off, .. } => {
                                    Part::Slice { term, off: off + (a - s) as u8, len: (b - a) as u8 }
                                }
                                Part::Lit { bits, .. } => {
                                    let n = b - a;
                                    let v = bits >> (8 * (a - s));
                                    Part::Lit {
                                        bits: if n >= 16 { v } else { v & ((1u128 << (8 * n)) - 1) },
                                        len: n as u8,
                                    }
                                }
                            });
                        }
                    }
                    _ => flat.push(p),
                },
                lit => flat.push(lit),
            }
        }
        let mut merged: Vec<Part> = Vec::with_capacity(flat.len());
        for p in flat {
            match (merged.last_mut(), p) {
                (Some(Part::Slice { term, off, len }), Part::Slice { term: t2, off: o2, len: l2 })
                    if *term == t2 && *off + *len == o2 =>
                {
                    *len += l2
                }
                (Some(Part::Lit { bits, len }), Part::Lit { bits: b2, len: l2 })
                    if *len as usize + l2 as usize <= 16 =>
                {
                    *bits |= b2 << (8 * *len as u32);
                    *len += l2;
                }
                _ => merged.push(p),
            }
        }
        if merged.iter().all(|p| matches!(p, Part::Lit { .. })) {
            return FREE;
        }
        if let [Part::Slice { term, off: 0, len }] = merged[..]
            && len as usize == self.size(term)
        {
            return term;
        }
        let total: usize = merged.iter().map(Part::len).sum();
        self.intern(Node::Bytes(merged.into()), total.min(255) as u8)
    }

    /// The value of the bytes `cells`, whose concrete bytes are `concrete` (which give the
    /// input-free ones).
    pub(in crate::sim) fn assemble(&mut self, cells: &[Cell], concrete: &[u8]) -> TermId {
        if cells.iter().all(|c| c.term == FREE) {
            return FREE;
        }
        if cells.iter().any(|c| c.term == UNKNOWN) {
            return UNKNOWN;
        }
        let first = cells[0];
        if first.off == 0
            && self.size(first.term) == cells.len()
            && cells.iter().enumerate().all(|(i, c)| c.term == first.term && c.off as usize == i)
        {
            return first.term;
        }
        let mut parts: Vec<Part> = Vec::new();
        for (i, c) in cells.iter().enumerate() {
            let byte = concrete.get(i).copied().unwrap_or(0);
            let part = if c.term == FREE {
                Part::Lit { bits: byte as u128, len: 1 }
            } else {
                Part::Slice { term: c.term, off: c.off, len: 1 }
            };
            parts.push(part);
        }
        // Merging happens in `bytes_of`, but long runs of literals must stay within 16 bytes.
        self.bytes_of(parts)
    }

    /// The input elements a term mentions (at most `limit`), as (parameter name, index).
    pub(in crate::sim) fn inputs_of(&self, t: TermId, limit: usize) -> Vec<(String, usize)> {
        let mut found = BTreeSet::new();
        let mut stack = vec![t];
        let mut seen = std::collections::HashSet::new();
        while let Some(x) = stack.pop() {
            if found.len() >= limit || !seen.insert(x) {
                continue;
            }
            match self.node(x) {
                Node::Input { param, index } => {
                    found.insert((*param as usize, *index as usize));
                }
                n => stack.extend(children(n)),
            }
        }
        found.into_iter().map(|(p, i)| (self.params[p].0.clone(), i)).collect()
    }

    /// The first unmodelled value a term contains: the instruction and its location.
    pub(in crate::sim) fn unmodelled_in(&self, t: TermId) -> Option<(&'static str, Option<Loc>)> {
        let mut stack = vec![t];
        let mut seen = std::collections::HashSet::new();
        while let Some(x) = stack.pop() {
            if !seen.insert(x) {
                continue;
            }
            match self.node(x) {
                Node::Unknown => return Some(("a write the symbolic run does not model", None)),
                Node::Fresh(i) => return Some(self.fresh[*i as usize]),
                n => stack.extend(children(n)),
            }
        }
        None
    }

    /// Whether a term contains an unmodelled value.
    pub(in crate::sim) fn has_unmodelled(&self, t: TermId) -> bool {
        self.unmodelled_in(t).is_some()
    }

    /// A readable rendering of `t`, cut at about `max` characters.
    pub(in crate::sim) fn show(&self, t: TermId, max: usize) -> String {
        let mut out = String::new();
        self.render(t, &mut out, max);
        if out.len() > max {
            let mut cut = max;
            while !out.is_char_boundary(cut) {
                cut -= 1;
            }
            out.truncate(cut);
            out.push_str(" ...");
        }
        out
    }

    fn render(&self, t: TermId, out: &mut String, max: usize) {
        if out.len() > max {
            return;
        }
        let paren = |s: &Self, x: TermId, out: &mut String| {
            let compound = matches!(s.node(x), Node::Add(..) | Node::Neg(_));
            if compound {
                out.push('(');
            }
            s.render(x, out, max);
            if compound {
                out.push(')');
            }
        };
        match self.node(t) {
            Node::Free => out.push_str("<input-free>"),
            Node::Unknown => out.push('?'),
            Node::Input { param, index } => {
                let _ = write!(out, "{}[{index}]", self.params[*param as usize].0);
            }
            Node::Const { ty, bits } => out.push_str(&const_value(*ty, *bits)),
            Node::Add(a, b) => {
                self.render(*a, out, max);
                out.push_str(" + ");
                self.render(*b, out, max);
            }
            Node::Mul(a, b) => {
                paren(self, *a, out);
                out.push('*');
                paren(self, *b, out);
            }
            Node::Neg(a) => {
                out.push('-');
                paren(self, *a, out);
            }
            Node::Fma(a, b, c) => {
                out.push_str("fma(");
                self.render(*a, out, max);
                out.push_str(", ");
                self.render(*b, out, max);
                out.push_str(", ");
                self.render(*c, out, max);
                out.push(')');
            }
            Node::Dot { name, c, prods } => {
                let _ = write!(out, "{name}(");
                self.render(*c, out, max);
                for (a, b) in prods.iter() {
                    if out.len() > max {
                        return;
                    }
                    out.push_str(" + ");
                    paren(self, *a, out);
                    out.push('*');
                    paren(self, *b, out);
                }
                out.push(')');
            }
            Node::Convert { to, x, .. } => {
                let _ = write!(out, "{}(", to.cute_name());
                self.render(*x, out, max);
                out.push(')');
            }
            Node::Bytes(parts) => {
                out.push_str("bytes[");
                for (i, p) in parts.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    match *p {
                        Part::Slice { term, off, len } => {
                            self.render(term, out, max);
                            let _ = write!(out, "[byte {off}..{}]", off + len);
                        }
                        Part::Lit { bits, len } => {
                            let _ = write!(out, "{bits:#0w$x}", w = 2 + 2 * len as usize);
                        }
                    }
                }
                out.push(']');
            }
            Node::Op { name, args } => {
                let _ = write!(out, "{name}(");
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.render(*a, out, max);
                }
                out.push(')');
            }
            Node::Fresh(i) => {
                let (what, loc) = self.fresh[*i as usize];
                match loc {
                    Some(l) => {
                        let _ = write!(out, "?({what} at {}:{})", l.shown_file(), l.line());
                    }
                    None => {
                        let _ = write!(out, "?({what})");
                    }
                }
            }
        }
    }

    /// Render one monomial of a polynomial.
    pub(in crate::sim) fn show_monomial(&self, factors: &[TermId], coeff: i64) -> String {
        let mut s = String::new();
        if coeff != 1 || factors.is_empty() {
            let _ = write!(s, "{coeff}");
            if !factors.is_empty() {
                s.push('*');
            }
        }
        for (i, f) in factors.iter().enumerate() {
            if i > 0 {
                s.push('*');
            }
            s.push_str(&self.show(*f, 80));
        }
        s
    }

    /// `t` as a real-number polynomial over its atoms (inputs, constants other than 0 and
    /// ±1, and operations the terms do not model), with every floating-point rounding
    /// erased: additions, multiplications, multiply-adds and MMA sums are exact, and
    /// conversions between floating-point types are the identity. The conversions erased
    /// are added to `erased` as (from, to).
    pub(in crate::sim) fn sop(&self, t: TermId, erased: &mut Vec<(DType, DType)>) -> Result<Poly, String> {
        let mut acc = Poly::new();
        self.add_sop(t, &[], 1, &mut acc, erased)?;
        acc.retain(|_, c| *c != 0);
        Ok(acc)
    }

    /// Add `coeff * mono * t` to `acc`.
    fn add_sop(
        &self,
        t: TermId,
        mono: &[TermId],
        coeff: i64,
        acc: &mut Poly,
        erased: &mut Vec<(DType, DType)>,
    ) -> Result<(), String> {
        if acc.len() > MAX_MONOMIALS {
            return Err(format!("the polynomial has more than {MAX_MONOMIALS} products"));
        }
        let atom = |x: TermId, acc: &mut Poly| {
            let mut m = mono.to_vec();
            let at = m.partition_point(|&f| f <= x);
            m.insert(at, x);
            *acc.entry(m).or_insert(0) += coeff;
        };
        match self.node(t) {
            Node::Add(a, b) => {
                self.add_sop(*a, mono, coeff, acc, erased)?;
                self.add_sop(*b, mono, coeff, acc, erased)?;
            }
            Node::Neg(a) => self.add_sop(*a, mono, -coeff, acc, erased)?,
            Node::Mul(a, b) => self.add_product(*a, *b, mono, coeff, acc, erased)?,
            Node::Fma(a, b, c) => {
                self.add_product(*a, *b, mono, coeff, acc, erased)?;
                self.add_sop(*c, mono, coeff, acc, erased)?;
            }
            Node::Dot { c, prods, .. } => {
                self.add_sop(*c, mono, coeff, acc, erased)?;
                for &(a, b) in prods.iter() {
                    self.add_product(a, b, mono, coeff, acc, erased)?;
                }
            }
            Node::Convert { from, to, x } => {
                if !erased.contains(&(*from, *to)) {
                    erased.push((*from, *to));
                }
                self.add_sop(*x, mono, coeff, acc, erased)?;
            }
            Node::Const { ty, bits } if ty.is_float() => {
                // A summand of 0 vanishes and a factor of 1 or -1 is its sign; any other constant
                // (a NaN, an infinity) is an atom.
                let sign = const_f64(*ty, *bits).and_then(|v| match v.abs() {
                    0.0 => Some(0),
                    1.0 => Some(v as i64),
                    _ => None,
                });
                match sign {
                    Some(0) => {}
                    Some(s) => *acc.entry(mono.to_vec()).or_insert(0) += s * coeff,
                    None => atom(t, acc),
                }
            }
            Node::Const { ty, bits } if ty.is_int() => {
                // The same for an integer constant (an integer MMA's zero accumulator).
                match int_value(*ty, *bits) {
                    0 => {}
                    v @ (1 | -1) => *acc.entry(mono.to_vec()).or_insert(0) += v as i64 * coeff,
                    _ => atom(t, acc),
                }
            }
            _ => atom(t, acc),
        }
        Ok(())
    }

    /// Add `coeff * mono * a * b` to `acc`.
    fn add_product(
        &self,
        a: TermId,
        b: TermId,
        mono: &[TermId],
        coeff: i64,
        acc: &mut Poly,
        erased: &mut Vec<(DType, DType)>,
    ) -> Result<(), String> {
        let mut pb = Poly::new();
        self.add_sop(b, &[], 1, &mut pb, erased)?;
        for (m, c) in pb {
            if c == 0 {
                continue;
            }
            let mut joined = mono.to_vec();
            joined.extend_from_slice(&m);
            joined.sort_unstable();
            self.add_sop(a, &joined, coeff * c, acc, erased)?;
        }
        Ok(())
    }
}

/// The terms a node refers to.
fn children(n: &Node) -> Vec<TermId> {
    match n {
        Node::Add(a, b) | Node::Mul(a, b) => vec![*a, *b],
        Node::Neg(a) => vec![*a],
        Node::Fma(a, b, c) => vec![*a, *b, *c],
        Node::Dot { c, prods, .. } => std::iter::once(*c).chain(prods.iter().flat_map(|&(a, b)| [a, b])).collect(),
        Node::Convert { x, .. } => vec![*x],
        Node::Bytes(parts) => parts
            .iter()
            .filter_map(|p| match p {
                Part::Slice { term, .. } => Some(*term),
                Part::Lit { .. } => None,
            })
            .collect(),
        Node::Op { args, .. } => args.to_vec(),
        _ => Vec::new(),
    }
}

/// A float constant's value.
pub(in crate::sim) fn const_f64(ty: DType, bits: u128) -> Option<f64> {
    let b = bits as u64;
    Some(match ty {
        DType::F64 => f64::from_bits(b),
        DType::F32 | DType::TF32 => f32::from_bits(b as u32) as f64,
        DType::F16 => crate::value::f16_bits_to_f32(b as u16) as f64,
        DType::BF16 => crate::value::bf16_bits_to_f32(b as u16) as f64,
        t => crate::numeric::decode(t.float_format()?, b as u32),
    })
}

/// An integer constant's value (sign-extended for a signed type).
fn int_value(ty: DType, bits: u128) -> i128 {
    let w = ty.bits().clamp(1, 128) as u32;
    if ty.is_signed() && w < 128 {
        let shift = 128 - w;
        ((bits << shift) as i128) >> shift
    } else {
        bits as i128
    }
}

/// A constant as the terms show it.
pub(in crate::sim) fn const_value(ty: DType, bits: u128) -> String {
    if ty.is_float() {
        return match const_f64(ty, bits) {
            Some(v) => format!("{v}"),
            None => format!("{bits:#x}"),
        };
    }
    if ty == DType::Bool {
        return format!("{}", bits != 0);
    }
    let w = ty.bits().max(1) as u32;
    if ty.is_signed() && w <= 128 {
        let shift = 128 - w;
        format!("{}", ((bits << shift) as i128) >> shift)
    } else {
        format!("{bits}")
    }
}
