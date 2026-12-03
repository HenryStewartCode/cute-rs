// SPDX-License-Identifier: MIT OR Apache-2.0

//! The calls `reference/gen_dynamic.py` makes of CuTe DSL with runtime extents, strides and
//! integer arguments, made in cute-rs.
//!
//! An argument leaf `%k` is the `k`-th runtime argument. A line ending in `trace` asks for the
//! answer as it is known when the kernel is built (`?` for a runtime value, with what is known of
//! it in braces, as both sides print it); a line ending in `vals=v0,v1,...` asks for the answer
//! with the runtime arguments set to those values. cute-rs answers the first with its symbolic
//! layout algebra, and the second by evaluating that same answer's runtime expressions with the
//! values ([`IndexExpr::eval_signed`]), so both lines test the algebra on runtime values.
//!
//! A traced line written `trace=v0,v1,...` also carries the values `gen_layouts.py` drew, which
//! its answer does not depend on; a traced call that cute-rs refuses is judged ill-posed or not
//! at those values. A run whose values make the call ill-posed on the modes the runtime values
//! keep apart is refused ([`ill_posed::at_values`]): there neither side's answer is the
//! operation's, and they are not compared.

use std::collections::HashMap;

use cute_rs::ir::ValueId;
use cute_rs::{
    Coord, IndexExpr, Layout, Shape, StrideLeaf, Tiler, Tree, blocked_product, cosize, crd2idx, flat_product, idx2crd,
    logical_product, make_ordered_layout, raked_product, size, tile_to_shape_ordered, tiled_product, zipped_product,
};

use crate::ill_posed::{self, Class};

/// How many indices `values` evaluates (the generator's `VALUES`).
const VALUES: usize = 12;

/// The runtime arguments met so far, by the value each `?` was parsed as.
#[derive(Default)]
struct Args {
    ids: HashMap<ValueId, usize>,
}

impl Args {
    /// `s` with each `%k` read as a fresh runtime value, remembered as argument `k`, and the
    /// order of the `k`s in the text.
    fn replace(s: &str) -> (String, Vec<usize>) {
        let (mut out, mut ks) = (String::new(), Vec::new());
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            if c != '%' {
                out.push(c);
                continue;
            }
            let mut k = String::new();
            while let Some(d) = chars.peek().filter(|d| d.is_ascii_digit()) {
                k.push(*d);
                chars.next();
            }
            ks.push(k.parse().unwrap_or_else(|e| panic!("unreadable argument %{k} in {s}: {e}")));
            out.push('?');
        }
        (out, ks)
    }

    /// Note the runtime leaves of `leaves`, in order, as the arguments `ks`.
    fn note<'a>(&mut self, leaves: impl IntoIterator<Item = &'a IndexExpr>, ks: &[usize]) {
        let dynamic: Vec<ValueId> = leaves
            .into_iter()
            .filter_map(|e| match e {
                IndexExpr::Dynamic(v) => Some(*v),
                _ => None,
            })
            .collect();
        assert_eq!(dynamic.len(), ks.len(), "the runtime leaves do not match the arguments");
        self.ids.extend(dynamic.into_iter().zip(ks.iter().copied()));
    }

    fn layout(&mut self, s: &str) -> Layout {
        let (text, ks) = Args::replace(s);
        let l: Layout = text.parse().unwrap_or_else(|e| panic!("unreadable layout {s}: {e}"));
        let strides: Vec<&IndexExpr> = l.stride().leaves().into_iter().filter_map(StrideLeaf::as_int).collect();
        self.note(l.shape().leaves().into_iter().chain(strides), &ks);
        l
    }

    /// A tuple or an integer, as a shape (whose leaves may be runtime values).
    fn tuple(&mut self, s: &str) -> Shape {
        let (text, ks) = Args::replace(s);
        let t: Shape = text.parse().unwrap_or_else(|e| panic!("unreadable tuple {s}: {e}"));
        self.note(t.leaves(), &ks);
        t
    }

    fn int(&mut self, s: &str) -> IndexExpr {
        self.tuple(s).as_leaf().unwrap_or_else(|| panic!("unreadable integer {s}")).clone()
    }
}

/// An answer: as known when the kernel is built, or evaluated with runtime values.
trait Show {
    fn show(&self, env: Option<&dyn Fn(ValueId) -> i64>) -> String;
}

fn value(e: &IndexExpr, env: Option<&dyn Fn(ValueId) -> i64>) -> IndexExpr {
    match env {
        Some(env) => IndexExpr::from_signed(e.eval_signed(env)),
        None => e.clone(),
    }
}

impl Show for IndexExpr {
    fn show(&self, env: Option<&dyn Fn(ValueId) -> i64>) -> String {
        value(self, env).to_string()
    }
}

impl Show for Coord {
    fn show(&self, env: Option<&dyn Fn(ValueId) -> i64>) -> String {
        self.map(&mut |e| value(e, env)).to_string()
    }
}

impl Show for Layout {
    fn show(&self, env: Option<&dyn Fn(ValueId) -> i64>) -> String {
        let shape = self.shape().map(&mut |e| value(e, env));
        let stride = self.stride().map(&mut |d| match d {
            StrideLeaf::Int(e) => StrideLeaf::Int(value(e, env)),
            other => other.clone(),
        });
        Layout::new(shape, stride).to_string()
    }
}

/// `a:b;c:d`, a static tiler of one layout per mode.
fn tilers(s: &str) -> Tiler {
    Tree::Branch(s.split(';').map(|l| Tree::Leaf(Some(l.parse().unwrap_or_else(|e| panic!("{l}: {e}"))))).collect())
}

fn list(s: &str) -> Vec<usize> {
    let inner = s.strip_prefix('(').and_then(|s| s.strip_suffix(')')).unwrap_or_else(|| panic!("unreadable {s}"));
    inner.split(',').map(|e| e.parse().unwrap_or_else(|e| panic!("unreadable {s}: {e}"))).collect()
}

/// A line's arguments and what it asks for.
struct Fields<'a> {
    args: &'a [&'a str],
    /// The values the line sets, `None` for the traced answer.
    vals: Option<Vec<i64>>,
    /// CuTe DSL's answer to the static call with those values.
    static_answer: Option<&'a str>,
    /// For the traced answer, the values `gen_layouts.py` drew, if the line has them
    /// (`trace=v0,v1,...`; files recorded before had a bare `trace`).
    drawn: Option<Vec<i64>>,
}

fn parse_values(v: &str) -> Vec<i64> {
    v.split(',').map(|x| x.parse().unwrap_or_else(|e| panic!("unreadable values {v}: {e}"))).collect()
}

fn fields<'a>(a: &'a [&'a str]) -> Fields<'a> {
    let (last, rest) = a.split_last().expect("a mode field");
    if *last == "trace" {
        return Fields { args: rest, vals: None, static_answer: None, drawn: None };
    }
    if let Some(v) = last.strip_prefix("trace=") {
        return Fields { args: rest, vals: None, static_answer: None, drawn: Some(parse_values(v)) };
    }
    let (static_answer, rest) = match last.strip_prefix("static=") {
        Some(s) => (Some(s), rest),
        None => (None, a),
    };
    let (vals, rest) = rest.split_last().expect("a values field");
    let v = vals.strip_prefix("vals=").unwrap_or_else(|| panic!("unreadable mode {vals}"));
    Fields { args: rest, vals: Some(parse_values(v)), static_answer, drawn: None }
}

/// The class of the call `op(a...)` with the runtime values `v`, if it is ill-posed on the modes
/// the runtime call has ([`Class::RuntimeIndivisible`]).
fn runtime_ill_posed(op: &str, a: &[&str], v: &[i64]) -> Option<Class> {
    let mut args = Args::default();
    let layouts: Vec<Vec<Layout>> = a
        .iter()
        .map(|s| if s.contains(':') { s.split(';').map(|l| args.layout(l)).collect() } else { Vec::new() })
        .collect();
    let env = |id: ValueId| v[args.ids[&id]];
    ill_posed::at_values(op, &layouts, &env)
}

/// cute-rs's answer to one recorded call, as CuTe DSL prints it. A call with values that CuTe
/// DSL refuses when they are static, and cute-rs too, is refused (see
/// [`Class::UndefinedAtValues`]).
pub fn answer(op: &str, a: &[&str]) -> String {
    let Fields { args: a, vals, static_answer, .. } = fields(a);
    if let (Some(v), Some("ERR" | "CRASH")) = (&vals, static_answer) {
        let bound: Vec<String> = a.iter().map(|s| bound(s, v)).collect();
        let bound: Vec<&str> = bound.iter().map(String::as_str).collect();
        if std::panic::catch_unwind(|| crate::answer(op, &bound)).is_err() {
            panic!("{op} is not defined with these values: both refuse the static call");
        }
    }
    if let Some(v) = &vals
        && runtime_ill_posed(op, a, v).is_some()
    {
        panic!("{op} is not defined with these values on the modes the runtime values keep apart");
    }
    let mut args = Args::default();
    let result: Box<dyn Show> = match op {
        "size" => Box::new(size(&args.layout(a[0]), &[])),
        "cosize" => Box::new(cosize(&args.layout(a[0]), &[])),
        "coalesce" => Box::new(args.layout(a[0]).coalesce()),
        "flatten" => Box::new(args.layout(a[0]).flatten()),
        "values" => {
            let l = args.layout(a[0]);
            let v: Vec<Coord> = (0..VALUES).map(|i| Tree::Leaf(l.offset_at(i))).collect();
            Box::new(Tree::Branch(v))
        }
        "idx2crd" => {
            let i = args.int(a[0]);
            Box::new(idx2crd(i, &args.tuple(a[1])))
        }
        "crd2idx" => {
            let c = args.tuple(a[0]);
            Box::new(crd2idx(c, &args.layout(a[1])))
        }
        "composition" => {
            let l = args.layout(a[0]);
            Box::new(l.compose(&args.layout(a[1])))
        }
        "complement" => {
            let l = args.layout(a[0]);
            Box::new(l.complement(args.int(a[1])))
        }
        "logical_divide" => {
            let l = args.layout(a[0]);
            Box::new(l.logical_divide(&Tiler::from(args.layout(a[1]))))
        }
        "zipped_divide" => Box::new(args.layout(a[0]).zipped_divide(&tilers(a[1]))),
        "tiled_divide" => Box::new(args.layout(a[0]).tiled_divide(&tilers(a[1]))),
        "flat_divide" => Box::new(args.layout(a[0]).flat_divide(&tilers(a[1]))),
        "logical_product" | "blocked_product" | "raked_product" | "zipped_product" | "tiled_product"
        | "flat_product" => {
            let (x, y) = (args.layout(a[0]), args.layout(a[1]));
            Box::new(match op {
                "logical_product" => logical_product(&x, y),
                "blocked_product" => blocked_product(&x, &y),
                "raked_product" => raked_product(&x, &y),
                "zipped_product" => zipped_product(&x, &y),
                "tiled_product" => tiled_product(&x, &y),
                _ => flat_product(&x, &y),
            })
        }
        "tile_to_shape" => {
            let block = args.layout(a[0]);
            Box::new(tile_to_shape_ordered(&block, args.tuple(a[1]), &list(a[2])))
        }
        "make_ordered_layout" => Box::new(make_ordered_layout(args.tuple(a[0]), &list(a[1]))),
        _ => panic!("unknown operation {op}"),
    };
    match vals {
        None => result.show(None),
        Some(v) => {
            let env = |id: ValueId| v[args.ids[&id]];
            result.show(Some(&env))
        }
    }
}

/// The text of argument `s` with each `%k` replaced by its value.
fn bound(s: &str, vals: &[i64]) -> String {
    let (mut out, mut chars) = (String::new(), s.chars().peekable());
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut k = String::new();
        while let Some(d) = chars.peek().filter(|d| d.is_ascii_digit()) {
            k.push(*d);
            chars.next();
        }
        out += &vals[k.parse::<usize>().expect("an argument number")].to_string();
    }
    out
}

/// A call with values is ill-posed if the static call with those values is, if CuTe DSL
/// refuses the static call (and cute-rs, which refused this one, refuses it too), or if it is
/// ill-posed at those values on the modes the runtime values keep apart. A traced call that
/// cute-rs refuses is judged so at the values `gen_layouts.py` drew, where the line has them.
pub fn ill_posed(op: &str, a: &[&str]) -> Option<Class> {
    let Fields { args: a, vals, static_answer, drawn } = fields(a);
    let v = vals.or(drawn)?;
    if matches!(static_answer, Some("ERR" | "CRASH")) {
        return Some(Class::UndefinedAtValues);
    }
    if let Some(c) = runtime_ill_posed(op, a, &v) {
        return Some(c);
    }
    let a: Vec<String> = a.iter().map(|s| bound(s, &v)).collect();
    let a: Vec<&str> = a.iter().map(String::as_str).collect();
    ill_posed::class(op, &a)
}
