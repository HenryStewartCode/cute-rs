// SPDX-License-Identifier: MIT OR Apache-2.0

//! The recorded calls that are ill-posed: CuTe DSL answers them, but the
//! answer is not the layout the operation is defined to give, so cute-rs
//! refuses them. Each class is recognised from the call's inputs alone (never
//! from either answer), by walking the static algebra as C++ CuTe 4.8.1 does.
//! The classes of the atom questions are recognised in [`crate::atoms::ill_posed`],
//! which reads the sizes of atoms and tiles it needs from cute-rs.
//! A call counts as ill-posed only when cute-rs refuses it; where cute-rs
//! answers, it is compared as any other call.

use std::panic::{self, AssertUnwindSafe};

use cute::{Layout, make_ordered_layout, raked_product};

/// Flat static modes `(extent, stride)`, the stride of either sign.
type Modes = Vec<(usize, i64)>;

/// Why a call is ill-posed, as the report names the class.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Class {
    /// The layout whose complement the operation takes is not injective.
    ///
    /// The complement walks the filtered modes in increasing stride order;
    /// when a stride is smaller than where the modes of smaller strides end,
    /// two coordinates meet and the gap before that stride has extent 0. C++
    /// CuTe refuses this with `static_assert(not is_constant<0, ...>,
    /// "Non-injective Layout detected in complement.")` in
    /// `detail::complement_prefix` (include/cute/layout.hpp). CuTe DSL does
    /// not check it and returns extents of 0 (`complement((2,2,3,3):(6,4,1,2),
    /// 24)` is `(0,0,0,2):(3,6,8,12)`), and the products and divides built on
    /// such a complement go on from there.
    NonInjective,
    /// A composition for which C++ CuTe's `composition_impl` builds a
    /// layout that is not the composition: some index of the right-hand side
    /// gets an offset other than `lhs(rhs(i))`.
    ///
    /// C++ CuTe's "Stride Divisibility Condition" in `composition_impl`
    /// (`rest_stride % curr_shape == 0 or rest_stride < curr_shape`) admits
    /// a stride smaller than a mode that does not divide it, and the walk
    /// then continues into the next mode as if the stride had divided the
    /// extent, or the modes of the right-hand side together step past the
    /// mode: `(3,2,2,5):(1,6,2,6) ∘ 8:2` gives `(2,2,2):(2,6,2)`,
    /// whose element 2 is 6, where the left-hand side sends 4 to 7. No static
    /// assertion in C++ CuTe refuses it (its "Shape Divisibility Condition"
    /// catches only the cases where the extents do not divide); CuTe DSL
    /// returns the same wrong layout. cute-rs refuses it (see
    /// `compose_static` in src/layout/layout.rs).
    InexactComposition,
    /// An upcast by `n` of a static stride that neither divides `n` nor is a
    /// multiple of it: C++ CuTe's `static_assert(Stride::value % N == 0 or N
    /// % Stride::value == 0, "Divisibility condition")` in `upcast`. CuTe DSL
    /// rounds the stride up (`recast_layout(16, 4, (4):(3))` is `(2):(1)`),
    /// which no longer addresses the same elements.
    RecastIndivisible,
    /// A downcast of a layout with no stride-1 leaf: C++ CuTe's
    /// `CUTE_STATIC_ASSERT(has_int1<Stride>::value, "Downcast requires
    /// adjacent elements")` in `downcast`. CuTe DSL multiplies every stride,
    /// which leaves the narrower elements between them unaddressed.
    RecastNoUnitStride,
    /// A tiled copy whose threads each hold a number of values that is not a
    /// multiple of what one copy of its atom moves: C++ CuTe's
    /// `CUTE_STATIC_ASSERT_V(TiledNumVal{} % AtomNumVal{} == Int<0>{}, "TiledCopy uses too few vals
    /// for selected CopyAtom")` in `TiledCopy` (include/cute/atom/copy_atom.hpp). CuTe DSL builds
    /// the tiled copy, and its partitions repeat values with stride 0.
    CopyTooFewValues,
    /// A cotiled copy whose atom layout reaches addresses the data layout does not hold: C++
    /// CuTe's `CUTE_STATIC_ASSERT_V(... , "The memory pointed to by AtomTVLayout does not exist
    /// in the DataLayout.")` in `make_cotiled_copy`.
    CotiledOutsideData,
    /// `local_partition` by a thread layout that is not a bijection onto `[0, size)`: thread
    /// `i` has no coordinate, or several. C++ CuTe has no assertion; its `get_flat_coord`
    /// gives a coordinate that means something only for compact layouts.
    ThreadLayoutNotCompact,
    /// A warpgroup MMA with A in registers and MN-major: C++ CuTe's
    /// `static_assert(tnspA == GMMA::Major::K, "Register source operand A must have K major
    /// layout.")` (include/cute/arch/mma_sm90_gmma.hpp); `wgmma.mma_async` with A in registers
    /// has no transpose of A.
    RegisterAMnMajor,
    /// A tcgen05 Int8 MMA whose N is neither 8 nor a multiple of 16: C++ CuTe's
    /// `static_assert(N == 8 || ((N % 16 == 0) && (16 <= N) && (N <= 256)), ...)` in
    /// `SM100_MMA_S8_SS` (include/cute/arch/mma_sm100_umma.hpp).
    UmmaInt8N,
    /// The tensor-memory accumulator of an `M = 64` tcgen05 MMA tiled over a first rest mode
    /// of odd extent: C++ CuTe's `tmem_frg_1sm` (include/cute/atom/mma_traits_sm100_frag.hpp)
    /// tiles the atom `((16,4),N):((1,32),128)` into its 16-lane gaps first, and the composition
    /// in that `tiled_product` fails its shape divisibility assertion when the first tile count
    /// is not even. CuTe DSL places such tiles in columns, or prints `x` for strides it lacks.
    TmemLaneGap,
    /// An operation that needs a layout whose offsets are not negative, given one with a
    /// negative stride on a mode of extent above 1: the complement (and the products and
    /// divides built on it, which take the complement of the block or the tiler), the left
    /// inverse (a layout defined on `[0, cosize)`), `make_layout_tv` (whose layouts place
    /// threads and values in a tile) and a swizzle (which permutes the bits of an offset).
    /// C++ CuTe has no assertion for it; its complement takes the most negative stride as the
    /// smallest and gives negative extents, and CuTe DSL does the same
    /// (`complement((3,2):(-2,16), 21)` is `(-2,-2):(1,-6)`).
    NegativeOffsets,
    /// A composition `lhs ∘ rhs` whose right-hand side sends some index to a negative value
    /// while the left-hand side has more than one mode (after C++ CuTe's `coalesce_x`): a
    /// layout is defined on `[0, size)`, and past its end by its last mode, but a negative
    /// index has no coordinate. CuTe DSL gives it the one C's truncating division and remainder
    /// give (`-3` in `(4,8)` is `(-3,0)`). With a single mode the layout is linear and the
    /// composition is defined (and cute-rs computes it).
    NegativeIndex,
    /// A call with runtime values (`gen_dynamic.py`) that, made with the same values as static
    /// integers, CuTe DSL refuses (its answer is recorded on the line) and cute-rs refuses too:
    /// a value outside the operation's domain, such as an extent that a stride does not
    /// divide, which neither side checks at run time. CuTe DSL's answer with the runtime value
    /// is what its formulas give there (it divides with floor where cute-rs rounds up, say).
    UndefinedAtValues,
    /// A TMA atom for a global tensor with a byte stride that is not a multiple of 16:
    /// `cuTensorMapEncodeTiled` requires each `globalStrides[i]` to be one (CUDA driver API,
    /// "Tensor Map Object Management"). CuTe DSL encodes the tensor map itself, a stride in
    /// units of 16 bytes, and drops the remainder (a 136-byte stride is encoded as 128), so
    /// its tensor map addresses other rows than the tensor's.
    TmaStrideNot16,
}

impl Class {
    pub const ALL: [Class; 14] = [
        Class::NonInjective,
        Class::InexactComposition,
        Class::RecastIndivisible,
        Class::RecastNoUnitStride,
        Class::CopyTooFewValues,
        Class::CotiledOutsideData,
        Class::ThreadLayoutNotCompact,
        Class::RegisterAMnMajor,
        Class::UmmaInt8N,
        Class::TmemLaneGap,
        Class::NegativeOffsets,
        Class::NegativeIndex,
        Class::UndefinedAtValues,
        Class::TmaStrideNot16,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Class::NonInjective => "complement of a non-injective layout",
            Class::InexactComposition => "inexact composition (indivisible stride)",
            Class::RecastIndivisible => "upcast of an indivisible stride",
            Class::RecastNoUnitStride => "downcast with no stride-1 leaf",
            Class::CopyTooFewValues => "tiled copy of too few values for its atom",
            Class::CotiledOutsideData => "cotiled copy outside its data layout",
            Class::ThreadLayoutNotCompact => "local_partition by a non-compact thread layout",
            Class::RegisterAMnMajor => "warpgroup MMA with an MN-major A in registers",
            Class::UmmaInt8N => "tcgen05 Int8 MMA of an N C++ CuTe refuses",
            Class::TmemLaneGap => "M = 64 TMEM accumulator tiles in its lane gaps",
            Class::NegativeOffsets => "complement, inverse or swizzle of negative offsets",
            Class::NegativeIndex => "composition at a negative index",
            Class::UndefinedAtValues => "runtime values the static call is refused for",
            Class::TmaStrideNot16 => "TMA tensor with a byte stride not a multiple of 16",
        }
    }
}

/// The flat modes of a layout with static integer strides, of either sign.
fn modes(l: &Layout) -> Modes {
    let shape = l.static_shape().flat_leaves();
    let stride = l.stride().leaves().into_iter().map(|d| {
        d.as_int().and_then(|e| e.as_static_signed()).unwrap_or_else(|| panic!("{l}: stride {d:?} is not static"))
    });
    shape.into_iter().zip(stride).collect()
}

/// C++ CuTe's `coalesce` of flat static modes: size-1 modes dropped,
/// contiguous modes merged.
fn coalesce(m: &[(usize, i64)]) -> Modes {
    let mut out: Modes = Vec::new();
    for &(s, d) in m {
        if s == 1 {
            continue;
        }
        if let Some(last) = out.last_mut()
            && last.0 as i64 * last.1 == d
        {
            last.0 *= s;
            continue;
        }
        out.push((s, d));
    }
    out
}

/// C++ CuTe's `filter`, flat: stride-0 modes dropped, then coalesced.
fn filter(l: &Layout) -> Modes {
    coalesce(&modes(l).into_iter().filter(|&(_, d)| d != 0).collect::<Modes>())
}

/// Whether some index of `l` has a negative offset: a mode of extent above 1 has a negative
/// stride (see [`Class::NegativeOffsets`]).
fn negative(l: &Layout) -> bool {
    !l.has_scaled_basis() && filter(l).iter().any(|&(_, d)| d < 0)
}

/// The modes of each mode path a basis layout's strides name, as integer layouts of the scales
/// (the layouts its complement is taken of, one for each path).
fn basis_groups(l: &Layout) -> Vec<Layout> {
    let mut groups: Vec<(Vec<usize>, Vec<Layout>)> = Vec::new();
    for (s, d) in l.static_shape().flat_leaves().into_iter().zip(l.stride().leaves()) {
        let Some((path, k)) = basis(d) else { continue };
        let mode = Layout::new(s, k as usize);
        match groups.iter_mut().find(|(p, _)| *p == path) {
            Some((_, g)) => g.push(mode),
            None => groups.push((path, vec![mode])),
        }
    }
    groups.into_iter().map(|(_, g)| Layout::from_modes(g)).collect()
}

/// Whether the complement of `l` meets a gap of extent 0: for a basis layout, the complement of
/// the modes of some mode path does.
fn complement_non_injective(l: &Layout) -> bool {
    if l.has_scaled_basis() { basis_groups(l).iter().any(non_injective) } else { non_injective(l) }
}

/// Whether `complement` of `l` meets a gap of extent 0 (see
/// [`Class::NonInjective`]). `l` has no negative offset.
fn non_injective(l: &Layout) -> bool {
    let mut m = filter(l);
    m.sort_by_key(|&(_, d)| d);
    let mut end = 1;
    for (s, d) in m {
        if d < end {
            return true;
        }
        end = s as i64 * d;
    }
    false
}

/// The gaps of an injective `l` with no negative offset, and where it ends (C++ CuTe's
/// `complement_prefix`).
fn prefix(l: &Layout) -> (Modes, usize) {
    let mut m = filter(l);
    m.sort_by_key(|&(_, d)| d);
    let (mut gaps, mut end) = (Vec::new(), 1);
    for (s, d) in m {
        let d = d as usize;
        gaps.push((d / end, end as i64));
        end = s * d;
    }
    (gaps, end)
}

/// C++ CuTe's `complement(l, cotarget)` for a static cotarget of the extents
/// `cotarget`, flat and coalesced. `l` has no negative offset.
fn complement(l: &Layout, cotarget: &[usize]) -> Modes {
    let (mut out, end) = prefix(l);
    let (mut span, mut stride) = (end, end);
    for &c in cotarget {
        let rest = c.div_ceil(span);
        out.push((rest, stride as i64));
        stride *= rest;
        span = span.div_ceil(c);
    }
    coalesce(&out)
}

/// A stride as a vector: an integer stride has one entry, a basis layout's stride one entry for
/// each mode path its basis strides name (the coefficient of that unit), so that the algebra
/// below scales and adds strides the same way for both.
type Vector = Vec<i64>;

/// Flat static modes with vector strides.
type VModes = Vec<(usize, Vector)>;

fn scaled(v: &[i64], k: i64) -> Vector {
    v.iter().map(|x| x * k).collect()
}

fn add(acc: &mut [i64], v: &[i64]) {
    acc.iter_mut().zip(v).for_each(|(a, x)| *a += x);
}

/// The flat modes of `l` with vector strides: its integer strides, or, for a layout with basis
/// strides of integer scales and no integer stride but 0, the coefficients of each named mode
/// path. `None` for a layout the rules do not read (a ratio scale, a dynamic leaf, or integer
/// strides mixed with basis strides).
fn vmodes(l: &Layout) -> Option<VModes> {
    let shape = l.static_shape().flat_leaves();
    let leaves = l.stride().leaves();
    if !l.has_scaled_basis() {
        let d: Option<Vec<i64>> = leaves.iter().map(|d| d.as_int()?.as_static_signed()).collect();
        return Some(shape.into_iter().zip(d?).map(|(s, d)| (s, vec![d])).collect());
    }
    let mut paths: Vec<Vec<usize>> = Vec::new();
    for d in &leaves {
        if let Some(b) = basis(d)
            && !paths.contains(&b.0)
        {
            paths.push(b.0);
        }
    }
    let mut out = Vec::new();
    for (s, d) in shape.into_iter().zip(&leaves) {
        let mut v = vec![0; paths.len()];
        match basis(d) {
            Some((path, k)) => v[paths.iter().position(|p| *p == path)?] = k,
            None if d.as_int().and_then(|e| e.as_static_signed()) == Some(0) => {}
            None => return None,
        }
        out.push((s, v));
    }
    Some(out)
}

/// The mode path and integer scale of a basis stride.
fn basis(d: &cute::StrideLeaf) -> Option<(Vec<usize>, i64)> {
    let cute::StrideLeaf::Basis(b) = d else { return None };
    Some((b.mode().to_vec(), b.value().as_int()?.as_static_signed()?))
}

fn vectors(m: &[(usize, i64)]) -> VModes {
    m.iter().map(|&(s, d)| (s, vec![d])).collect()
}

/// C++ CuTe's `detail::coalesce_x` of flat static modes: as [`coalesce`],
/// but a last mode of extent 1 is kept with extent 2.
fn coalesce_x(m: &[(usize, Vector)]) -> VModes {
    let Some(((ls, ld), rest)) = m.split_last() else { return vec![(1, vec![0])] };
    let mut out = vec![(if *ls == 1 { 2 } else { *ls }, ld.clone())];
    for (s, d) in rest.iter().rev() {
        if *s == 1 {
            continue;
        }
        if scaled(d, *s as i64) == out[0].1 {
            out[0] = (s * out[0].0, d.clone());
            continue;
        }
        out.insert(0, (*s, d.clone()));
    }
    out
}

/// C++ CuTe's `composition_impl` of the flat, `coalesce_x`-ed `lhs` with the
/// right-hand leaf `s:d` (`d` not negative), as flat modes, or `None` where C++ CuTe's static
/// assertions refuse it.
fn compose_leaf(lhs: &[(usize, Vector)], s: usize, d: usize) -> Option<VModes> {
    let ((_, last), init) = lhs.split_last()?;
    if d == 0 {
        return Some(vec![(s, scaled(last, 0))]);
    }
    let (mut rest_shape, mut rest_stride, mut out) = (s, d, Vec::new());
    for (cs, cd) in init {
        let cs = *cs;
        if !(rest_stride.is_multiple_of(cs) || rest_stride < cs) {
            return None;
        }
        let next_shape = cs.div_ceil(rest_stride);
        let next_stride = rest_stride.div_ceil(cs);
        if next_shape == 1 || rest_shape == 1 {
            rest_stride = next_stride;
            continue;
        }
        let new_shape = next_shape.min(rest_shape);
        if !rest_shape.is_multiple_of(new_shape) {
            return None;
        }
        out.push((new_shape, scaled(cd, rest_stride as i64)));
        rest_shape /= new_shape;
        rest_stride = next_stride;
    }
    if out.is_empty() || rest_shape != 1 {
        out.push((rest_shape, scaled(last, rest_stride as i64)));
    }
    Some(out)
}

/// The value at index `i` of flat modes, the last mode taking whatever is
/// left (so a layout goes on past its domain, as composition takes it).
fn offset(m: &[(usize, Vector)], mut i: usize) -> Vector {
    let mut off = vec![0; m.first().map_or(1, |(_, d)| d.len())];
    for (k, (s, d)) in m.iter().enumerate() {
        let c = if k + 1 == m.len() { i } else { i % s };
        add(&mut off, &scaled(d, c as i64));
        if k + 1 < m.len() {
            i /= s;
        }
    }
    off
}

/// Whether C++ CuTe's composition of `lhs` (integer or basis strides) with the right-hand
/// leaves `rhs` is defined (passes its static assertions) but is not the composition: some
/// index `i` of the right-hand side, sent to `lhs(rhs(i))` by the definition, gets another
/// value (see [`Class::InexactComposition`]). Only for a right-hand side with no negative
/// stride on a mode of extent above 1.
fn inexact_composition(lhs: &Layout, rhs: &[(usize, i64)]) -> bool {
    if rhs.iter().any(|&(s, d)| s > 1 && d < 0) {
        return false;
    }
    // A mode of extent 1 adds nothing, whatever its stride.
    let rhs: Modes = rhs.iter().map(|&(s, d)| (s, if s == 1 { 0 } else { d })).collect();
    let Some(lhs) = vmodes(lhs) else { return false };
    let lhs = coalesce_x(&lhs);
    let Some(parts) = rhs.iter().map(|&(s, d)| compose_leaf(&lhs, s, d as usize)).collect::<Option<Vec<VModes>>>()
    else {
        return false;
    };
    let size: usize = rhs.iter().map(|&(s, _)| s).product();
    (0..size).any(|i| {
        let (mut rest, mut got, mut at) = (i, vec![0; lhs[0].1.len()], 0);
        for (&(s, d), part) in rhs.iter().zip(&parts) {
            let c = rest % s;
            rest /= s;
            add(&mut got, &offset(part, c));
            at += c * d as usize;
        }
        got != offset(&lhs, at)
    })
}

/// Whether the composition `lhs ∘ rhs` is ill-posed because `rhs` sends an index to a negative
/// value of a `lhs` with more than one mode (see [`Class::NegativeIndex`]).
fn negative_index(lhs: &[(usize, i64)], rhs: &Layout) -> bool {
    negative(rhs) && coalesce_x(&vectors(lhs)).len() > 1
}

/// The class of an ill-posed composition `lhs ∘ rhs`, or `None`.
fn composition(lhs: &Layout, rhs: &Layout) -> Option<Class> {
    if !lhs.has_scaled_basis() && negative_index(&modes(lhs), rhs) {
        return Some(Class::NegativeIndex);
    }
    inexact_composition(lhs, &modes(rhs)).then_some(Class::InexactComposition)
}

/// `logical_divide(l, t)` is ill-posed: `t` has a negative offset or is not injective, or the
/// composition of `l` with `(t, complement(t, shape(coalesce(l))))` is inexact.
fn divide(l: &Layout, t: &Layout) -> Option<Class> {
    if negative(t) {
        return Some(Class::NegativeOffsets);
    }
    if non_injective(t) {
        return Some(Class::NonInjective);
    }
    let shape: Vec<usize> = l.coalesce().static_shape().flat_leaves();
    let mut rhs = modes(t);
    rhs.extend(complement(t, &shape));
    inexact_composition(l, &rhs).then_some(Class::InexactComposition)
}

/// A product of `block` by `tiler` is ill-posed: `block` has a negative offset or is not
/// injective, or the composition of `complement(block, size(block) * cosize(tiler))` with
/// `tiler` is inexact or sends an index to a negative value of a complement of several modes.
/// (The `1:0` modes blocked and raked products pad with change neither.)
fn product(block: &Layout, tiler: &Layout) -> Option<Class> {
    if negative(block) {
        return Some(Class::NegativeOffsets);
    }
    if complement_non_injective(block) {
        return Some(Class::NonInjective);
    }
    if block.has_scaled_basis() {
        // The complement of a basis layout as CuTe DSL takes it (cute-rs's, which follows it).
        let n = block.size() * tiler.cosize();
        let comp = panic::catch_unwind(AssertUnwindSafe(|| block.complement(n))).ok()?;
        return inexact_composition(&comp, &modes(tiler)).then_some(Class::InexactComposition);
    }
    let comp = complement(block, &[block.size() * tiler.cosize()]);
    let comp = if comp.is_empty() { vec![(1, 0)] } else { comp };
    if negative_index(&comp, tiler) {
        return Some(Class::NegativeIndex);
    }
    let comp = Layout::from_modes(comp.iter().map(|&(s, d)| Layout::new(s, d)));
    inexact_composition(&comp, &modes(tiler)).then_some(Class::InexactComposition)
}

/// The entries of a flat tuple of integers, `(2,0,1)`.
fn entries_of(s: &str) -> Option<Vec<usize>> {
    let inner = s.strip_prefix('(')?.strip_suffix(')')?;
    inner.split(',').map(|e| e.parse().ok()).collect()
}

fn layout(s: &str) -> Layout {
    s.parse().unwrap_or_else(|e| panic!("unreadable layout {s}: {e}"))
}

/// The class of an ill-posed call, or `None`.
pub fn class(op: &str, a: &[&str]) -> Option<Class> {
    match op {
        "complement" => {
            let l = layout(a[0]);
            if negative(&l) {
                return Some(Class::NegativeOffsets);
            }
            complement_non_injective(&l).then_some(Class::NonInjective)
        }
        "composition" => composition(&layout(a[0]), &layout(a[1])),
        "logical_divide" => divide(&layout(a[0]), &layout(a[1])),
        "zipped_divide" | "tiled_divide" | "flat_divide" => {
            let l = layout(a[0]);
            a[1].split(';').enumerate().find_map(|(i, t)| divide(&l.mode(i), &layout(t)))
        }
        "logical_product" | "blocked_product" | "raked_product" | "zipped_product" | "tiled_product"
        | "flat_product" => product(&layout(a[0]), &layout(a[1])),
        // A blocked product of the block with a compact layout.
        "tile_to_shape" => {
            let block = layout(a[0]);
            if negative(&block) {
                return Some(Class::NegativeOffsets);
            }
            if complement_non_injective(&block) {
                return Some(Class::NonInjective);
            }
            // `blocked_product(block, make_ordered_layout(repeats, order))`.
            let target: Vec<usize> = entries_of(a[1])?;
            let order: Vec<usize> = entries_of(a[2])?;
            let shape = block.static_shape();
            let repeats: Vec<usize> = target
                .iter()
                .enumerate()
                .map(|(i, &t)| {
                    t.div_ceil(if i < shape.rank() { shape.mode(i).flat_leaves().iter().product::<usize>() } else { 1 })
                })
                .collect();
            let tiler = panic::catch_unwind(|| make_ordered_layout(repeats, &order)).ok()?;
            product(&block.pad_to_rank(target.len()), &tiler)
        }
        "left_inverse" => negative(&layout(a[0])).then_some(Class::NegativeOffsets),
        "swizzle_values" => negative(&layout(a[3])).then_some(Class::NegativeOffsets),
        "make_layout_tv" => {
            let (thr, val) = (layout(a[0]), layout(a[1]));
            if negative(&thr) || negative(&val) {
                return Some(Class::NegativeOffsets);
            }
            product(&thr, &val).or_else(|| {
                // `right_inverse(raked_product(thr, val)) ∘ (size(thr), size(val))`.
                let mn = panic::catch_unwind(AssertUnwindSafe(|| raked_product(&thr, &val))).ok()?;
                let tv = [(thr.size(), 1), (val.size(), thr.size() as i64)];
                inexact_composition(&mn.right_inverse(), &tv).then_some(Class::InexactComposition)
            })
        }
        "max_common_vector" | "max_common_layout" => {
            let (x, y) = (layout(a[0]), layout(a[1]));
            inexact_composition(&x, &modes(&y.right_inverse())).then_some(Class::InexactComposition)
        }
        "recast_layout" => {
            let (new, old): (usize, usize) = (a[0].parse().ok()?, a[1].parse().ok()?);
            let strides: Vec<i64> = modes(&layout(a[2])).into_iter().map(|(_, d)| d).collect();
            if new > old {
                let n = (new / old) as u64;
                strides
                    .iter()
                    .map(|d| d.unsigned_abs())
                    .any(|d| d != 0 && !d.is_multiple_of(n) && !n.is_multiple_of(d))
                    .then_some(Class::RecastIndivisible)
            } else if new < old {
                (!strides.contains(&1)).then_some(Class::RecastNoUnitStride)
            } else {
                None
            }
        }
        _ => None,
    }
}
