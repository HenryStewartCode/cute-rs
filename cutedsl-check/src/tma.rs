// SPDX-License-Identifier: MIT OR Apache-2.0

//! The questions `reference/gen_tma.py` asks CuTe DSL about TMA atoms, asked of cute-rs.
//!
//! A line is `tma.QUERY arch OP DTYPE GMEM SMEM TILER MULTICAST [CTA] => answer`: the atom
//! `make_tiled_tma_atom(OP, tensor of GMEM, SMEM, TILER, MULTICAST)`, made here while a kernel
//! for sm_90a is built, with the global tensor a kernel parameter of layout GMEM. SMEM is a
//! plain layout or `atom:KIND`, the SM90 shared-memory layout atom of KIND tiled to the tiler.
//! OP `RED:KIND` is a reduction store. `i2c.*` lines are im2col atoms (`make_im2col_tma_atom`,
//! sm_90a) and `g4.*` lines gather4 and scatter4 atoms (sm_100a), see [`im2col_answer`] and
//! [`gather_answer`].
//!
//! CuTe DSL's composed layouts swizzle byte addresses, cute-rs's swizzle element offsets: a
//! shared-memory layout is printed with its swizzle restated on bytes, as CuTe DSL prints it.
//! The `desc` and `map` answers are the tensor map cute-rs encodes at a launch, its fields
//! printed as `gen_tma.py` decodes CuTe DSL's (with `$CUTEDSL_CHECK_TMA_DUMP` set, the `map`
//! answers are also appended to that file, for `gen_tma.py --check-ours`). The `ptx` answer lists
//! the TMA instructions of a kernel that issues the atom's first box, compiled with the
//! toolchain (`CUTE_MLIR_OPT`).
//!
//! `frag.*`, `umma.*` and `tmem.*` lines (`gen_tma.py --frag`) are the shared-memory descriptor
//! fragments of warpgroup and tcgen05 MMAs, the tcgen05 accumulator in tensor memory and
//! `make_tmem_copy` over it ([`frag_answer`]).

use std::io::Write;
use std::sync::OnceLock;

use cute_rs::atom::copy::{CopyArgs, CopyAtom, CopyOp};
use cute_rs::cpasync::{self, Im2colOptions};
use cute_rs::nvgpu::MN_Major_Or_K_Major;
use cute_rs::nvgpu::warpgroup::{SmemLayoutAtomKind, make_smem_layout_atom_dtype};
use cute_rs::prelude::*;
use cute_rs::tcgen05::{Ld32x32bOp, MmaNumberOfBlocksInvolved, TMEM_or_SMEM, make_tmem_copy};
use cute_rs::tensor::Ident;
use cute_rs::utils::sm100::{make_smem_layout_a, make_smem_layout_b, make_trivial_tiled_mma};

use crate::ill_posed::Class;
use cute_rs::tensor::SmemLayout;
use cute_rs::tma::TmaDesc;
use cute_rs::{
    BF16, ComposedLayout, F8E4M3FN, F16, IndexExpr, Numeric, Tiler, Toolchain, Tree, alloc_smem, copy_aux,
    tile_to_shape_swizzled_ordered,
};

/// Run `$body` with `$t` the host type of the element type `$d`.
macro_rules! with_type {
    ($d:expr, $t:ident => $body:expr) => {
        match $d {
            DType::F16 => {
                type $t = F16;
                $body
            }
            DType::BF16 => {
                type $t = BF16;
                $body
            }
            DType::F32 => {
                type $t = f32;
                $body
            }
            DType::I8 => {
                type $t = i8;
                $body
            }
            DType::TF32 => {
                type $t = cute_rs::TF32;
                $body
            }
            DType::F8E4M3FN => {
                type $t = F8E4M3FN;
                $body
            }
            DType::I32 => {
                type $t = i32;
                $body
            }
            DType::U32 => {
                type $t = u32;
                $body
            }
            DType::I64 => {
                type $t = i64;
                $body
            }
            DType::U64 => {
                type $t = u64;
                $body
            }
            DType::F64 => {
                type $t = f64;
                $body
            }
            d => panic!("unreadable element type {d:?}"),
        }
    };
}

fn layout(s: &str) -> Layout {
    s.parse().unwrap_or_else(|e| panic!("unreadable layout {s}: {e}"))
}

fn ints(s: &str) -> Vec<usize> {
    let inner = s.strip_prefix('(').and_then(|s| s.strip_suffix(')')).unwrap_or_else(|| panic!("unreadable {s}"));
    inner.split(',').map(|e| e.parse().unwrap_or_else(|e| panic!("unreadable {s}: {e}"))).collect()
}

fn dtype(s: &str) -> DType {
    match s {
        "Float16" => DType::F16,
        "BFloat16" => DType::BF16,
        "Float32" => DType::F32,
        "Int8" => DType::I8,
        "Float8E4M3FN" => DType::F8E4M3FN,
        "TFloat32" => DType::TF32,
        "Int32" => DType::I32,
        "Uint32" => DType::U32,
        "Int64" => DType::I64,
        "Uint64" => DType::U64,
        "Float64" => DType::F64,
        _ => panic!("unreadable element type {s}"),
    }
}

fn kind(s: &str) -> SmemLayoutAtomKind {
    *SmemLayoutAtomKind::ALL
        .iter()
        .find(|k| format!("{k:?}") == s)
        .unwrap_or_else(|| panic!("unreadable layout atom kind {s}"))
}

/// The shared-memory layout of a case: a plain layout, or `atom:KIND` tiled to `tiler` in the
/// mode order `(0, 1)`, as `gen_tma.py` makes it.
fn smem(s: &str, dt: DType, tiler: &[usize]) -> ComposedLayout {
    match s.strip_prefix("atom:") {
        Some(k) => {
            let atom = make_smem_layout_atom_dtype(kind(k), dt);
            tile_to_shape_swizzled_ordered(&atom, IntTuple::from(tiler.to_vec()), &[0, 1])
        }
        None => layout(s).into_composed(),
    }
}

/// A composed layout as CuTe DSL prints it, its swizzle on bytes: `S<3,4,3>o0o(8,64):(64,1)`;
/// with `plain`, a layout with the identity swizzle is printed as its outer layout alone.
fn smem_text(l: &ComposedLayout, bits: usize, plain: bool) -> String {
    match l.swizzle() {
        Some(sw) if plain && sw.is_identity() => l.outer().to_string().replace(' ', ""),
        Some(sw) => format!("{}o{}o{}", sw.to_bytes(bits), l.offset(), l.outer()).replace(' ', ""),
        None => l.to_string().replace(' ', ""),
    }
}

/// Whether a case's global tensor has a byte stride, of a mode of more than one element, that is
/// not a multiple of 16 (see [`Class::TmaStrideNot16`]).
pub fn ill_posed(op: &str, a: &[&str]) -> Option<Class> {
    if !["tma.", "i2c.", "g4."].iter().any(|p| op.starts_with(p)) {
        return None;
    }
    if let Some(kind) = a[1].strip_prefix("RED:")
        && op == "tma.ptx"
        && !reduction_takes(kind, a[2])
    {
        return Some(Class::TmaReductionType);
    }
    let (dt, g) = (dtype(a[2]), layout(a[3]));
    let flat = g.flatten();
    let bytes = |s: i64| s * dt.bits() as i64 / 8;
    (0..flat.rank())
        .filter_map(|i| {
            let m = flat.mode(i);
            let (e, s) = (m.size(), m.stride().as_leaf()?.as_int()?.as_static_signed()?);
            (e > 1 && s != 1).then_some(bytes(s))
        })
        .any(|b| b % 16 != 0)
        .then_some(Class::TmaStrideNot16)
}

/// Whether PTX defines `cp.reduce.async.bulk.tensor`'s reduction `kind` on `dtype` elements (the
/// PTX ISA's table for the instruction): `add` on `.f16`, `.bf16`, `.f32`, `.u32`, `.s32` and
/// `.u64`; `min` and `max` on `.f16`, `.bf16`, `.u32`, `.s32`, `.u64` and `.s64`; `inc` and `dec`
/// on `.u32`; `and`, `or` and `xor` on `.b32` and `.b64`.
fn reduction_takes(kind: &str, dtype: &str) -> bool {
    let types: &[&str] = match kind {
        "ADD" => &["Float16", "BFloat16", "Float32", "Uint32", "Int32", "Uint64"],
        "MIN" | "MAX" => &["Float16", "BFloat16", "Uint32", "Int32", "Uint64", "Int64"],
        "INC" | "DEC" => &["Uint32"],
        _ => &["Uint32", "Int32", "Uint64", "Int64"],
    };
    types.contains(&dtype)
}

/// CuTe DSL's name of a tensor map's data type, as its TMA atoms print it (`tma_format`).
fn format_name(t: cute_rs::tma::TensorMapDataType) -> String {
    match t.name() {
        "uint8" => "U8".into(),
        "uint16" => "U16".into(),
        "uint32" => "U32".into(),
        "int32" => "S32".into(),
        "uint64" => "U64".into(),
        "int64" => "S64".into(),
        "float16" => "F16_RN".into(),
        "float32" => "F32_RN".into(),
        "float64" => "F64_RN".into(),
        "bfloat16" => "BF16_RN".into(),
        "tfloat32" => "TF32_RN".into(),
        other => other.to_string(),
    }
}

/// A coordinate tensor as CuTe DSL prints it: `tensor<(0,0)o(256,128):(1@1,1@0)>`. cute-rs
/// keeps a zero origin as one `0` (the zero of every rank), which is printed here with one
/// entry per global mode, as CuTe DSL's.
fn tensor_text(t: &Tensor<Ident>, modes: usize) -> String {
    let origin = match t.origin() {
        Tree::Leaf(e) if e.as_static() == Some(0) && modes > 1 => format!("({})", vec!["0"; modes].join(",")),
        o => o.to_string(),
    };
    format!("tensor<{origin}o{}>", t.layout()).replace(' ', "")
}

fn statics(v: &[IndexExpr]) -> String {
    let e: Vec<String> = v.iter().map(|e| e.as_static().map_or("?".to_string(), |x| x.to_string())).collect();
    format!("({})", e.join(","))
}

fn major(s: &str) -> MN_Major_Or_K_Major {
    match s {
        "K" => MN_Major_Or_K_Major::K_Major,
        "MN" => MN_Major_Or_K_Major::MN_Major,
        _ => panic!("unreadable major mode {s}"),
    }
}

/// A tensor's swizzle on bytes and its layout, as `gen_tma.py` prints a partition of a swizzled
/// shared-memory tensor (`_` for none): `S<3,4,3>;((64,16),1,4):((64,1),0,16)`.
fn ptr_text<T>(t: &Tensor<T>, bits: usize) -> String {
    let sw = match t.swizzle() {
        Some(sw) if !sw.is_identity() => sw.to_bytes(bits).to_string(),
        _ => "_".to_string(),
    };
    format!("{sw};{}", t.layout()).replace(' ', "")
}

/// The answer to a `frag.*`, `umma.*` or `tmem.*` line, from the MMA atoms and tensors made while
/// a kernel for sm_90a or sm_100a is built.
fn frag_answer(op: &str, a: &[&str]) -> String {
    let (family, q) = op.split_once('.').unwrap_or_else(|| panic!("unknown operation {op}"));
    let mut out = String::new();
    let arch = if family == "frag" { Arch::Sm90a } else { Arch::Sm100a };
    Kernel::builder("frag").target(arch).build(|| {
        out = match family {
            // frag ARCH AB MAJOR_A MAJOR_B N M K KIND: a warpgroup MMA, A and B in shared memory.
            "frag" => {
                let (dt, ma, mb, n, m, kt) = (a[1], a[2], a[3], a[4], a[5].parse::<usize>().unwrap(), a[6]);
                let ab = dtype(dt);
                let spec = match dt {
                    "Float16" | "BFloat16" => {
                        format!("warpgroup.MmaF16BF16Op({dt},Float32,(64,{n},16),SMEM,{ma},{mb})")
                    }
                    "Int8" => format!("warpgroup.MmaI8Op(Int8,Int8,Int32,(64,{n},32),SMEM,{ma},{mb})"),
                    _ => format!("warpgroup.MmaF8Op({dt},{dt},Float32,(64,{n},32),SMEM,{ma},{mb})"),
                };
                let tm = make_tiled_mma(crate::atoms::mma_op(&spec), Layout::col_major((m / 64, 1, 1)));
                let thr = tm.create_mma_thread_view(0);
                let (w, mj, rows) = match q {
                    "part_A" | "desc_A" => ("A", ma, m),
                    _ => ("B", mb, n.parse().unwrap()),
                };
                let atom = make_smem_layout_atom_dtype(kind(&format!("{mj}_{}", a[7])), ab);
                let lay = tile_to_shape_swizzled_ordered(&atom, (rows, kt.parse::<usize>().unwrap(), 2), &[0, 1, 2]);
                with_type!(ab, T => {
                    let st = make_smem_tensor_aligned::<T>(lay, 1024);
                    let part = if w == "A" { thr.create_thread_view_a(&st) } else { thr.create_thread_view_b(&st) };
                    match q {
                        "part_A" | "part_B" => ptr_text(&part, ab.bits()),
                        "desc_A" => tm.make_fragment_a(&part).layout().to_string(),
                        "desc_B" => tm.make_fragment_b(&part).layout().to_string(),
                        _ => panic!("unknown operation {op}"),
                    }
                })
            }
            // umma ARCH AB MAJOR_A MAJOR_B (M,N): a tcgen05 MMA from make_trivial_tiled_mma.
            "umma" => {
                let (ab, mn) = (dtype(a[1]), ints(a[4]));
                let tm = make_trivial_tiled_mma(
                    ab,
                    ab,
                    major(a[2]),
                    major(a[3]),
                    DType::F32,
                    MmaNumberOfBlocksInvolved::ONE,
                    (mn[0], mn[1]),
                    TMEM_or_SMEM::SMEM,
                );
                let tiler = (mn[0], mn[1], 4 * tm.tile_size(2));
                let lay = |w: &str| {
                    if w == "A" {
                        make_smem_layout_a(&tm, tiler, ab, 2, None)
                    } else {
                        make_smem_layout_b(&tm, tiler, ab, 2, None)
                    }
                };
                with_type!(ab, T => match q {
                    "smem_A" => smem_text(&lay("A"), ab.bits(), false),
                    "smem_B" => smem_text(&lay("B"), ab.bits(), false),
                    "desc_A" => tm.make_fragment_a(&make_smem_tensor_aligned::<T>(lay("A"), 1024)).layout().to_string(),
                    "desc_B" => tm.make_fragment_b(&make_smem_tensor_aligned::<T>(lay("B"), 1024)).layout().to_string(),
                    "acc" => tm.make_fragment_c::<f32>(&tm.partition_shape_c((mn[0], mn[1]))).layout().to_string(),
                    _ => panic!("unknown operation {op}"),
                })
            }
            // tmem ARCH (M,N) REPETITION SUBTILES [TID]: make_tmem_copy over the accumulator.
            "tmem" => {
                let (mn, sub) = (ints(a[1]), a[3].parse::<usize>().unwrap());
                let tm = make_trivial_tiled_mma(
                    DType::F16,
                    DType::F16,
                    MN_Major_Or_K_Major::K_Major,
                    MN_Major_Or_K_Major::K_Major,
                    DType::F32,
                    MmaNumberOfBlocksInvolved::ONE,
                    (mn[0], mn[1]),
                    TMEM_or_SMEM::SMEM,
                );
                let acc = tm.make_fragment_c::<f32>(&tm.partition_shape_c((mn[0], mn[1])));
                let acc_mma = acc.layout().mode(0);
                let epi = ((acc_mma.mode(0).size(), acc_mma.mode(1).size() / sub),);
                let acc_epi = zipped_divide(&acc, epi);
                let atom = make_copy_atom::<f32>(Ld32x32bOp::new(crate::atoms::repetition(a[2])));
                let tc = make_tmem_copy(&atom, &acc_epi.slice((.., 0)));
                let tid = || a[4].parse::<i64>().unwrap();
                match q {
                    "tv" => tc.layout_tv_tiled().to_string(),
                    "tiler" => crate::atoms::tiler_text(tc.tiler_mn()),
                    "part_S" => tc.copy_thread_view(tid()).create_source_view_for_thread(&acc_epi).layout().to_string(),
                    "part_D" => {
                        let c = make_tensor(0usize, Layout::col_major((mn[0], mn[1])));
                        let g = zipped_divide(&tm.create_mma_thread_view(0).create_thread_view_c(&c), epi);
                        crate::atoms::tensor_text(&tc.copy_thread_view(tid()).create_destination_view_for_thread(&g))
                    }
                    _ => panic!("unknown operation {op}"),
                }
            }
            _ => panic!("unknown operation {op}"),
        }
        .replace(' ', "");
    });
    out
}

/// A tensor map's fields as `gen_tma.py` decodes CuTe DSL's (`map` lines), names as the driver's
/// enums have them.
fn desc_text(d: &TmaDesc) -> String {
    let r = d.rank as usize;
    let list = |v: Vec<String>| format!("({})", v.join(","));
    let nums = |v: &[u64]| list(v.iter().map(|x| x.to_string()).collect());
    let mut s = format!(
        "mode={};type={};rank={r};dims={};strides={}",
        if d.im2col.is_some() { "im2col" } else { "tile" },
        d.data_type.name(),
        nums(&d.global_dims[..r]),
        nums(&d.global_strides[..r.saturating_sub(1)]),
    );
    match &d.im2col {
        Some(p) => {
            let n = r.saturating_sub(2);
            let ints = |v: &[i32]| list(v.iter().map(|x| x.to_string()).collect());
            s += &format!(
                ";lower={};upper={};channels={};pixels={}",
                ints(&p.lower_corner[..n]),
                ints(&p.upper_corner[..n]),
                p.channels_per_pixel,
                p.pixels_per_column
            );
        }
        None => s += &format!(";box={}", list(d.box_dims[..r].iter().map(|x| x.to_string()).collect())),
    }
    s + &format!(
        ";estrides={};interleave={};swizzle={};l2={};oob={}",
        list(d.element_strides[..r].iter().map(|x| x.to_string()).collect()),
        d.interleave.name(),
        d.swizzle.name(),
        d.l2_promotion.name(),
        d.oob_fill.name()
    )
}

/// The descriptor an atom's launch encodes (at an aligned address; the extents are static).
fn atom_desc(spec: &cute_rs::tma::TmaDescSpec) -> TmaDesc {
    spec.evaluate(1 << 20, &|_| None).unwrap_or_else(|e| panic!("{e}"))
}

/// The TMA instructions of a PTX text as `gen_tma.py` lists CuTe DSL's: each mnemonic with the
/// number of entries of each brace operand, and how often it appears, in order.
fn ptx_text(ptx: &str) -> String {
    let mut seen: Vec<(String, usize)> = Vec::new();
    for line in ptx.lines().map(str::trim) {
        let is_tma = ["cp.async.bulk.tensor.", "cp.reduce.async.bulk.tensor.", "cp.async.bulk.prefetch.tensor."]
            .iter()
            .any(|p| line.starts_with(p));
        let Some((mnemonic, operands)) = line.split_once(char::is_whitespace).filter(|_| is_tma) else { continue };
        let counts: Vec<String> = operands
            .split('{')
            .skip(1)
            .map(|b| b.split('}').next().unwrap_or("").split(',').count().to_string())
            .collect();
        let key = format!("{mnemonic}{{{}}}", counts.join(","));
        match seen.iter_mut().find(|(k, _)| *k == key) {
            Some((_, n)) => *n += 1,
            None => seen.push((key, 1)),
        }
    }
    if seen.is_empty() {
        return "NONE".to_string();
    }
    seen.iter().map(|(k, n)| format!("{k}x{n}")).collect::<Vec<_>>().join(";")
}

/// The PTX of `kernel` for `arch`, as [`ptx_text`] lists its TMA instructions.
fn kernel_ptx(kernel: &Kernel, arch: Arch) -> String {
    static TOOLCHAIN: OnceLock<Option<Toolchain>> = OnceLock::new();
    let tc = TOOLCHAIN.get_or_init(Toolchain::discover).as_ref().expect("no mlir-opt found (set CUTE_MLIR_OPT)");
    ptx_text(&kernel.compile_ptx(tc, arch).unwrap_or_else(|e| panic!("{e}")))
}

/// Append a `map` answer to `$CUTEDSL_CHECK_TMA_DUMP`, for `gen_tma.py --check-ours`.
fn dump(op: &str, a: &[&str], ours: &str) {
    if let Ok(path) = std::env::var("CUTEDSL_CHECK_TMA_DUMP") {
        let line = format!("{op}\t{}\t{ours}\n", a.join("\t"));
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&path) {
            let _ = f.write_all(line.as_bytes());
        }
    }
}

/// `(None, 0, ..., 0)`: the first box of every rest mode of a partitioned tensor.
fn first_box<T>(t: &Tensor<T>) -> Tensor<T> {
    let mut c = vec![Tree::Leaf(None)];
    c.extend((1..t.layout().rank()).map(|_| Tree::Leaf(Some(IndexExpr::Static(0)))));
    t.slice(Tree::Branch(c))
}

/// Issue the copy of `atom` between the global box `g` and shared memory `s` as `gen_tma.py`'s
/// kernels do: a store, or a load on an mbarrier (multicast to all `mc` CTAs).
fn issue<T: Numeric>(atom: &CopyAtom<T>, g: &Tensor<Ident>, s: &Tensor<T>, store: bool, multicast: bool, mc: usize) {
    if store {
        copy(atom, s, g);
    } else {
        let mbar = alloc_smem::<u64>(1, 8);
        let args = CopyArgs::new().tma_bar_ptr(&mbar);
        let args = if multicast { args.mcast_mask(((1u32 << mc) - 1) as i16) } else { args };
        copy_with(atom, g, s, args);
    }
}

/// The parts of an answer that are the same for every family.
fn common_answer<T: Numeric>(q: &str, atom: &CopyAtom<T>, s: &ComposedLayout, plain: bool) -> Option<String> {
    let bits = T::DTYPE.bits();
    let tma = atom.tma_info().expect("a TMA atom");
    Some(match q {
        // The bits of the whole box (of which each CTA of a multicast loads its share).
        "type" => {
            format!("{};{};{}", atom.layout_src_tv().size() * bits, tma.tma_gbasis(), format_name(tma.spec().data_type))
        }
        "smem" => smem_text(s, bits, plain),
        "tv_src" => atom.layout_src_tv().to_string(),
        "tv_dst" => atom.layout_dst_tv().to_string(),
        "map" => desc_text(&atom_desc(tma.spec())),
        _ => return None,
    })
}

/// cute-rs's answer to one recorded line, as `gen_tma.py` writes CuTe DSL's.
pub fn answer(op: &str, a: &[&str]) -> String {
    let out = match op.split_once('.').map(|(f, _)| f) {
        Some("tma") => tile_answer(op, a),
        Some("i2c") => im2col_answer(op, a),
        Some("g4") => gather_answer(op, a),
        _ => return frag_answer(op, a),
    }
    .replace(' ', "");
    if op.ends_with(".map") {
        dump(op, a, &out);
    }
    out
}

/// `tma.QUERY arch OP DTYPE GMEM SMEM TILER MULTICAST [CTA]`: a tiled TMA atom (OP `G2S`,
/// `G2S_MC`, `S2G` or `RED:KIND`).
fn tile_answer(op: &str, a: &[&str]) -> String {
    let q = op.strip_prefix("tma.").unwrap_or_else(|| panic!("unknown operation {op}"));
    let (copy_op, dt, gmem, tiler, mc) = (a[1], dtype(a[2]), layout(a[3]), ints(a[5]), a[6].parse::<usize>().unwrap());
    let cta: usize = a.get(7).map_or(0, |c| c.parse().expect("a CTA"));
    let bits = dt.bits();
    let s = smem(a[4], dt, &tiler);
    let cop: CopyOp = match copy_op {
        "G2S" => cpasync::CopyBulkTensorTileG2SOp::default().into(),
        "G2S_MC" => cpasync::CopyBulkTensorTileG2SMulticastOp::default().into(),
        "S2G" => cpasync::CopyBulkTensorTileS2GOp.into(),
        r => match r.strip_prefix("RED:") {
            Some(kind) => cpasync::CopyReduceBulkTensorTileS2GOp { reduction_kind: reduction(kind) }.into(),
            None => panic!("unreadable operation {copy_op}"),
        },
    };
    let store = copy_op == "S2G" || copy_op.starts_with("RED:");
    let mut out = String::new();
    let kernel = Kernel::builder("tma").target(Arch::Sm90a).build(|| {
        out = with_type!(dt, T => {
            let g = param_tensor_aligned::<T>("g", gmem.clone(), 16);
            let tile = Tiler::from(&IntTuple::from(tiler.clone()));
            let info = cpasync::make_tiled_tma_atom(cop, &g, s.clone(), tile, mc);
            let (atom, tma_tensor) = (info.atom, info.tma_tensor);
            let partition = |cta: usize| {
                let rank = tiler.len();
                let buffer = make_smem_tensor_aligned::<T>(s.clone(), 1024);
                let all = Tree::Branch(vec![Tree::Leaf(None); gmem.rank()]);
                let tiles = local_tile(&tma_tensor, Tiler::from(&IntTuple::from(tiler.clone())), all);
                cpasync::tma_partition(
                    &atom,
                    cta,
                    &Layout::col_major(mc),
                    &buffer.group_modes(0, rank),
                    &tiles.group_modes(0, rank),
                )
            };
            match common_answer(q, &atom, &s, !a[4].starts_with("atom:")) {
                Some(x) => x,
                None => match q {
                    "tensor" => tensor_text(&tma_tensor, gmem.rank()),
                    "part_s" => smem_text(&partition(cta).0.composed_layout(), bits, true),
                    "part_g" => partition(cta).1.layout().to_string(),
                    // The data type is left out: `type` compares it by name.
                    "desc" => {
                        let spec = atom.tma_info().expect("a TMA atom").spec();
                        format!(
                            "rank={};dims={};strides={};box=({});swizzle={}",
                            spec.global_dims.len(),
                            statics(&spec.global_dims),
                            statics(&spec.global_strides),
                            spec.box_dims.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(","),
                            spec.swizzle.code()
                        )
                    }
                    "ptx" => {
                        let (ts, tg) = partition(0);
                        issue(&atom, &first_box(&tg), &ts, store, copy_op == "G2S_MC", mc);
                        String::new()
                    }
                    _ => panic!("unknown operation {op}"),
                },
            }
        });
    });
    if q == "ptx" { kernel_ptx(&kernel, Arch::Sm90a) } else { out }
}

fn reduction(kind: &str) -> cpasync::ReductionKind {
    use cpasync::ReductionKind as R;
    match kind {
        "ADD" => R::ADD,
        "MIN" => R::MIN,
        "MAX" => R::MAX,
        "INC" => R::INC,
        "DEC" => R::DEC,
        "AND" => R::AND,
        "OR" => R::OR,
        "XOR" => R::XOR,
        _ => panic!("unreadable reduction {kind}"),
    }
}

/// `lc=(..);uc=(..);lp=..;up=..;st=..;ls=..;ss=..` (`-` for none) as the im2col options.
fn im2col_options(s: &str, mc: usize) -> Im2colOptions {
    let mut o = Im2colOptions::new().num_multicast(mc);
    if s == "-" {
        return o;
    }
    for kv in s.split(';') {
        let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("unreadable im2col arguments {s}"));
        let inner = v.strip_prefix('(').and_then(|v| v.strip_suffix(')')).unwrap_or(v);
        let v: Vec<i32> =
            inner.split(',').map(|e| e.parse().unwrap_or_else(|e| panic!("unreadable {s}: {e}"))).collect();
        let slot = match k {
            "lc" => &mut o.lower_corner_whd,
            "uc" => &mut o.upper_corner_whd,
            "lp" => &mut o.lower_padding_whd,
            "up" => &mut o.upper_padding_whd,
            "st" => &mut o.stride_whd,
            "ls" => &mut o.lower_srt,
            "ss" => &mut o.stride_srt,
            _ => panic!("unreadable im2col arguments {s}"),
        };
        *slot = Some(v);
    }
    o
}

/// `i2c.QUERY arch OP DTYPE GMEM SMEM TILER MULTICAST ARGS [CTA]`: an im2col TMA atom (OP
/// `G2S`, `G2S_MC` or `S2G`) of an activation tensor `((w, h[, d], n), c)`.
fn im2col_answer(op: &str, a: &[&str]) -> String {
    let q = op.strip_prefix("i2c.").unwrap_or_else(|| panic!("unknown operation {op}"));
    let (copy_op, dt, gmem, tiler, mc) = (a[1], dtype(a[2]), layout(a[3]), ints(a[5]), a[6].parse::<usize>().unwrap());
    let options = im2col_options(a[7], mc);
    let cta: usize = a.get(8).map_or(0, |c| c.parse().expect("a CTA"));
    let bits = dt.bits();
    let s = smem(a[4], dt, &tiler);
    let cop: CopyOp = match copy_op {
        "G2S" => cpasync::CopyBulkTensorIm2ColG2SOp::default().into(),
        "G2S_MC" => cpasync::CopyBulkTensorIm2ColG2SMulticastOp::default().into(),
        "S2G" => cpasync::CopyBulkTensorIm2ColS2GOp.into(),
        _ => panic!("unreadable operation {copy_op}"),
    };
    let mut out = String::new();
    let kernel = Kernel::builder("i2c").target(Arch::Sm90a).build(|| {
        out = with_type!(dt, T => {
            let g = param_tensor_aligned::<T>("x", gmem.clone(), 16);
            let tile = Tiler::from(&IntTuple::from(tiler.clone()));
            let info = cpasync::make_im2col_tma_atom(cop, &g, s.clone(), tile, &options);
            let (atom, tma_tensor) = (info.atom, info.tma_tensor);
            let partition = |cta: usize| {
                let buffer = make_smem_tensor_aligned::<T>(s.clone(), 1024);
                let all = Tree::Branch(vec![Tree::Leaf(None); tma_tensor.layout().rank()]);
                let tiles = local_tile(&tma_tensor, Tiler::from(&IntTuple::from(tiler.clone())), all);
                cpasync::tma_partition(&atom, cta, &Layout::col_major(mc), &buffer.group_modes(0, 2), &tiles.group_modes(0, 2))
            };
            match common_answer(q, &atom, &s, !a[4].starts_with("atom:")) {
                Some(x) => x,
                None => match q {
                    "tensor" => crate::atoms::tensor_text(&tma_tensor),
                    "part_s" => smem_text(&partition(cta).0.composed_layout(), bits, true),
                    "part_g" => crate::atoms::tensor_text(&partition(cta).1),
                    "ptx" => {
                        let (ts, tg) = partition(0);
                        issue(&atom, &first_box(&tg), &ts, copy_op == "S2G", copy_op == "G2S_MC", mc);
                        String::new()
                    }
                    _ => panic!("unknown operation {op}"),
                },
            }
        });
    });
    if q == "ptx" { kernel_ptx(&kernel, Arch::Sm90a) } else { out }
}

/// `g4.QUERY arch OP DTYPE GMEM INDEX SMEM TILER MULTICAST [CTA]`: a gather4 load (OP `G2S`,
/// `G2S_MC`) or scatter4 store (`S2G`) of a 2-D tensor, rows from an Int32 index tensor of
/// layout INDEX.
fn gather_answer(op: &str, a: &[&str]) -> String {
    let q = op.strip_prefix("g4.").unwrap_or_else(|| panic!("unknown operation {op}"));
    let (copy_op, dt, gmem, index, tiler) = (a[1], dtype(a[2]), layout(a[3]), layout(a[4]), ints(a[6]));
    let mc = a[7].parse::<usize>().unwrap();
    let cta: usize = a.get(8).map_or(0, |c| c.parse().expect("a CTA"));
    let bits = dt.bits();
    let s = smem(a[5], dt, &tiler);
    let cop: CopyOp = match copy_op {
        "G2S" => cpasync::CopyBulkTensor2DGather4G2SOp::default().into(),
        "G2S_MC" => cpasync::CopyBulkTensor2DGather4G2SMulticastOp::default().into(),
        "S2G" => cpasync::CopyBulkTensor2DScatter4S2GOp.into(),
        _ => panic!("unreadable operation {copy_op}"),
    };
    let mut out = String::new();
    let kernel = Kernel::builder("g4").target(Arch::Sm100a).build(|| {
        out = with_type!(dt, T => {
            let g = param_tensor_aligned::<T>("a", gmem.clone(), 16);
            let idx = global_parameter_tensor::<i32>("idx", index.clone());
            let options = cpasync::TmaAtomOptions::new().gmem_coord_tensor(&idx);
            let tile = Tiler::from(&IntTuple::from(tiler.clone()));
            let info = cpasync::make_tiled_tma_atom_with(cop, &g, s.clone(), tile.clone(), mc, &options);
            let (atom, tma_tensor) = (info.atom, info.tma_tensor);
            let partition = |cta: usize| {
                let buffer = make_smem_tensor_aligned::<T>(s.clone(), 1024);
                // cute-rs's tma_partition takes the tile's modes grouped into one, as for a
                // tiled atom; CuTe DSL's takes the 2-D tiles of a gather4 atom as they are.
                cpasync::tma_partition_indexed(
                    &atom,
                    cta,
                    &Layout::col_major(mc),
                    &buffer.group_modes(0, 2),
                    &local_tile(&tma_tensor, tile.clone(), (0, 0)).group_modes(0, 2),
                    &local_tile(&idx, tile.clone(), (0, 0)).group_modes(0, 2),
                )
            };
            match common_answer(q, &atom, &s, !a[5].starts_with("atom:")) {
                Some(x) => x,
                None => match q {
                    "tensor" => tensor_text(&tma_tensor, gmem.rank()),
                    "part_s" => smem_text(&partition(cta).0.composed_layout(), bits, true),
                    "part_g" => partition(cta).1.layout().to_string(),
                    "part_i" => partition(cta).2.layout().to_string(),
                    "ptx" => {
                        let (ts, tg, ti) = partition(0);
                        let (ts, tg, ti) = (first_box(&ts), first_box(&tg), first_box(&ti));
                        if copy_op == "S2G" {
                            copy_aux(&atom, (&ts, &[]), (&tg, &[(&ti).into()]), CopyArgs::new());
                        } else {
                            let mbar = alloc_smem::<u64>(1, 8);
                            let args = CopyArgs::new().tma_bar_ptr(&mbar);
                            let args =
                                if copy_op == "G2S_MC" { args.mcast_mask(((1u32 << mc) - 1) as i16) } else { args };
                            copy_aux(&atom, (&tg, &[(&ti).into()]), (&ts, &[]), args);
                        }
                        String::new()
                    }
                    _ => panic!("unknown operation {op}"),
                },
            }
        });
    });
    if q == "ptx" { kernel_ptx(&kernel, Arch::Sm100a) } else { out }
}
