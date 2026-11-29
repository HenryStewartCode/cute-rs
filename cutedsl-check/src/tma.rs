// SPDX-License-Identifier: MIT OR Apache-2.0

//! The questions `reference/gen_tma.py` asks CuTe DSL about TMA atoms, asked of cute-rs.
//!
//! A line is `tma.QUERY arch OP DTYPE GMEM SMEM TILER MULTICAST [CTA] => answer`: the atom
//! `make_tiled_tma_atom(OP, tensor of GMEM, SMEM, TILER, MULTICAST)`, made here while a kernel
//! for sm_90a is built, with the global tensor a kernel parameter of layout GMEM. SMEM is a
//! plain layout or `atom:KIND`, the SM90 shared-memory layout atom of KIND tiled to the tiler.
//!
//! CuTe DSL's composed layouts swizzle byte addresses, cute-rs's swizzle element offsets: a
//! shared-memory layout is printed with its swizzle restated on bytes, as CuTe DSL prints it.
//! The `desc` answer is the tensor map cute-rs encodes at a launch, its fields printed as
//! `gen_tma.py` decodes CuTe DSL's.
//!
//! `frag.*`, `umma.*` and `tmem.*` lines (`gen_tma.py --frag`) are the shared-memory descriptor
//! fragments of warpgroup and tcgen05 MMAs, the tcgen05 accumulator in tensor memory and
//! `make_tmem_copy` over it ([`frag_answer`]).

use cute::cpasync;
use cute::nvgpu::OperandMajorMode;
use cute::nvgpu::warpgroup::{SmemLayoutAtomKind, make_smem_layout_atom_dtype};
use cute::prelude::*;
use cute::tcgen05::{CtaGroup, Ld32x32bOp, OperandSource, make_tmem_copy};
use cute::tensor::Ident;
use cute::utils::sm100::{make_smem_layout_a, make_smem_layout_b, make_trivial_tiled_mma};

use crate::ill_posed::Class;
use cute::tensor::SmemLayout;
use cute::{BF16, ComposedLayout, F8E4M3FN, F16, IndexExpr, Tiler, Tree, tile_to_shape_swizzled_ordered};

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
                type $t = cute::TF32;
                $body
            }
            DType::F8E4M3FN => {
                type $t = F8E4M3FN;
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
    if !op.starts_with("tma.") {
        return None;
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

/// CuTe DSL's name of a tensor map's data type, as its TMA atoms print it (`tma_format`).
fn format_name(t: cute::tma::TensorMapDataType) -> String {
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

fn major(s: &str) -> OperandMajorMode {
    match s {
        "K" => OperandMajorMode::K,
        "MN" => OperandMajorMode::MN,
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
                let thr = tm.get_slice(0);
                let (w, mj, rows) = match q {
                    "part_A" | "desc_A" => ("A", ma, m),
                    _ => ("B", mb, n.parse().unwrap()),
                };
                let atom = make_smem_layout_atom_dtype(kind(&format!("{mj}_{}", a[7])), ab);
                let lay = tile_to_shape_swizzled_ordered(&atom, (rows, kt.parse::<usize>().unwrap(), 2), &[0, 1, 2]);
                with_type!(ab, T => {
                    let st = make_smem_tensor_aligned::<T>(lay, 1024);
                    let part = if w == "A" { thr.partition_a(&st) } else { thr.partition_b(&st) };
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
                    CtaGroup::ONE,
                    (mn[0], mn[1]),
                    OperandSource::SMEM,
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
                    OperandMajorMode::K,
                    OperandMajorMode::K,
                    DType::F32,
                    CtaGroup::ONE,
                    (mn[0], mn[1]),
                    OperandSource::SMEM,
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
                    "part_S" => tc.get_slice(tid()).partition_s(&acc_epi).layout().to_string(),
                    "part_D" => {
                        let c = make_tensor(0usize, Layout::col_major((mn[0], mn[1])));
                        let g = zipped_divide(&tm.get_slice(0).partition_c(&c), epi);
                        crate::atoms::tensor_text(&tc.get_slice(tid()).partition_d(&g))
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

/// cute-rs's answer to one recorded line, as `gen_tma.py` writes CuTe DSL's.
pub fn answer(op: &str, a: &[&str]) -> String {
    if !op.starts_with("tma.") {
        return frag_answer(op, a);
    }
    let q = op.strip_prefix("tma.").unwrap_or_else(|| panic!("unknown operation {op}"));
    let (copy, dt, gmem, tiler, mc) = (a[1], dtype(a[2]), layout(a[3]), ints(a[5]), a[6].parse::<usize>().unwrap());
    let cta: usize = a.get(7).map_or(0, |c| c.parse().expect("a CTA"));
    let bits = dt.bits();
    let s = smem(a[4], dt, &tiler);
    let mut out = String::new();
    Kernel::builder("tma").target(Arch::Sm90a).build(|| {
        out = with_type!(dt, T => {
            let g = param_tensor_aligned::<T>("g", gmem.clone(), 16);
            let tile = Tiler::from(&IntTuple::from(tiler.clone()));
            let info = match copy {
                "G2S" => cpasync::make_tiled_tma_atom(cpasync::CopyBulkTensorTileG2SOp::default(), &g, s.clone(), tile, 1),
                "G2S_MC" => cpasync::make_tiled_tma_atom(
                    cpasync::CopyBulkTensorTileG2SMulticastOp::default(), &g, s.clone(), tile, mc,
                ),
                "S2G" => cpasync::make_tiled_tma_atom(cpasync::CopyBulkTensorTileS2GOp, &g, s.clone(), tile, 1),
                _ => panic!("unreadable operation {copy}"),
            };
            let (atom, tma_tensor) = (info.atom, info.tma_tensor);
            let tma = atom.tma_info().expect("a TMA atom");
            let spec = tma.spec();
            match q {
                // The bits of the whole box (of which each CTA of a multicast loads its share).
                "type" => {
                    let box_bits = atom.layout_src_tv().size() * bits;
                    format!("{box_bits};{};{}", tma.tma_gbasis(), format_name(spec.data_type)).replace(' ', "")
                }
                "smem" => smem_text(&s, bits, !a[4].starts_with("atom:")),
                "tv_src" => atom.layout_src_tv().to_string(),
                "tv_dst" => atom.layout_dst_tv().to_string(),
                "tensor" => tensor_text(&tma_tensor, gmem.rank()),
                "part_s" | "part_g" => {
                    let rank = tiler.len();
                    let buffer = make_smem_tensor_aligned::<T>(s.clone(), 1024);
                    let all = Tree::Branch(vec![Tree::Leaf(None); gmem.rank()]);
                    let tiles = local_tile(&tma_tensor, Tiler::from(&IntTuple::from(tiler.clone())), all);
                    let (ts, tg) = cpasync::tma_partition(
                        &atom,
                        cta,
                        &Layout::col_major(mc),
                        &buffer.group_modes(0, rank),
                        &tiles.group_modes(0, rank),
                    );
                    if q == "part_s" { smem_text(&ts.composed_layout(), bits, true) } else { tg.layout().to_string() }
                }
                // The data type is left out: the tensor map's own code for it is not the driver
                // API's for every type (BFloat16 is 10 in CuTe DSL's tensor maps, 9 in the API),
                // and `type` compares it by name.
                "desc" => format!(
                    "rank={};dims={};strides={};box=({});swizzle={}",
                    spec.global_dims.len(),
                    statics(&spec.global_dims),
                    statics(&spec.global_strides),
                    spec.box_dims.iter().map(|b| b.to_string()).collect::<Vec<_>>().join(","),
                    spec.swizzle.code()
                ),
                _ => panic!("unknown operation {op}"),
            }
        })
        .replace(' ', "");
    });
    out
}
