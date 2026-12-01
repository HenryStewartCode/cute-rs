#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record what NVIDIA CuTe DSL's TMA atoms are, for `cutedsl-check tma`.

    python gen_tma.py OUT.tsv [--words WORDS.txt] [--cases FROM:TO] [--only FAMILY] [-j N] [--driver]
    python gen_tma.py --frag OUT.tsv
    python gen_tma.py --check-ours DUMP.tsv --words WORDS.txt
    python gen_tma.py --bits

Needs the `nvidia-cutlass-dsl` package (4.8.1 was used), PyTorch and a CUDA GPU
of any architecture (the global tensors are PyTorch tensors on it). Each case
is a TMA atom for a global tensor, a shared-memory layout, a CTA tiler and a
multicast factor, traced with `CUTE_DSL_ARCH` and compiled (not launched) with
a kernel that issues it, each case in a process of its own (`-j` at a time)
and with CuTe DSL's file cache off (`CUTE_DSL_DISABLE_FILE_CACHING`: the cache
gives two cases that differ only in a constant of the traced code, such as the
reduction kind, the same compiled function) and a dump directory of its own
(the kept PTX is a file named after the function, which parallel cases would
share).
Three families, each with its own prefix:

* `tma.*` (sm_90a): `cpasync.make_tiled_tma_atom` of a tile load
  (`G2S`), multicast load (`G2S_MC`), store (`S2G`) or reduction store
  (`RED:KIND`, `CopyReduceBulkTensorTileS2GOp(ReductionKind.KIND)`, every
  kind over nine element types);
* `i2c.*` (sm_90a): `cpasync.make_im2col_tma_atom` of an im2col load,
  multicast load or store, for an activation tensor `((w, h[, d], n), c)`;
  the im2col arguments (`lower_corner_whd` ... `stride_srt`) are the
  case's eighth field, `lc=..;uc=..;lp=..;up=..;st=..;ls=..;ss=..` (`-` for a
  store);
* `g4.*` (sm_100a): `make_tiled_tma_atom` of a gather4 load, its multicast
  form or a scatter4 store, with `gmem_coord_tensor` an Int32 tensor of the
  layout in the case's fourth field (one mode broadcast).

One line per question:

* `type`: the atom's `copy_bits` (the bits of the box), `tma_gbasis` (C++
  CuTe's TMA basis: the box extents and the global modes each walks) and
  `tma_format`, as the atom's MLIR type prints them;
* `smem`: the shared-memory layout (for `atom:KIND`, CuTe DSL's
  `make_smem_layout_atom` tiled to the tiler; its swizzle is on bytes);
* `tv_src`, `tv_dst`: the atom's thread-value layouts;
* `tensor`: the TMA tensor (coordinates over the global tensor);
* `part_s CTA`, `part_g CTA` (and for gather4 `part_i CTA`, the index
  tensor's): the layouts `tma_partition` gives the shared-memory tile and the
  tiled TMA tensor for CTA `CTA` of the multicast group (0, and the last one);
* `desc` (`tma.*` only): the fields of the tensor map the first recordings
  compared (rank, extents, byte strides, box, swizzle);
* `map`: every field of the tensor map, decoded with the layout below:
  `mode=tile|im2col;type=..;rank=..;dims=..;strides=..;box=..` (an im2col
  map has `lower=..;upper=..;channels=..;pixels=..` instead of a box)
  `;estrides=..;interleave=..;swizzle=..;l2=..;oob=..`, names as
  `CUtensorMapDataType` and the other driver enums have them;
* `ptx`: the TMA instructions the kernel's PTX issues, each as its mnemonic
  with every modifier and the number of entries of each brace operand (the
  coordinates, and im2col's offsets), with a count: `MNEMONIC{2}x1`.

CuTe DSL encodes a static tensor's map itself, in the host code, so its 128
bytes are constants of the compiled host function; they are read from its IR.
A case whose kernel does not compile with the copy (`ERR` or `CRASH` in
`ptx`) is traced again with a kernel that only prefetches the descriptor, for
the other answers and the map; an im2col case whose copy crashes the static
build has its `ptx` from a build with dynamic extents and strides
(`mark_layout_dynamic`).

Words of the tensor map (`--bits` finds them again with the driver, by changing
one parameter of `cuTensorMapEncodeTiled`/`cuTensorMapEncodeIm2col` at a
time; bits counted from 0, extents, boxes and element strides stored minus
one, strides in units of 16 bytes):

    word 0      the global address
    word 1      bit 0 im2col; bit 1 set by CuTe DSL, not by the driver; bits
                4-6 rank - 1; bits 7-10 the data type (the hardware's code:
                the driver's enum for 0-7, then float32_ftz 8, float64 9,
                bfloat16 10, f416u4_align8b 11, f416u4_align16b 12,
                f416u6_align16b 13; tfloat32 and tfloat32_ftz are float32
                and float32_ftz with bit 16); bits 11-12 the interleave; bits
                13-14 the swizzle (none, 32, 64, 128 bytes); bit 15 the NaN
                out-of-bounds fill; bits 17-18 the L2 promotion; bits 19-20
                the 128-byte swizzle's atom (0, then the driver's 4, 5, 6);
                bit 21 derived by the driver (set for larger tensors); bits
                32-63 stride 1
    word 2      bits 0-31 stride 2; bits 32-63 stride 3
    word 3      bits 0-31 stride 4; bits 32+4k to 35+4k bits 32-35 of
                stride k + 1
    word 4      extents 0 and 1 (32 bits each)
    word 5      extents 2 and 3
    word 6      bits 0-31 extent 4; bits 32+3i to 34+3i element stride i;
                bits 56-63 box 0 (im2col: channels per pixel)
    word 7      tiled: bits 8(i-1) to 8i-1 box i, i = 1 to 4; im2col: the
                lower corners from bit 0 and the upper ones from bit 16, each
                corner 16, 8 or 5 bits (ranks 3, 4 and 5), W first, signed;
                bits 32-41 pixels per column
    word 8      the box's bytes (the driver; CuTe DSL leaves 0)
    word 9      the swizzle's pattern bytes, 16 without one (the driver;
                CuTe DSL leaves 0)

Dimension 0 is the innermost (the TMA order). With `--driver` (a GPU of
compute capability 9.0 or newer) every map read from CuTe DSL is encoded
again by the driver from its decoded fields and the words compared, which
shows whether the decoding accounts for every bit. `--check-ours` does the
same for the maps cute-rs encodes: it reads the `map` answers that
`cutedsl-check tma` writes to `$CUTEDSL_CHECK_TMA_DUMP`, has the driver
encode each (which is what cute-rs does at a launch) and compares the words
with CuTe DSL's from `--words`.

`--frag` records instead, in kernels traced for sm_90a and sm_100a (not
compiled), what hangs off the MMA atoms in shared and tensor memory:

* `frag.part_A`, `frag.desc_A` (and `_B`), sm_90a: for a warpgroup MMA with A
  and B in shared memory (laid out by `make_smem_layout_atom(KIND)` tiled to
  the tile with `tile_to_shape`, swizzled through the pointer), thread 0's
  `partition_A` (the pointer's swizzle on bytes and the layout) and the
  `make_fragment_A` of it: the layout of the tensor of shared-memory matrix
  descriptors.
* `umma.smem_A`, `umma.desc_A` (and `_B`), `umma.acc`, sm_100a: for a tcgen05
  MMA from `make_trivial_tiled_mma`, `make_smem_layout_a/b` of the MMA tile,
  `make_fragment_A` of that tensor, and `make_fragment_C` of
  `partition_shape_C` (the accumulator in tensor memory).
* `tmem.tv`, `tmem.tiler`, `tmem.part_S TID`, `tmem.part_D TID`, sm_100a:
  `make_tmem_copy` of a `Ld32x32bOp` atom over the accumulator's first
  epilogue subtile (the tutorial GEMM's epilogue: the accumulator divided into
  SUBTILES column tiles), its thread-value layout and tiler, and thread TID's
  `partition_S` of the divided accumulator and `partition_D` of the divided
  coordinate tensor `make_tensor(0, (M,N):(1,M))`.

`cutedsl-check tma` replays these files.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

MASK = (1 << 64) - 1


def text(x):
    if isinstance(x, (tuple, list)):
        return "(" + ",".join(text(e) for e in x) + ")"
    return str(x).replace(" ", "")


def lay_text(shape, stride):
    return text(shape) + ":" + text(stride)


def row_major(shape):
    out, s = [], 1
    for e in reversed(shape):
        out.append(s)
        s *= e
    return tuple(reversed(out))


def col_major(shape):
    out, s = [], 1
    for e in shape:
        out.append(s)
        s *= e
    return tuple(out)


# ---- cases ----

BITS = {"Float16": 16, "BFloat16": 16, "Float32": 32, "Int8": 8, "Float8E4M3FN": 8, "Int32": 32, "Uint32": 32,
        "Int64": 64, "Uint64": 64, "Float64": 64}
KINDS = ["INTER", "SW32", "SW64", "SW128"]
CONTIGUOUS = {"INTER": 128, "SW32": 256, "SW64": 512, "SW128": 1024}
REDUCTIONS = ["ADD", "MIN", "MAX", "INC", "DEC", "AND", "OR", "XOR"]


def tma_cases():
    """`tma.*`: (op, element type, (global shape, strides), shared-memory layout, CTA tiler,
    multicast). The shared-memory layout is ("atom", KIND): `warpgroup.make_smem_layout_atom(KIND,
    type)` tiled to the tiler with `tile_to_shape` (order (0, 1)), or (None, shape, stride)."""
    out = []
    for dt in ("Float16", "BFloat16", "Float32", "Int8", "Float8E4M3FN"):
        bits = BITS[dt]
        for kind in KINDS:
            c = CONTIGUOUS[kind] // bits
            for major in ("K", "MN"):
                for (m, k), tm in [((256, 128), 64), ((200, 136), 128), ((1024, 512), 64)]:
                    if major == "K":
                        tile = (tm, max(64, c))
                        gmem = ((m, k), row_major((m, k)))
                    else:
                        tile = (max(64, c), 64)
                        gmem = ((m, k), col_major((m, k)))
                    if tile[0] > m or tile[1] > k:
                        continue
                    out.append(("G2S", dt, gmem, ("atom", f"{major}_{kind}"), tile, 1))
    # Padded strides, batch modes, a 3-D tile, stores and multicast.
    out += [
        ("G2S", "Float16", ((256, 128), (136, 1)), (None, (64, 64), (64, 1)), (64, 64), 1),
        ("G2S", "Float16", ((256, 128), (192, 1)), ("atom", "K_SW128"), (64, 64), 1),
        ("G2S", "Float16", ((256, 128, 4), (128, 1, 32768)), (None, (64, 64), (64, 1)), (64, 64), 1),
        ("G2S", "Float16", ((256, 128, 3), (1, 256, 32768)), ("atom", "MN_SW128"), (64, 64), 1),
        ("G2S", "Float32", ((64, 32, 6), (32, 1, 2048)), (None, (16, 32, 2), (32, 1, 512)), (16, 32, 2), 1),
        ("G2S", "Float16", ((128, 64, 8), (64, 1, 8192)), ("atom", "K_SW128"), (32, 64), 1),
        ("S2G", "Float16", ((256, 128), (128, 1)), (None, (64, 64), (64, 1)), (64, 64), 1),
        ("S2G", "Float32", ((200, 136), (136, 1)), ("atom", "K_SW64"), (32, 64), 1),
        ("S2G", "Float16", ((256, 128, 2), (128, 1, 32768)), ("atom", "K_SW128"), (128, 64), 1),
    ]
    for mc in (2, 4):
        out += [
            ("G2S_MC", "Float16", ((256, 128), (128, 1)), ("atom", "K_SW128"), (64, 64), mc),
            ("G2S_MC", "Float16", ((256, 128), (1, 256)), ("atom", "MN_SW128"), (64, 64), mc),
            ("G2S_MC", "BFloat16", ((512, 256, 2), (256, 1, 131072)), ("atom", "K_SW128"), (128, 64), mc),
            ("G2S_MC", "Float32", ((128, 64), (64, 1)), ("atom", "K_SW64"), (128, 16), mc),
        ]
    # Reduction stores: every kind over nine element types (a 64x64 tile of a 256x128 tensor,
    # 64x32 for 64-bit elements), and a few layouts for the common ones.
    for dt in ("Float16", "BFloat16", "Float32", "Float64", "Int8", "Int32", "Uint32", "Int64", "Uint64"):
        tile = (64, 32) if BITS[dt] == 64 else (64, 64)
        for kind in REDUCTIONS:
            out.append((f"RED:{kind}", dt, ((256, 128), (128, 1)), (None, tile, (tile[1], 1)), tile, 1))
    out += [
        ("RED:ADD", "Float32", ((256, 128), (128, 1)), ("atom", "K_SW128"), (64, 32), 1),
        ("RED:ADD", "Float16", ((200, 136), (136, 1)), ("atom", "K_SW64"), (64, 64), 1),
        ("RED:ADD", "BFloat16", ((256, 128), (1, 256)), ("atom", "MN_SW128"), (64, 64), 1),
        ("RED:MAX", "Float16", ((256, 128, 2), (128, 1, 32768)), ("atom", "K_SW128"), (128, 64), 1),
        ("RED:ADD", "Float32", ((64, 32, 6), (32, 1, 2048)), (None, (16, 32, 2), (32, 1, 512)), (16, 32, 2), 1),
        ("RED:AND", "Int32", ((256, 128), (136, 1)), (None, (64, 64), (64, 1)), (64, 64), 1),
    ]
    return out


def conv_params(filt, lpad, upad, stride, dil):
    """The im2col arguments of a forward convolution, as NVIDIA's convolution example derives
    them (W first)."""
    n = len(filt)
    return {"lc": tuple(-p for p in lpad), "uc": tuple(upad[i] - (filt[i] - 1) * dil[i] for i in range(n)),
            "lp": tuple(lpad), "up": tuple(upad), "st": tuple(stride), "ls": (0,) * n, "ss": tuple(dil)}


def params_text(p):
    if p is None:
        return "-"
    return ";".join(f"{k}={text(p[k])}" for k in ("lc", "uc", "lp", "up", "st", "ls", "ss"))


def act(pix, c, pad=0):
    """An activation tensor ((w, h, d, n), c), channels contiguous, a pixel `c + pad` elements."""
    shape, stride, s = [], [], c + pad
    for e in pix:
        shape.append(e)
        stride.append(s)
        s *= e
    return (tuple(shape), c), (tuple(stride), 1)


def i2c_cases():
    """`i2c.*`: (op, element type, ((pixel shape, C), (pixel strides, 1)), shared-memory layout,
    tiler, multicast, im2col arguments or None)."""
    out = []
    one = lambda n, v: (v,) * n
    for dt in ("Float16", "BFloat16", "Float32", "Int8", "Float8E4M3FN"):
        bits = BITS[dt]
        for kind in KINDS:
            c = CONTIGUOUS[kind] // bits
            ch = max(c, 64 * 8 // bits * 2) if kind == "INTER" else c
            tile = (128, c if kind != "INTER" else 64 * 8 // bits)
            out.append(("G2S", dt, act((16, 16, 2), ch), ("atom", f"K_{kind}"), tile, 1,
                        conv_params((3, 3), one(2, 1), one(2, 1), one(2, 1), one(2, 1))))
    # One, two and three spatial dimensions; ragged and padded pixels; strides, dilation,
    # asymmetric padding, a 1x1 filter.
    f16 = "Float16"
    out += [
        ("G2S", f16, act((64, 4), 64), ("atom", "K_SW128"), (64, 64), 1, conv_params((3,), (1,), (1,), (1,), (1,))),
        ("G2S", f16, act((17, 13, 3), 64), ("atom", "K_SW128"), (128, 64), 1,
         conv_params((3, 3), (1, 1), (1, 1), (1, 1), (1, 1))),
        ("G2S", f16, act((16, 16, 2), 64, pad=8), ("atom", "K_SW128"), (128, 64), 1,
         conv_params((3, 3), (1, 1), (1, 1), (1, 1), (1, 1))),
        ("G2S", f16, act((32, 32, 2), 64), ("atom", "K_SW128"), (128, 64), 1,
         conv_params((3, 3), (1, 1), (1, 1), (2, 2), (1, 1))),
        ("G2S", f16, act((32, 32, 2), 64), ("atom", "K_SW128"), (128, 64), 1,
         conv_params((3, 3), (2, 2), (2, 2), (1, 1), (2, 2))),
        ("G2S", f16, act((16, 16, 2), 128), ("atom", "K_SW128"), (128, 64), 1,
         conv_params((5, 3), (2, 0), (1, 1), (1, 2), (1, 1))),
        ("G2S", f16, act((16, 16, 2), 64), ("atom", "K_SW128"), (128, 64), 1,
         conv_params((1, 1), (0, 0), (0, 0), (1, 1), (1, 1))),
        ("G2S", f16, act((8, 8, 8, 2), 64), ("atom", "K_SW128"), (128, 64), 1,
         conv_params((3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1))),
        ("G2S", f16, act((8, 6, 5, 2), 32), ("atom", "K_SW64"), (64, 32), 1,
         conv_params((3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1))),
        ("G2S", f16, act((16, 16, 2), 64), (None, (128, 64), (64, 1)), (128, 64), 1,
         conv_params((3, 3), (1, 1), (1, 1), (1, 1), (1, 1))),
        ("G2S", f16, act((16, 16, 2), 64), ("atom", "K_SW128"), (64, 64), 1,
         conv_params((3, 3), (1, 1), (1, 1), (1, 1), (1, 1))),
        ("G2S", "BFloat16", act((16, 16, 4), 256), ("atom", "K_SW128"), (256, 64), 1,
         conv_params((3, 3), (1, 1), (1, 1), (1, 1), (1, 1))),
    ]
    for mc in (2, 4):
        out.append(("G2S_MC", f16, act((16, 16, 2), 64), ("atom", "K_SW128"), (128, 64), mc,
                    conv_params((3, 3), (1, 1), (1, 1), (1, 1), (1, 1))))
    # Stores of an output tensor ((q, p, z, n), k).
    out += [
        ("S2G", f16, act((16, 16, 2), 64), ("atom", "K_SW128"), (128, 64), 1, None),
        ("S2G", "Float32", act((16, 16, 2), 64), ("atom", "K_SW128"), (128, 32), 1, None),
        ("S2G", f16, act((8, 8, 8, 2), 64), (None, (64, 64), (64, 1)), (64, 64), 1, None),
        ("S2G", f16, act((64, 4), 128, pad=8), ("atom", "K_SW64"), (64, 32), 1, None),
    ]
    return out


def g4_cases():
    """`g4.*`: (op, element type, (global shape, strides), (index shape, strides), shared-memory
    layout, tiler, multicast). The tensor is (columns, rows) with the columns contiguous, as CuTe
    DSL takes it; the index tensor broadcasts the columns (stride 0) and gives one row per row."""
    out = []
    for dt in ("Float16", "BFloat16", "Float32", "Int8", "Float8E4M3FN"):
        bits = BITS[dt]
        for cols, rows, smem in [(64 * 16 // bits, 8, None), (128 * 8 // bits, 32, "MN_SW128"),
                                 (64 * 8 // bits, 16, "MN_SW64")]:
            n, m = 2 * cols, 4 * rows
            sm = ("atom", smem) if smem else (None, (cols, rows), (1, cols))
            out.append(("G2S", dt, ((n, m), (1, n)), ((n, m), (0, 1)), sm, (cols, rows), 1))
    out += [
        # Ragged rows, a padded row stride, a 4-row tile, a store and multicasts.
        ("G2S", "Float16", ((128, 100), (1, 128)), ((128, 100), (0, 1)), (None, (64, 8), (1, 64)), (64, 8), 1),
        ("G2S", "Float16", ((128, 64), (1, 136)), ((128, 64), (0, 1)), (None, (64, 8), (1, 64)), (64, 8), 1),
        ("G2S", "Float32", ((64, 64), (1, 64)), ((64, 64), (0, 1)), (None, (32, 4), (1, 32)), (32, 4), 1),
        ("S2G", "Float16", ((128, 64), (1, 128)), ((128, 64), (0, 1)), (None, (64, 8), (1, 64)), (64, 8), 1),
        ("S2G", "Float32", ((64, 64), (1, 64)), ((64, 64), (0, 1)), ("atom", "MN_SW128"), (32, 16), 1),
        ("G2S_MC", "Float16", ((128, 64), (1, 128)), ((128, 64), (0, 1)), (None, (64, 8), (1, 64)), (64, 8), 2),
        ("G2S_MC", "Float16", ((128, 64), (1, 128)), ((128, 64), (0, 1)), (None, (64, 8), (1, 64)), (64, 8), 1),
        # Rows contiguous instead (the tensor's mode 1): CuTe DSL's tma_partition refuses it.
        ("G2S", "Float16", ((64, 128), (128, 1)), ((64, 128), (1, 0)), (None, (8, 64), (64, 1)), (8, 64), 1),
    ]
    return out


FAMILIES = {"tma": ("sm_90a", tma_cases), "i2c": ("sm_90a", i2c_cases), "g4": ("sm_100a", g4_cases)}


def smem_text(smem):
    if smem[0] == "atom":
        return "atom:" + smem[1]
    return lay_text(smem[1], smem[2])


def case_args(fam, c):
    if fam == "tma":
        op, dt, (gs, gd), smem, tiler, mc = c
        return [op, dt, lay_text(gs, gd), smem_text(smem), text(tiler), str(mc)]
    if fam == "i2c":
        op, dt, (gs, gd), smem, tiler, mc, p = c
        return [op, dt, lay_text(gs, gd), smem_text(smem), text(tiler), str(mc), params_text(p)]
    op, dt, (gs, gd), (i_s, i_d), smem, tiler, mc = c
    return [op, dt, lay_text(gs, gd), lay_text(i_s, i_d), smem_text(smem), text(tiler), str(mc)]


# ---- tensor maps ----

API_TYPES = ["uint8", "uint16", "uint32", "int32", "uint64", "int64", "float16", "float32", "float64", "bfloat16",
             "float32_ftz", "tfloat32", "tfloat32_ftz", "f416u4_align8b", "f416u4_align16b", "f416u6_align16b"]
# The hardware's code (bits 7-10 of word 1) and bit 16, for each driver type.
HW_TYPES = {(0, 0): "uint8", (1, 0): "uint16", (2, 0): "uint32", (3, 0): "int32", (4, 0): "uint64", (5, 0): "int64",
            (6, 0): "float16", (7, 0): "float32", (8, 0): "float32_ftz", (9, 0): "float64", (10, 0): "bfloat16",
            (7, 1): "tfloat32", (8, 1): "tfloat32_ftz", (11, 0): "f416u4_align8b", (12, 0): "f416u4_align16b",
            (13, 0): "f416u6_align16b"}
INTERLEAVES = ["none", "i16b", "i32b", "?3"]
SWIZZLES = ["none", "s32b", "s64b", "s128b", "s128b_atom_32b", "s128b_atom_32b_flip_8b", "s128b_atom_64b"]
L2S = ["none", "l2_64b", "l2_128b", "l2_256b"]
OOBS = ["none", "nan_request_zero_fma"]
CORNER_BITS = {3: 16, 4: 8, 5: 5}


def signed(v, bits):
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def decode_map(words):
    """The fields of a tensor map from its 16 words (word 0, the address, unused)."""
    w = [int(x) & MASK for x in words]
    f = {"mode": "im2col" if w[1] & 1 else "tile"}
    rank = ((w[1] >> 4) & 7) + 1
    f["type"] = HW_TYPES.get(((w[1] >> 7) & 15, (w[1] >> 16) & 1), "hw%d.%d" % ((w[1] >> 7) & 15, (w[1] >> 16) & 1))
    f["rank"] = rank
    f["dims"] = [((w[4 + i // 2] >> (32 * (i % 2))) & 0xFFFFFFFF) + 1 for i in range(rank)]
    lows = [w[1] >> 32, w[2] & 0xFFFFFFFF, w[2] >> 32, w[3] & 0xFFFFFFFF]
    f["strides"] = [(lows[k] | (((w[3] >> (32 + 4 * k)) & 15) << 32)) << 4 for k in range(rank - 1)]
    if f["mode"] == "tile":
        f["box"] = [(w[6] >> 56) + 1] + [((w[7] >> (8 * (i - 1))) & 0xFF) + 1 for i in range(1, rank)]
    else:
        n, b = rank - 2, CORNER_BITS.get(rank, 16)
        f["lower"] = [signed(w[7] >> (b * i), b) for i in range(n)]
        f["upper"] = [signed(w[7] >> (16 + b * i), b) for i in range(n)]
        f["channels"] = (w[6] >> 56) + 1
        f["pixels"] = ((w[7] >> 32) & 0x3FF) + 1
    f["estrides"] = [((w[6] >> (32 + 3 * i)) & 7) + 1 for i in range(rank)]
    f["interleave"] = INTERLEAVES[(w[1] >> 11) & 3]
    atom = (w[1] >> 19) & 3
    f["swizzle"] = SWIZZLES[((w[1] >> 13) & 3) if atom == 0 else 3 + atom]
    f["l2"] = L2S[(w[1] >> 17) & 3]
    f["oob"] = OOBS[(w[1] >> 15) & 1]
    return f


FIELD_ORDER = ["mode", "type", "rank", "dims", "strides", "box", "lower", "upper", "channels", "pixels", "estrides",
               "interleave", "swizzle", "l2", "oob"]


def map_text(f):
    return ";".join(f"{k}={text(f[k])}" for k in FIELD_ORDER if k in f)


def parse_map(s):
    f = {}
    for kv in s.split(";"):
        k, v = kv.split("=", 1)
        if v.startswith("("):
            inner = v[1:-1]
            f[k] = [int(e) for e in inner.split(",")] if inner else []
        elif k in ("rank", "channels", "pixels"):
            f[k] = int(v)
        else:
            f[k] = v
    return f


class Driver:
    """`cuTensorMapEncodeTiled` and `cuTensorMapEncodeIm2col` through ctypes."""

    def __init__(self):
        import ctypes as C

        self.C = C
        self.cu = C.CDLL("libcuda.so.1")
        assert self.cu.cuInit(0) == 0
        dev, ctx = C.c_int(), C.c_void_p()
        assert self.cu.cuDeviceGet(C.byref(dev), 0) == 0
        assert self.cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev) == 0
        assert self.cu.cuCtxSetCurrent(ctx) == 0

    def encode(self, f, address=1 << 20):
        C = self.C

        def arr(t, v):
            return (t * max(1, len(v)))(*v)

        m = (C.c_uint64 * 16)()
        common_head = (m, C.c_uint(API_TYPES.index(f["type"])), C.c_uint(f["rank"]), C.c_void_p(address),
                       arr(C.c_uint64, f["dims"]), arr(C.c_uint64, f["strides"]))
        tail = (arr(C.c_uint32, f["estrides"]), C.c_uint(INTERLEAVES.index(f["interleave"])),
                C.c_uint(SWIZZLES.index(f["swizzle"])), C.c_uint(L2S.index(f["l2"])), C.c_uint(OOBS.index(f["oob"])))
        if f["mode"] == "tile":
            r = self.cu.cuTensorMapEncodeTiled(*common_head, arr(C.c_uint32, f["box"]), *tail)
        else:
            r = self.cu.cuTensorMapEncodeIm2col(*common_head, arr(C.c_int, f["lower"]), arr(C.c_int, f["upper"]),
                                                C.c_uint(f["channels"]), C.c_uint(f["pixels"]), *tail)
        return r, [int(x) for x in m]


def compare_words(ours, theirs):
    """How a driver encoding `ours` differs from CuTe DSL's words `theirs` (word 0 left out):
    `same`, or the words that differ with their bits; the driver's words 8 and 9 and CuTe DSL's
    bit 1 of word 1 are reported apart (`w8,w9,w1b1`) as they differ in every map."""
    known, other = [], []
    for i in range(1, 16):
        d = (ours[i] ^ theirs[i]) & MASK
        if i == 1 and d & 2:
            known.append("w1b1")
            d &= ~2
        if i in (8, 9) and d and theirs[i] == 0:
            known.append(f"w{i}")
            continue
        if d:
            other.append(f"w{i}:{ours[i]:x}/{theirs[i]:x}")
    return ("same" if not other else "differ " + " ".join(other)) + (" (" + ",".join(known) + ")" if known else "")


def bits_main():
    """Find the tensor map's fields again: encode a base map and change one parameter at a time."""
    d = Driver()
    base = {"mode": "tile", "type": "float16", "rank": 2, "dims": [256, 128], "strides": [512], "box": [64, 64],
            "estrides": [1, 1], "interleave": "none", "swizzle": "none", "l2": "none", "oob": "none"}
    i2c = {"mode": "im2col", "type": "float16", "rank": 4, "dims": [64, 32, 32, 2], "strides": [128, 4096, 131072],
           "lower": [-1, -1], "upper": [-1, -1], "channels": 64, "pixels": 128, "estrides": [1] * 4,
           "interleave": "none", "swizzle": "none", "l2": "none", "oob": "none"}
    for name, b, change in [
        ("type", base, [{"type": t} for t in API_TYPES[:13]]),
        ("rank 3", base, [{"rank": 3, "dims": [256, 128, 4], "strides": [512, 65536], "box": [64, 64, 1],
                           "estrides": [1, 1, 1]}]),
        ("extents", base, [{"dims": [255, 128]}, {"dims": [256, 129]}]),
        ("stride", base, [{"strides": [528]}, {"strides": [1 << 38]}]),
        ("box", base, [{"box": [32, 64]}, {"box": [64, 32]}]),
        ("element strides", base, [{"estrides": [2, 1]}, {"estrides": [1, 8]}]),
        ("interleave", base, [{"rank": 3, "dims": [32, 3, 5], "strides": [64, 192], "box": [8, 2, 3],
                               "estrides": [1, 1, 1], "interleave": "i16b"}]),
        ("swizzle", base, [{"swizzle": s, "box": [16 * (1 << i), 64]} for i, s in enumerate(SWIZZLES[1:3])] +
         [{"swizzle": s} for s in SWIZZLES[3:]]),
        ("l2", base, [{"l2": v} for v in L2S[1:]]),
        ("oob", base, [{"oob": OOBS[1]}]),
        ("corners", i2c, [{"lower": [-2, -1]}, {"upper": [-1, 0]}]),
        ("channels/pixels", i2c, [{"channels": 32}, {"pixels": 256}]),
    ]:
        r0, w0 = d.encode(b)
        for ch in change:
            r, w = d.encode(dict(b, **ch))
            diffs = ", ".join(f"w{i} bits {[k for k in range(64) if (w0[i] ^ w[i]) >> k & 1]}"
                              for i in range(16) if w0[i] != w[i])
            print(f"{name} {ch}: " + (f"error {r}" if r else diffs))


# ---- recording ----

def ir_words(txt):
    """The words stored into each 128-byte, 64-byte aligned stack slot of the host function: the
    tensor maps CuTe DSL encodes. `?` for a word that is not a constant."""
    consts = dict(re.findall(r"(%\d+) = llvm\.mlir\.constant\((-?\d+) : i64\)", txt))
    out = []
    for a in re.findall(r"(%\d+) = llvm\.alloca %\d+ x i64 \{alignment = 64 : i64\}", txt):
        geps = dict(re.findall(r"(%\d+) = llvm\.getelementptr " + re.escape(a) + r"\[0, (\d+)\]", txt))
        w = {}
        for val, ptr in re.findall(r"llvm\.store (%\d+), (%\d+) : i64", txt):
            if ptr in geps:
                w[int(geps[ptr])] = consts.get(val, "?")
        out.append([w.get(k, "0") for k in range(16)])
    return out


def decode(w):
    """The fields the first recordings compared, as `cutedsl-check tma` prints cute-rs's."""
    f = decode_map(w)
    return "rank=%d;dims=%s;strides=%s;box=%s;swizzle=%d" % (f["rank"], text(f["dims"]), text(f["strides"]),
                                                             text(f["box"]), SWIZZLES.index(f["swizzle"]))


def ptx_text(ptx):
    """The TMA instructions of a PTX text: `MNEMONIC{N,...}xCOUNT` in order of first appearance,
    `N` the entries of each brace operand."""
    seen = {}
    for line in ptx.splitlines():
        m = re.match(r"\s*(cp\.(?:reduce\.)?async\.bulk\.(?:prefetch\.)?tensor\.\S+)\s+(.*);", line)
        if not m:
            continue
        braces = re.findall(r"\{([^}]*)\}", m.group(2))
        key = m.group(1) + "{" + ",".join(str(len(b.split(","))) for b in braces) + "}"
        seen[key] = seen.get(key, 0) + 1
    return ";".join(f"{k}x{n}" for k, n in seen.items()) or "NONE"


def run_child(fam, index, variant):
    """Trace and compile one case: `full` with the copy, `nocopy` with a descriptor prefetch
    instead, `dyn` with the copy and dynamic extents and strides (for the PTX alone). Returns the
    answers by question, the map's words and the PTX's TMA instructions."""
    import torch
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync, warpgroup
    from cutlass.cute.runtime import from_dlpack

    c = FAMILIES[fam][1]()[index]
    op, dt_name = c[0], c[1]
    gs, gd = c[2]
    dt = getattr(cutlass, dt_name)
    tdt = {"Float16": torch.float16, "BFloat16": torch.bfloat16, "Float32": torch.float32, "Int8": torch.int8,
           "Float8E4M3FN": torch.uint8, "Int32": torch.int32, "Uint32": torch.int32, "Int64": torch.int64,
           "Uint64": torch.int64, "Float64": torch.float64}[dt_name]
    relabel = dt_name in ("Float8E4M3FN", "Uint32", "Uint64")
    if fam == "i2c":
        gs, gd = tuple(gs[0]) + (gs[1],), tuple(gd[0]) + (gd[1],)
    span = 1 + sum((e - 1) * s for e, s in zip(gs, gd))
    t = torch.zeros(span, dtype=tdt, device="cuda").as_strided(gs, gd)
    if fam == "tma":
        smem_spec, tiler, mc = c[3], c[4], c[5]
    elif fam == "i2c":
        smem_spec, tiler, mc, params = c[3], c[4], c[5], c[6]
    else:
        (i_s, i_d), smem_spec, tiler, mc = c[3], c[4], c[5], c[6]
    copy = variant != "nocopy"
    rank_t = len(tiler)
    # An im2col load's tiler nests the channels, (M, (K,)), as NVIDIA's convolution example has it.
    g_tiler = (tiler[0], (tiler[1],)) if fam == "i2c" and op != "S2G" else tiler
    rest = len(gs)
    rec = {}

    def smem_layout():
        if smem_spec[0] == "atom":
            kind = getattr(warpgroup.SmemLayoutAtomKind, smem_spec[1])
            return cute.tile_to_shape(warpgroup.make_smem_layout_atom(kind, dt), tiler, (0, 1))
        return cute.make_layout(smem_spec[1], stride=smem_spec[2])

    def make_op():
        if op.startswith("RED:"):
            return cpasync.CopyReduceBulkTensorTileS2GOp(getattr(cpasync.ReductionKind, op[4:]))
        names = {"tma": {"G2S": "CopyBulkTensorTileG2SOp", "G2S_MC": "CopyBulkTensorTileG2SMulticastOp",
                         "S2G": "CopyBulkTensorTileS2GOp"},
                 "i2c": {"G2S": "CopyBulkTensorIm2ColG2SOp", "G2S_MC": "CopyBulkTensorIm2ColG2SMulticastOp",
                         "S2G": "CopyBulkTensorIm2ColS2GOp"},
                 "g4": {"G2S": "CopyBulkTensor2DGather4G2SOp", "G2S_MC": "CopyBulkTensor2DGather4G2SMulticastOp",
                        "S2G": "CopyBulkTensor2DScatter4S2GOp"}}[fam]
        return getattr(cpasync, names[op])()

    store = op == "S2G" or op.startswith("RED:")

    def issue(atom, src, dst, bar):
        if cutlass.const_expr(store):
            cute.copy(atom, src, dst)
        elif cutlass.const_expr(mc > 1 or op == "G2S_MC"):
            cute.copy(atom, src, dst, tma_bar_ptr=bar, mcast_mask=cutlass.Int16((1 << mc) - 1))
        else:
            cute.copy(atom, src, dst, tma_bar_ptr=bar)

    def partitions(atom, s_tile, g_tiles):
        # Outside the kernels' bodies, whose loops CuTe DSL rewrites.
        parts = []
        for cta in sorted({0, mc - 1}):
            r = cpasync.tma_partition(atom, cta, cute.make_layout(mc), s_tile, g_tiles)
            rec[f"part_s {cta}"] = str(r[0].layout)
            rec[f"part_g {cta}"] = str(r[1]) if fam == "i2c" else str(r[1].layout)
            if len(r) > 2:
                rec[f"part_i {cta}"] = str(r[2].layout)
            parts.append(r)
        return parts[0]

    @cute.kernel
    def kernel(atom: cute.CopyAtom, tma_tensor: cute.Tensor):
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(dt, smem_layout(), 1024)
        bar = smem.allocate_array(cutlass.Int64, 1)
        s_tile = cute.group_modes(buf, 0, rank_t)
        if cutlass.const_expr(fam == "tma"):
            g_tiles = cute.group_modes(cute.local_tile(tma_tensor, tiler, (None,) * rest), 0, rank_t)
        else:
            # A batch mode, as NVIDIA's convolution example adds to its im2col tensors.
            tt = cute.make_tensor(tma_tensor.iterator, cute.append(tma_tensor.layout, cute.make_layout(1)))
            g_tiles = cute.group_modes(cute.local_tile(tt, g_tiler, (None, None, None)), 0, rank_t)
        ts, tg = partitions(atom, s_tile, g_tiles)
        if cutlass.const_expr(fam == "tma"):
            first = tg[(None,) + (0,) * (cute.rank(tg) - 1)]
        else:
            first = tg[(None, 0, cute.repeat_like(0, cute.shape(tg, mode=[2])), 0)]
        if cutlass.const_expr(not copy):
            cpasync.prefetch_descriptor(atom)
        elif cutlass.const_expr(store):
            issue(atom, ts, first, bar)
        else:
            issue(atom, first, ts, bar)

    @cute.kernel
    def kernel_g4(atom: cute.CopyAtom, tma_tensor: cute.Tensor, idx: cute.Tensor):
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(dt, smem_layout(), 1024)
        bar = smem.allocate_array(cutlass.Int64, 1)
        gt = cute.local_tile(tma_tensor, tiler, (0, 0))
        gi = cute.local_tile(idx, tiler, (0, 0))
        ts, tg, ti = partitions(atom, buf, [gt, gi])
        if cutlass.const_expr(not copy):
            cpasync.prefetch_descriptor(atom)
        elif cutlass.const_expr(store):
            issue(atom, ts[(None, 0)], [tg[(None, 0)], ti[(None, 0)]], bar)
        else:
            issue(atom, [tg[(None, 0)], ti[(None, 0)]], ts[(None, 0)], bar)

    def describe(atom, tma_tensor):
        rec["type"] = str(atom.type)
        rec["tv_src"] = str(atom.layout_src_tv)
        rec["tv_dst"] = str(atom.layout_dst_tv)
        rec["tensor"] = str(tma_tensor)
        rec["smem"] = str(smem_layout())

    def launch(k, *args):
        if cutlass.const_expr(mc > 1 or op == "G2S_MC"):
            k(*args).launch(grid=(mc, 1, 1), block=(32, 1, 1), cluster=(mc, 1, 1))
        else:
            k(*args).launch(grid=(1, 1, 1), block=(32, 1, 1))

    @cute.jit
    def host(src: cute.Tensor):
        if cutlass.const_expr(fam == "i2c"):
            src = cute.group_modes(src, 0, rest - 1)
            if cutlass.const_expr(params is None):
                atom, tma_tensor = cpasync.make_im2col_tma_atom(make_op(), src, smem_layout(), tiler)
            else:
                p = params
                atom, tma_tensor = cpasync.make_im2col_tma_atom(make_op(), src, smem_layout(), g_tiler, p["lc"], p["uc"],
                                                                p["lp"], p["up"], p["st"], p["ls"], p["ss"],
                                                                num_multicast=mc)
        elif cutlass.const_expr(mc > 1):
            atom, tma_tensor = cpasync.make_tiled_tma_atom(make_op(), src, smem_layout(), tiler, num_multicast=mc)
        else:
            atom, tma_tensor = cpasync.make_tiled_tma_atom(make_op(), src, smem_layout(), tiler)
        describe(atom, tma_tensor)
        launch(kernel, atom, tma_tensor)

    @cute.jit
    def host_g4(src: cute.Tensor, ibuf: cute.Tensor):
        idx = cute.make_tensor(ibuf.iterator, cute.make_layout(i_s, stride=i_d))
        if cutlass.const_expr(mc > 1):
            atom, tma_tensor = cpasync.make_tiled_tma_atom(make_op(), src, smem_layout(), tiler, num_multicast=mc,
                                                           gmem_coord_tensor=idx)
        else:
            atom, tma_tensor = cpasync.make_tiled_tma_atom(make_op(), src, smem_layout(), tiler,
                                                           gmem_coord_tensor=idx)
        describe(atom, tma_tensor)
        launch(kernel_g4, atom, tma_tensor, idx)

    out = {"rec": rec}
    try:
        src = from_dlpack(t, assumed_align=16)
        if relabel:
            src.element_type = dt
        if variant == "dyn":
            src = src.mark_layout_dynamic(leading_dim=len(gs) - 1)
        if fam == "g4":
            ispan = 1 + sum((e - 1) * s for e, s in zip(i_s, i_d))
            ib = from_dlpack(torch.zeros(ispan, dtype=torch.int32, device="cuda"), assumed_align=16)
            compiled = cute.compile(host_g4, src, ib)
        else:
            compiled = cute.compile(host, src)
    except Exception as e:
        out["error"] = type(e).__name__
        return out
    maps = ir_words(str(compiled.ir_module))
    if len(maps) == 1 and all(x != "?" for x in maps[0][1:]):
        out["words"] = [0] + [int(x) & MASK for x in maps[0][1:]]
    if copy:
        out["ptx"] = ptx_text(getattr(compiled, "__ptx__", None) or "")
    return out


def child_main(fam, index, variant, path):
    with open(path, "w") as f:
        json.dump(run_child(fam, int(index), variant), f)


def spawn(fam, index, variant, workdir):
    path = os.path.join(workdir, f"{fam}-{index}-{variant}.json")
    dump = os.path.join(workdir, f"dump-{fam}-{index}-{variant}")
    os.makedirs(dump, exist_ok=True)
    # CuTe DSL's file cache keys a compiled function on less than these cases vary (two cases
    # differing only in their reduction kind share an entry), so it is off; and each process
    # has its own dump directory, since the PTX is kept in a file named after the function.
    env = dict(os.environ, CUTE_DSL_ARCH=FAMILIES[fam][0], CUTE_DSL_KEEP_PTX="1",
               CUTE_DSL_DUMP_DIR=dump,
               CUTE_DSL_DISABLE_FILE_CACHING="1")
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--child", fam, str(index), variant, path], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0 or not os.path.exists(path):
        if os.path.exists(path):
            os.remove(path)
        return {"crash": True, "rec": {}}
    with open(path) as f:
        res = json.load(f)
    os.remove(path)
    return res


def ptx_answer(res):
    if res.get("crash"):
        return "CRASH"
    return res.get("ptx", "ERR")


def record(fam, index, workdir):
    """Every line of one case, and its map's words."""
    c = FAMILIES[fam][1]()[index]
    res = spawn(fam, index, "full", workdir)
    ptx, note = ptx_answer(res), ""
    if "words" not in res:
        alt = spawn(fam, index, "nocopy", workdir)
        alt["rec"] = {**alt.get("rec", {}), **res.get("rec", {})} if not res.get("crash") else alt.get("rec", {})
        res = alt
        if fam == "i2c" and ptx in ("CRASH", "ERR"):
            dyn = spawn(fam, index, "dyn", workdir)
            if "ptx" in dyn:
                ptx, note = dyn["ptx"], f"ptx {ptx} with static extents; from dynamic ones"
    rec = res.get("rec", {})
    args = case_args(fam, c)
    lines = []
    if "type" in rec:
        m = re.search(r"copy_bits = (\d+), tma_gbasis = <\"([^\"]*)\">, tma_format = (\w+)", rec["type"])
        ty = f"{m.group(1)};{m.group(2)};{m.group(3)}" if m else "ERR"
    else:
        ty = "ERR"
    lines.append(("type", args, ty))
    for q in ("smem", "tv_src", "tv_dst", "tensor"):
        lines.append((q, args, text(rec.get(q, "ERR"))))
    mc = int(args[-2] if fam == "i2c" else args[-1])
    for cta in sorted({0, mc - 1}):
        for q in ("part_s", "part_g") + (("part_i",) if fam == "g4" else ()):
            lines.append((q, args + [str(cta)], text(rec.get(f"{q} {cta}", "ERR"))))
    words = res.get("words")
    if fam == "tma":
        lines.append(("desc", args, decode(words) if words else "ERR"))
    lines.append(("map", args, map_text(decode_map(words)) if words else "ERR"))
    lines.append(("ptx", args, ptx))
    return [(f"{fam}.{q}", a, ans) for q, a, ans in lines], words, note


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--words", help="also write the words of each tensor map here (with --check-ours: read them)")
    ap.add_argument("--cases", help="the cases to record, by index within each family: `0:10`, `5`")
    ap.add_argument("--only", help="the families to record: tma, i2c, g4 (comma-separated)")
    ap.add_argument("-j", type=int, default=6, help="cases at a time")
    ap.add_argument("--driver", action="store_true", help="encode every map again with the driver and compare")
    ap.add_argument("--check-ours", help="encode cute-rs's maps (cutedsl-check's dump) with the driver and compare")
    ap.add_argument("--bits", action="store_true", help="find the tensor map's fields with the driver")
    ap.add_argument("--frag", action="store_true", help="record the descriptor fragments and TMEM copies instead")
    ap.add_argument("--frag-arch", help=argparse.SUPPRESS)
    ap.add_argument("--child", nargs=4, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        return child_main(*a.child)
    if a.bits:
        return bits_main()
    if a.check_ours:
        return check_ours(a.check_ours, a.words)
    if a.frag:
        return frag_main(a.out)
    if a.frag_arch:
        with open(a.out, "w") as f:
            for q, args, ans in frag_lines(a.frag_arch):
                f.write("\t".join([q, a.frag_arch] + args + ["=>", ans]) + "\n")
        return
    import cutlass

    workdir = os.path.abspath(a.out) + ".work"
    os.makedirs(workdir, exist_ok=True)
    jobs = []
    for fam in (a.only.split(",") if a.only else list(FAMILIES)):
        n = len(FAMILIES[fam][1]())
        idx = range(n)
        if a.cases:
            lo, _, hi = a.cases.partition(":")
            idx = range(int(lo), min(n, int(hi))) if hi else [int(lo)]
        jobs += [(fam, i) for i in idx]
    with ThreadPoolExecutor(a.j) as pool:
        results = list(pool.map(lambda j: record(j[0], j[1], workdir), jobs))
    drv = Driver() if a.driver else None
    words_out = open(a.words, "w") if a.words else None
    n_lines = 0
    with open(a.out, "w") as f:
        f.write(f"# cute-dsl {getattr(cutlass, '__version__', '?')} TMA atoms\n")
        for (fam, _), (lines, words, note) in zip(jobs, results):
            arch = FAMILIES[fam][0]
            for q, args, ans in lines:
                f.write("\t".join([q, arch] + args + ["=>", ans]) + "\n")
                n_lines += 1
            if note:
                print(f"{fam} {' '.join(lines[0][1])}: {note}", file=sys.stderr)
            if words and words_out:
                words_out.write("\t".join([fam] + lines[0][1]) + "\t" + " ".join("%x" % x for x in words[1:]) + "\n")
            if words and drv:
                r, ours = drv.encode(decode_map(words))
                verdict = f"error {r}" if r else compare_words(ours, words)
                print(f"driver\t{fam}\t{' '.join(lines[0][1])}\t{verdict}")
    print(f"{n_lines} lines -> {a.out}", file=sys.stderr)


def check_ours(dump, words_path):
    """Encode cute-rs's maps with the driver and compare them with CuTe DSL's words."""
    d = Driver()
    theirs = {}
    for line in open(words_path):
        parts = line.rstrip("\n").split("\t")
        theirs[tuple(parts[:-1])] = [0] + [int(x, 16) for x in parts[-1].split()]
    counts = {}
    for line in open(dump):
        parts = line.rstrip("\n").split("\t")
        key, ours = (parts[0].split(".")[0],) + tuple(parts[2:-1]), parts[-1]
        if key not in theirs:
            continue
        r, w = d.encode(parse_map(ours))
        verdict = f"error {r}" if r else compare_words(w, theirs[key])
        counts[verdict] = counts.get(verdict, 0) + 1
        if not verdict.startswith("same"):
            print(f"{' '.join(key)}: {verdict}")
    for v, n in sorted(counts.items()):
        print(f"{n:6d}  {v}")


# Warpgroup MMAs: (A/B type, the op's arguments), majors, N, M tile, K tile, layout atom kinds.
WGMMA = []
for ab, kt in [("Float16", 64), ("BFloat16", 64), ("Float8E4M3FN", 128), ("Int8", 128)]:
    majors = [("K", "K"), ("MN", "MN"), ("K", "MN")] if ab in ("Float16", "BFloat16") else [("K", "K")]
    for ma, mb in majors:
        for n in (64, 256):
            for m in (64, 128):
                for kind in KINDS:
                    WGMMA.append((ab, ma, mb, n, m, kt, kind))
# tcgen05 MMAs: A/B type, majors, the MMA tile (M, N), stages; TMEM copies: repetition, subtiles.
UMMA = [(ab, ma, mb, mn) for ab in ("Float16", "BFloat16", "TFloat32") for ma, mb in [("K", "K"), ("MN", "MN"), ("K", "MN")]
        for mn in [(128, 64), (128, 256), (64, 128)]]
TMEM = [(mn, rep, sub) for mn in [(128, 64), (128, 256), (64, 128), (128, 128)] for rep, sub in
        [("x64", 4), ("x16", 4), ("x32", 2), ("x8", 8)]]


class Traced(Exception):
    pass


def frag_lines(arch):
    """Every `frag`/`umma`/`tmem` line of `arch`, answered while a kernel is traced."""
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute import nvgpu
    from cutlass.cute.nvgpu import tcgen05, warpgroup
    import cutlass.utils.blackwell_helpers as sm100_utils

    out = []

    def ptr_text(t):
        sw = re.search(r"S<\d+,\d+,\d+>", str(t.iterator))
        return (sw.group(0) if sw else "_") + ";" + text(t.layout)

    def major(m):
        return getattr(nvgpu.OperandMajorMode, m)

    def wgmma(smem, c):
        ab, ma, mb, n, m, kt, kind = c
        dt = getattr(cutlass, ab)
        args = [ab, ma, mb, str(n), str(m), str(kt), kind]
        try:
            src = warpgroup.OperandSource.SMEM
            if ab in ("Float16", "BFloat16"):
                op = warpgroup.MmaF16BF16Op(dt, cutlass.Float32, (64, n, 16), src, major(ma), major(mb))
            elif ab == "Int8":
                op = warpgroup.MmaI8Op(dt, dt, cutlass.Int32, (64, n, 32), src, major(ma), major(mb))
            else:
                op = warpgroup.MmaF8Op(dt, dt, cutlass.Float32, (64, n, 32), src, major(ma), major(mb))
            tm = cute.make_tiled_mma(op, cute.make_layout((m // 64, 1, 1)))
            thr = tm.get_slice(0)
            res = {}
            for w, mj, rows in (("A", ma, m), ("B", mb, n)):
                atom = warpgroup.make_smem_layout_atom(getattr(warpgroup.SmemLayoutAtomKind, f"{mj}_{kind}"), dt)
                lay = cute.tile_to_shape(atom, (rows, kt, 2), (0, 1, 2))
                st = smem.allocate_tensor(dt, lay.outer, 1024, swizzle=lay.inner)
                part = getattr(thr, "partition_" + w)(st)
                res["part_" + w] = ptr_text(part)
                res["desc_" + w] = text(getattr(tm, "make_fragment_" + w)(part).layout)
        except Exception as e:
            res = {"err": f"{type(e).__name__}"}
        for q in ("part_A", "desc_A", "part_B", "desc_B"):
            out.append(("frag." + q, args, res.get(q, "ERR")))

    def trivial_mma(ab, ma, mb, mn):
        dt = getattr(cutlass, ab)
        return sm100_utils.make_trivial_tiled_mma(dt, major(ma), major(mb), cutlass.Float32, tcgen05.CtaGroup.ONE, mn)

    def umma(smem, c):
        ab, ma, mb, mn = c
        dt = getattr(cutlass, ab)
        args = [ab, ma, mb, text(mn)]
        res = {}
        try:
            tm = trivial_mma(ab, ma, mb, mn)
            k = 4 * cute.size(tm.shape_mnk, mode=[2])
            tiler = (mn[0], mn[1], k)
            for w in "AB":
                lay = getattr(sm100_utils, "make_smem_layout_" + w.lower())(tm, tiler, dt, 2)
                res["smem_" + w] = text(lay)
                st = smem.allocate_tensor(dt, lay.outer, 1024, swizzle=lay.inner)
                res["desc_" + w] = text(getattr(tm, "make_fragment_" + w)(st).layout)
            res["acc"] = text(tm.make_fragment_C(tm.partition_shape_C(mn)).layout)
        except Exception as e:
            res = {"err": f"{type(e).__name__}"}
        for q in ("smem_A", "desc_A", "smem_B", "desc_B", "acc"):
            out.append(("umma." + q, args, res.get(q, "ERR")))

    def tmem(c):
        mn, rep, sub = c
        args = [text(mn), rep, str(sub)]
        res = {}
        try:
            tm = trivial_mma("Float16", "K", "K", mn)
            acc = tm.make_fragment_C(tm.partition_shape_C(mn))
            epi = ((cute.size(acc, mode=[0, 0]), cute.size(acc, mode=[0, 1]) // sub),)
            acc_epi = cute.zipped_divide(acc, epi)
            atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(getattr(tcgen05.Repetition, rep)), cutlass.Float32)
            tc = tcgen05.make_tmem_copy(atom, acc_epi[None, 0])
            res["tv"] = text(tc.layout_tv_tiled)
            res["tiler"] = text(tc.tiler_mn)
            g = cute.zipped_divide(tm.get_slice(0).partition_C(cute.make_tensor(0, cute.make_layout(mn))), epi)
            for tid in (0, 127):
                thr = tc.get_slice(tid)
                res[("part_S", tid)] = text(thr.partition_S(acc_epi).layout)
                res[("part_D", tid)] = text(thr.partition_D(g))
        except Exception as e:
            res = {"err": f"{type(e).__name__}"}
        out.append(("tmem.tv", args, res.get("tv", "ERR")))
        out.append(("tmem.tiler", args, res.get("tiler", "ERR")))
        for tid in (0, 127):
            for q in ("part_S", "part_D"):
                out.append(("tmem." + q, args + [str(tid)], res.get((q, tid), "ERR")))

    def body():
        smem = cutlass.utils.SmemAllocator()
        if arch == "sm_90a":
            for c in WGMMA:
                wgmma(smem, c)
        else:
            for c in UMMA:
                umma(smem, c)
            for c in TMEM:
                tmem(c)

    @cute.kernel
    def kernel():
        body()
        raise Traced()

    @cute.jit
    def host():
        kernel().launch(grid=(1, 1, 1), block=(128, 1, 1))

    try:
        host()
    except Traced:
        pass
    return out


def frag_main(path):
    import subprocess

    lines = []
    for arch in ("sm_90a", "sm_100a"):
        part = f"{path}.{arch}.part"
        env = dict(os.environ, CUTE_DSL_ARCH=arch)
        subprocess.run([sys.executable, os.path.abspath(__file__), part, "--frag-arch", arch], env=env, check=True)
        lines += [ln for ln in open(part).read().splitlines() if ln]
        os.remove(part)
    import cutlass

    with open(path, "w") as f:
        f.write(f"# cute-dsl {getattr(cutlass, '__version__', '?')} descriptor fragments and TMEM copies\n")
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} lines -> {path}")


if __name__ == "__main__":
    main()
