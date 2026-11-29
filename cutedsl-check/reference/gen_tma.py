#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record what NVIDIA CuTe DSL's TMA atoms are, for `cutedsl-check tma`.

    python gen_tma.py OUT.tsv [--words WORDS.txt] [--cases FROM:TO]
    python gen_tma.py --frag OUT.tsv

Needs the `nvidia-cutlass-dsl` package (4.8.1 was used), PyTorch and a CUDA GPU
of any architecture (the global tensors are PyTorch tensors on it). Each case
is a TMA atom made with `cpasync.make_tiled_tma_atom` for a global tensor, a
shared-memory layout, a CTA tiler and a multicast factor, traced for sm_90a
with `CUTE_DSL_ARCH` and compiled (not launched) with a kernel that issues it.
One line per question:

* `tma.type`: the atom's `copy_bits` (the bits of the box), `tma_gbasis`
  (C++ CuTe's TMA basis: the box extents and the global modes each walks) and
  `tma_format`, as the atom's MLIR type prints them;
* `tma.smem`: the shared-memory layout (for `atom:KIND`, CuTe DSL's
  `make_smem_layout_atom` tiled to the tiler; its swizzle is on bytes);
* `tma.tv_src`, `tma.tv_dst`: the atom's thread-value layouts;
* `tma.tensor`: the TMA tensor (coordinates over the global tensor);
* `tma.part_s CTA`, `tma.part_g CTA`: the layouts `tma_partition` gives the
  shared-memory tile and the tiled TMA tensor for CTA `CTA` of the multicast
  group (0, and the last one);
* `tma.desc`: the tensor map. CuTe DSL encodes a static tensor's map itself, in
  the host code, so its 128 bytes are constants of the compiled host function;
  they are read from its IR and decoded (rank, global extents, byte strides,
  box extents, swizzle) with the layout below, which was found by changing one
  parameter at a time. The other bits are not decoded; `--words` writes every
  case's eight non-zero words. The data type is compared by name in
  `tma.type` (the map's own code for it is the driver API's for Float16,
  Float32 and Uint8, but BFloat16 is 10 where the API's is 9).

Words of the tensor map, as decoded here (bits counted from 0):

    word 0      the global address
    word 1      bit 1 set; bits 4-6 rank - 1; bits 7-10 the data type; bits
                13-14 the swizzle (0 none, 1 32-byte, 2 64-byte, 3 128-byte);
                bits 32-63 stride 1 / 16
    word 2      bits 0-31 stride 2 / 16
    word 4      bits 0-31 extent 0 - 1; bits 32-63 extent 1 - 1
    word 5      bits 0-31 extent 2 - 1
    word 6      bits 56-63 box 0 - 1
    word 7      bits 0-7 box 1 - 1; bits 8-15 box 2 - 1

Dimension 0 is the innermost (the TMA order). Bit 21 of word 1 is set for
tensors of more than 64 KiB only; it is reported, not compared.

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

`cutedsl-check tma` replays both files.
"""

import argparse
import os
import re
import sys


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


# A case: the operation (G2S, G2S_MC, S2G), the element type, the global tensor's shape and
# strides (elements), the shared-memory layout, the CTA tiler and the multicast factor. The
# shared-memory layout is ("atom", KIND): `warpgroup.make_smem_layout_atom(KIND, type)` tiled to
# the tiler with `tile_to_shape` (order (0, 1)), or (None, shape, stride), a plain layout.
BITS = {"Float16": 16, "BFloat16": 16, "Float32": 32, "Int8": 8, "Float8E4M3FN": 8}
KINDS = ["INTER", "SW32", "SW64", "SW128"]
CONTIGUOUS = {"INTER": 128, "SW32": 256, "SW64": 512, "SW128": 1024}


def cases():
    out = []
    for dt, bits in BITS.items():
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
    return out


def smem_text(smem):
    if smem[0] == "atom":
        return "atom:" + smem[1]
    return lay_text(smem[1], smem[2])


def case_args(c):
    op, dt, (gs, gd), smem, tiler, mc = c
    return [op, dt, lay_text(gs, gd), smem_text(smem), text(tiler), str(mc)]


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
    """The tensor map's fields, as `cutedsl-check tma` prints cute-rs's."""
    w = [int(x) & ((1 << 64) - 1) for x in w[1:8]]
    w = [None] + w
    rank = ((w[1] >> 4) & 7) + 1
    dtype = (w[1] >> 7) & 0xF
    swizzle = (w[1] >> 13) & 3
    dims = [(w[4] & 0xFFFFFFFF) + 1, (w[4] >> 32) + 1, (w[5] & 0xFFFFFFFF) + 1][:rank]
    strides = [(w[1] >> 32) << 4, (w[2] & 0xFFFFFFFF) << 4][:rank - 1]
    box = [(w[6] >> 56) + 1, (w[7] & 0xFF) + 1, ((w[7] >> 8) & 0xFF) + 1][:rank]
    del dtype  # compared by name in `tma.type`: the code is not the driver API's for every type
    return "rank=%d;dims=%s;strides=%s;box=%s;swizzle=%d" % (rank, text(dims), text(strides), text(box), swizzle)


def record(c, words_out):
    import torch
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync, warpgroup
    from cutlass.cute.runtime import from_dlpack

    op, dt_name, (gs, gd), smem_spec, tiler, mc = c
    dt = getattr(cutlass, dt_name)
    tdt = {"Float16": torch.float16, "BFloat16": torch.bfloat16, "Float32": torch.float32, "Int8": torch.int8,
           "Float8E4M3FN": torch.float8_e4m3fn}[dt_name]
    span = 1 + sum((e - 1) * s for e, s in zip(gs, gd))
    # DLPack has no 8-bit floats: an FP8 tensor goes in as Uint8 storage, relabelled.
    fp8 = dt_name.startswith("Float8")
    t = torch.zeros(span, dtype=torch.uint8 if fp8 else tdt, device="cuda").as_strided(gs, gd)
    rank_t = len(tiler)
    rest = len(gs)
    rec = {}

    def smem_layout():
        if smem_spec[0] == "atom":
            kind = getattr(warpgroup.SmemLayoutAtomKind, smem_spec[1])
            return cute.tile_to_shape(warpgroup.make_smem_layout_atom(kind, dt), tiler, (0, 1))
        return cute.make_layout(smem_spec[1], stride=smem_spec[2])

    def partitions(atom, s_tile, g_tiles):
        # Outside the kernel's body, whose loops CuTe DSL rewrites.
        parts = []
        for cta in sorted({0, mc - 1}):
            ts, tg = cpasync.tma_partition(atom, cta, cute.make_layout(mc), s_tile, g_tiles)
            rec[("part_s", cta)] = str(ts.layout)
            rec[("part_g", cta)] = str(tg.layout)
            parts.append((ts, tg))
        return parts[0]

    @cute.kernel
    def kernel(atom: cute.CopyAtom, tma_tensor: cute.Tensor):
        smem = cutlass.utils.SmemAllocator()
        buf = smem.allocate_tensor(dt, smem_layout(), 1024)
        bar = smem.allocate_array(cutlass.Int64, 1)
        s_tile = cute.group_modes(buf, 0, rank_t)
        g_tiles = cute.group_modes(cute.local_tile(tma_tensor, tiler, (None,) * rest), 0, rank_t)
        ts, tg = partitions(atom, s_tile, g_tiles)
        first = tg[(None,) + (0,) * (cute.rank(tg) - 1)]
        if cutlass.const_expr(op == "S2G"):
            cute.copy(atom, ts, first)
        elif cutlass.const_expr(op == "G2S_MC"):
            cute.copy(atom, first, ts, tma_bar_ptr=bar, mcast_mask=cutlass.Int16((1 << mc) - 1))
        else:
            cute.copy(atom, first, ts, tma_bar_ptr=bar)

    @cute.jit
    def host(src: cute.Tensor):
        tma_op = {"G2S": cpasync.CopyBulkTensorTileG2SOp, "G2S_MC": cpasync.CopyBulkTensorTileG2SMulticastOp,
                  "S2G": cpasync.CopyBulkTensorTileS2GOp}[op]()
        if cutlass.const_expr(mc > 1):
            atom, tma_tensor = cpasync.make_tiled_tma_atom(tma_op, src, smem_layout(), tiler, num_multicast=mc)
        else:
            atom, tma_tensor = cpasync.make_tiled_tma_atom(tma_op, src, smem_layout(), tiler)
        rec["type"] = str(atom.type)
        rec["tv_src"] = str(atom.layout_src_tv)
        rec["tv_dst"] = str(atom.layout_dst_tv)
        rec["tensor"] = str(tma_tensor)
        rec["smem"] = str(smem_layout())
        if cutlass.const_expr(mc > 1):
            kernel(atom, tma_tensor).launch(grid=(mc, 1, 1), block=(32, 1, 1), cluster=(mc, 1, 1))
        else:
            kernel(atom, tma_tensor).launch(grid=(1, 1, 1), block=(32, 1, 1))

    args = case_args(c)
    lines = []
    try:
        src = from_dlpack(t, assumed_align=16)
        if fp8:
            src.element_type = dt
        compiled = cute.compile(host, src)
    except Exception as e:
        print(f"{args}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}", file=sys.stderr)
        compiled = None
    if "type" in rec:
        m = re.search(r"copy_bits = (\d+), tma_gbasis = <\"([^\"]*)\">, tma_format = (\w+)", rec["type"])
        ty = f"{m.group(1)};{m.group(2)};{m.group(3)}" if m else "ERR"
    else:
        ty = "ERR"
    lines.append(("tma.type", args, ty))
    for q in ("smem", "tv_src", "tv_dst", "tensor"):
        lines.append(("tma." + q, args, text(rec.get(q, "ERR"))))
    for cta in sorted({0, mc - 1}):
        for q in ("part_s", "part_g"):
            lines.append(("tma." + q, args + [str(cta)], text(rec.get((q, cta), "ERR"))))
    desc = "ERR"
    if compiled is not None:
        maps = ir_words(str(compiled.ir_module))
        if len(maps) == 1 and all(x != "?" for x in maps[0][1:8]):
            desc = decode(maps[0])
            if words_out:
                words_out.write("\t".join(args) + "\t" + " ".join("%x" % (int(x) & ((1 << 64) - 1))
                                                                   for x in maps[0][1:8]) + "\n")
    lines.append(("tma.desc", args, desc))
    return lines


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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--words", help="also write the eight words of each tensor map here")
    ap.add_argument("--cases", help="the cases to record, by index: `0:10`, `5`")
    ap.add_argument("--frag", action="store_true", help="record the descriptor fragments and TMEM copies instead")
    ap.add_argument("--frag-arch", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.frag:
        return frag_main(a.out)
    if a.frag_arch:
        with open(a.out, "w") as f:
            for q, args, ans in frag_lines(a.frag_arch):
                f.write("\t".join([q, a.frag_arch] + args + ["=>", ans]) + "\n")
        return
    os.environ["CUTE_DSL_ARCH"] = "sm_90a"
    import cutlass

    words = open(a.words, "w") if a.words else None
    all_lines = []
    chosen = cases()
    if a.cases:
        lo, _, hi = a.cases.partition(":")
        chosen = chosen[int(lo):int(hi)] if hi else [chosen[int(lo)]]
    for c in chosen:
        all_lines += record(c, words)
    with open(a.out, "w") as f:
        f.write(f"# cute-dsl {getattr(cutlass, '__version__', '?')} TMA atoms\n")
        for q, args, ans in all_lines:
            f.write("\t".join([q, "sm_90a"] + args + ["=>", ans]) + "\n")
    print(f"{len(all_lines)} lines -> {a.out}")


if __name__ == "__main__":
    main()
