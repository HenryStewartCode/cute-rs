#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record what NVIDIA CuTe DSL's static persistent tile scheduler gives.

    python gen_sched.py OUT.tsv [--only host|device|clusters] [--cluster MxN]

Needs the `nvidia-cutlass-dsl` package (4.8.1 was used), PyTorch and a CUDA
GPU of any architecture. Two kinds of line:

* `grid PROBLEM CLUSTER SWIZZLE RASTER_M MAX_CLUSTERS => GRID;LAYOUT`: on the
  host, `PersistentTileSchedulerParams` of a problem of PROBLEM tiles (M, N, L)
  in clusters of CLUSTER CTAs, and what `StaticPersistentTileScheduler.
  get_grid_shape` gives for MAX_CLUSTERS active clusters, with the params'
  `problem_layout_ncluster_mnl`.
* `tiles PROBLEM SWIZZLE RASTER_M MAX_CLUSTERS => T0;T1;...`: a kernel run on
  the GPU, one-CTA clusters, the grid `get_grid_shape` gives; CTA `c` walks
  its work tiles with `initial_work_tile_info`, `advance_to_next_work` and
  `get_current_work` and writes each tile's `tile_idx`; Tc is the list of
  CTA c's tiles, `((m,n,l),...)`, for c below MAX_CLUSTERS.
* `ctiles PROBLEM CLUSTER SWIZZLE RASTER_M MAX_CLUSTERS => T0;T1;...`: the
  same kernel launched in clusters of CLUSTER CTAs (an sm_90 GPU), CTA `c`
  the linear block index `x + X (y + Y z)` of a grid (X, Y, Z), for c below
  MAX_CLUSTERS times the cluster's size. Each CTA of a cluster gets its own
  tile of the cluster's.

`--only` records one kind of line (`clusters` is the `ctiles` lines), and
`--cluster` the `ctiles` lines of one cluster shape, so that a GPU shared with
other work is held in short runs; without them, every kind is recorded (the
`ctiles` lines only on a GPU of sm_90 or later).

`cutedsl-check sched OUT.tsv` asks cute-rs the same (the kernel in its
simulator) and compares.
"""

import itertools
import sys

PROBLEMS = [(1, 1, 1), (3, 2, 1), (5, 3, 2), (8, 8, 1), (7, 4, 3), (16, 2, 1), (2, 9, 2)]
CLUSTERS = [(1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4)]
SWIZZLES = [1, 2, 4]
MAX_CLUSTERS = [1, 3, 8, 148]
DEVICE = [(p, s, r, c) for p in PROBLEMS[:6] for s in (1, 2) for r in (True, False) for c in (1, 3, 8)]
# Clusters of more than one CTA; problems whose M or N is not a multiple of the cluster's
# extent are included (the schedule pads them).
CLUSTER_DEVICE = [(p, c, s, r, mx) for c in CLUSTERS[1:] for p in PROBLEMS[1:] for s in (1, 2)
                  for r in (True, False) for mx in (2, 5)]


def text(x):
    if isinstance(x, (tuple, list)):
        return "(" + ",".join(text(e) for e in x) + ")"
    return str(x).replace(" ", "")


def host_lines():
    import cutlass.cute as cute
    from cutlass import utils

    lines = []

    @cute.jit
    def traced():
        for p, c, s, r, mx in itertools.product(PROBLEMS, CLUSTERS, SWIZZLES, (True, False), MAX_CLUSTERS):
            try:
                params = utils.PersistentTileSchedulerParams(p, (*c, 1), swizzle_size=s, raster_along_m=r)
                grid = utils.StaticPersistentTileScheduler.get_grid_shape(params, mx)
                answer = text(grid) + ";" + text(params.problem_layout_ncluster_mnl)
            except Exception:
                answer = "ERR"
            lines.append("\t".join(["grid", text(p), text(c), str(s), str(r).lower(), str(mx), "=>", answer]))
        raise SystemExit(0)

    try:
        traced()
    except SystemExit:
        pass
    return lines


def device_lines(configs):
    import torch
    import cutlass
    import cutlass.cute as cute
    from cutlass import utils
    from cutlass.cute.runtime import from_dlpack

    @cute.kernel
    def sched_kernel(params: utils.PersistentTileSchedulerParams, out: cute.Tensor):
        bx, by, bz = cute.arch.block_idx()
        gx, gy, _ = cute.arch.grid_dim()
        cta = bx + gx * (by + gy * bz)
        sched = utils.StaticPersistentTileScheduler.create(params, cute.arch.block_idx(), cute.arch.grid_dim())
        work = sched.initial_work_tile_info()
        it = cutlass.Int32(0)
        while work.is_valid_tile:
            m, n, l = work.tile_idx
            out[cta, it, 0] = m
            out[cta, it, 1] = n
            out[cta, it, 2] = l
            it += 1
            sched.advance_to_next_work()
            work = sched.get_current_work()

    lines = []
    for p, c, s, r, mx in configs:
        cluster = (*c, 1)

        @cute.jit
        def run(out: cute.Tensor):
            params = utils.PersistentTileSchedulerParams(p, cluster, swizzle_size=s, raster_along_m=r)
            grid = utils.StaticPersistentTileScheduler.get_grid_shape(params, mx)
            if cutlass.const_expr(cluster == (1, 1, 1)):
                sched_kernel(params, out).launch(grid=grid, block=(1, 1, 1))
            else:
                sched_kernel(params, out).launch(grid=grid, block=(1, 1, 1), cluster=cluster)

        ctas = mx * c[0] * c[1]
        # Swizzled and clustered schedules hand out padding tiles too.
        total = (p[0] + c[0] * 4) * (p[1] + c[1] * 4) * p[2]
        out = torch.full((ctas, total, 3), -1, dtype=torch.int32, device="cuda")
        try:
            run(from_dlpack(out))
            torch.cuda.synchronize()
            rows = out.cpu().tolist()
            per_cta = [tuple(tuple(t) for t in row if t[0] >= 0) for row in rows]
            answer = ";".join(text(t) if t else "()" for t in per_cta)
        except Exception as e:
            answer = "ERR"
            print(f"tiles {p} {c} {s} {r} {mx}: {type(e).__name__}: {e}", file=sys.stderr)
        if c == (1, 1):
            lines.append("\t".join(["tiles", text(p), str(s), str(r).lower(), str(mx), "=>", answer]))
        else:
            lines.append("\t".join(["ctiles", text(p), text(c), str(s), str(r).lower(), str(mx), "=>", answer]))
    return lines


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--only", choices=["host", "device", "clusters"])
    ap.add_argument("--cluster", help="MxN: the ctiles lines of this cluster shape only")
    a = ap.parse_args()
    import cutlass
    import torch

    kinds = {a.only} if a.only else {"host", "device", "clusters"}
    if a.cluster:
        kinds = {"clusters"}
    if not a.only and torch.cuda.get_device_capability()[0] < 9:
        kinds.discard("clusters")
    clustered = [x for x in CLUSTER_DEVICE if not a.cluster or "x".join(map(str, x[1])) == a.cluster]
    lines = []
    if "host" in kinds:
        lines += host_lines()
    if "device" in kinds:
        lines += device_lines([(p, (1, 1), s, r, mx) for p, s, r, mx in DEVICE])
    if "clusters" in kinds:
        lines += device_lines(clustered)
    with open(a.out, "w") as f:
        f.write(f"# cute-dsl {getattr(cutlass, '__version__', '?')} tile scheduler\n")
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} lines -> {a.out}")


if __name__ == "__main__":
    main()
