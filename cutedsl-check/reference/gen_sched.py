#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record what NVIDIA CuTe DSL's static persistent tile scheduler gives.

    python gen_sched.py OUT.tsv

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
  CTA c's tiles, `((m,n,l),...)`.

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


def device_lines():
    import torch
    import cutlass
    import cutlass.cute as cute
    from cutlass import utils
    from cutlass.cute.runtime import from_dlpack

    @cute.kernel
    def sched_kernel(params: utils.PersistentTileSchedulerParams, out: cute.Tensor):
        _, _, cta = cute.arch.block_idx()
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
    for p, s, r, mx in DEVICE:

        @cute.jit
        def run(out: cute.Tensor):
            params = utils.PersistentTileSchedulerParams(p, (1, 1, 1), swizzle_size=s, raster_along_m=r)
            grid = utils.StaticPersistentTileScheduler.get_grid_shape(params, mx)
            sched_kernel(params, out).launch(grid=grid, block=(1, 1, 1))

        total = p[0] * p[1] * p[2] * 4  # swizzled schedules hand out padding tiles too
        out = torch.full((mx, total, 3), -1, dtype=torch.int32, device="cuda")
        try:
            run(from_dlpack(out))
            torch.cuda.synchronize()
            rows = out.cpu().tolist()
            ctas = [tuple(tuple(t) for t in row if t[0] >= 0) for row in rows]
            answer = ";".join(text(c) if c else "()" for c in ctas)
        except Exception as e:
            answer = "ERR"
            print(f"tiles {p} {s} {r} {mx}: {type(e).__name__}: {e}", file=sys.stderr)
        lines.append("\t".join(["tiles", text(p), str(s), str(r).lower(), str(mx), "=>", answer]))
    return lines


def main():
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    import cutlass

    lines = host_lines() + device_lines()
    with open(sys.argv[1], "w") as f:
        f.write(f"# cute-dsl {getattr(cutlass, '__version__', '?')} tile scheduler\n")
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} lines -> {sys.argv[1]}")


if __name__ == "__main__":
    main()
