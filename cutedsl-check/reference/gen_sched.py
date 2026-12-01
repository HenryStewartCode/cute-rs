#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record what NVIDIA CuTe DSL's tile schedulers give.

    python gen_sched.py OUT.tsv [--only host|device|clusters|clc|grouped] [--cluster MxN]
                        [--examples CUTEDSL_EXAMPLES]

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

The cluster launch control (CLC) scheduler and the grouped GEMM's scheduler
are recorded from `cutlass.utils` (IMPL `utils`) and, with `--examples`, from
the examples' `helpers` package that cute-rs ports (IMPL `helpers`):

* `clc_grid IMPL PROBLEM CLUSTER SWIZZLE RASTER_M => GRID;LAYOUT`: on the
  host, `ClcDynamicPersistentTileSchedulerParams` and its `get_grid_shape`.
* `clc_tiles IMPL PROBLEM CLUSTER SWIZZLE RASTER_M => T0;T1;...`: a kernel
  launched with that grid, each CTA `c` (the linear block index) writing the
  tile `initial_work_tile_info` gives it. Which cluster a CLC query cancels
  is decided by the hardware; the tile it then gives is the same function of
  the cancelled cluster's first CTA, so these lines cover every tile a
  schedule can hand out. The query itself (`clusterlaunchcontrol`) needs
  sm_100; the PTX of a whole CLC loop is compared by `gen_pipes.py`.
* `grouped IMPL GROUPS CLUSTER TILE MAX_CLUSTERS CACHED => T0;T1;...`: the
  grouped GEMM's scheduler (`StaticPersistentGroupTileScheduler`) over groups
  of shapes GROUPS `((M,N,K,L),...)`, clusters of CLUSTER CTAs, CTA tiles of
  TILE `(M,N,K)` (the cluster tile is CLUSTER times TILE in M and N) and the
  grid `get_grid_shape` gives for MAX_CLUSTERS; CACHED is the `cutlass.utils`
  copy's `use_cached_problem_shapes` (the helper always caches). One warp
  per CTA walks its tiles; Tc is CTA c's list of `(tile_idx,group,m,n,
  problem_m,problem_n,problem_k,k_tiles)`.

The CLC and grouped kernels are launched without clusters: both schedulers
take a CTA's place in its cluster from its block index, so a GPU without
clusters computes what one with them would.

`cutedsl-check sched OUT.tsv` asks cute-rs the same (the kernel in its
simulator) and compares.
"""

import itertools
import os
import sys

# CuTe DSL's file cache can hand back another case's compiled function, so it is off.
os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"

PROBLEMS = [(1, 1, 1), (3, 2, 1), (5, 3, 2), (8, 8, 1), (7, 4, 3), (16, 2, 1), (2, 9, 2)]
CLUSTERS = [(1, 1), (2, 1), (1, 2), (2, 2), (4, 1), (1, 4)]
SWIZZLES = [1, 2, 4]
MAX_CLUSTERS = [1, 3, 8, 148]
DEVICE = [(p, s, r, c) for p in PROBLEMS[:6] for s in (1, 2) for r in (True, False) for c in (1, 3, 8)]
# Clusters of more than one CTA; problems whose M or N is not a multiple of the cluster's
# extent are included (the schedule pads them).
CLUSTER_DEVICE = [(p, c, s, r, mx) for c in CLUSTERS[1:] for p in PROBLEMS[1:] for s in (1, 2)
                  for r in (True, False) for mx in (2, 5)]
# The CLC scheduler: problems (some not multiples of the cluster or the swizzle), clusters,
# swizzles and raster orders; the device lines for the smaller problems.
CLC_PROBLEMS = PROBLEMS + [(6, 4, 1), (4, 6, 2), (9, 5, 1)]
CLC_HOST = list(itertools.product(CLC_PROBLEMS, CLUSTERS, SWIZZLES + [3], (True, False)))
CLC_DEVICE = [(p, c, s, r) for p in CLC_PROBLEMS[1:] for c in CLUSTERS for s in (1, 2, 3) for r in (True, False)
              if p != (16, 2, 1)]
# The grouped scheduler: sets of groups (M, N, K, L), among them a group with K = 0, ragged
# extents and more groups than a warp has lanes.
GROUP_SETS = [
    ((128, 128, 64, 1),),
    ((256, 128, 64, 1), (64, 256, 128, 1), (300, 200, 100, 1)),
    ((128, 384, 0, 1), (200, 64, 64, 1), (1, 1, 1, 1), (512, 128, 32, 1)),
    tuple(((37 * i) % 300 + 1, (53 * i) % 260 + 1, (29 * i) % 200, 1) for i in range(40)),
]
GROUPED = [(g, c, t, mx, cached) for g in GROUP_SETS for c in ((1, 1), (2, 1), (1, 2))
           for t in ((128, 128, 64), (64, 32, 32)) for mx in (1, 3, 8) for cached in (True, False)]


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


def impls(examples):
    """The implementations to record: (IMPL, module with the CLC classes, module with the grouped
    scheduler and its params, whether the grouped `create` takes `use_cached_problem_shapes`)."""
    from cutlass import utils

    out = [("utils", utils, utils, True)]
    if examples:
        sys.path.insert(0, examples)
        import helpers.dynamic_persistent_tile_scheduler as clc
        import helpers.grouped_gemm_persistent_tile_scheduler as grouped
        import helpers.static_persistent_tile_scheduler as static

        grouped.PersistentTileSchedulerParams = getattr(grouped, "PersistentTileSchedulerParams",
                                                        static.PersistentTileSchedulerParams)
        out.append(("helpers", clc, grouped, False))
    return out


def clc_host_lines(examples):
    import cutlass.cute as cute

    lines = []
    for impl, mod, _, _ in impls(examples):

        @cute.jit
        def traced():
            for p, c, s, r in CLC_HOST:
                try:
                    params = mod.ClcDynamicPersistentTileSchedulerParams(p, (*c, 1), swizzle_size=s,
                                                                         raster_along_m=r)
                    grid = mod.ClcDynamicPersistentTileScheduler.get_grid_shape(params)
                    answer = text(grid) + ";" + text(params.problem_layout_ncluster_mnl)
                except Exception:
                    answer = "ERR"
                lines.append("\t".join(["clc_grid", impl, text(p), text(c), str(s), str(r).lower(), "=>", answer]))
            raise SystemExit(0)

        try:
            traced()
        except SystemExit:
            pass
    return lines


def clc_device_lines(examples):
    import torch
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    lines = []
    for impl, mod, _, _ in impls(examples):

        @cute.kernel
        def clc_kernel(params: mod.ClcDynamicPersistentTileSchedulerParams, out: cute.Tensor):
            bx, by, bz = cute.arch.block_idx()
            gx, gy, _ = cute.arch.grid_dim()
            cta = bx + gx * (by + gy * bz)
            smem = cutlass.utils.SmemAllocator()
            response = smem.allocate_array(cutlass.Int32, 4)
            sched = mod.ClcDynamicPersistentTileScheduler.create(params, cute.arch.block_idx(), cute.arch.grid_dim(),
                                                                 response)
            work = sched.initial_work_tile_info()
            m, n, l = work.tile_idx
            out[cta, 0] = m
            out[cta, 1] = n
            out[cta, 2] = l

        for p, c, s, r in CLC_DEVICE:

            @cute.jit
            def run(out: cute.Tensor):
                params = mod.ClcDynamicPersistentTileSchedulerParams(p, (*c, 1), swizzle_size=s, raster_along_m=r)
                grid = mod.ClcDynamicPersistentTileScheduler.get_grid_shape(params)
                clc_kernel(params, out).launch(grid=grid, block=(1, 1, 1))

            # The grid covers the problem rounded up to whole clusters and, swizzled, to whole bands.
            ctas = (p[0] + 4 * c[0] * 3) * (p[1] + 4 * c[1] * 3) * p[2]
            out = torch.full((ctas, 3), -1, dtype=torch.int32, device="cuda")
            try:
                run(from_dlpack(out))
                torch.cuda.synchronize()
                rows = [tuple(t) for t in out.cpu().tolist()]
                while rows and rows[-1][0] < 0:
                    rows.pop()
                answer = ";".join(text(t) for t in rows)
            except Exception as e:
                answer = "ERR"
                print(f"clc_tiles {impl} {p} {c} {s} {r}: {type(e).__name__}: {e}", file=sys.stderr)
            lines.append("\t".join(["clc_tiles", impl, text(p), text(c), str(s), str(r).lower(), "=>", answer]))
    return lines


def grouped_lines(examples):
    import torch
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    lines = []
    for impl, _, mod, has_cached in impls(examples):
        for groups, c, tile, mx, cached in GROUPED:
            if not has_cached and not cached:
                continue
            ct = (tile[0] * c[0], tile[1] * c[1], tile[2])
            clusters = sum(-(-g[0] // ct[0]) * -(-g[1] // ct[1]) for g in groups)
            count = len(groups)
            kw = {"use_cached_problem_shapes": cached} if has_cached else {}

            @cute.kernel
            def grouped_kernel(params: mod.PersistentTileSchedulerParams, shapes: cute.Tensor, out: cute.Tensor):
                bx, by, bz = cute.arch.block_idx()
                gx, gy, _ = cute.arch.grid_dim()
                cta = bx + gx * (by + gy * bz)
                sched = mod.StaticPersistentGroupTileScheduler.create(
                    params, cute.arch.block_idx(), cute.arch.grid_dim(), ct, mod.create_initial_search_state(), count,
                    shapes, **kw)
                sched.prefetch_problem_shapes()
                work = sched.initial_work_tile_info()
                it = cutlass.Int32(0)
                while work.is_valid_tile:
                    g = work.group_search_result
                    m, n, l = work.tile_idx
                    if cute.arch.lane_idx() == 0:
                        out[cta, it, 0] = m
                        out[cta, it, 1] = n
                        out[cta, it, 2] = l
                        out[cta, it, 3] = g.group_idx
                        out[cta, it, 4] = g.cta_tile_idx_m
                        out[cta, it, 5] = g.cta_tile_idx_n
                        out[cta, it, 6] = g.problem_shape_m
                        out[cta, it, 7] = g.problem_shape_n
                        out[cta, it, 8] = g.problem_shape_k
                        out[cta, it, 9] = g.cta_tile_count_k
                    it += 1
                    sched.advance_to_next_work()
                    work = sched.get_current_work()

            @cute.jit
            def run(shapes: cute.Tensor, out: cute.Tensor):
                params = mod.PersistentTileSchedulerParams((c[0], c[1], clusters), (*c, 1))
                grid = mod.StaticPersistentGroupTileScheduler.get_grid_shape(params, mx)
                grouped_kernel(params, shapes, out).launch(grid=grid, block=(32, 1, 1))

            ctas = mx * c[0] * c[1]
            shapes = torch.tensor(groups, dtype=torch.int32, device="cuda")
            out = torch.full((ctas, clusters + 1, 10), -1, dtype=torch.int32, device="cuda")
            try:
                run(from_dlpack(shapes), from_dlpack(out))
                torch.cuda.synchronize()
                per = []
                for row in out.cpu().tolist():
                    per.append("(" + ",".join(
                        "((%d,%d,%d),%d,%d,%d,%d,%d,%d,%d)" % tuple(t) for t in row if t[3] >= 0 or t[0] >= 0) + ")")
                answer = ";".join(per)
            except Exception as e:
                answer = "ERR"
                print(f"grouped {impl} {groups[:2]} {c} {tile} {mx} {cached}: {type(e).__name__}: {e}",
                      file=sys.stderr)
            lines.append("\t".join(["grouped", impl, text(groups), text(c), text(tile), str(mx), str(cached).lower(),
                                    "=>", answer]))
    return lines


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--only", choices=["host", "device", "clusters", "clc", "grouped"])
    ap.add_argument("--cluster", help="MxN: the ctiles lines of this cluster shape only")
    ap.add_argument("--examples", help="examples/python/CuTeDSL of a CUTLASS checkout: also record its helpers")
    a = ap.parse_args()
    import cutlass
    import torch

    kinds = {a.only} if a.only else {"host", "device", "clusters", "clc", "grouped"}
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
    if "clc" in kinds:
        lines += clc_host_lines(a.examples) + clc_device_lines(a.examples)
    if "grouped" in kinds:
        lines += grouped_lines(a.examples)
    with open(a.out, "w") as f:
        f.write(f"# cute-dsl {getattr(cutlass, '__version__', '?')} tile scheduler\n")
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} lines -> {a.out}")


if __name__ == "__main__":
    main()
