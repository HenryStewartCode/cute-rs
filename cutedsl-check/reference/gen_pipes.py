#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record the PTX that NVIDIA's CuTe DSL emits for small kernels that drive one
pipeline class each, for comparison with the same kernels written with cute-rs.

    python gen_pipes.py OUT_DIR [NAME...]

The `pipe.*` kernels other than the `.data` ones create one pipeline of STAGES
stages in shared memory and run `n` (a runtime argument) iterations of its
producer's and its consumer's operations, with no data: producer acquire and
commit (and the producer tail), consumer wait and release.

The `.data` kernels move data through the pipeline:

* `pipe.cp_async.data` (sm_90): warp 0 copies tile `i` of `src` (128 Float32)
  into a stage with 16-byte `cp.async` per lane and commits it; warp 1 waits,
  writes `2 x + i` of each element to `dst` and releases. CuTe DSL builds
  `PipelineCpAsync` for sm_90 and later only. On such a GPU the kernel runs,
  and its output is saved (OUT_DIR/cases/, in `gen_outputs.py`'s format) for
  `cutedsl-check outputs`.
* `pipe.tma_async.data` (sm_90a): warp 0 loads tile `i` (64 x 64 Float16) of a
  `(64, 64 n)` row-major tensor with TMA into a stage of a `PipelineTmaAsync`;
  warp 1 waits, adds each lane's column of the tile to `dst` and releases.

`sched.clc` (sm_100a) is the cluster launch control scheduler's loop: warp 0
walks its tiles, writing each one's coordinates, and waits for the next
response of a one-stage `PipelineClcFetchAsync`; warp 1 issues the queries.

The kernels are compiled for the architecture they need with
`CUTE_DSL_ARCH`, `CUTE_DSL_KEEP_PTX` and `CUTE_DSL_DUMP_DIR`, so each leaves its
PTX in OUT_DIR/NAME.dsl/; an architecture the GPU lacks only makes the launch
fail after the PTX is written. `cutedsl-check pipes OUT_DIR` writes the cute-rs
kernels (NAME.rs.ptx) and `cmp_ptx.py --pairs gen_pipes OUT_DIR` compares them.

Needs the `nvidia-cutlass-dsl` package, PyTorch and a CUDA GPU of any
architecture.
"""

import os
import subprocess
import sys
from collections import namedtuple

STAGES = 4
TX_BYTES = 1024

# A kernel: its name, the architecture it is compiled for and its block size.
Kernel = namedtuple("Kernel", "name arch threads")

KERNELS = [
    Kernel("pipe.async", "sm_90", 64),
    Kernel("pipe.cp_async", "sm_90", 64),
    Kernel("pipe.tma_async", "sm_90a", 64),
    Kernel("pipe.tma_umma", "sm_100a", 64),
    Kernel("pipe.umma_async", "sm_100a", 160),
    Kernel("pipe.async_umma", "sm_100a", 160),
    Kernel("pipe.cp_async.data", "sm_90", 64),
    Kernel("pipe.tma_async.data", "sm_90a", 64),
    Kernel("sched.clc", "sm_100a", 64),
]

# The `.data` kernels: the elements of a cp.async tile, the TMA tile, and the tile counts of
# the cases run on the GPU.
CP_TILE = 128
TMA_TILE = (64, 64)
DATA_TILES = (1, 4, 9)
# The problem `sched.clc` is built for (tiles M, N, L).
CLC_PROBLEM = (5, 3, 2)

# For cmp_ptx.py: the cute-rs kernel NAME, the run (OUT_DIR/RUN.dsl), the DSL
# entry's name and which match to take.
Pair = namedtuple("Pair", "name run entry nth", defaults=(0,))
PAIRS = [Pair(k.name, k.name, "clc_kernel" if k.name == "sched.clc" else "pipe_kernel") for k in KERNELS]


def build(name, threads):
    import cutlass
    import cutlass.cute as cute
    from cutlass import pipeline

    thread = pipeline.Agent.Thread

    def make(storage):
        ptr = storage.mbar.data_ptr()
        single = cute.make_layout((1, 1, 1, 1))
        if name == "pipe.async":
            return pipeline.PipelineAsync.create(
                barrier_storage=ptr, num_stages=STAGES, producer_group=pipeline.CooperativeGroup(thread, 32),
                consumer_group=pipeline.CooperativeGroup(thread, 32))
        if name == "pipe.cp_async":
            return pipeline.PipelineCpAsync.create(
                barrier_storage=ptr, num_stages=STAGES, producer_group=pipeline.CooperativeGroup(thread, 32),
                consumer_group=pipeline.CooperativeGroup(thread, 32))
        if name == "pipe.tma_async":
            return pipeline.PipelineTmaAsync.create(
                barrier_storage=ptr, num_stages=STAGES, producer_group=pipeline.CooperativeGroup(thread),
                consumer_group=pipeline.CooperativeGroup(thread, 1), tx_count=TX_BYTES, cta_layout_vmnk=single)
        if name == "pipe.tma_umma":
            return pipeline.PipelineTmaUmma.create(
                barrier_storage=ptr, num_stages=STAGES, producer_group=pipeline.CooperativeGroup(thread),
                consumer_group=pipeline.CooperativeGroup(thread, 1), tx_count=TX_BYTES, cta_layout_vmnk=single)
        if name == "pipe.umma_async":
            return pipeline.PipelineUmmaAsync.create(
                barrier_storage=ptr, num_stages=STAGES, producer_group=pipeline.CooperativeGroup(thread),
                consumer_group=pipeline.CooperativeGroup(thread, 128), cta_layout_vmnk=single)
        if name == "pipe.async_umma":
            return pipeline.PipelineAsyncUmma.create(
                barrier_storage=ptr, num_stages=STAGES, producer_group=pipeline.CooperativeGroup(thread, 128),
                consumer_group=pipeline.CooperativeGroup(thread), cta_layout_vmnk=single)
        raise SystemExit(f"unknown kernel {name}")

    # The producer and consumer warps: the MMA warp is warp 0 where a UMMA pipeline's
    # producer or consumer is one thread, and warps 1 to 4 are the other side.
    many = threads == 160
    producer_warp, consumer_warp = 0, 1
    if name == "pipe.async_umma":
        producer_warp, consumer_warp = 1, 0

    @cute.kernel
    def pipe_kernel(n: cutlass.Int32):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2 * STAGES]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage, 64)
        pipe = make(storage)
        is_producer = (warp_idx >= 1) if (many and producer_warp == 1) else (warp_idx == producer_warp)
        is_consumer = (warp_idx >= 1) if (many and consumer_warp == 1) else (warp_idx == consumer_warp)
        if is_producer:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
            for _ in cutlass.range(n, unroll=1):
                pipe.producer_acquire(state)
                pipe.producer_commit(state)
                state.advance()
            pipe.producer_tail(state)
        if is_consumer:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
            for _ in cutlass.range(n, unroll=1):
                pipe.consumer_wait(state)
                pipe.consumer_release(state)
                state.advance()

    @cute.jit
    def launch(n: cutlass.Int32):
        pipe_kernel(n).launch(grid=(1, 1, 1), block=(threads, 1, 1))

    return launch


def cp_async_data():
    """`pipe.cp_async.data`: the host function, launched with `src`, `dst` and the tile count."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import pipeline
    from cutlass.cute.nvgpu import cpasync

    thread = pipeline.Agent.Thread

    @cute.kernel
    def pipe_kernel(src: cute.Tensor, dst: cute.Tensor, n: cutlass.Int32):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2 * STAGES]
            data: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, STAGES * CP_TILE], 16]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage, 64)
        pipe = pipeline.PipelineCpAsync.create(
            barrier_storage=storage.mbar.data_ptr(), num_stages=STAGES,
            producer_group=pipeline.CooperativeGroup(thread, 32), consumer_group=pipeline.CooperativeGroup(thread, 32))
        sdata = storage.data.get_tensor(cute.make_layout((4, 32, STAGES), stride=(1, 4, CP_TILE)))
        gsrc = cute.make_tensor(src.iterator, cute.make_layout((4, 32, n), stride=(1, 4, CP_TILE)))
        gdst = cute.make_tensor(dst.iterator, cute.make_layout((4, 32, n), stride=(1, 4, CP_TILE)))
        atom = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), cutlass.Float32,
                                   num_bits_per_copy=128)
        if warp_idx == 0:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
            for i in cutlass.range(n, unroll=1):
                pipe.producer_acquire(state)
                cute.copy(atom, gsrc[(None, lane, i)], sdata[(None, lane, state.index)])
                pipe.producer_commit(state)
                state.advance()
            pipe.producer_tail(state)
        if warp_idx == 1:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
            for i in cutlass.range(n, unroll=1):
                pipe.consumer_wait(state)
                for j in cutlass.range_constexpr(4):
                    gdst[j, lane, i] = sdata[j, lane, state.index] * cutlass.Float32(2.0) + cutlass.Float32(i)
                pipe.consumer_release(state)
                state.advance()

    @cute.jit
    def launch(src: cute.Tensor, dst: cute.Tensor, n: cutlass.Int32):
        pipe_kernel(src, dst, n).launch(grid=(1, 1, 1), block=(64, 1, 1))

    return launch


def tma_async_data():
    """`pipe.tma_async.data`: the host function, launched with `src` (64, 64 n), `dst` (64 n,
    32) and the tile count."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import pipeline
    from cutlass.cute.nvgpu import cpasync

    thread = pipeline.Agent.Thread
    tile_bytes = TMA_TILE[0] * TMA_TILE[1] * 2

    @cute.kernel
    def pipe_kernel(atom: cute.CopyAtom, tma_src: cute.Tensor, dst: cute.Tensor, n: cutlass.Int32):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2 * STAGES]
            data: cute.struct.Align[cute.struct.MemRange[cutlass.Float16, STAGES * TMA_TILE[0] * TMA_TILE[1]], 1024]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage, 64)
        pipe = pipeline.PipelineTmaAsync.create(
            barrier_storage=storage.mbar.data_ptr(), num_stages=STAGES,
            producer_group=pipeline.CooperativeGroup(thread), consumer_group=pipeline.CooperativeGroup(thread, 32),
            tx_count=tile_bytes, cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)))
        layout = cute.make_layout((TMA_TILE[0], TMA_TILE[1], STAGES),
                                  stride=(TMA_TILE[1], 1, TMA_TILE[0] * TMA_TILE[1]))
        sdata = storage.data.get_tensor(layout)
        gtiles = cute.local_tile(tma_src, TMA_TILE, (0, None))
        tAs, tAg = cpasync.tma_partition(atom, 0, cute.make_layout(1), cute.group_modes(sdata, 0, 2),
                                         cute.group_modes(gtiles, 0, 2))
        if warp_idx == 0:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, STAGES)
            for i in cutlass.range(n, unroll=1):
                pipe.producer_acquire(state)
                cute.copy(atom, tAg[(None, i)], tAs[(None, state.index)], tma_bar_ptr=pipe.producer_get_barrier(state))
                pipe.producer_commit(state)
                state.advance()
            pipe.producer_tail(state)
        if warp_idx == 1:
            state = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, STAGES)
            for i in cutlass.range(n, unroll=1):
                pipe.consumer_wait(state)
                for j in cutlass.range_constexpr(2):
                    acc = cutlass.Float32(0.0)
                    for r in cutlass.range_constexpr(TMA_TILE[0]):
                        acc = acc + sdata[r, lane + 32 * j, state.index].to(cutlass.Float32)
                    dst[i, lane + 32 * j] = acc
                pipe.consumer_release(state)
                state.advance()

    @cute.jit
    def launch(src: cute.Tensor, dst: cute.Tensor, n: cutlass.Int32):
        layout = cute.make_layout(TMA_TILE, stride=(TMA_TILE[1], 1))
        atom, tma_src = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileG2SOp(), src, layout, TMA_TILE)
        pipe_kernel(atom, tma_src, dst, n).launch(grid=(1, 1, 1), block=(64, 1, 1))

    return launch


def clc_sched():
    """`sched.clc`: the host function, launched with `out` (one Int32 per tile of CLC_PROBLEM)."""
    import cutlass
    import cutlass.cute as cute
    from cutlass import pipeline, utils

    thread = pipeline.Agent.Thread
    m_tiles, n_tiles, _ = CLC_PROBLEM

    @cute.kernel
    def clc_kernel(params: utils.ClcDynamicPersistentTileSchedulerParams, out: cute.Tensor):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        @cute.struct
        class SharedStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, 2]
            response: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, 4], 16]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage, 64)
        pipe = pipeline.PipelineClcFetchAsync.create(
            barrier_storage=storage.mbar.data_ptr(), num_stages=1, producer_group=pipeline.CooperativeGroup(thread),
            consumer_group=pipeline.CooperativeGroup(thread, 64), tx_count=16,
            cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)))
        sched = utils.ClcDynamicPersistentTileScheduler.create(params, cute.arch.block_idx(), cute.arch.grid_dim(),
                                                               storage.response.data_ptr())
        work = sched.initial_work_tile_info()
        if warp_idx == 0:
            consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            while work.is_valid_tile:
                m, n, l = work.tile_idx
                if cute.arch.lane_idx() == 0:
                    out[m + m_tiles * (n + n_tiles * l)] = cutlass.Int32(1)
                pipe.consumer_wait(consumer)
                work = sched.get_current_work()
                pipe.consumer_release(consumer)
                consumer.advance()
        if warp_idx == 1:
            producer = pipeline.make_pipeline_state(pipeline.PipelineUserType.ProducerConsumer, 1)
            consumer = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)
            while work.is_valid_tile:
                pipe.producer_acquire(producer)
                sched.advance_to_next_work(pipe.producer_get_barrier(producer))
                producer.advance()
                pipe.consumer_wait(consumer)
                work = sched.get_current_work()
                pipe.consumer_release(consumer)
                consumer.advance()
            pipe.producer_tail(producer)

    @cute.jit
    def launch(out: cute.Tensor):
        params = utils.ClcDynamicPersistentTileSchedulerParams(CLC_PROBLEM, (1, 1, 1))
        grid = utils.ClcDynamicPersistentTileScheduler.get_grid_shape(params)
        clc_kernel(params, out).launch(grid=grid, block=(64, 1, 1))

    return launch


def run_data(name, out):
    """Compile and launch a `.data` kernel or `sched.clc`; save what the cp.async kernel computes
    on the GPU under OUT/cases/."""
    import torch
    import cutlass
    from cutlass.cute.runtime import from_dlpack

    if name == "sched.clc":
        t = torch.zeros(CLC_PROBLEM[0] * CLC_PROBLEM[1] * CLC_PROBLEM[2], dtype=torch.int32, device="cuda")
        clc_sched()(from_dlpack(t))
        return
    if name == "pipe.tma_async.data":
        n = 3
        src = torch.randn((TMA_TILE[0], TMA_TILE[1] * n), dtype=torch.float16, device="cuda")
        dst = torch.zeros((n, TMA_TILE[1]), dtype=torch.float32, device="cuda")
        tma_async_data()(from_dlpack(src, assumed_align=16), from_dlpack(dst), cutlass.Int32(n))
        return
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from gen_outputs import Case

    launch = cp_async_data()
    gen = torch.Generator().manual_seed(20261129)
    for n in DATA_TILES:
        c = Case("pipe.cp_async.data", n=n)
        src = c.input("src", "f32", torch.randn(n * CP_TILE, generator=gen)).cuda()
        dst = torch.full((n * CP_TILE,), float("nan"), dtype=torch.float32, device="cuda")
        launch(from_dlpack(src, assumed_align=16), from_dlpack(dst, assumed_align=16), cutlass.Int32(n))
        torch.cuda.synchronize()
        c.output("dst", "f32", dst)
        c.write(os.path.join(out, "cases", f"pipe.cp_async.data.{n}"))


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--one":
        name = sys.argv[2]
        kernel = next(k for k in KERNELS if k.name == name)
        import cutlass
        try:
            if name.endswith(".data") or name == "sched.clc":
                run_data(name, sys.argv[3])
            else:
                build(name, kernel.threads)(cutlass.Int32(3))
        except Exception as e:  # the launch fails on a GPU of another architecture
            print(f"{name}: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}")
        return
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    out = sys.argv[1]
    only = sys.argv[2:]
    for k in KERNELS:
        if only and k.name not in only:
            continue
        d = os.path.join(out, k.name + ".dsl")
        os.makedirs(d, exist_ok=True)
        # The file cache can hand back another kernel's compiled function: it is off. Each kernel
        # runs in a process of its own with a dump directory of its own.
        env = dict(os.environ, CUTE_DSL_ARCH=k.arch, CUTE_DSL_KEEP_PTX="1", CUTE_DSL_DUMP_DIR=os.path.abspath(d),
                   CUTE_DSL_DISABLE_FILE_CACHING="1")
        with open(os.path.join(out, k.name + ".dsl.log"), "w") as log:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--one", k.name, os.path.abspath(out)],
                           env=env, stdout=log, stderr=subprocess.STDOUT)
        ptx = [f for f in os.listdir(d) if f.endswith(".ptx")]
        print(f"{k.name:<20} {k.arch:<8} {'ok' if ptx else 'no PTX (see the log)'}")


if __name__ == "__main__":
    main()
