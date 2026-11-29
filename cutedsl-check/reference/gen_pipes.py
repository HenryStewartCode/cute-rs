#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record the PTX that NVIDIA's CuTe DSL emits for small kernels that drive one
pipeline class each, for comparison with the same kernels written with cute-rs.

    python gen_pipes.py OUT_DIR [NAME...]

Each kernel creates one pipeline of STAGES stages in shared memory and runs `n`
(a runtime argument) iterations of its producer's and its consumer's operations,
with no data: producer acquire and commit (and the producer tail), consumer wait
and release. The kernels are compiled for the architecture the class needs with
`CUTE_DSL_ARCH`, `CUTE_DSL_KEEP_PTX` and `CUTE_DSL_DUMP_DIR`, so each leaves its
PTX in OUT_DIR/NAME.dsl/; an architecture the GPU lacks only makes the launch
fail after the PTX is written. `cutedsl-check pipes OUT_DIR` writes the cute-rs
kernels (NAME.rs.ptx) and `cmp_ptx.py --pairs gen_pipes OUT_DIR` compares them.

Needs the `nvidia-cutlass-dsl` package and a CUDA GPU of any architecture.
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
]

# For cmp_ptx.py: the cute-rs kernel NAME, the run (OUT_DIR/RUN.dsl), the DSL
# entry's name and which match to take.
Pair = namedtuple("Pair", "name run entry nth", defaults=(0,))
PAIRS = [Pair(k.name, k.name, "pipe_kernel") for k in KERNELS]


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


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--one":
        name = sys.argv[2]
        kernel = next(k for k in KERNELS if k.name == name)
        launch = build(name, kernel.threads)
        import cutlass
        try:
            launch(cutlass.Int32(3))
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
        env = dict(os.environ, CUTE_DSL_ARCH=k.arch, CUTE_DSL_KEEP_PTX="1", CUTE_DSL_DUMP_DIR=os.path.abspath(d))
        with open(os.path.join(out, k.name + ".dsl.log"), "w") as log:
            subprocess.run([sys.executable, os.path.abspath(__file__), "--one", k.name], env=env, stdout=log,
                           stderr=subprocess.STDOUT)
        ptx = [f for f in os.listdir(d) if f.endswith(".ptx")]
        print(f"{k.name:<20} {k.arch:<8} {'ok' if ptx else 'no PTX (see the log)'}")


if __name__ == "__main__":
    main()
