// SPDX-License-Identifier: MIT OR Apache-2.0

//! The cute-rs side of the pipeline comparison: the kernels of `reference/gen_pipes.py`, each
//! driving one pipeline class, written with cute-rs's pipelines.
//!
//! ```text
//! cutedsl-check pipes OUT_DIR [NAME...]
//! ```
//!
//! writes `OUT_DIR/NAME.rs.ptx`; `reference/cmp_ptx.py --pairs gen_pipes OUT_DIR` compares them
//! with the PTX `gen_pipes.py` records. Each `pipe.*` kernel but the `.data` ones creates one
//! pipeline of [`STAGES`] stages in shared memory and runs `n` (a runtime argument) iterations
//! of its producer's operations (acquire, commit, then the producer tail) and its consumer's
//! (wait, release), with no data. The `.data` kernels move data through the pipeline
//! ([`cp_async_data`], [`tma_async_data`]), and `sched.clc` runs the cluster launch control
//! scheduler's loop ([`clc_sched`]).

use cute_rs::cpasync;
use cute_rs::cute_struct;
use cute_rs::pipeline::{
    Agent, CooperativeGroup, Pipeline, PipelineAsync, PipelineAsyncOptions, PipelineAsyncUmma, PipelineBarriers,
    PipelineClcFetchAsync, PipelineClcFetchAsyncOptions, PipelineCpAsync, PipelineState, PipelineTmaAsync,
    PipelineTmaAsyncOptions, PipelineTmaUmma, PipelineTmaUmmaOptions, PipelineUmmaAsync, PipelineUmmaOptions,
    PipelineUserType, make_pipeline_state,
};
use cute_rs::prelude::*;
use cute_rs::utils::{ClcDynamicPersistentTileScheduler, ClcDynamicPersistentTileSchedulerParams};

use crate::ptx::{Pair, pair};

/// The stages of every pipeline (the generator's `STAGES`).
pub const STAGES: usize = 4;
/// The transaction bytes of the TMA pipelines (`TX_BYTES`).
const TX_BYTES: i32 = 1024;

cute_struct! {
    /// The kernels' shared memory: the pipeline's `2 * STAGES` mbarriers.
    pub struct SharedStorage() {
        mbar: MemRange<i64>[2 * STAGES],
    }
}

/// Which side runs in which warps: warp 0, or warps 1 to 4 of a 160-thread block.
#[derive(Clone, Copy)]
enum Warps {
    First,
    Second,
    Rest,
}

impl Warps {
    fn holds(self, warp: Int32) -> Boolean {
        match self {
            Warps::First => warp.eq(0),
            Warps::Second => warp.eq(1),
            Warps::Rest => warp.ge(1),
        }
    }
}

/// The kernel `NAME` of `gen_pipes.py`: `make` creates the pipeline from the barriers' storage.
fn kernel<P: Pipeline + 'static>(
    name: &'static str,
    threads: u32,
    (producer, consumer): (Warps, Warps),
    make: impl Fn(Ptr<u64>) -> P + 'static,
) -> Kernel {
    Kernel::builder(name.replace(".", "_")).block_dim([threads, 1, 1]).build(|| {
        let n = param_scalar::<i32>("n");
        let warp = make_warp_uniform(warp_idx());
        let storage = SharedStorage::allocate_aligned(64);
        let pipe = make(storage.mbar.data_ptr().cast::<u64>());
        if_(producer.holds(warp), || {
            let state = make_pipeline_state(PipelineUserType::Producer, STAGES);
            let mut state: PipelineState = for_range_carry(0, n, 1, state, |_, mut state| {
                pipe.producer_acquire(&state, None);
                pipe.producer_commit(&state);
                state.advance();
                state
            });
            pipe.producer_tail(&mut state);
        });
        if_(consumer.holds(warp), || {
            let state = make_pipeline_state(PipelineUserType::Consumer, STAGES);
            for_range_carry(0, n, 1, state, |_, mut state| {
                pipe.consumer_wait(&state, None);
                pipe.consumer_release(&state);
                state.advance();
                state
            });
        });
    })
}

fn thread(n: usize) -> CooperativeGroup {
    CooperativeGroup::new(Agent::Thread, n)
}

/// A single CTA, `(1, 1, 1, 1)`, as the generator passes it.
fn single() -> Option<Layout> {
    Some(Layout::col_major((1, 1, 1, 1)))
}

/// The elements of a `pipe.cp_async.data` tile (`CP_TILE`): four Float32 per lane.
pub const CP_TILE: usize = 128;
/// The tile of `pipe.tma_async.data` (`TMA_TILE`).
const TMA_TILE: (usize, usize) = (64, 64);
/// The problem `sched.clc` is built for (`CLC_PROBLEM`).
const CLC_PROBLEM: (usize, usize, usize) = (5, 3, 2);

/// `pipe.cp_async.data` for `tiles` tiles: warp 0 copies tile `i` of `src` into a stage of a
/// `PipelineCpAsync` with 16-byte `cp.async` (`.cg`) per lane and commits it; warp 1 waits,
/// writes `2 x + i` of each element to `dst` and releases. Parameters `src`, `dst` (`tiles *
/// CP_TILE` Float32 each) and `n`, the tiles to move.
pub fn cp_async_data(tiles: usize) -> Kernel {
    Kernel::builder("pipe_cp_async_data").block_dim([64, 1, 1]).build(move || {
        let src = param_tensor_aligned::<f32>("src", Layout::col_major(tiles * CP_TILE), 16);
        let dst = param_tensor_aligned::<f32>("dst", Layout::col_major(tiles * CP_TILE), 16);
        let n = param_scalar::<i32>("n");
        let warp = make_warp_uniform(warp_idx());
        let lane = lane_idx();
        let storage = SharedStorage::allocate_aligned(64);
        let data = make_smem_tensor_aligned::<f32>(Layout::col_major(STAGES * CP_TILE), 16);
        let options =
            PipelineAsyncOptions { barrier_storage: Some(storage.mbar.data_ptr().cast::<u64>()), ..Default::default() };
        let pipe = PipelineCpAsync::create(STAGES, thread(32), thread(32), options);
        let atom = make_copy_atom::<f32>(CopyOp::CpAsync { bytes: 16, bypass_l1: true });
        let tile = CP_TILE as i32;
        if_(warp.eq(0), || {
            let state = make_pipeline_state(PipelineUserType::Producer, STAGES);
            let mut state: PipelineState = for_range_carry(0, n, 1, state, |i, mut state| {
                pipe.producer_acquire(&state, None);
                let from = src.ptr().offset(i * tile + lane * 4);
                let to = data.ptr().offset(state.index() * tile + lane * 4);
                copy(&atom, &make_tensor(&from, Layout::col_major(4)), &make_tensor(&to, Layout::col_major(4)));
                pipe.producer_commit(&state);
                state.advance();
                state
            });
            pipe.producer_tail(&mut state);
        });
        if_(warp.eq(1), || {
            let state = make_pipeline_state(PipelineUserType::Consumer, STAGES);
            for_range_carry(0, n, 1, state, |i, mut state| {
                pipe.consumer_wait(&state, None);
                for j in 0..4 {
                    let x = data.load(state.index() * tile + lane * 4 + j);
                    dst.store(i * tile + lane * 4 + j, x * 2.0f32 + i.to::<f32>());
                }
                pipe.consumer_release(&state);
                state.advance();
                state
            });
        });
    })
}

/// `pipe.tma_async.data`: warp 0 loads tile `i` (64 x 64 Float16) of the `(64, cols)` row-major
/// `src` with TMA into a stage of a `PipelineTmaAsync`; warp 1 waits, adds up each lane's two
/// columns of the tile into `dst` (`(rows, 64)` Float32) and releases.
fn tma_async_data() -> Kernel {
    let (tm, tn) = TMA_TILE;
    Kernel::builder("pipe_tma_async_data").block_dim([64, 1, 1]).target(Arch::Sm90a).build(move || {
        let cols = param_extent("cols", 16);
        let rows = param_extent("rows", 1);
        let src = param_tensor_aligned::<F16>("src", Layout::new((tm, cols), (cols, 1)), 16);
        let dst = global_parameter_tensor::<f32>("dst", Layout::new((rows, tn), (tn, 1)));
        let n = param_scalar::<i32>("n");
        let smem_layout = Layout::new((tm, tn), (tn, 1));
        let (atom, tma_src) =
            cpasync::make_tiled_tma_atom(cpasync::CopyBulkTensorTileG2SOp::default(), &src, smem_layout, (tm, tn), 1)
                .into();
        let warp = make_warp_uniform(warp_idx());
        let lane = lane_idx();
        let storage = SharedStorage::allocate_aligned(64);
        let data = make_smem_tensor_aligned::<F16>(Layout::new((tm, tn, STAGES), (tn, 1, tm * tn)), 1024);
        let options = PipelineTmaAsyncOptions {
            barrier_storage: Some(storage.mbar.data_ptr().cast::<u64>()),
            cta_layout_vmnk: single(),
            ..Default::default()
        };
        let pipe = PipelineTmaAsync::create(STAGES, thread(1), thread(32), (tm * tn * 2) as i32, options);
        let tiles = local_tile(&tma_src, (tm, tn), (0, ..));
        let (t_as, t_ag) =
            cpasync::tma_partition(&atom, 0, &make_layout(1, 0), &data.group_modes(0, 2), &tiles.group_modes(0, 2));
        if_(warp.eq(0), || {
            let state = make_pipeline_state(PipelineUserType::Producer, STAGES);
            let mut state: PipelineState = for_range_carry(0, n, 1, state, |i, mut state| {
                pipe.producer_acquire(&state, None);
                let bar = pipe.producer_get_barrier(&state);
                let (from, to) = (t_ag.slice((.., i)), t_as.slice((.., state.index())));
                if_(elect_one(), || copy_with(&atom, &from, &to, CopyArgs::new().tma_bar_ptr(&bar)));
                pipe.producer_commit(&state);
                state.advance();
                state
            });
            pipe.producer_tail(&mut state);
        });
        if_(warp.eq(1), || {
            let state = make_pipeline_state(PipelineUserType::Consumer, STAGES);
            for_range_carry(0, n, 1, state, |i, mut state| {
                pipe.consumer_wait(&state, None);
                for j in 0..2 {
                    let col = lane + 32 * j;
                    let mut acc = Float32::from(0.0f32);
                    for r in 0..tm {
                        acc = acc + data.load((r as i32, col, state.index())).to::<f32>();
                    }
                    dst.store((i, col), acc);
                }
                pipe.consumer_release(&state);
                state.advance();
                state
            });
        });
    })
}

cute_struct! {
    /// `sched.clc`'s shared memory: the pipeline's two mbarriers and the 16-byte response.
    pub struct ClcStorage() {
        mbar: MemRange<i64>[2],
        response: MemRange<i32>[4],
    }
}

/// `sched.clc`: warp 0 walks the CLC scheduler's tiles, writing a 1 for each, and waits for the
/// next response of a one-stage `PipelineClcFetchAsync`; warp 1 issues the queries
/// (`advance_to_next_work`) and reads each response too, to know when to stop.
fn clc_sched() -> Kernel {
    let (mt, nt, lt) = CLC_PROBLEM;
    Kernel::builder("clc_kernel").block_dim([64, 1, 1]).target(Arch::Sm100a).build(move || {
        let out = global_parameter_tensor::<i32>("out", Layout::col_major(mt * nt * lt));
        let params = ClcDynamicPersistentTileSchedulerParams::new(CLC_PROBLEM, [1, 1, 1], Default::default());
        let warp = make_warp_uniform(warp_idx());
        let storage = ClcStorage::allocate_aligned(64);
        let options = PipelineClcFetchAsyncOptions {
            barrier_storage: Some(storage.mbar.data_ptr().cast::<u64>()),
            cta_layout_vmnk: single(),
            ..Default::default()
        };
        let pipe = PipelineClcFetchAsync::create(1, thread(1), thread(64), 16, options);
        let response = storage.response.data_ptr();
        let sched = ClcDynamicPersistentTileScheduler::create(&params, block_idx(), grid_dim(), &response, true);
        let work = sched.initial_work_tile_info();
        if_(warp.eq(0), || {
            let consumer = make_pipeline_state(PipelineUserType::Consumer, 1);
            while_carry(
                (work, consumer),
                |(w, _)| w.is_valid_tile(),
                |(w, mut c)| {
                    let [m, n, l] = w.tile_idx();
                    if_(lane_idx().eq(0), || out.store(m + n * mt as i32 + l * (mt * nt) as i32, 1));
                    pipe.consumer_wait(&c, None);
                    let next = sched.get_current_work();
                    pipe.consumer_release(&c);
                    c.advance();
                    (next, c)
                },
            );
        });
        if_(warp.eq(1), || {
            let producer = make_pipeline_state(PipelineUserType::ProducerConsumer, 1);
            let consumer = make_pipeline_state(PipelineUserType::Consumer, 1);
            let (_, mut producer, _, _) = while_carry(
                (work, producer, consumer, sched.clone()),
                |(w, _, _, _)| w.is_valid_tile(),
                |(_, mut p, mut c, mut s)| {
                    pipe.producer_acquire(&p, None);
                    s.advance_to_next_work(&pipe.producer_get_barrier(&p));
                    p.advance();
                    pipe.consumer_wait(&c, None);
                    let next = s.get_current_work();
                    pipe.consumer_release(&c);
                    c.advance();
                    (next, p, c, s)
                },
            );
            pipe.producer_tail(&mut producer);
        });
    })
}

/// The pairs, as `gen_pipes.py`'s `KERNELS` lists them.
pub fn pairs() -> Vec<Pair> {
    vec![
        pair("pipe.async", Arch::Sm90, || {
            kernel("pipe.async", 64, (Warps::First, Warps::Second), |ptr| {
                let options = PipelineAsyncOptions { barrier_storage: Some(ptr), ..Default::default() };
                PipelineAsync::create(STAGES, thread(32), thread(32), options)
            })
        }),
        pair("pipe.cp_async", Arch::Sm90, || {
            kernel("pipe.cp_async", 64, (Warps::First, Warps::Second), |ptr| {
                let options = PipelineAsyncOptions { barrier_storage: Some(ptr), ..Default::default() };
                PipelineCpAsync::create(STAGES, thread(32), thread(32), options)
            })
        }),
        pair("pipe.tma_async", Arch::Sm90a, || {
            kernel("pipe.tma_async", 64, (Warps::First, Warps::Second), |ptr| {
                let options = PipelineTmaAsyncOptions {
                    barrier_storage: Some(ptr),
                    cta_layout_vmnk: single(),
                    ..Default::default()
                };
                PipelineTmaAsync::create(STAGES, thread(1), thread(1), TX_BYTES, options)
            })
        }),
        pair("pipe.tma_umma", Arch::Sm100a, || {
            kernel("pipe.tma_umma", 64, (Warps::First, Warps::Second), |ptr| {
                let options = PipelineTmaUmmaOptions {
                    barrier_storage: Some(ptr),
                    cta_layout_vmnk: single(),
                    ..Default::default()
                };
                PipelineTmaUmma::create(STAGES, thread(1), thread(1), TX_BYTES, options)
            })
        }),
        pair("pipe.umma_async", Arch::Sm100a, || {
            kernel("pipe.umma_async", 160, (Warps::First, Warps::Rest), |ptr| {
                let options =
                    PipelineUmmaOptions { barrier_storage: Some(ptr), cta_layout_vmnk: single(), ..Default::default() };
                PipelineUmmaAsync::create(STAGES, thread(1), thread(128), options)
            })
        }),
        pair("pipe.async_umma", Arch::Sm100a, || {
            kernel("pipe.async_umma", 160, (Warps::Rest, Warps::First), |ptr| {
                let options =
                    PipelineUmmaOptions { barrier_storage: Some(ptr), cta_layout_vmnk: single(), ..Default::default() };
                PipelineAsyncUmma::create(STAGES, thread(128), thread(1), options)
            })
        }),
        pair("pipe.cp_async.data", Arch::Sm90, || cp_async_data(9)),
        pair("pipe.tma_async.data", Arch::Sm90a, tma_async_data),
        pair("sched.clc", Arch::Sm100a, clc_sched),
    ]
}
