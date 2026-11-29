// SPDX-License-Identifier: MIT OR Apache-2.0

//! The cute-rs side of the pipeline comparison: the kernels of `reference/gen_pipes.py`, each
//! driving one pipeline class, written with cute-rs's pipelines.
//!
//! ```text
//! cutedsl-check pipes OUT_DIR [NAME...]
//! ```
//!
//! writes `OUT_DIR/NAME.rs.ptx`; `reference/cmp_ptx.py --pairs gen_pipes OUT_DIR` compares them
//! with the PTX `gen_pipes.py` records. Each kernel creates one pipeline of [`STAGES`] stages
//! in shared memory and runs `n` (a runtime argument) iterations of its producer's operations
//! (acquire, commit, then the producer tail) and its consumer's (wait, release), with no data.

use cute::cute_struct;
use cute::pipeline::{
    Agent, CooperativeGroup, Pipeline, PipelineAsync, PipelineAsyncOptions, PipelineAsyncUmma, PipelineCpAsync,
    PipelineState, PipelineTmaAsync, PipelineTmaAsyncOptions, PipelineTmaUmma, PipelineTmaUmmaOptions,
    PipelineUmmaAsync, PipelineUmmaOptions, PipelineUserType, make_pipeline_state,
};
use cute::prelude::*;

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
    ]
}
