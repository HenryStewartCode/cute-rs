//! A `tcgen05.commit` multicast to another CTA pair's mbarrier orders that pair's later
//! TMA writes after this pair's MMAs, and so after the copies those MMAs waited for.
//!
//! In a 2 x 2 cluster of CTA pairs with multicast, CTA 1 multicasts its slice of A into
//! CTA 3 too, and the MMA of the pair (2, 3) reads it; that MMA's commit arrives on CTA 1's
//! "empty" mbarrier. When the A/B ring wraps, CTA 1's TMA overwrites the stage in CTA 3,
//! which copies that landed in CTA 3 last wrote. The simulator published only the
//! mbarrier's own CTA's agent time on a commit's arrival, so the overwrite looked
//! unordered after those copies (a false data race). Both GEMMs need more k-tiles than
//! A/B stages (6 here) for the ring to wrap: 448 / 64 = 7.

// Each example includes its own copies of shared modules.
#![allow(clippy::duplicate_mod)]
// The examples are included as modules: their `main`s and unused helpers are dead here.
#![allow(dead_code)]

#[path = "../examples/custom_epilogue_dense_gemm.rs"]
mod custom;
#[path = "../examples/blackwell_dense_gemm.rs"]
mod dense;

use custom::efc::dense_gemm::EFC_GEMM_2CTA_MULTICAST;
use cute_rs::cpasync;
use cute_rs::memory::{TmemAllocator, TmemAllocatorOptions};
use cute_rs::nvgpu::{make_tiled_tma_atom_a, make_tiled_tma_atom_b};
use cute_rs::pipeline::{
    self, Agent, CooperativeGroup, CtaGroup as PipeCtaGroup, NamedBarrier, Pipeline, PipelineTmaUmma,
    PipelineTmaUmmaOptions, PipelineUmmaAsync, PipelineUmmaOptions,
};
use cute_rs::prelude::*;
use cute_rs::tcgen05::{Field, Ld32x32bOp, MmaNumberOfBlocksInvolved, Repetition, TMEM_or_SMEM};
use cute_rs::utils::LayoutEnum;
use cute_rs::utils::sm100::{
    cluster_shape_to_tma_atom_a, cluster_shape_to_tma_atom_b, make_smem_layout_a, make_smem_layout_b,
    make_trivial_tiled_mma,
};

/// The smallest reproduction: one cluster tile, seven k-tiles; race detection on and the
/// result exact.
#[test]
fn efc_gemm_2cta_multicast_ring_wrap_is_race_free() {
    let opts = SimOptions { detect_races: true, ..Default::default() };
    let run =
        custom::run(EFC_GEMM_2CTA_MULTICAST, (256, 256, 448), custom::FLOAT32, LayoutEnum::ROW_MAJOR, 1, &opts, &[]);
    run.assert_close("custom 2cta multicast 256x256x448", 0.0, 0.0);
}

/// The plain dense GEMM, whose 2 x 2 multicast build matched NVIDIA's on a B200, shows
/// the same pattern.
#[test]
fn dense_gemm_2cta_multicast_ring_wrap_is_race_free() {
    let opts = SimOptions { detect_races: true, ..Default::default() };
    dense::run_with::<f32>(&dense::DENSE_GEMM_2CTA_MULTICAST, (256, 256, 448), &opts, &[]);
}

/// The reported size: several tiles per persistent cluster and a ragged last k-tile.
#[test]
#[ignore = "slow: about three minutes in release"]
fn efc_gemm_2cta_multicast_reported_size() {
    let opts = SimOptions { detect_races: true, ..Default::default() };
    let run =
        custom::run(EFC_GEMM_2CTA_MULTICAST, (1000, 776, 520), custom::FLOAT32, LayoutEnum::ROW_MAJOR, 2, &opts, &[]);
    run.assert_close("custom 2cta multicast 1000x776x520", 0.0, 0.0);
}

// ---------------------------------------------------------------------------------------
// The same traffic in a small kernel, with and without the hazard.
// ---------------------------------------------------------------------------------------

/// K: two k-tiles of 64 through one stage, so the second load reuses the stage.
const K: usize = 128;
/// M of the pair's tile, N of each pair's tile; C is `M x 2N`.
const M: usize = 256;
const N: usize = 128;

/// `C = A B^T` (A `(256, 128)`, B `(256, 128)` K-major f16, C row-major f32) on a
/// `(2, 2, 1)` cluster of two CTA pairs through a one-stage `PipelineTmaUmma`. Pair `n`
/// computes columns `n * 128..`; each CTA loads half of its A slice and multicasts it to the
/// CTA with the same M coordinate in the other pair. Warp 0 of each CTA produces; the even
/// CTA's warp 0 also waits, issues `256x128x16` MMAs and releases the stage.
///
/// With `hazard`, the release names only the MMA's own pair and the empty barrier counts
/// one arrival: a CTA then reuses the stage once its own pair's MMA is done, while the
/// other pair's MMA may still be reading the half the CTA multicast into it. That is a
/// real hazard on hardware.
fn pair_mcast_kernel(hazard: bool) -> Kernel {
    Kernel::builder("pair_mcast").block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let tiler = (M, N, 64);
        let a = param_tensor_aligned::<F16>("a", Layout::new((M, K), (K, 1)), 16);
        let b = param_tensor_aligned::<F16>("b", Layout::new((2 * N, K), (K, 1)), 16);
        let c = global_parameter_tensor::<f32>("c", Layout::new((M, 2 * N), (2 * N, 1)));
        let mma = make_trivial_tiled_mma(
            DType::F16,
            DType::F16,
            MN_Major_Or_K_Major::K_Major,
            MN_Major_Or_K_Major::K_Major,
            DType::F32,
            MmaNumberOfBlocksInvolved::TWO,
            (M, N),
            TMEM_or_SMEM::SMEM,
        );
        let cluster = (2, 2, 1);
        let vmnk = Layout::col_major(cluster).tiled_divide(&Tree::Branch(vec![Tree::Leaf(Some(mma.thr_id().clone()))]));
        let sa_layout = make_smem_layout_a(&mma, tiler, DType::F16, 1, None);
        let sb_layout = make_smem_layout_b(&mma, tiler, DType::F16, 1, None);
        let op_a = cluster_shape_to_tma_atom_a(cluster, mma.thr_id()).unwrap();
        let op_b = cluster_shape_to_tma_atom_b(cluster, mma.thr_id()).unwrap();
        let (atom_a, tma_a) =
            make_tiled_tma_atom_a(op_a, &a, sa_layout.select(&[0, 1, 2]), tiler, &mma, Some(vmnk.shape().clone()))
                .into();
        let (atom_b, tma_b) =
            make_tiled_tma_atom_b(op_b, &b, sb_layout.select(&[0, 1, 2]), tiler, &mma, Some(vmnk.shape().clone()))
                .into();
        let sa = make_smem_tensor_aligned::<F16>(sa_layout.clone(), 1024);
        let sb = make_smem_tensor_aligned::<F16>(sb_layout.clone(), 1024);

        let mut tmem = TmemAllocator::new(
            NamedBarrier::new(1, 128),
            TmemAllocatorOptions { is_two_cta: true, arch: Arch::Sm100a, ..Default::default() },
        );
        let one = CooperativeGroup::new(Agent::Thread, 1);
        let tx = size_in_bytes::<F16>(&sa_layout.select(&[0, 1, 2])).as_static().unwrap()
            + size_in_bytes::<F16>(&sb_layout.select(&[0, 1, 2])).as_static().unwrap();
        let tx = (tx * 2) as i32;
        // The MMAs that read what a CTA loads: its pair's, and the other pair's through A.
        let consumers = if hazard { 1 } else { vmnk.mode(1).size() + vmnk.mode(2).size() - 1 };
        let ab = PipelineTmaUmma::create(
            1,
            one,
            CooperativeGroup::new(Agent::Thread, consumers),
            tx,
            PipelineTmaUmmaOptions { cta_layout_vmnk: Some(vmnk.clone()), ..Default::default() },
        );
        let acc = PipelineUmmaAsync::create(
            1,
            one,
            CooperativeGroup::new(Agent::Thread, 256),
            PipelineUmmaOptions { cta_layout_vmnk: Some(vmnk.clone()), ..Default::default() },
        );
        tmem.allocate(N);

        let rank = make_warp_uniform(block_idx_in_cluster());
        let coord_vmnk = vmnk.get_flat_coord(rank);
        let coord = |i: usize| match &coord_vmnk {
            Tree::Branch(modes) => modes[i].clone(),
            leaf => leaf.clone(),
        };
        let v = rank % 2;
        let leader = v.eq(0);
        let pair_n = rank / 2;
        let thr = mma.create_mma_thread_view(v);
        let ga = local_tile_proj(&tma_a, tiler, (Int32::from(0), pair_n, ..), &[true, false, true]);
        let gb = local_tile_proj(&tma_b, tiler, (Int32::from(0), pair_n, ..), &[false, true, true]);
        let (tcga, tcgb) = (thr.create_thread_view_a(&ga), thr.create_thread_view_b(&gb));
        let (tas, tag) = cpasync::tma_partition(
            &atom_a,
            coord(2),
            &make_layout(vmnk.mode(2).size(), 1),
            &sa.group_modes(0, 3),
            &tcga.group_modes(0, 3),
        );
        let (tbs, tbg) = cpasync::tma_partition(
            &atom_b,
            coord(1),
            &make_layout(vmnk.mode(1).size(), 1),
            &sb.group_modes(0, 3),
            &tcgb.group_modes(0, 3),
        );
        let mask_a = cpasync::create_tma_multicast_mask(&vmnk, coord_vmnk.clone(), 2);
        let mask_b = cpasync::create_tma_multicast_mask(&vmnk, coord_vmnk.clone(), 1);
        tmem.wait_for_alloc();
        let tmem_ptr = tmem.retrieve_ptr::<f32>();
        let acc_t =
            make_tensor(tmem_ptr.clone(), mma.make_fragment_c::<f32>(&mma.partition_shape_c((M, N))).layout().clone());
        let (fa, fb) = (mma.make_fragment_a(&sa), mma.make_fragment_b(&sb));
        let warp = make_warp_uniform(warp_idx());

        if_(warp.eq(0), || {
            let (mut p, mut cons) = ab.make_participants();
            let (mut accp, _) = acc.make_participants();
            let acc_h = accp.current_handle();
            accp.advance(1);
            if_(leader, || acc.producer_acquire(&acc_h.state(), None));
            for kt in 0..K / 64 {
                let h = p.current_handle();
                p.advance(1);
                ab.producer_acquire(&h.state(), None);
                let bar = CopyArgs::new().tma_bar_ptr(&h.barrier());
                copy_with(&atom_a, &tag.slice((.., kt)), &tas.slice((.., h.index())), bar.clone().mcast_mask(mask_a));
                copy_with(&atom_b, &tbg.slice((.., kt)), &tbs.slice((.., h.index())), bar.mcast_mask(mask_b));
                let ch = cons.current_handle();
                cons.advance(1);
                if_(leader, || {
                    ab.consumer_wait(&ch.state(), None);
                    let mut m = mma.clone();
                    for kb in 0..4 {
                        m.set(Field::ACCUMULATE, kt > 0 || kb > 0);
                        let k = (.., .., kb, ch.index());
                        gemm(&m, &acc_t, &fa.slice(k), &fb.slice(k), &acc_t);
                    }
                    if hazard {
                        // The pair's two CTAs only.
                        let pair = Int32::from(3) << (rank - v);
                        ab.sync_object_empty().arrive(ch.index(), Some(pair), Some(PipeCtaGroup::Two));
                    } else {
                        ab.consumer_release(&ch.state());
                    }
                });
            }
            if_(leader, || acc.producer_commit(&acc_h.state()));
        });

        // Epilogue: every warp of the pair's two CTAs reads its 32 TMEM lanes.
        let (_, mut acc_c) = acc.make_participants();
        let h = acc_c.wait_and_advance(None);
        let lane_stride = 1usize << 16;
        let row = v * 128 + (warp % 4) * 32 + lane_idx();
        let ld = make_copy_atom::<f32>(Ld32x32bOp::new(Repetition::X32));
        for chunk in 0..N / 32 {
            let layout = Layout::from_modes([Layout::new((32, 32), (1, lane_stride))]);
            let view =
                make_tensor(tmem_ptr.clone() + (warp % 4) * (32 * lane_stride) as i32 + (32 * chunk) as i32, layout);
            let frag = make_fragment::<f32>(32);
            copy(&ld, &view, &frag);
            fence_view_async_tmem_load();
            for e in 0..32 {
                c.store((row, pair_n * N as i32 + (32 * chunk + e) as i32), frag.load(e));
            }
        }
        h.release();

        if_(warp.eq(0), || {
            let (mut p, _) = ab.make_participants();
            p.advance(K / 64);
            p.tail();
            if_(leader, || {
                let (mut accp, _) = acc.make_participants();
                accp.advance(1);
                accp.tail();
            });
        });
        tmem.relinquish_alloc_permit();
        pipeline::sync(1);
        tmem.free(&tmem_ptr, 0);
    })
}

fn pair_mcast_run(hazard: bool) -> (Result<SimReport, String>, Vec<f32>, Vec<f32>) {
    let ints = |n: usize, seed: u64| -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
                ((s >> 40) % 9) as f32 - 4.0
            })
            .collect()
    };
    let (av, bv) = (ints(M * K, 5), ints(2 * N * K, 7));
    let f16 = |v: &[f32]| v.iter().map(|&x| F16::from_f32(x)).collect::<Vec<_>>();
    let mut want = vec![0f32; M * 2 * N];
    for r in 0..M {
        for col in 0..2 * N {
            want[r * 2 * N + col] = (0..K).map(|i| av[r * K + i] * bv[col * K + i]).sum();
        }
    }
    let mut args =
        vec![KernelArg::buffer(&f16(&av)), KernelArg::buffer(&f16(&bv)), KernelArg::buffer(&vec![0f32; M * 2 * N])];
    let launch = LaunchConfig::new([2, 2, 1], [128, 1, 1]).with_cluster([2, 2, 1]);
    let res = pair_mcast_kernel(hazard).simulate(launch, &mut args).map_err(|e| e.to_string());
    (res, args[2].to_vec::<f32>(), want)
}

/// The kernel with the pipeline as the examples use it: race-free, and C exact.
#[test]
fn pair_mcast_ring_wrap_is_race_free() {
    let (res, got, want) = pair_mcast_run(false);
    res.unwrap_or_else(|e| panic!("{e}"));
    assert!(got == want, "C differs from the reference");
}

/// The release that names only the MMA's own pair: a CTA overwrites the other pair's copy
/// of its A half before that pair's MMA is known to be done with it; reported.
#[test]
fn pair_mcast_release_without_the_other_pair_is_reported() {
    let (res, _, _) = pair_mcast_run(true);
    let e = res.expect_err("expected a simulator report");
    // CTA 1's multicast A load into CTA 3's stage, which only pair (2, 3)'s MMA orders.
    assert!(e.contains("block (1,0,0)") && e.contains("overwrites smem0[0], which a bulk copy wrote"), "{e}");
}
