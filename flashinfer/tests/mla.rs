// SPDX-License-Identifier: Apache-2.0

//! MLA paged attention on the simulator against the f64 reference, with cute-rs's race and
//! `cp.async` checks (the simulator runs the cooperative grid resident, so the grid
//! barrier and the merge run too); the planner against FlashInfer's rules; and, when a
//! toolchain is found, the PTX it lowers to.

use cute_rs::prelude::*;
use flashinfer::mla::*;

fn check(qo: &[usize], kv: &[usize], page: usize, heads: usize, causal: bool, num_sm: usize, split: bool) {
    for smem in SmemConfig::ALL {
        check_with(smem, qo, kv, page, heads, causal, num_sm, split);
    }
}

#[allow(clippy::too_many_arguments)]
fn check_with(
    smem: SmemConfig,
    qo: &[usize],
    kv: &[usize],
    page: usize,
    heads: usize,
    causal: bool,
    num_sm: usize,
    split: bool,
) {
    let p = Problem::new(qo, kv, page, heads, causal, 5);
    let (plan, eo, el) = simulate_with(&p, num_sm, smem);
    let what = format!("{smem:?}: qo {qo:?} kv {kv:?} page {page} heads {heads} causal {causal} sms {num_sm}");
    assert_eq!(plan.split(), split, "{what}: {plan:?}");
    assert!(eo < 2e-3 && el < 1e-3, "{what}: |o| {eo:.2e}, |lse| {el:.2e}");
}

/// Decode (one query per request), 16 heads: single tokens, partial and whole pages.
#[test]
fn decode_16_heads() {
    check(&[1; 4], &[1, 7, 21, 40], 4, 16, false, 8, false);
}

/// Decode with 128 heads: two CTAs per cluster share each request's KV.
#[test]
fn decode_128_heads() {
    check(&[1, 1], &[5, 33], 16, 128, false, 4, false);
}

/// A short causal prefill: ragged queries, a second query tile, partial pages.
#[test]
fn prefill_causal() {
    check(&[3, 5], &[10, 37], 4, 16, true, 8, false);
}

/// Split KV: one long request cut into chunks on several clusters, its rows merged by
/// several merge CTAs after the grid barrier; a short request stays whole.
#[test]
fn decode_split_and_merge() {
    let p = Problem::new(&[1, 1], &[1024, 9], 16, 16, false, 5);
    let plan = p.plan(8);
    let merge_ctas = plan.merge.chunks(MERGE_FIELDS).filter(|m| m[1] > m[0]).count();
    assert!(merge_ctas >= 2, "{plan:?}");
    check(&[1, 1], &[1024, 9], 16, 16, false, 8, true);
}

/// Causal prefill with a split chunk.
#[test]
fn prefill_causal_split() {
    check(&[4], &[150], 4, 16, true, 8, true);
}

/// The planner: clusters of two above 64 packed rows, a whole wave of clusters, every
/// tile's KV covered exactly once, and merge rows covering the split tiles.
#[test]
fn plan_follows_flashinfer() {
    let qo_indptr = [0, 1, 2, 3];
    let kv_indptr = [0, 40, 80, 120];
    let plan = Plan::new(&qo_indptr, &kv_indptr, &[4096, 300, 5], 128, false, 22);
    assert_eq!((plan.cluster_size, plan.num_clusters), (2, 11));
    assert_eq!(plan.work_indptr.len(), 12);
    // total 4401 / 11 clusters = 401 -> 512.
    assert_eq!(plan.kv_len_limit, 512);
    let mut covered = [0usize; 3];
    for w in plan.work.chunks(WORK_FIELDS) {
        let b = w[0] as usize;
        covered[b] += (w[7] - w[6]) as usize;
        assert_eq!(w[2] >= 0, b == 0, "{w:?}");
    }
    assert_eq!(covered, [4096, 300, 5]);
    assert_eq!(plan.partial_rows, 8 * 128);
    let merged: i32 = plan.merge.chunks(MERGE_FIELDS).map(|m| m[1] - m[0]).sum();
    assert_eq!(merged, 128);
    let small = Plan::new(&[0, 1, 2], &[0, 1, 2], &[10, 20], 16, false, 22);
    assert_eq!((small.cluster_size, small.num_clusters), (1, 22));
}

/// The kernel lowers to 16-byte `cp.async`, `ldmatrix` (plain and transposed), f16 MMAs
/// with f32 accumulators and `ex2.approx.ftz`.
#[test]
fn lowers_to_mma_and_ldmatrix() {
    let Some(tc) = Toolchain::discover() else {
        eprintln!("skipping: no mlir-opt found (set CUTE_MLIR_OPT)");
        return;
    };
    for smem in SmemConfig::ALL {
        let spec = KernelSpec { num_heads: 128, page_size: 1, causal: false, smem };
        let arch = if smem.tile_kv == 64 { Arch::Sm90 } else { Arch::Sm89 };
        let compiled = kernel(&spec).compile_with(&tc, &CompileOptions::new().gpu_arch(arch)).unwrap();
        let ptx = compiled.ptx();
        assert!(ptx.contains("cp.async.cg.shared.global"), "{ptx}");
        assert!(ptx.contains("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16"), "{ptx}");
        // Q K^T: 36 steps of two MMAs per 16 tokens of this warpgroup's scores; P V: two per
        // 16 output columns of the warpgroup per 16 tokens of the tile.
        let per_wg = if smem.qk_shard { smem.tile_kv / 32 } else { smem.tile_kv / 16 };
        let mmas = 72 * per_wg + 32 * smem.tile_kv / 16;
        assert!(ptx.matches("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32").count() > mmas, "{ptx}");
        assert!(ptx.contains("ex2.approx.ftz.f32"), "{ptx}");
    }
}

/// FlashInfer's `DISPATCH_SMEM_CONFIG` thresholds, and the shared memory each pipeline needs.
#[test]
fn smem_configs() {
    assert_eq!(SmemConfig::for_smem_per_sm(92671), None);
    assert_eq!(SmemConfig::for_smem_per_sm(102400), Some(SmemConfig::KV16)); // SM89
    assert_eq!(SmemConfig::for_smem_per_sm(167936), Some(SmemConfig::KV32)); // SM80
    assert_eq!(SmemConfig::for_smem_per_sm(233472), Some(SmemConfig::KV64)); // SM90
    for smem in SmemConfig::ALL {
        let spec = KernelSpec { num_heads: 16, page_size: 16, causal: true, smem };
        for k in [kernel(&spec), kernel_unmerged(&spec, "mla_unmerged")] {
            assert_eq!(k.ir().shared_memory_bytes(), smem.shared_bytes(), "{smem:?}");
        }
        assert!(smem.shared_bytes() <= smem.dispatch_bytes(), "{smem:?}");
    }
    assert_eq!(
        KernelSpec { num_heads: 64, page_size: 16, causal: true, smem: SmemConfig::KV64 }.name(),
        "flashinfer_mla_paged_h64_p16_causal_kv64"
    );
}

/// Runs [`kernel_unmerged`] on the simulator under a plan of the caller's own: every request
/// split into `chunk`-token chunks from position 0, one 64-row tile per work item, every item
/// writing partial rows, merged here in order. Returns the merged `o` and the raw partial
/// buffers.
fn run_unmerged(p: &Problem, chunk: usize, smem: SmemConfig) -> (Vec<f32>, Vec<F16>, Vec<f32>) {
    let h = p.num_heads;
    let mut work = vec![];
    // Per output row: its partial rows in chunk order.
    let mut parts: Vec<Vec<usize>> = vec![vec![]; p.num_tokens() * h];
    let mut prow = 0usize;
    for (b, (&ql, &kl)) in p.qo_lens.iter().zip(&p.kv_lens).enumerate() {
        let packed = ql * h;
        for q_start in (0..packed).step_by(CTA_TILE_Q) {
            let rows = CTA_TILE_Q.min(packed - q_start);
            // Causal: the last query of the tile sees up to this many keys.
            let last_q = (q_start + rows - 1) / h;
            let visible = kl - ql + last_q + 1;
            for kv_start in (0..visible).step_by(chunk) {
                let kv_end = (kv_start + chunk).min(kl);
                work.push([
                    p.qo_indptr[b],
                    p.kv_indptr[b],
                    prow as i32,
                    ql as i32,
                    kl as i32,
                    q_start as i32,
                    kv_start as i32,
                    kv_end as i32,
                ]);
                for r in 0..rows {
                    parts[p.qo_indptr[b] as usize * h + q_start + r].push(prow + r);
                }
                prow += CTA_TILE_Q;
            }
        }
    }
    let plan = Plan {
        num_sm: 3,
        cluster_size: 1,
        num_clusters: 3,
        kv_len_limit: chunk,
        work_indptr: (0..=3).map(|c| (work.len() * c / 3) as i32).collect(),
        work: work.concat(),
        merge: vec![0; 3 * MERGE_FIELDS],
        partial_rows: prow,
    };
    let mut args = p.args(&plan);
    let k = kernel_unmerged(&p.spec_with(smem), "mla_unmerged");
    k.simulate(LaunchConfig::new([1, 3, 1], [32, 4, 2]), &mut args).unwrap_or_else(|e| panic!("{e}"));
    let po = args[p::PARTIAL_O].to_vec::<F16>();
    let pl = args[p::PARTIAL_LSE].as_f32().to_vec();
    let mut o = vec![0f32; parts.len() * HEAD_DIM_CKV];
    for (row, list) in parts.iter().enumerate() {
        let m = list.iter().map(|&r| pl[r]).fold(f32::NEG_INFINITY, f32::max);
        let mut d = 0f32;
        for &r in list {
            let w = (pl[r] - m).exp2();
            d += w;
            for e in 0..HEAD_DIM_CKV {
                o[row * HEAD_DIM_CKV + e] += w * po[r * HEAD_DIM_CKV + e].to_f32();
            }
        }
        o[row * HEAD_DIM_CKV..(row + 1) * HEAD_DIM_CKV].iter_mut().for_each(|x| *x /= d);
    }
    (o, po, pl)
}

/// The kernel without the fused merge, with every pipeline, on chunks of 256 tokens and on
/// chunks that are not multiples of the 32- and 64-token tiles: the merged result matches the
/// reference.
#[test]
fn unmerged_fixed_chunks() {
    for smem in SmemConfig::ALL {
        for chunk in [256, 48, 80] {
            let p = Problem::new(&[1, 3, 2], &[300, 70, 129], 16, 16, true, 9);
            let (o, _, _) = run_unmerged(&p, chunk, smem);
            let err = max_error(&o, &p.reference().0);
            assert!(err < 2e-3, "{smem:?} chunk {chunk}: |o| {err:.2e}");
        }
    }
}

/// A request's partial states are bit-identical whether it runs alone or with others in the
/// same tiles: a row's result depends only on its own query and keys.
#[test]
fn unmerged_rows_independent() {
    for smem in [SmemConfig::KV32, SmemConfig::KV64] {
        // 16 heads, 2 queries: 32 packed rows; batched with 2 more queries, they share a tile.
        let alone = Problem::new(&[2], &[200], 16, 16, true, 3);
        let mut both = Problem::new(&[2, 2], &[200, 90], 16, 16, true, 4);
        // Same data for request 0.
        let n0 = 2 * 16;
        both.q_nope[..n0 * HEAD_DIM_CKV].copy_from_slice(&alone.q_nope);
        both.q_pe[..n0 * HEAD_DIM_KPE].copy_from_slice(&alone.q_pe);
        for t in 0..200 {
            let page = |p: &Problem, t: usize| p.kv_indices[t / 16] as usize * 16 + t % 16;
            let (a, b) = (page(&alone, t), page(&both, t));
            both.ckv[b * HEAD_DIM_CKV..(b + 1) * HEAD_DIM_CKV]
                .copy_from_slice(&alone.ckv[a * HEAD_DIM_CKV..(a + 1) * HEAD_DIM_CKV]);
            both.kpe[b * HEAD_DIM_KPE..(b + 1) * HEAD_DIM_KPE]
                .copy_from_slice(&alone.kpe[a * HEAD_DIM_KPE..(a + 1) * HEAD_DIM_KPE]);
        }
        let (oa, _, _) = run_unmerged(&alone, 128, smem);
        let (ob, _, _) = run_unmerged(&both, 128, smem);
        assert_eq!(oa, ob[..oa.len()], "{smem:?}");
        assert!(max_error(&ob, &both.reference().0) < 2e-3, "{smem:?}");
    }
}
