// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause
//
// The tile kernels' structure (TMEM allocation, partition_shape_C / make_fragment_C over the
// TMEM pointer, a k-block loop that sets ACCUMULATE after the first MMA, a commit to an
// mbarrier, and a make_tmem_copy epilogue) follows NVIDIA CUTLASS 4.8.1's
//   examples/python/CuTeDSL/cute/blackwell/tutorial/tutorial_gemm/fp16_gemm_0.py,
//     Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// That portion is under the BSD-3-Clause licence, and the rest of the file is cute-rs's own,
// under MIT OR Apache-2.0. THIRD-PARTY-NOTICES.md has the licence text.

//! Symbolic runs (`Kernel::prove`) of Blackwell kernels: `tcgen05.mma` accumulating into
//! tensor memory, `tcgen05.st`, `tcgen05.ld` and `tcgen05.cp` carrying terms. The tutorial
//! GEMM and the dense GEMM (one CTA, a CTA pair, a multicast cluster) are proved to write
//! every element of C once as the sum of exactly its products; single-tile kernels cover the
//! dense kinds (TF32, Int8, FP8, Float16 with a Float16 accumulator), M = 64, an MN-major
//! operand and A in tensor memory; broken variants are refuted with the products named;
//! block-scaled MMAs are refused.

// The examples are included as modules: their `main`s, and the helpers this file does not call, are unused here.
#![allow(dead_code)]

#[path = "../examples/blackwell_dense_gemm.rs"]
mod blackwell_dense_gemm;
#[path = "../examples/blackwell_fp16_gemm.rs"]
mod blackwell_fp16_gemm;
#[path = "../examples/blackwell_nvfp4_gemm.rs"]
mod blackwell_nvfp4_gemm;

use cute_rs::prelude::*;
use cute_rs::sim::symbolic::{Expr, ProveError};
use cute_rs::tcgen05::{
    self, BlackwellMmaF16BF16Op, Field, Ld16x32bx2Op, Ld32x32bOp, MmaF8F6F4Op, MmaI8Op, MmaNumberOfBlocksInvolved,
    MmaSharedMemoryLayoutPattern, MmaTF32Op, Pack, Repetition, St32x32bOp, TMEM_or_SMEM, make_tmem_copy,
};

/// `c[i, j]` (C `(m, n)` row-major) sums `a[i, l] * b[j, l]` over `l`, for A `(m, k)` and B
/// `(n, k)` K-major.
fn tn_products(n: usize, k: usize, e: usize) -> Vec<Vec<Expr>> {
    let (i, j) = (e / n, e % n);
    (0..k).map(|l| vec![Expr::input("a", i * k + l), Expr::input("b", j * k + l)]).collect()
}

/// The arguments of the tutorial and dense GEMMs: `m`, `n`, `k`, then A, B and C (all zero:
/// only the sizes matter).
fn gemm_args((m, n, k): (usize, usize, usize)) -> Vec<KernelArg> {
    let z = |len: usize| KernelArg::buffer(&vec![F16::from_f32(0.0); len]);
    let s = |x: usize| KernelArg::scalar(x as i32);
    vec![s(m), s(n), s(k), z(m * k), z(n * k), z(m * n)]
}

/// The tutorial GEMM (`fp16_gemm_0`: TMA loads, a 4-stage pipeline, `128x256x16` MMAs into
/// tensor memory, `tcgen05.ld` in four subtiles, Float16 stores) on one tile with K = 64:
/// every element of C is written once and is the sum of its 64 products; the Float32
/// accumulator's rounding to Float16 is erased and named.
#[test]
fn tutorial_gemm_is_a_sum_of_products() {
    let cfg = blackwell_fp16_gemm::FP16_GEMM_0;
    let (m, n, k) = (128, 256, 64);
    let proof = cfg.build().prove(cfg.launch(m, n), &gemm_args((m, n, k)), &SimOptions::default()).unwrap();
    assert!(proof.unmodelled().is_empty(), "{proof}");
    proof.written_exactly_once("c").unwrap();
    proof.written_times("a", |_| 0).unwrap();
    let r = proof.is_sum_of_products("c", |e| tn_products(n, k, e)).unwrap();
    assert_eq!(r.products, m * n * k);
    assert_eq!(r.erased, vec![("Float32".to_string(), "Float16".to_string(), false)], "{r}");
    // Exactly: four MMA nodes of 16 products each, nested through the accumulator.
    let t = proof.term("c", 0);
    assert!(t.starts_with("Float16(tcgen05.mma.kind::f16.m128n256k16.Float32.Float16.Float16("), "{t}");
}

/// The tutorial's second step (`fp16_gemm_1`): a CTA pair's `256x256x16` MMAs in a (2, 1, 1)
/// cluster with multicast TMA loads.
#[test]
fn tutorial_gemm_on_a_cta_pair_is_a_sum_of_products() {
    let cfg = blackwell_fp16_gemm::FP16_GEMM_1;
    let (m, n, k) = (256, 256, 64);
    let proof = cfg.build().prove(cfg.launch(m, n), &gemm_args((m, n, k)), &SimOptions::default()).unwrap();
    proof.written_exactly_once("c").unwrap();
    proof.is_sum_of_products("c", |e| tn_products(n, k, e)).unwrap();
    assert!(proof.term("c", 0).starts_with("Float16(tcgen05.mma.kind::f16.m256n256k16"), "{}", proof.term("c", 0));
}

/// The dense GEMM (warp-specialised roles, `epilogue_tma_store`: TMEM -> registers -> shared
/// memory -> TMA store) on one CTA, under every built-in schedule, and on a CTA pair.
#[test]
fn dense_gemm_is_a_sum_of_products() {
    use blackwell_dense_gemm::{DENSE_GEMM_1CTA, DENSE_GEMM_2CTA};
    for (cfg, (m, n, k)) in [(DENSE_GEMM_1CTA, (128, 128, 64)), (DENSE_GEMM_2CTA, (256, 128, 64))] {
        let kernel = cfg.build::<F16>();
        let (launch, args, opts) = (cfg.launch(m, n), gemm_args((m, n, k)), SimOptions::default());
        let proof = if cfg.use_2cta_instrs {
            kernel.prove(launch, &args, &opts).unwrap()
        } else {
            let proof = kernel.prove_all_orders(launch, &args, &opts, &Default::default()).unwrap();
            assert_eq!(proof.schedules().len(), 4);
            proof
        };
        proof.written_exactly_once("c").unwrap();
        let r = proof.is_sum_of_products("c", |e| tn_products(n, k, e)).unwrap();
        assert_eq!(r.products, m * n * k, "{}", cfg.name);
    }
}

/// The tutorial GEMM launched with `k` = 64 while A and B hold 128 columns: element 0 lacks
/// half of its products, and the counterexample names them.
#[test]
fn short_k_is_refuted_with_the_missing_products() {
    let cfg = blackwell_fp16_gemm::FP16_GEMM_0;
    let (m, n, k) = (128, 256, 128);
    let mut args = gemm_args((m, n, k));
    args[2] = KernelArg::scalar(64);
    let proof = cfg.build().prove(cfg.launch(m, n), &args, &SimOptions::default()).unwrap();
    proof.written_exactly_once("c").unwrap();
    let e = proof.is_sum_of_products("c", |e| tn_products(n, k, e)).unwrap_err();
    let text = e.to_string();
    assert_eq!(e.index, 0, "{text}");
    assert!(text.contains("the sum of 128 products, but 64 of them are missing: a[64]*b[64]"), "{text}");
    assert!(!text.contains("it also adds"), "{text}");
}

/// The dense GEMM with an epilogue that adds each value to itself: every product is summed
/// twice, and the counterexample says so.
#[test]
fn doubled_epilogue_is_refuted() {
    let cfg = blackwell_dense_gemm::DENSE_GEMM_1CTA;
    let (m, n, k) = (128, 128, 64);
    let kernel = cfg.build_with::<F16>(|v| v.clone() + v);
    let proof = kernel.prove(cfg.launch(m, n), &gemm_args((m, n, k)), &SimOptions::default()).unwrap();
    proof.written_exactly_once("c").unwrap();
    let e = proof.is_sum_of_products("c", |e| tn_products(n, k, e)).unwrap_err();
    assert!(e.to_string().contains("summed the wrong number of times: a[0]*b[0] 2 times instead of 1"), "{e}");
}

/// The block-scaled NVFP4 GEMM is outside what the run models: the error names the MMA.
#[test]
fn block_scaled_mma_is_refused() {
    let cfg = blackwell_nvfp4_gemm::NVFP4_GEMM_0;
    let (m, n, k) = (128, 256, 256);
    use blackwell_nvfp4_gemm::{AbDtype, CDtype, Problem, typed};
    let p = Problem::new(&cfg, m, n, k);
    let (sfa, sfb) = (p.sf_image(&p.sfa, m, cfg.sf_vec_size), p.sf_image(&p.sfb, n, cfg.sf_vec_size));
    let args = [
        KernelArg::scalar(m as i32),
        KernelArg::scalar(n as i32),
        KernelArg::scalar(k as i32),
        typed::<AbDtype>(&p.a),
        typed::<AbDtype>(&p.b),
        typed::<F8E4M3FN>(&sfa),
        typed::<F8E4M3FN>(&sfb),
        KernelArg::buffer(&vec![CDtype::from_f32(0.0); m * n]),
    ];
    assert_eq!(cfg.sf_dtype, DType::F8E4M3FN);
    let err = match cfg.build().prove(cfg.launch(m, n), &args, &SimOptions::default()) {
        Err(e) => e,
        Ok(proof) => panic!("expected a refusal, got {proof}"),
    };
    let ProveError::Unsupported(found) = &err else { panic!("expected ProveError::Unsupported, got {err}") };
    assert_eq!(found.len(), 1, "{err}");
    assert!(err.to_string().contains("block-scaled MMA multiplies each product by two scale factors"), "{err}");
}

// ---- Single-tile kernels of the dense kinds ----

fn reps(r: usize) -> Repetition {
    match r {
        8 => Repetition::X8,
        16 => Repetition::X16,
        32 => Repetition::X32,
        64 => Repetition::X64,
        _ => Repetition::X128,
    }
}

/// Read the `(m, n)` accumulator `acc` into the row-major `c`: `tcgen05.ld.32x32b` for
/// M = 128, `.16x32bx2` per warp for M = 64, packed for a 16-bit accumulator.
fn epilogue<C: Numeric>(acc: &Tensor<C>, c: &Tensor<C>, m: usize, n: usize) {
    let t = thread_idx().x;
    let half = C::DTYPE.bits() == 16;
    let block = acc.layout().mode(0);
    let tile = make_tensor(acc.ptr(), Layout::from_modes([block.mode(0), block.mode(1)]));
    if m == 128 {
        let ld =
            if half { Ld32x32bOp::new(reps(n / 2)).with_pack(Pack::Pack16bIn32b) } else { Ld32x32bOp::new(reps(n)) };
        let tiled = make_tmem_copy(&make_copy_atom::<C>(ld), &tile);
        let thr = tiled.copy_thread_view(t);
        let src = thr.create_source_view_for_thread(&tile);
        let dst = thr.create_destination_view_for_thread(c);
        let frag = make_fragment_like::<C, _>(&dst);
        copy(&tiled, &src, &frag);
        fence_view_async_tmem_load();
        basic_copy(&frag, &dst);
    } else {
        let per_word = 32 / C::DTYPE.bits();
        let lane_stride = (1usize << 16) * per_word;
        let w = warp_idx() % 4;
        let layout = Layout::from_modes([Layout::new((n, 16), (per_word, lane_stride))]);
        let view = make_tensor(acc.ptr() + w * (32 * lane_stride) as i32, layout);
        let num = if half { n / 4 } else { n / 2 };
        let ld = Ld16x32bx2Op::new(reps(num));
        let ld = if half { ld.with_pack(Pack::Pack16bIn32b) } else { ld };
        let frag = make_fragment::<C>(n / 2);
        copy(&make_copy_atom::<C>(ld), &view, &frag);
        fence_view_async_tmem_load();
        let l = lane_idx();
        let row = w * 16 + l % 16;
        let col0 = (l / 16) * (n / 2) as i32;
        for e in 0..n / 2 {
            c.store((row, col0 + e as i32), frag.load(e));
        }
    }
}

/// An `(mn, k)` operand's shared-memory layout of atom `kind`.
fn operand_layout<T: Numeric>(kind: MmaSharedMemoryLayoutPattern, mn: usize, k: usize) -> ComposedLayout {
    let atom = tcgen05::make_smem_layout_atom::<T>(kind);
    if kind.major_mode() == MN_Major_Or_K_Major::K_Major {
        tile_to_shape_swizzled(&atom, (mn, k))
    } else {
        tile_to_shape_swizzled_ordered(&atom, (mn, k), &[1, 0])
    }
}

/// An `(mn, k)` operand in global memory, row-major (K-major) or column-major (MN-major).
fn global_layout(kind: MmaSharedMemoryLayoutPattern, mn: usize, k: usize) -> Layout {
    if kind.major_mode() == MN_Major_Or_K_Major::K_Major {
        Layout::new((mn, k), (k, 1))
    } else {
        Layout::new((mn, k), (1, mn))
    }
}

/// Copy the `(mn, k)` global operand `g` into shared tensor `s` with plain stores by all
/// 128 threads.
fn fill<T: Numeric>(g: &Tensor<T>, s: &Tensor<T>, mn: usize, k: usize) {
    let t = thread_idx().x;
    for_range(0, (mn * k / 128) as i32, 1, |j| {
        let idx = j * 128 + t;
        let (r, col) = (idx % mn as i32, idx / mn as i32);
        s.store((r, col), g.load((r, col)));
    });
}

/// Where A in TMEM starts (D is at column 0).
const A_COL: i32 = 128;

/// One `(m, n)` tile of `C = A B^T` by four warps: A `(m, k)` and B `(n, k)` copied into
/// shared memory with plain stores, or (`a_tmem`) A written into tensor memory with
/// `tcgen05.st` (A K-major there), the MMAs over the k-blocks, a commit, and the epilogue.
fn tile_kernel<TA: Numeric, TB: Numeric, C: Numeric>(
    op: impl Into<MmaAtom>,
    (m, n, k): (usize, usize, usize),
    (a_kind, b_kind): (MmaSharedMemoryLayoutPattern, MmaSharedMemoryLayoutPattern),
    a_tmem: bool,
) -> Kernel {
    let atom: MmaAtom = op.into();
    let kb = atom.shape_mnk()[2];
    Kernel::builder("tile").block_dim([128, 1, 1]).target(Arch::Sm100a).build(move || {
        let a = param_tensor_aligned::<TA>("a", global_layout(a_kind, m, k), 16);
        let b = param_tensor_aligned::<TB>("b", global_layout(b_kind, n, k), 16);
        let c = global_parameter_tensor::<C>("c", Layout::new((m, n), (n, 1)));
        let mma = make_tiled_mma(atom.clone(), Layout::col_major((1, 1, 1)));
        let sb = make_smem_tensor_aligned::<TB>(operand_layout::<TB>(b_kind, n, k), 1024);
        let slot = alloc_smem::<u32>(1, 4);
        let mbar = alloc_smem::<u64>(1, 8);
        let t = thread_idx().x;
        let sa = (!a_tmem).then(|| make_smem_tensor_aligned::<TA>(operand_layout::<TA>(a_kind, m, k), 1024));
        if let Some(sa) = &sa {
            fill(&a, sa, m, k);
        }
        fill(&b, &sb, n, k);
        fence_view_async_shared();
        if_(warp_idx().eq(0), || alloc_tmem(256, &slot, None, Arch::Sm100a));
        if_(t.eq(0), || mbarrier_init(&mbar, 1));
        mbarrier_init_fence();
        sync_threads();
        let thr = mma.create_mma_thread_view(0);
        let fb = mma.make_fragment_b(&thr.create_thread_view_b(&sb));
        let fa = match &sa {
            Some(sa) => mma.make_fragment_a(&thr.create_thread_view_a(sa)),
            None => {
                // Each warp writes its 32 rows of A (M = 128), K elements per lane, with
                // tcgen05.st.32x32b: two Float16 values per 32-bit column.
                let w = warp_idx() % 4;
                let row = w * 32 + lane_idx();
                let frag = make_fragment::<TA>(k);
                for e in 0..k {
                    frag.store(e, a.load((row, e as i32)));
                }
                let per = (32 / TA::DTYPE.bits()) as i32;
                let words = k / per as usize;
                let base = retrieve_tmem_ptr::<TA>(16, &slot) + (w * (32 << 16) + A_COL) * per;
                let view =
                    make_tensor(base, Layout::from_modes([Layout::new((k, 32), (1, (1usize << 16) * per as usize))]));
                copy(&make_copy_atom::<TA>(St32x32bOp::new(reps(words))), &frag, &view);
                fence_view_async_tmem_store();
                sync_threads();
                let a_ptr = retrieve_tmem_ptr::<TA>(16, &slot) + A_COL * per;
                make_tensor(a_ptr, mma.make_tmem_fragment_a::<TA>(&mma.partition_shape_a((m, k))).layout().clone())
            }
        };
        let tmem_ptr = retrieve_tmem_ptr::<C>(16, &slot);
        let acc =
            make_tensor(tmem_ptr.clone(), mma.make_fragment_c::<C>(&mma.partition_shape_c((m, n))).layout().clone());
        if_(warp_idx().eq(0), || {
            let mut mma = mma.clone();
            mma.set(Field::ACCUMULATE, false);
            for j in 0..k / kb {
                gemm(&mma, &acc, &fa.slice((.., .., j)), &fb.slice((.., .., j)), &acc);
                mma.set(Field::ACCUMULATE, true);
            }
            if_(elect_one(), || tcgen05::commit(&mbar, None, MmaNumberOfBlocksInvolved::ONE));
        });
        mbarrier_wait(&mbar, 0);
        epilogue(&acc, &c, m, n);
        sync_threads();
        if_(warp_idx().eq(0), || {
            relinquish_tmem_alloc_permit(None);
            dealloc_tmem(&tmem_ptr, 256, None, Arch::Sm100a)
        });
    })
}

/// Prove a tile kernel on zero inputs of these types and check C: written once, and the sum
/// of its products; returns the conversions erased.
fn prove_tile<TA: Numeric + Default + Copy, TB: Numeric + Default + Copy, C: Numeric + Default + Copy>(
    kernel: &Kernel,
    (m, n, k): (usize, usize, usize),
    b_kind: MmaSharedMemoryLayoutPattern,
) -> Vec<(String, String, bool)> {
    let args = [
        KernelArg::buffer(&vec![TA::default(); m * k]),
        KernelArg::buffer(&vec![TB::default(); n * k]),
        KernelArg::buffer(&vec![C::default(); m * n]),
    ];
    let proof = kernel.prove(LaunchConfig::new([1, 1, 1], [128, 1, 1]), &args, &SimOptions::default()).unwrap();
    assert!(proof.unmodelled().is_empty(), "{proof}");
    proof.written_exactly_once("c").unwrap();
    // A is K-major; B K- or MN-major (column-major `(n, k)`: element (j, l) at l * n + j).
    let b_at =
        |j: usize, l: usize| if b_kind.major_mode() == MN_Major_Or_K_Major::K_Major { j * k + l } else { l * n + j };
    let r = proof
        .is_sum_of_products("c", |e| {
            let (i, j) = (e / n, e % n);
            (0..k).map(|l| vec![Expr::input("a", i * k + l), Expr::input("b", b_at(j, l))]).collect()
        })
        .unwrap();
    r.erased
}

const K_SW128: MmaSharedMemoryLayoutPattern = MmaSharedMemoryLayoutPattern::K_SW128;
const K_MAJOR: MN_Major_Or_K_Major = MN_Major_Or_K_Major::K_Major;

/// `.kind::tf32`: the operands' truncation to TFloat32 is part of the term (the concrete run
/// drops their low mantissa bits), and erased when read as real numbers.
#[test]
fn tf32_tile_is_a_sum_of_products() {
    let tile = (128, 64, 32);
    let op = MmaTF32Op::new((128, 64), MmaNumberOfBlocksInvolved::ONE, TMEM_or_SMEM::SMEM, K_MAJOR, K_MAJOR);
    let kernel = tile_kernel::<f32, f32, f32>(op, tile, (K_SW128, K_SW128), false);
    let erased = prove_tile::<f32, f32, f32>(&kernel, tile, K_SW128);
    assert_eq!(erased, vec![("Float32".to_string(), "TFloat32".to_string(), false)]);
}

/// `.kind::i8` (Int8 into an Int32 accumulator, M = 64): read as integers, the sum of the
/// products (wrapping is not part of the statement).
#[test]
fn i8_tile_is_a_sum_of_products() {
    let tile = (64, 64, 64);
    let op = MmaI8Op::new(DType::I8, (64, 64), MmaNumberOfBlocksInvolved::ONE, TMEM_or_SMEM::SMEM, K_MAJOR, K_MAJOR);
    let kernel = tile_kernel::<i8, i8, i32>(op, tile, (K_SW128, K_SW128), false);
    assert!(prove_tile::<i8, i8, i32>(&kernel, tile, K_SW128).is_empty());
}

/// `.kind::f8f6f4` with E4M3 A, E5M2 B, a Float16 accumulator (packed TMEM loads) and M = 64.
#[test]
fn fp8_tile_is_a_sum_of_products() {
    let tile = (64, 64, 64);
    let op = MmaF8F6F4Op::new(
        DType::F8E4M3FN,
        DType::F8E5M2,
        DType::F16,
        (64, 64),
        MmaNumberOfBlocksInvolved::ONE,
        TMEM_or_SMEM::SMEM,
        K_MAJOR,
        K_MAJOR,
    );
    let kernel = tile_kernel::<F8E4M3FN, F8E5M2, F16>(op, tile, (K_SW128, K_SW128), false);
    assert!(prove_tile::<F8E4M3FN, F8E5M2, F16>(&kernel, tile, K_SW128).is_empty());
}

/// `.kind::f16` (BFloat16) with an MN-major B.
#[test]
fn mn_major_bf16_tile_is_a_sum_of_products() {
    let tile = (128, 64, 64);
    let b_kind = MmaSharedMemoryLayoutPattern::MN_SW128;
    let op = BlackwellMmaF16BF16Op::new(
        DType::BF16,
        DType::F32,
        (128, 64, 16),
        MmaNumberOfBlocksInvolved::ONE,
        TMEM_or_SMEM::SMEM,
        K_MAJOR,
        MN_Major_Or_K_Major::MN_Major,
    );
    let kernel = tile_kernel::<BF16, BF16, f32>(op, tile, (K_SW128, b_kind), false);
    assert!(prove_tile::<BF16, BF16, f32>(&kernel, tile, b_kind).is_empty());
}

/// A in tensor memory (written by `tcgen05.st`, two Float16 values per column) and B in
/// shared memory.
#[test]
fn a_from_tensor_memory_tile_is_a_sum_of_products() {
    let tile = (128, 64, 32);
    let op = BlackwellMmaF16BF16Op::new(
        DType::F16,
        DType::F32,
        (128, 64, 16),
        MmaNumberOfBlocksInvolved::ONE,
        TMEM_or_SMEM::TMEM,
        K_MAJOR,
        K_MAJOR,
    );
    let kernel = tile_kernel::<F16, F16, f32>(op, tile, (K_SW128, K_SW128), true);
    assert!(prove_tile::<F16, F16, f32>(&kernel, tile, K_SW128).is_empty());
}
