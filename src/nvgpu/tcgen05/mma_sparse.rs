// SPDX-License-Identifier: (MIT OR Apache-2.0) AND BSD-3-Clause
//
// Portions of this file are ported from NVIDIA CUTLASS 4.8.1:
//   include/cute/arch/mma_sm100_umma.hpp (the shape checks of SM100_MMA_F16BF16_SS_SPARSE,
//   SM100_MMA_F16BF16_2x1SM_SS_SPARSE, SM100_MMA_F8F6F4_SS_SPARSE and
//   SM100_MMA_F8F6F4_2x1SM_SS_SPARSE, and their PTX forms),
//     Copyright (c) 2023 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// Those portions are under the BSD-3-Clause licence, and the rest of the file
// is cute-rs's own, under MIT OR Apache-2.0. THIRD-PARTY-NOTICES.md has the
// licence text and lists what each part ports.

//! The 2:4 structured-sparse tcgen05 MMAs:
//! CuTe DSL's `tcgen05.MmaF16BF16SparseOp` and `tcgen05.MmaFP8SparseOp`,
//! `tcgen05.mma.sp.cta_group::N.kind::{f16,f8f6f4}` (PTX 8.6, sm_100a and
//! its family).
//!
//! Of every four consecutive K elements of a row of A at most two are
//! nonzero. A is stored compressed in shared memory, the two kept values
//! of each group of four in order, so an A tile has half the
//! instruction's K. The atoms partition A in logical K, as CuTe DSL's do
//! (`tv_A` is `(128, K)` for K = 32 or 64: `partition_shape_a` of an `(M,
//! K)` tile has one k-block per MMA). CuTe DSL addresses that logical K
//! through a tensor of a sparse element type
//! ([`get_sparse_elem_type`](crate::get_sparse_elem_type)`(2, 1, ab)`), which here is a
//! [`SparseTensor`](crate::SparseTensor):
//! [`ThrMma::partition_a_sparse`](crate::ThrMma::partition_a_sparse)
//! partitions it and
//! [`TiledMma::make_fragment_a_sparse`](crate::TiledMma::make_fragment_a_sparse)
//! makes the descriptor fragment from the partition or from A in the MMA
//! shape. A type other than 2 logical elements in 1 physical one of the
//! atom's A type panics. A plain [`Tensor`](crate::Tensor) holds stored
//! elements, so [`make_fragment_a`](crate::TiledMma::make_fragment_a) takes
//! compressed A, `(MMA_M, K / 2)` per MMA
//! ([`make_sparse_smem_layout_a`](crate::utils::sm100::make_sparse_smem_layout_a)'s
//! layout), and gives the same fragment; it panics for a logical-K partition
//! of a plain tensor.
//! The metadata, one 4-bit field per group of four (the
//! position of the first kept value in bits 0-1, of the second in bits
//! 2-3, the first lower), lives in tensor memory in the layout of
//! [`make_sparse_tmem_layout_e`](crate::utils::sm100::make_sparse_tmem_layout_e)
//! (staged there from shared memory with `tcgen05.cp`); it is passed to
//! [`gemm`](crate::gemm) with A as `(&a, &e)` (CuTe DSL's `[a, e]`) or set
//! with [`TiledMma::set_tensor`](crate::TiledMma::set_tensor)`(Field::METADATA, ..)`.
//! For each MMA `gemm` passes the TMEM address of the metadata tensor
//! sliced at the MMA's `(MMA_M, MMA_K)` with its column's lowest bit
//! cleared, and puts that bit into the instruction descriptor's sparse
//! selector (bits 0-1), as CuTe C++'s `MMA_Traits` of the sparse atoms do;
//! the metadata address is therefore two-column aligned.
//!
//! cute-rs models M = 128 on one CTA and M = 256 on a CTA pair (CuTe C++'s
//! metadata TMEM layout `tmem_e_frg` is written for 128 rows per CTA), A in
//! shared memory.

use super::mma::{MmaNumberOfBlocksInvolved, TMEM_or_SMEM};
use crate::atom::mma::{MmaAtom, MmaOp, SparseMetadataFormat};
use crate::ir::{DType, UmmaDataKind, UmmaKind};
use crate::nvgpu::MN_Major_Or_K_Major;
use crate::nvgpu::warpgroup::InstructionShape;

/// The checks of both sparse MMAs, and their instruction.
#[track_caller]
fn sparse_kind(
    name: &str,
    kind: UmmaDataKind,
    ab: DType,
    acc: DType,
    instruction_shape: impl InstructionShape,
    cta_group: MmaNumberOfBlocksInvolved,
    a_src: TMEM_or_SMEM,
    (a_major_mode, b_major_mode): (MN_Major_Or_K_Major, MN_Major_Or_K_Major),
) -> UmmaKind {
    let (m, n, k) = instruction_shape.mnk();
    let want_k = 2 * kind.k();
    let got = k.unwrap_or(want_k);
    assert!(
        got == want_k,
        "cute: tcgen05.{name}: the instruction shape's K is {got}; this sparse MMA has K = {want_k} (A stores half)"
    );
    assert!(
        a_src == TMEM_or_SMEM::SMEM,
        "cute: tcgen05.{name}: a_src=TMEM_or_SMEM.TMEM: the sparse MMAs read A from shared memory \
         (TMEM_or_SMEM.SMEM)"
    );
    let pair = cta_group == MmaNumberOfBlocksInvolved::TWO;
    let want_m = if pair { 256 } else { 128 };
    assert!(
        m == want_m,
        "cute: tcgen05.{name}: the instruction shape's M is {m}; cute-rs models sparse MMAs with 128 rows per CTA: M = \
         128 with MmaNumberOfBlocksInvolved.ONE, 256 with MmaNumberOfBlocksInvolved.TWO"
    );
    super::mma::check_instruction_shape(name, (m, n), cta_group, ab, b_major_mode);
    // The 8-bit forms step N by 16 (32 for a pair) at M = 128 (256).
    if kind == UmmaDataKind::F8F6F4 {
        let step = if pair { 32 } else { 16 };
        assert!(
            n.is_multiple_of(step),
            "cute: tcgen05.{name}: the instruction shape's N is {n}; the sparse 8-bit MMA with M = {m} has N a \
             multiple of {step}"
        );
    }
    UmmaKind {
        kind,
        m: m as u32,
        n: n as u32,
        a: ab,
        b: ab,
        acc,
        trans_a: a_major_mode == MN_Major_Or_K_Major::MN_Major,
        trans_b: b_major_mode == MN_Major_Or_K_Major::MN_Major,
        two_cta: pair,
        a_tmem: false,
        scale: None,
        sparse: true,
        sm107: None,
        prims: Default::default(),
    }
}

macro_rules! sparse_accessors {
    ($t:ident) => {
        impl $t {
            /// The type of A (as stored, compressed) and of B.
            pub fn ab_dtype(&self) -> DType {
                self.kind.a
            }

            pub fn acc_dtype(&self) -> DType {
                self.kind.acc
            }

            /// `(M, N, K)`, K the logical (uncompressed) extent.
            pub fn shape_mnk(&self) -> (usize, usize, usize) {
                self.kind.shape_mnk()
            }

            pub fn cta_group(&self) -> MmaNumberOfBlocksInvolved {
                if self.kind.two_cta { MmaNumberOfBlocksInvolved::TWO } else { MmaNumberOfBlocksInvolved::ONE }
            }

            /// Always shared memory.
            pub fn a_src(&self) -> TMEM_or_SMEM {
                TMEM_or_SMEM::SMEM
            }

            pub fn a_major_mode(&self) -> MN_Major_Or_K_Major {
                if self.kind.trans_a { MN_Major_Or_K_Major::MN_Major } else { MN_Major_Or_K_Major::K_Major }
            }

            pub fn b_major_mode(&self) -> MN_Major_Or_K_Major {
                if self.kind.trans_b { MN_Major_Or_K_Major::MN_Major } else { MN_Major_Or_K_Major::K_Major }
            }

            /// CuTe DSL's `sparse_metadata_format`.
            pub fn sparse_metadata_format(&self) -> SparseMetadataFormat {
                self.format
            }

            /// The instruction it issues.
            pub fn kind(&self) -> UmmaKind {
                self.kind
            }
        }

        impl From<$t> for MmaOp {
            fn from(op: $t) -> MmaOp {
                MmaOp::Sm100_Blackwell(op.kind)
            }
        }

        impl From<$t> for MmaAtom {
            fn from(op: $t) -> MmaAtom {
                MmaAtom::new(op.into())
            }
        }
    };
}

/// CuTe DSL's `tcgen05.MmaF16BF16SparseOp(ab_dtype, acc_dtype,
/// instruction_shape, cta_group, a_src, a_major_mode, b_major_mode,
/// sparse_metadata_format)`: `tcgen05.mma.sp.cta_group::N.kind::f16`,
/// K = 32, 2:4-sparse Float16 or BFloat16 A (16 stored values per row
/// per instruction) times dense B, accumulated in Float16 or Float32 in
/// TMEM (BFloat16 into Float32 only). M is 128 (`CtaGroup::ONE`, N a
/// multiple of 8 up to 256) or 256 (`CtaGroup::TWO`, N a multiple of 16);
/// A and B may each be K-major or MN-major. Takes the runtime fields
/// `ACCUMULATE`, `NEGATE_A`, `NEGATE_B`, `METADATA` and
/// `DISABLE_OUTPUT_LANE`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MmaF16BF16SparseOp {
    kind: UmmaKind,
    format: SparseMetadataFormat,
}

impl MmaF16BF16SparseOp {
    #[track_caller]
    pub fn new(
        ab_dtype: DType,
        acc_dtype: DType,
        instruction_shape: impl InstructionShape,
        cta_group: MmaNumberOfBlocksInvolved,
        a_src: TMEM_or_SMEM,
        a_major_mode: MN_Major_Or_K_Major,
        b_major_mode: MN_Major_Or_K_Major,
        sparse_metadata_format: SparseMetadataFormat,
    ) -> MmaF16BF16SparseOp {
        let name = "MmaF16BF16SparseOp";
        assert!(
            matches!(ab_dtype, DType::F16 | DType::BF16),
            "cute: tcgen05.{name}: 'ab_dtype' is {ab_dtype}; its A and B operands are Float16 or BFloat16"
        );
        assert!(
            matches!(acc_dtype, DType::F16 | DType::F32),
            "cute: tcgen05.{name}: 'acc_dtype' is {acc_dtype}; it accumulates in Float16 or Float32"
        );
        assert!(
            ab_dtype != DType::BF16 || acc_dtype == DType::F32,
            "cute: tcgen05.{name}: BFloat16 operands accumulate in Float32 only, and 'acc_dtype' is {acc_dtype}"
        );
        let kind = sparse_kind(
            name,
            UmmaDataKind::F16,
            ab_dtype,
            acc_dtype,
            instruction_shape,
            cta_group,
            a_src,
            (a_major_mode, b_major_mode),
        );
        MmaF16BF16SparseOp { kind, format: sparse_metadata_format }
    }
}

sparse_accessors!(MmaF16BF16SparseOp);

/// CuTe DSL's `tcgen05.MmaFP8SparseOp(ab_dtype, acc_dtype,
/// instruction_shape, cta_group, a_src, a_major_mode, b_major_mode,
/// sparse_metadata_format)`: `tcgen05.mma.sp.cta_group::N.kind::f8f6f4`,
/// K = 64, 2:4-sparse A and dense B both Float8E4M3FN or both Float8E5M2,
/// accumulated in Float16 or Float32. M is 128 (`CtaGroup::ONE`, N a
/// multiple of 16) or 256 (`CtaGroup::TWO`, N a multiple of 32). The
/// fields and metadata are those of [`MmaF16BF16SparseOp`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MmaFP8SparseOp {
    kind: UmmaKind,
    format: SparseMetadataFormat,
}

impl MmaFP8SparseOp {
    #[track_caller]
    pub fn new(
        ab_dtype: DType,
        acc_dtype: DType,
        instruction_shape: impl InstructionShape,
        cta_group: MmaNumberOfBlocksInvolved,
        a_src: TMEM_or_SMEM,
        a_major_mode: MN_Major_Or_K_Major,
        b_major_mode: MN_Major_Or_K_Major,
        sparse_metadata_format: SparseMetadataFormat,
    ) -> MmaFP8SparseOp {
        let name = "MmaFP8SparseOp";
        assert!(
            matches!(ab_dtype, DType::F8E4M3FN | DType::F8E5M2),
            "cute: tcgen05.{name}: 'ab_dtype' is {ab_dtype}; A and B are both Float8E4M3FN or both Float8E5M2"
        );
        assert!(
            matches!(acc_dtype, DType::F16 | DType::F32),
            "cute: tcgen05.{name}: 'acc_dtype' is {acc_dtype}; it accumulates in Float16 or Float32"
        );
        let kind = sparse_kind(
            name,
            UmmaDataKind::F8F6F4,
            ab_dtype,
            acc_dtype,
            instruction_shape,
            cta_group,
            a_src,
            (a_major_mode, b_major_mode),
        );
        MmaFP8SparseOp { kind, format: sparse_metadata_format }
    }
}

sparse_accessors!(MmaFP8SparseOp);

#[cfg(test)]
mod tests {
    use super::*;
    use MN_Major_Or_K_Major::K_Major;

    #[test]
    fn sparse_descriptors() {
        let (s, tid) = (TMEM_or_SMEM::SMEM, SparseMetadataFormat::Tid);
        // F16 -> F32, 128 x 64: the sparse flag (bit 2), K = 32.
        let f = MmaF16BF16SparseOp::new(
            DType::F16,
            DType::F32,
            (128, 64),
            MmaNumberOfBlocksInvolved::ONE,
            s,
            K_Major,
            K_Major,
            tid,
        )
        .kind();
        assert_eq!((f.k(), f.a_k()), (32, 16));
        assert_eq!(f.idesc(), 1 << 2 | 1 << 4 | 8 << 17 | 8 << 24);
        assert_eq!(f.ptx(), "tcgen05.mma.sp.cta_group::1.kind::f16");
        // E5M2 -> F16 on a pair, 256 x 128: K = 64.
        let e = MmaFP8SparseOp::new(
            DType::F8E5M2,
            DType::F16,
            (256, 128),
            MmaNumberOfBlocksInvolved::TWO,
            s,
            K_Major,
            K_Major,
            tid,
        )
        .kind();
        assert_eq!((e.k(), e.a_k()), (64, 32));
        assert_eq!(e.idesc(), 1 << 2 | 1 << 7 | 1 << 10 | 16 << 17 | 16 << 24);
        assert_eq!(e.ptx(), "tcgen05.mma.sp.cta_group::2.kind::f8f6f4");
    }
}
