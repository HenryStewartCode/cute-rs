// SPDX-License-Identifier: MIT OR Apache-2.0

//! CuTe DSL's `cute.nvgpu` common types: the major modes of MMA operands
//! ([`OperandMajorMode`]) and of the output ([`OutputMajorMode`]).

use std::fmt;
use std::str::FromStr;

/// Which mode of an MMA operand is contiguous (CuTe DSL's
/// `cute.nvgpu.OperandMajorMode`, passed as `a_major_mode` /
/// `b_major_mode` to the warpgroup and tcgen05 MMA operations). `K`: the
/// reduction mode is contiguous (A row-major, B column-major); `MN`: the M
/// mode of A or the N mode of B is.
///
/// The mode also picks the shared-memory layout atom
/// ([`SmemLayoutAtomKind`](crate::nvgpu::warpgroup::SmemLayoutAtomKind)'s
/// `MN_*` or `K_*` kinds). WGMMA takes `MN` only for 16-bit operands in
/// shared memory, and a register A is always `K`; those rules belong to the
/// MMA operations that take the mode. `"k"` and `"mn"` parse to it, in
/// either case, as CuTe DSL's enum accepts strings.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MN_Major_Or_K_Major {
    MN_Major,
    K_Major,
}

impl fmt::Display for MN_Major_Or_K_Major {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MN_Major_Or_K_Major::MN_Major => f.write_str("OperandMajorMode.MN"),
            MN_Major_Or_K_Major::K_Major => f.write_str("OperandMajorMode.K"),
        }
    }
}

impl FromStr for MN_Major_Or_K_Major {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_uppercase().as_str() {
            "MN" => Ok(MN_Major_Or_K_Major::MN_Major),
            "K" => Ok(MN_Major_Or_K_Major::K_Major),
            _ => Err(format!("OperandMajorMode: {s:?} is neither \"MN\" nor \"K\"")),
        }
    }
}

/// Which mode of the MMA output `D(M, N)` is contiguous (CuTe DSL's
/// `cute.nvgpu.OutputMajorMode`): `M`, column-major, stride `(1, M)`; `N`,
/// row-major, stride `(N, 1)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum OutputMajorMode {
    M,
    N,
}

impl fmt::Display for OutputMajorMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OutputMajorMode::M => f.write_str("OutputMajorMode.M"),
            OutputMajorMode::N => f.write_str("OutputMajorMode.N"),
        }
    }
}

impl FromStr for OutputMajorMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_uppercase().as_str() {
            "M" => Ok(OutputMajorMode::M),
            "N" => Ok(OutputMajorMode::N),
            _ => Err(format!("OutputMajorMode: {s:?} is neither \"M\" nor \"N\"")),
        }
    }
}
