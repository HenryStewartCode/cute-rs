# Toolchain reproducers

The PTX here is cute-rs's own, as it ran in the random-kernel runs of 2026-11-29 on an
RTX 2000 Ada (sm_89) and an H100 PCIe (sm_90), and (`rk_4_909.ptx`) of 2026-11-30 on a B200
(sm_100a), unchanged apart from a first comment line that says where it comes from.
`rk_4_909.ptx` has been loaded only through the driver's JIT; it has not been through
`ptxas`, and the runner has not run it yet. [docs/toolchain-quirks.md](../../docs/toolchain-quirks.md)
describes each pattern and how sure the evidence is. The runner is
`tests/gpu_toolchain_quirks.rs`:

```bash
cargo test --release --features cuda --test gpu_toolchain_quirks -- --ignored --nocapture
```

It loads each file three ways: with the driver's JIT (as the recorded runs did) and as a
`ptxas` cubin at `-O3` and at `-O0` (`ptxas` from `PATH` or `/usr/local/cuda/bin`), launches
it on the inputs below and prints the defined value, the device's value and whether the
pattern shows. It reports and does not fail. On an H100 80GB HBM3 (2026-11-30) every pattern
it runs showed with the JIT and with `-O3`, and none with `-O0`.

Each stand-alone kernel runs one block of 32 threads; thread `i` takes row `i % rows`. All
values are bit patterns in hexadecimal.

| # | File | Target | Inputs | Defined | Device (recorded) |
| --- | --- | --- | --- | --- | --- |
| 1 | `abs_i16_sext.ptx` | sm_89 | i16 `8000` / `7fff` / `ffff` / `5` | i32 `ffff8000` / `7fff` / `1` / `5` | `00008000` / `7fff` / `1` / `5` (Ada) |
| 2 | `add_then_sub_sat.ptx` | sm_89 | (x, d) = (`3fffff80`, `7f000001`) / (`7ffffff0`, `20`) / (`3`, `4`) | `80000000` / `80000000` / `3` (if `add.s32` wraps) | `3fffff80` / `7ffffff0` / `3` (Ada) |
| 3 | `lop3_or.ptx` | sm_89 | (a, b) = (`fffffffd`, `ffffffe0`) / (`7fffffff`, `ffffffe1`) / (`12345678`, `0f0f0f0f`) | b: `ffffffe0` / `ffffffe1` / `0f0f0f0f` | a \| b: `fffffffd` / `ffffffff` / `1f3f5f7f` (Ada) |
| 4 | `sin_approx_gt.ptx` | sm_89 | f32 `7f800000` (inf) / `7fc00000` (NaN) / `3f800000` (1) | `0` / `0` / `1` | `1` / `1` / `1` (Ada) |
| 5 | none saved | | | | |
| 6 | `bf16_i32_f16_f32.ptx` | sm_89 | bf16 `4780` (65536) / `4700` / `3f80` | `7f800000` (inf) / `47000000` / `3f800000` by the LLVM IR; the PTX has no Float16 step | `47800000` / `47000000` / `3f800000` (Ada) |
| 7 | `rk_4_2911.ptx` | sm_90 | the generator's, seed 4, kernel 2911 (sm_89 instructions) | argument 5 (Bool), 14 elements (listed in the runner) | all 14 the other way (H100) |
| 8 | `abs_f32_to_f64.ptx` | sm_90 | f32 `7fa00001` / `ffa00001` / `7fc00001` / `ffc01234` / `7fffffff` | some NaN (unspecified by the ISA); the simulator gives `7fffffffe0000000` | `7ffc000020000000` / `fffc000020000000` / `7ff8000020000000` / `fff8024680000000` / `7fffffffe0000000` (H100) |
| 9 | `rk_11_1741.ptx` | sm_90 | the generator's, seed 11, kernel 1741 (sm_90 instructions) | argument 10 (u32), 30 elements `3t` (the `bfe.u32` results) | all 30 the other way (H100, built for sm_90a) |
| 9 | `bfe_uniform.ptx` | sm_90 | `rk_11_1741` reduced (no register read before it is written): the generator's buffers, with word `4t` of argument 1 set to thread `t`'s start as the H100 computed it in the recorded run (listed in the runner) | argument 10 (u32), the same 30 elements `3t` | the same 30 the other way (H100, 2026-12-01: driver JIT and `ptxas -O3`; `-O0` right) |
| 10 | `rk_4_909.ptx` | sm_100a | the generator's, seed 4, kernel 909 (`CUTE_RS_RANDOM_ARCH=sm_100a`) | argument 7 (i32), the first 20 of 221 differing elements `14t + 12`, `14t + 13` (listed in the runner) | those 20 as listed (B200, driver JIT); a candidate, seen once, not reduced |

For 7, 9 and 10 the runner rebuilds the inputs with the generator in `tests/random_kernels/`,
and a test without a GPU checks that they hash to the recorded run's inputs and that the
simulator gives the defined values.

`bfe_uniform.ptx` is pattern 9 cut down from 325 to 93 body lines by deleting lines while
`ptxas -O3` for sm_90 still moved the per-thread result of the shift through `R2UR` into a
uniform register (one value per warp); the kernel reads its start from argument 1 instead
of computing it. It keeps `rk_11_1741`'s parameters and runs on that kernel's buffers, so
`rk_11_1741.ptx` stays as the kernel that ran. The simulator cannot run PTX; a test without
a GPU builds the same `bfe.u32` of 1 on the 128 starts in cute-rs IR and checks the
simulator gives the ISA's value for every thread, including the 30 listed.
