# Changelog

No version has been tagged yet; 0.1.0 will be the first.

## Unreleased

### Fixed

- A vector store to shared memory was emitted with its element's alignment. With LLVM 21 that
  makes the NVPTX backend drop the conversion of a stored vector of converted values (Float32
  to Float16 or BFloat16): an `autovec_copy` of converted values could store unconverted bits.
  Such stores carry the vector's alignment now (`tests/narrowing_vector_store.rs`).
- `make_tmem_layout_sfb` and `make_smem_layout_sfb` for a CTA pair with M = 128 and N = 64 put
  scale factors at odd columns of tensor memory, which a B200 refuses with a misaligned-address
  error; B's factors are padded to 128 rows there. The simulator refuses an odd column.
- `tests/gpu_tcgen05_n_steps.rs` read no verdict from the cases it spawned.
- `gen_outputs.py` recorded none of the `hopper_gemm` cases after the previous change to it (an
  undefined name), and asked the device for its cluster count before a CUDA context existed.
- The simulator read the sparsity metadata of the sm_120 sparse block-scaled warp MMA where
  the 16-bit sparse MMA has it; it now reads it where an RTX PRO 4000 Blackwell does
  (`tests/gpu_sm120_mma.rs`, `docs/testing.md`).
- The simulator's race detector reported a race that is not one in 2 x 2 clusters of CTA pairs
  with multicast, once the stage ring wrapped: a `tcgen05.commit` arriving on another CTA's
  barrier published only that CTA's clock. It now publishes those of the CTAs the MMAs ran in
  (`tests/efc_multicast_race.rs`, with a kernel whose race is real and is still reported).
- Under `MmaModel::Blackwell` the simulator panicked on a dense tcgen05 MMA with FP6 or FP4
  operands, which the model was never fitted on; they now keep the order of K.
- From a second B200 run: the simulator reads a block-scaled MMA's scale factors from each
  32-lane sub-partition, as the device does, so a CTA pair's M = 128 MMA runs in it; it takes an
  M = 64 accumulator at lane 16, and with A in tensor memory wants A and the accumulator at the
  same lane, as the device does. With A in tensor memory the atoms put a second accumulator
  tile in the next columns (CuTe DSL's placement); the interleaved one faults on the device.
- `cute_ext` pipelines: a peer CTA's TMA and CLC producers arrive `.relaxed.cluster`, as CuTe
  DSL's do. With `release`, the compiler's memory barrier before the arrive made a CTA pair run
  one k-tile at a time: the 2SM persistent GEMM took 6.2 ms on a B200 and now takes 2.2 ms
  (CuTe DSL's build 2.0 ms).
- The simulator's `multimem.ld_reduce` returns the NaN a pair of H100s returns for a NaN sum
  (`0x7fffffff`, or `0x7fff` for Float16 and BFloat16); it kept the first NaN's sign and payload.
- `MulticastGroup::new` refuses one device named twice, which the driver answered with an
  unknown error, and a launch refuses host buffers for a multicast parameter, which it used to
  upload into ordinary memory.
- `examples/ts_copy_persistent_skip_tile.rs` copies Float16, as the tutorial does (it copied
  Float32); its output is now compared with CuTe DSL's and is identical.
- tcgen05's `tile_to_mma_shape` gives the stage count one mode (`2:S`), as CuTe does; it left two,
  `(1,2):(0,S)`, so the shared-memory layouts and descriptors differed from CuTe DSL's in form.
- `examples/hopper_fmha.rs` takes the precise logarithm for the log-sum-exp, as the original
  does (it took `lg2.approx`, and a fifth to a half of the rows differed from CuTe DSL's by an
  ulp or two).
- The simulator, where random kernels on an RTX 2000 Ada disagreed with it: `mma.sync` gives the
  canonical NaN, skips a sparse A's pruned elements and adds each product with one rounding; a
  Float64 NaN keeps its payload when converted to Float16; a 128-bit value yielded by an `if`
  that splits its warp keeps its high word.
- `tests/mlir.rs` `cta_norm_kernels` counts 128-bit loads that LLVM 21 writes as `v2.b64`
  (it failed with LLVM 21 since `cta_norm` took `rsqrt.approx.f32`).
- Layouts with negative or scaled-basis strides: `cosize`, `composition`, `left_inverse` and the
  complement of a basis layout give CuTe DSL's answers. Of 21,600 recorded calls cute-rs had
  refused 2,172 wrongly and answered 379 differently.
- `tcgen05::MmaMXF8F6F4Op` with A in shared memory takes N in steps of 8 (16 for a CTA pair)
  with an MN-major B too.
- `StaticPersistentTileScheduler`'s unswizzled cluster layout gives extent-1 modes stride 0, as
  CuTe DSL's does.
- The XLA FFI handlers answer XLA's metadata request (API version and traits). They ignored
  it, and registering them with jaxlib 0.12.1 failed.
- `examples/cta_norm.rs` takes `rsqrt.approx.f32`, as CuTe DSL's `cute.rsqrt` does. It took the
  correctly rounded one, and up to 24% of its Float32 outputs differed from CuTe DSL's in the
  last bits.
- A tiled MMA's thread-value layouts write the thread mode flat, `(4,8,4,2)`, as CuTe does (it
  was nested, `((4,8,4),2)`: the same map).
- `partition_fragment_a` of a tcgen05 MMA with A in tensor memory gives the tensor-memory
  fragment (it gave a register fragment).
- The layout algebra, where a comparison with CuTe DSL 4.8.1 on 20,500 recorded calls showed
  cute-rs differing (`cutedsl-check/`):
  - `complement` divides with floor and refuses only overlapping modes, as C++ CuTe does; it
    used to refuse any strides that do not divide each other, and so did every divide and
    product built on it;
  - `composition` follows C++ CuTe's walk over static values: an extent-1 mode keeps the stride
    the walk reaches (it was 0), and a stride smaller than a mode that does not divide it is
    accepted when the result is the composition, checked value by value;
  - `left_inverse` is built directly, as CUTLASS 4.8.1 builds it (`left_inverse(4:3)` is
    `(3,4):(0,1)`);
  - `zipped_product`, `tiled_product` and `flat_product` no longer pad to a common rank, and
    `raked_product` coalesces each mode;
  - `logical_divide` takes the complement in the layout's coalesced shape;
  - `make_ordered_layout`, `make_layout_tv` and `max_common_layout` give an extent-1 mode
    stride 0.
- `cute-flashinfer`: the error measures of the GEMM and MoE tests no longer drop a NaN, and
  the modules share one `max_error` (`flashinfer::check`).
- About twenty statements in the documentation and comments that a feature was not built yet
  when it is (the tensor-map form of `prefetch`, `CtaGroup::TWO` loads, `param_struct`,
  `utils::sm90`, the byte-masked bulk store and others).
- Launch scalars with a `multiple_of` requirement are checked as signed values (an `Int32`
  of -1 used to pass as a multiple of 3).
- `jit_options()` keeps the `ptxas` flags the driver's JIT can take when another flag has no
  JIT equivalent, instead of dropping them all.
- A value that is always zero (`x * 0`) counts as divisible by anything in alignment checks.
- A CUDA graph replay fails, instead of using freed device memory, once a `DeviceBuffer`
  its capture used has been dropped.
- A tcgen05 MN-major shared-memory operand is refused unless it pairs `MN_SW128_32B` with
  32-bit elements and the other MN-major layouts with narrower ones: a B200 reads the other
  pairings as zeros, which the simulator did not show.
- The Hopper and Blackwell device tests compile a kernel for its own target (the sm_90 TMA
  copy failed to compile on an sm_100 GPU).
- The simulator, where a B200 disagreed with it: `ldmatrix`'s 4-bit unpacking zero-extends
  each value (it was two bits higher); `fma` with `oob` gives zero only for the out-of-bounds
  NaN `0x7fff` and the canonical NaN for any other; `aggr_smem_size` is not rounded up to the
  allocation unit; a scatter4 store with a negative coordinate is reported, like any other
  store's; and a CTA pair's block-scaled MMA with M = 128 is refused, as its scale-factor
  layout for B is not the one modelled.
- `cute-flashinfer`, three faults that the check against FlashInfer found:
  - single decode with a sliding window returned NaN when the cache was longer than the
    window (the plan split the whole cache, but the kernel reads only the window);
  - a causal prefill split into chunks returned NaN for the queries that see nothing of one
    of their chunks, as after a cached prefix (such a chunk's share is now zero);
  - top-k then top-p sampling on a vocabulary of 65,536 or more (k up to 256) now sorts the
    kept values before it draws, as FlashInfer does, so it returns FlashInfer's token for
    the same seed (`compact_sort_kernel`).
- `cute-flashinfer`: the `max_error` helpers of `decode`, `prefill`, `attention`, `mla`,
  `rope`, `sparse` and `xqa` return NaN when an output is NaN. They dropped it, so a NaN
  output passed the tests that used them; that hid the prefill fault above.
- What the first run on an H100 showed (no fault in a kernel):
  - the Hopper GEMM check allows for a Float16 accumulator's rounding over a long K
    (`f16_accumulator_rounding`): at K = 1024 the device and the simulator, which agree bit
    for bit, were outside the old tolerance;
  - `MulticastGroup::new` refuses a team of one device with the reason (the driver makes
    teams of two or more, and gave a bare invalid-value error for one);
  - a tensor map of a packed 4- or 6-bit type on a GPU below sm_100 fails with the GPU it
    needs, and the driver test expects that refusal.

### Added

- A sparse-typed A for the 2:4 sparse tcgen05 MMAs: `ThrMma::partition_a_sparse` partitions a
  `SparseTensor` in logical K and `TiledMma::make_fragment_a_sparse` makes the descriptor
  fragment from it, the one `make_fragment_a` makes from compressed A in stored elements. A type
  that is not 2 logical elements in 1 physical one of the atom's A type panics.
- A time limit in the comparison of the simulator with a GPU (`CUTE_RS_CROSSCHECK_GPU`): a
  launch with no answer after `CUTE_RS_CROSSCHECK_TIMEOUT` seconds (60 by default) gets a
  `HANG` line in the log and the process ends, as a running kernel cannot be cancelled; a
  second run into the same log skips that kernel. Not yet run on a GPU.
- From a B200 on 2026-12-01 (`docs/testing.md`): 95 more output runs compared with CuTe DSL's
  builds (83 identical, 12 by rounding), the FlashInfer Blackwell prefill check (43 cases, all
  within their rule), the speed table with `elect.sync`, and the probes of scale-factor columns
  and of N (`sf_column_offsets` in `tests/gpu_tcgen05_probe.rs`).
- `docs/toolchain-quirks.md`: pattern 9 (`bfe.u32` on an H100) is a fault of `ptxas`, which puts a
  per-thread value in a uniform register; `scripts/toolchain-quirks/bfe_uniform.ptx` is a
  93-line reproducer of it.
- `cutedsl-check tma` compares every field of the tensor map, im2col, gather4 and scatter4, and
  reduction stores with CuTe DSL (276 cases, no fault in cute-rs), and checks the tensor-map
  decoding against the driver on an sm_120 card. The recorders turn CuTe DSL's file cache off.
- For the next B200 run: `cutedsl-check outputs` cases for the mixed-input GEMM, NVFP4 with
  UE8M0 factors and the custom-epilogue examples (`gen_outputs.py --compile-only`), and
  `flashinfer-check`'s `prefill_sm100` cases with `fi-check --simulate`. The probes written for
  that run now go through `ptxas` in their tests when one is installed
  (`CUTE_RS_RANDOM_PTX_DIR` writes the random kernels' PTX).
- `tests/gpu_elect.rs`: which lane `elect_one` picks, on a device.
- `create_epilogue_function_in` and `meta_epilogue_in` in the activation and synthetic
  custom-epilogue examples take the layout of C, so M-major outputs can be run.
- `Kernel::prove` covers Blackwell kernels: dense `tcgen05.mma` (one CTA and CTA pairs, A from
  shared or tensor memory), `tcgen05.ld`, `st` and `cp`, and tensor memory. What it does not
  model (block-scaled and sparse MMAs, FP6 and FP4 operands, `.ws`) is refused by name with
  `ProveError::Unsupported`. `examples/prove_blackwell_gemm.rs`, `docs/verification.md`.
- `SimOptions::fp_contract` (`CUTE_RS_SIM_FP_CONTRACT=on`): the simulator fuses a multiplication
  and an addition as LLVM's NVPTX backend does. Off by default. `SimOptions` has a new public
  field, so a literal without `..Default::default()` needs it.
- For the next B200 run, written and simulated but not yet run on a device:
  `tests/gpu_tcgen05_n_steps.rs` (which N steps the hardware takes), random tcgen05 kernels of
  the block-scaled, FP6/FP4, A-in-tensor-memory and CTA-pair forms
  (`CUTE_RS_RANDOM_TCGEN05_FORMS=all`), and a candidate tenth compiler pattern in
  `scripts/toolchain-quirks/`.
- `make_tmem_layout_sfb` and `make_smem_layout_sfb` for a CTA pair's M = 128 block-scaled MMA:
  B's scale factors by the column within each half of N, where a B200 reads them. The
  device test is `pair_m128_library_scale_factors_on_a_b200` in `tests/umma_blockscaled.rs`; on
  a B200 all its cases give the reference (after the N = 64 fix above).
- `cute-flashinfer`, MLA: FlashInfer's 2-stage KV pipelines with 32- and 64-token tiles
  (`SmemConfig`), and `kernel_unmerged`, the kernel without the fused merge or the grid barrier,
  for callers that merge the partial states themselves.
- `cute-flashinfer`, prefill: `body_with`, `KvLayout` and `KvVector`, for K and V in a caller's
  own cache layout (FlashInfer's NHD is the default, and its PTX is unchanged), with `Params`,
  `Params::declare_dt` and `CtaCoords` public for kernels built around the prefill body.
- `MmaModel::Blackwell` (`CUTE_RS_SIM_MMA=blackwell`): `tcgen05` sums as a B200 computes them,
  fitted to a random run that `tests/random_kernels.rs` now generates with
  `CUTE_RS_RANDOM_ARCH=sm_100a`; it reproduces every value of that run. The default is unchanged.
- `tests/gpu_tcgen05_probe.rs`: the probes of scale-factor and tensor-memory placement, with
  simulator tests of what a B200 answered.
- `cutedsl-check outputs` on a B200: four Blackwell examples, 51 runs, all identical to CuTe
  DSL's; `gemm_speed` and `time_gemms.py` time the tutorial, dense and `cute_ext` Blackwell
  GEMMs (`docs/testing.md`).
- `tests/gpu_multicast.rs`: multicast memory on two NVLink-connected GPUs, run on a pair of
  H100s (`multimem.ld_reduce`, `st` and `red` against the simulator, the all-reduce example with
  both ranks at once, misuse). `examples/all_reduce_two_shot_multimem.rs` runs on the GPUs with
  `--features cuda`. `docs/testing.md`.
- `tests/random_kernels.rs` generates `wgmma` kernels with `CUTE_RS_RANDOM_ARCH=sm_90a`;
  `CUTE_RS_CROSSCHECK_DUMP_ALL` saves the runs that agree as well as those that differ.
- `tests/gpu_toolchain_quirks.rs` loads each reproducer through the driver and as `ptxas` output
  at `-O3` and `-O0`; run on an H100, where every pattern shows with optimisation and none
  without (`docs/toolchain-quirks.md`).
- `docs/toolchain-quirks.md` with `scripts/toolchain-quirks/` and `tests/gpu_toolchain_quirks.rs`:
  nine patterns where a device's result is not the simulator's because of the compiler chain,
  with the PTX that showed each and a runner that reports whether a device still shows it.
- A data race reported after a peer CTA released an `mbarrier` at CTA scope carries a note saying
  so: that the PTX memory model needs cluster scope there, that NVIDIA's kernels release this way,
  and which option restores the cluster-scope arrive.
- Ports of the three Hopper examples that had none: `examples/hopper_fp8_2xacc_gemm.rs`
  (`dense_gemm_fp8_2xacc.py`), `examples/hopper_fp8_gelu_persistent_gemm.rs`
  (`dense_gemm_fp8_gelu_persistent.py`) and `examples/hopper_grouped_gemm.rs` (`grouped_gemm.py`).
  Simulated, assembled, compared with CuTe DSL's instructions, and run on an H100: device
  tests in `tests/gpu_hopper.rs`, and outputs and speed against CuTe DSL's builds
  (`cutedsl-check outputs`, `gemm_speed`, `time_gemms.py`).
- `cutedsl-check`: the `cute_ext` and mixed-input examples' instructions, the CLC and grouped
  schedulers, pipelines that move data, and TMA atoms with their tensor maps, descriptor
  fragments and `make_tmem_copy` (`gen_tma.py`, `cutedsl-check tma`); `docs/testing.md`.
- `xla_ffi::launch_stats`: how many launches the XLA handlers made, and how many while XLA's
  stream was capturing. `scripts/bindings-check` uses it to show that XLA records the call in a
  CUDA graph and replays it.
- `Kernel::prove` (`cute_rs::sim::symbolic`): a symbolic run of the simulator that tracks how each
  value is computed from the inputs. For a fixed launch it establishes that no decision depends
  on the data, counts the writes to every output element, and compares each element's term with
  a specification (exactly, or as a sum of products). `examples/prove_gemm.rs`,
  `docs/verification.md`.
- `tests/random_kernels.rs` generates sm_90's instructions with `CUTE_RS_RANDOM_ARCH=sm_90`
  (BFloat16 arithmetic, `stmatrix`, `mbarrier` operations and waits, named barriers), and was
  run on an H100: no further simulator fault; `docs/testing.md`.
- `PipelineTmaAsyncOptions::peer_release_cta_scope` and `pipeline::with_wait_time_limit`.
- `cutedsl-check outputs` and `sched` on an H100: the Hopper examples' outputs (183 runs, none
  at fault after the fix above) and the tile scheduler in real clusters; `gemm_speed` and
  `time_gemms.py` time the Hopper GEMMs and the FMHA.
- `examples/missing_wait.rs`: the simulator reporting a `cp.async` copy read without its wait, a
  mistake that passes when the copy happens to finish in time. The README opens with it.
- `tests/random_kernels.rs`: a seeded generator of random kernels for the simulator, compared
  with the device under `CUTE_RS_CROSSCHECK_GPU`, and a triage that traces each difference to
  its first instruction; `docs/testing.md`.
- `cutedsl-check`'s `gemm_speed` binary and `reference/time_gemms.py`: timings of the Ampere
  GEMM ports, CuTe DSL's builds of the originals and cuBLAS.
- `cutedsl-check`: negative and scaled-basis strides (`gen_layouts.py --strides`), runtime sizes
  (`gen_dynamic.py`, `cutedsl-check dynamic`), a sweep of `tcgen05` instruction shapes, the
  pipeline classes (`gen_pipes.py`, `cutedsl-check pipes`) and the static tile scheduler
  (`gen_sched.py`, `cutedsl-check sched`); `docs/testing.md`.
- `scripts/bindings-check`: the TVM-FFI and JAX bindings called through the real `tvm_ffi` and
  `jax.ffi` on a GPU; `docs/testing.md`.
- `cutedsl-check outputs` with `gen_outputs.py`: the outputs of 15 examples compared with CuTe
  DSL's kernels on the same inputs on an RTX 2000 Ada. 87 of 94 runs identical, 7 differ in
  rounding for known reasons; `docs/testing.md`.
- `cutedsl-check ptx` with `gen_ptx.py` and `cmp_ptx.py`: the special instructions of 50 example
  kernels compared with CuTe DSL's PTX for the same examples. No fault found; `docs/testing.md`.
- Tests for the layout code's blind spots that a mutation test showed (`Ratio`, runtime index
  arithmetic, basis layouts, swizzle parsing): `docs/testing.md` has the numbers.
- Tests for the simulator's: error reports that name their source line and block, failures
  under other schedules, sector counts, sub-byte TMA stores and sparse metadata.
- `cutedsl-check atoms`: the same comparison with CuTe DSL for atoms and partitioning, on 9,604
  recorded cases. `docs/testing.md` has the table and what still differs.
- `cutedsl-check/`: records NVIDIA CuTe DSL's answers to seeded random layout-algebra calls
  and replays them in cute-rs. On two seeds (41,000 calls) cute-rs gives the same answer on
  every call both libraries answer; `docs/testing.md` has the table.
- Results of the first run on an H100 (`docs/testing.md`): the Hopper device tests pass, the
  simulator agrees with the device on 18,998 of 20,370 kernel runs with no difference that is
  an error, and the Hopper GEMM and FMHA are timed against cuBLAS and PyTorch.
- `flashinfer-check/`: a check of the `cute-flashinfer` ports against FlashInfer itself.
  FlashInfer's Python package and the ports are given the same inputs on one GPU and their
  outputs compared under a rule per output (the same bytes, one representable value apart,
  or a tolerance for sums). On an RTX 2000 Ada, all 1,092 outputs over 18 modules agree,
  after the three `cute-flashinfer` fixes listed above, which it led to.
- On-device tests for the Blackwell custom-epilogue, `cute_ext` persistent and
  task-scheduling GEMMs (`tests/gpu_blackwell_more.rs`; they need an sm_100 GPU).
- Tests of `make_tiled_copy_c_atom` with one- and two-value atoms.
- `CUTE_RS_CROSSCHECK_GPU=<log file>` (with the `cuda` feature): every simulated kernel is
  also run on GPU 0 and compared with the simulator, one `SAME`/`DIFF`/`SKIP`/`FAIL` line each.
  `CUTE_RS_CROSSCHECK_DUMP=<directory>` saves the buffers of the kernels that differ, and
  `CUTE_RS_CROSSCHECK_REPLAY=<directory>` compares the simulator with such saved runs on a
  machine without the GPU.
- `tests/gpu_blackwell_soak.rs`: each Blackwell GEMM launched 200 times and on about ten
  shapes, every result checked (they need an sm_100 GPU; all pass on a B200).
- TF32 and 8-bit tcgen05 tiles with MN-major operands in the tile tests.

### Changed

- The library is imported as `cute_rs`; it was `cute`. The import name now matches the
  package name, `cute-rs`, and no longer clashes with the unrelated `cute` crate on crates.io.
  Replace `cute::` by `cute_rs::` in code that uses it. Messages still begin `cute:`.
- The README is shorter and written for a first visit: the demos and how to run them first,
  then a summary of what has been checked. Its full tables of comparisons, known gaps and
  sizes are in the new `docs/evidence.md`.
- `docs/limitations.md` agrees with the hardware runs again: it said that no SM90 or Blackwell
  GPU had run the Hopper and Blackwell instructions, that the launcher had run on one GPU, and
  that cluster barriers and the block-scaled `mma.sync` forms were missing. Each such statement
  now says what ran where, or what is implemented, with the test that shows it.
- The `cute-flashinfer` crate carries a README and the Apache-2.0 text of its own and depends
  on `cute-rs` by version as well as by path, so that it can be packaged: `cargo package`
  builds both crates from their packages.
- The Blackwell epilogue (`epilogue_tma_store`) stores 16-byte vectors where its store atom is
  the plain one: the dense GEMM is 704 machine instructions where it was 960. Timed from a
  trial build on a B200 it was worth 0 to 3%; this form has not run on a GPU.
- `MmaModel::Blackwell` has rules for three more forms, fitted to 2,984 random kernels run on a
  B200: FP6 and FP4 operands of `kind::f8f6f4` and `kind::mxf8f6f4` reproduce the device bit
  for bit; `kind::mxf4` and `kind::mxf4nvf4` in 125 of 193 kernels, and to one unit in the last
  place in the rest.
- `examples/hopper_fmha.rs`: the softmax's 2^x is the fast-math `exp2` (`ex2.approx.ftz.f32`), as in
  the original. Without `.ftz` ptxas guarded every exponential against subnormals; on an H100
  the FMHA forward takes 0.59 ms where it took 0.79 (not causal) and 0.37 where it took 0.51
  (causal). Outputs against CuTe DSL's are as before.
- `elect_one` is emitted as `elect.sync` over the active lanes for sm_90 and newer (PTX ISA 8.0
  on); it was a test for the lowest active lane everywhere. `ptxas` wrapped each instruction
  behind that test in a loop over lanes: the dense tcgen05 GEMM's k-tile loop goes from 195
  machine instructions to 96. On an sm_120 card `elect.sync` picks the same lane. PTX for
  older targets and from `to_mlir` is unchanged (`MlirOptions::elect_sync`). On an H100 the
  Hopper device tests pass with it and no time moves. On a B200 the dense GEMM is 2 to 6%
  behind CuTe DSL's build with it, where it was 23 to 45%.
- The tcgen05 sparse atoms partition A in logical K (`(128,32)` for K = 32), as CuTe DSL does;
  the sparse kernels' PTX is unchanged. `make_fragment_a` refuses a tile that counts logical K
  on a plain tensor.
- The N a tcgen05 MMA takes is what a B200 takes (`tests/gpu_tcgen05_n_steps.rs`, 76 shapes on
  the device): steps of 8, or 16 where B is 8-bit and MN-major and for Int8 above 32; 16 and 32
  for a CTA pair. The atoms and `prims` agree with each other, and the simulator refuses what
  the device rejects. CuTe DSL and C++ CuTe take 8 for the block-scaled kind with an 8-bit
  MN-major B.
- `math::erf` for Float32 is a new method at about a quarter of the cost (35 PTX lines against
  128, no division): at most 1.143 ulp from the true value, measured over all 2^32 inputs
  (`tests/erf_f32.rs`). Its fast mode takes `ex2.approx` and is within 1.7 ulp. Float64 is
  unchanged.
- `MmaModel::Hopper` now covers `wgmma` (one block for the instruction; FP8 sums keep 13 bits)
  and the H100's FP8 `mma.sync`, which `ptxas` expands into two Float16 MMAs and an addition. It
  reproduces every `mma.sync` and `wgmma` value saved from an H100. The default model is
  unchanged.
- `README.md` and `docs/testing.md` reorganised: short rows with links in the README, and the
  testing page ordered by what is compared with what. No result changed.
- Register fragments, partition shapes, transposed `ldmatrix` and `stmatrix` layouts, tilers and
  tensor-memory fragments are written in CuTe DSL's form; every element stays on its thread and
  no simulated result changes.
- Composition and the divides on runtime extents compute what CuTe DSL computes at run time and
  no longer take an extent to be large or divisible; no existing kernel changes (one test
  kernel's IR is three operations shorter).
- The simulator's `mma.sync` follows the hardware's block sums: `SimOptions::mma_model`
  (`CUTE_RS_SIM_MMA`) is `Ada` by default, which reproduces every value an RTX 2000 Ada gave in
  the random-kernel runs, or `Hopper`, which reproduces an H100's except for FP8, or `Sequential`,
  the model it had. Float64 `mma.sync` is a chain of FMAs with the hardware's NaN precedence.
- The Hopper ports follow the originals in three more ways, and on an H100 now run level with
  CuTe DSL's builds of them (`docs/testing.md`): `hopper_gemm` and `hopper_persistent_gemm`
  release a peer CTA's stage with a CTA-scope arrive (12 to 15% faster; `peer_release_cluster_scope`
  gives the cluster-scope one back), `hopper_fmha` waits with `try_wait` and a time hint (the
  causal case 18% faster), and the persistent GEMM and the FMHA set `.minnctapersm 1`.
- `examples/tensorop_gemm.rs` has the original's block rasterization, register pipeline, B
  permutation (four matrices per `ldmatrix`) and 4 stages, by default for Float16 and BFloat16.
  At 4096^3 Float16 on an RTX 2000 Ada it takes 3.6 ms where it took 6.3; `docs/testing.md`.
- The README says how the project was built and separates what has been compared with
  CuTe DSL, FlashInfer and real GPUs from what only its own tests cover.
- Comments and documentation no longer cite the project's internal milestone names.
- Lint allowances: `too_many_arguments` and `type_complexity` are allowed once, in
  `Cargo.toml`, and unused-code allowances once per shared test module, each with its reason.
- `scripts/pod-run.sh --worktree` takes the paths to leave behind from `POD_EXCLUDE`.
- Floating-point multiply-adds contract into `fma` by default
  (`CompileOptions::fp_contract`); bit-for-bit comparisons with the simulator turn it off.
- The README is a short introduction; the reference material moved to `docs/`.
- The errors of compile options that cannot be set by option string no longer name internal
  work items.
- `scripts/gpu-validate.sh` takes `LLVM_VERSION` to choose the LLVM it installs.
- The task-scheduling copy examples (`ts_copy_tma`, `ts_merge_copy`) set the tutorials'
  per-task register counts and prefetch the TMA descriptor.
