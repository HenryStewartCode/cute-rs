# Testing

This page says how to run cute-rs's tests and what each suite covers, and then gives the
results of every comparison with something written independently of cute-rs: NVIDIA's CuTe
DSL, real GPUs, the JAX and TVM-FFI libraries and FlashInfer. It ends with the speed
measurements, the runs on rented B200 and H100 machines, and a measure of how much the tests
would notice.

Contents

* [Running the tests](#running-the-tests)
  * [What each suite covers](#what-each-suite-covers)
* [Comparisons with NVIDIA's CuTe DSL](#comparisons-with-nvidias-cute-dsl)
  * [Checking the layout algebra against CuTe DSL](#checking-the-layout-algebra-against-cute-dsl)
  * [Checking atoms and partitioning against CuTe DSL](#checking-atoms-and-partitioning-against-cute-dsl)
  * [Comparing the examples' instructions with CuTe DSL's](#comparing-the-examples-instructions-with-cute-dsls)
  * [Tile schedulers](#tile-schedulers)
  * [Comparing the examples' outputs with CuTe DSL's](#comparing-the-examples-outputs-with-cute-dsls)
* [The simulator against real GPUs](#the-simulator-against-real-gpus)
  * [Checking the simulator against a GPU](#checking-the-simulator-against-a-gpu)
  * [Random kernels](#random-kernels)
  * [The tensor-core model](#the-tensor-core-model)
  * [Where the tools do not do what the PTX says](#where-the-tools-do-not-do-what-the-ptx-says)
* [Checking the JAX and TVM-FFI bindings under the real libraries](#checking-the-jax-and-tvm-ffi-bindings-under-the-real-libraries)
* [Checking the FlashInfer ports against FlashInfer](#checking-the-flashinfer-ports-against-flashinfer)
* [Speed](#speed)
  * [Speed of the Ampere GEMMs on an RTX 2000 Ada](#speed-of-the-ampere-gemms-on-an-rtx-2000-ada)
  * [Speed of the Hopper kernels on an H100](#speed-of-the-hopper-kernels-on-an-h100)
* [The hardware runs](#the-hardware-runs)
  * [Results on a B200](#results-on-a-b200)
  * [Results on an H100](#results-on-an-h100)
* [Testing the tests](#testing-the-tests)

## Running the tests

```bash
cargo test                                    # everything that needs no GPU
cargo test --features cuda --test gpu         # the GPU suite; skipped when there is no GPU
CUTE_RS_CROSSCHECK_GPU=/tmp/crosscheck.log cargo test --release --features cuda   # the simulator against the GPU
```

The tests that compile to PTX are skipped when no `mlir-opt` is found, and those that assemble
with NVIDIA's `ptxas` are skipped unless it is installed. On a GPU machine,
`scripts/gpu-validate.sh` does a whole validation pass in one go (it installs Rust and
`mlir-opt`, runs the architecture's suite, then the full suite, then the timings, and packs the
results), and `scripts/pod-run.sh` drives it on a rented machine over SSH.

### What each suite covers

* `src/layout/tests.rs` covers the layout algebra: CuTe's documented examples
  and the test vectors of CUTLASS 4.8.1's CuTe dialect documentation and
  `cutlass_compiler` tests, written as layout strings, which parse
  (`"(2,(3,4)):(1,(2,6))".parse::<Layout>()`, and `"(?,?):(?,1)"` with
  runtime leaves). Brute-force property tests cover coalesce, composition,
  complement, inverses, TV layouts, nullspace, `tile_to_shape` with an order,
  `increment_coord`, `find` and weak congruence, and evaluate the algebra on
  layouts with runtime extents and strides at random values, against the
  same operations on the static layouts of those values, including
  compositions whose right-hand runtime values stand for small values that
  are multiples of nothing in particular.
* `tests/launch_pdl.rs` covers griddepcontrol (validator, MLIR, sm_90 PTX and `ptxas`), the
  `SimStream` PDL model (a dependent reading the producer's output or overwriting its input
  before the wait is caught, a correct pair passes) and `programmatic_dependent_launch`;
  `tests/dlpack.rs` builds DLPack managed tensors with counting deleters and covers
  layouts, marking, dtype codes, errors, FP4 packing, the simulator on host tensors, cache
  keys and `call_bypass_dlpack`; `tests/jit_cache.rs` covers the in-memory and on-disk
  compile caches (a re-run of the test binary hits the disk) and `KernelCache`. With the
  `cuda` feature, `tests/gpu_pdl_events.rs` (PDL, events, launch events, cooperative
  launch), `tests/gpu_external.rs` (DLPack device tensors, raw pointers, views, null
  pointers) and `tests/gpu_jit_cache.rs` (the module cache and unload callbacks) run on
  the GPU.
* `tests/tvm_ffi.rs` calls exported TVM-FFI functions through their C ABI with a stub
  runtime: the ABI's layout, `kTVMFFIDLTensorPtr` and tensor-object arguments, scalars, and
  every check failing with its exception kind and message. `tests/autotune.rs` covers
  `workspace_count_for_l2`, `tune_by`'s skipping and selection, and the `Autotuner`'s cache.
  With the `cuda` feature, `tests/gpu_tvm_ffi.rs` runs the exported functions on device
  memory (on the environment's stream, proved by capturing the call into a graph, and from
  an export), and with `CUTE_RS_TVM_FFI_LIB` set to the built `libtvm_ffi_add.so` a C
  program compiled with `cc` calls the library with its own stubs, and
  `CUTE_RS_TVM_FFI_PYTHON` (a Python with `tvm_ffi` and `torch`) runs
  `examples/tvm_ffi/*.py` on torch tensors; `tests/gpu_benchmark.rs` ports the
  `benchmark_autotune` notebook's walkthrough: stable times eager and from graphs,
  workspace rotation with the device's count, graphs' lower overhead on a small kernel,
  `tune` skipping the unbuildable and unimplementable tiles, and the `Autotuner` tuning
  again only when `M` or `N` changes.
* `tests/examples.rs` simulates every example and checks it against a CPU
  reference. The GEMMs are bit-exact. The runtime-shape ports build each
  kernel once and run it at several sizes, partial tiles and (for
  `ampere_sgemm`) K below the K tile included.
* `tests/ops.rs` checks every scalar operation and control-flow construct
  against Rust semantics, and `tests/vars.rs` checks the IR that `Var`s
  turn into (loop-carried values and `if` results) and more `Var`
  patterns, simulated against Rust.
* `tests/math.rs` sweeps every `cute_rs::math` function on every type
  (signed zeros, infinities, NaN, subnormals, extremes, known hard cases,
  uniform and random samples; `CUTE_MATH_SWEEP=n` inputs per function, 2^14
  by default) against an independent double-double reference
  (`tests/math_ref`) and asserts the documented bounds in precise and fast
  mode, and checks the rounding modes, `ftz` (also on `abs`, `min`, `max`
  and `clamp`), `min`/`max`/`clamp`, the classifications, `ipowi`, `absi`,
  the exact functions, and `abs`, `neg` and `copysign` as bit operations on
  raw patterns (NaN payloads, signaling NaNs).
* `tests/schedules.rs` holds the seeded schedules and independent thread
  scheduling to planted bugs and divergent warps: a seed replays its run,
  an `atomic_cas` race whose winner writes its id is reported by
  `simulate_schedules` with the element and the two schedules, a producer
  without back-pressure is reported as phase aliasing, a consumer that
  polls `mbarrier_test_wait` once and reads anyway is caught only by
  random completion, lane 0 waits on an mbarrier that lanes 1 to 31 of
  its warp arrive at in the else-branch, divergent unaligned
  `barrier.arrive`s complete a warp's arrival, a shuffle meets across the
  two branches of an `if` (each lane sending its own branch's operand), a
  vote that lanes which left a loop never reach is reported, and a
  divergent `mma.sync` and an intra-warp deadlock are reported with each
  group's lanes; a failing seed replays with the same step count.
* `tests/diagnostics/` builds deliberately broken kernels and checks that
  each bug is caught (races, missing waits, OOB, misalignment, divergent
  barriers, barriers that cannot complete, mbarrier parity waits that pass
  early, bulk copies missing from `expect_tx`, escaping values, a `Var` or
  loop state whose type or register-tensor layout changes, a `Var`'s
  alignment or constant relied on inside a loop that carries it, a register
  fragment a runtime loop reads and then writes, a loop marked
  `at_least_once` that runs zero times, a vectorize hint below sm_100,
  `cute.math` options CuTe DSL rejects or PTX lacks, integer instructions on
  types they do not take, warp collectives (votes too) run outside their
  member masks or without all of their lanes, a shuffle reading a lane past
  a short last warp, `redux.sync` kinds on types they do not
  take, Float32 `redux.sync` for targets other than sm_100a, `fmax` with
  `abs` for sm_80, a `warp_reduction` group of 12 lanes, half-precision
  options CuTe DSL rejects (`sat` with `relu`, `ftz` on BFloat16, `oob`
  with `ftz`, a predicate on fma), bf16x2 `add` for sm_89, the s2f6x2
  conversion for sm_100, unsupported `cvt_i8_bf16_intrinsic` and
  `sext_unpacked_i4_i8_intrinsic` lengths, `pack` widths that do not add
  up, carry chains that
  start nowhere, are broken by control flow, a call, inline PTX or a 64-bit
  division by a runtime value, or switch between adding and subtracting,
  inline PTX names without operands and operands without names, positional
  operands in a named template, a predicated template of two instructions
  or with a guard of its own, constraint strings that do not match their
  operands or use codes NVPTX does not take, immediates that are not
  integer constants, 32-bit addresses outside shared memory, hand-written
  MLIR naming operands it lacks, inline statements without a simulation,
  static-only layout operations on runtime extents and strides, a runtime
  tiler stride that is 0 at launch, a `Tensor::size`, a register fragment,
  a copy's per-thread chunk or rest mode, a gemm operand or an element-wise
  loop with a runtime extent, an identity tensor made with one or divided
  into one, a store past a runtime extent, accesses past the dynamic shared-memory
  region's launch size, shared memory larger than any GPU gives a block,
  `cp.async` tracked by an mbarrier whose count has no room for the tracked
  arrivals, or read by a warp that has not waited for its phase (or for its
  own `cp.async` group), a producer's ordinary stores read as if the
  tracked arrival had released them, each combination of memory ordering
  and cache hints that PTX's `ld`, `st` and `prefetch` refuse, a cluster
  scope below sm_90, non-coherent loads of memory the kernel writes, an
  access wider than its buffer's declared alignment, strong accesses of
  different sizes to the same bytes, …). It also holds the race checker to
  the PTX memory model on flag hand-offs: release and acquire, the fence
  patterns, `st.release; st.relaxed`, release sequences through atomics and
  copy atoms' memory orders are accepted, and each broken form (a relaxed
  load or store where the pattern needs more, a missing fence, data written
  after the release, another warp's store in between, a plain flag, an
  acquire of part of a release) is reported.
* `tests/atoms.rs` checks copy-atom and tiled-copy introspection and the
  layouts of CuTe's tiled-copy constructors and `retile`, and
  `make_cotiled_copy` against layouts worked by hand from CuTe's C++
  algorithm.
* `tests/dynamic_tensors.rs` applies every tiling and partitioning function
  (`local_tile`, `local_tile_proj`, `local_partition`, the divides, the
  partitions of tiled copies and MMAs, slicing, composition) to tensors of
  runtime extents, evaluates the results at many extents, and holds them
  to the same functions on static tensors where the tilers divide the
  extents, and to the static-upper-bound layouts (static bounds, the same
  runtime strides) on the tensors' own domains at any extents, partial
  tiles included. It also checks that the size queries on tensors fold
  where they can and evaluate to the static answers (an identity tensor's
  cosize is the size of its coshape, as in CuTe), and that `runtime_gemm`
  with runtime extents is correct on random small integers and gives the
  static-bound kernel's bits, there and on random values whose sums round,
  at several problem sizes from one built kernel.
* `tests/int_facts.rs` checks how divisibility facts flow through value and
  index arithmetic (`assume`, `get_divisibility`, floor division, the
  `?{div=N}` and `?{i64}` printing), that an assumption is what lets a
  vector copy through and costs no PTX instruction, that `i64` leaves make
  64-bit offsets in the MLIR, the PTX and the simulator while the thread
  arithmetic stays 32-bit, and `FastDivmod` prepared on the host; the
  feature kernels `assume_vector_copy`, `int64_strides` and `fast_divmod`
  run in the simulator and on the GPU, and `src/fast_divmod.rs` tests the
  formula on every divisor up to 2^16 and on random ones up to 2^31 - 1.
* `tests/mlir.rs` verifies every example with `mlir-opt` and checks its
  sm_80 PTX for the expected instructions, as well as every `mma.sync` kind,
  the named barriers, the SM80 and SM90 mbarrier operations, the effect of
  the loop hints (`unroll=4` gives four copies of the body plus a
  remainder, `unroll=1` `.pragma "nounroll"`, `unroll_full` a loop without a
  branch, `at_least_once` a loop without the zero-trip check in front), and
  every `cute_rs::math` function on every type in both modes: precise PTX
  contains no approximation and no libdevice call, fast PTX the
  approximations the documentation names, and float `abs`, `neg` and
  `copysign` are `and.bN` and `xor.bN`, never `abs.f32` or `neg.f32`, and
  that each integer and bit instruction appears in the PTX as pure inline
  assembly (`lop3` with its table as the immediate), that the warp
  collectives are their PTX instructions: one `shfl.sync` per 32-bit word
  with the segment masks and clamps as immediates, every `redux.sync`
  kind, `match.{any,all}.sync` on `.b32` and `.b64`, `bar.warp.sync` with
  constant and runtime masks, `max` and `min` in all eight modifier
  combinations (PTX 7.2 on sm_86, refused on sm_80), and Float32
  `redux.sync` for sm_100a (PTX 8.6), refused for every other target; that
  carry chains keep their order in the PTX at O0 to O3, with nothing
  between a carry-out and its carry-in that touches the flag (also
  around 64-bit divisions by constants, warp collectives, the
  special-register reads and `cp.async.mbarrier.arrive`), that named
  inline PTX, raw inline assembly and hand-written MLIR are emitted as
  translated (operand numbers, constraints, integer constants as
  immediates, 32-bit shared addresses, guards, side effects, stores that a
  memory clobber keeps between a store and the reload it forces, pointer
  operands of MLIR operations), that an error of LLVM's that `mlir-opt`
  prints (an unknown constraint) fails the compile on every installed
  `mlir-opt`, even where it exits with success, that each memory ordering,
  scope and cache hint of `load`, `store` and the G2R and R2G copy atoms
  reaches the PTX as the qualifiers it names (plain ordered accesses as
  LLVM atomics, PTX 7.4 for the hints and 8.2 for MMIO, strong vectors of
  narrow elements with their element type), and that each `prefetch` form
  is one instruction. The packed half-precision operations are their instructions with every
  modifier, the predicated ones `@p`-guarded with the result tied to the
  first operand, `fma` on BFloat16 values is `fma.rn.bf16`, the bf16x2,
  `ex2.approx.ftz.bf16x2` and `.oob` forms are refused below sm_90 (`.oob`
  raising sm_90's PTX version to 8.1), `cvt.rn.satfinite.bf16x2.f32` takes
  element 1 first and raises the version to 8.1 on sm_80 and sm_89, the
  int8 conversions are `dp4a.s32.s32` against one-hot masks and
  `cvt.rn.f32.s32`, and the s2f6x2 conversions are refused for all but
  sm_100a and sm_120a and verified as MLIR (and as PTX 9.1 when `mlir-opt`
  is LLVM 23). Over tensors of runtime extents, the tiled copies of
  `feature_kernels::dynamic_tiles` keep their 128-bit accesses, behind
  compares with the runtime extents, and `runtime_gemm` with runtime extents
  issues the static-bound kernel's `mma.sync`, `ldmatrix` and `cp.async`
  instructions in no more PTX. It also compiles
  kernels for each of sm_80, sm_86, sm_89, sm_90, sm_100 and sm_120. For
  the compile options it checks that the split pipeline gives every example
  and feature kernel, and a kernel for each of `cute_rs::math`'s instruction
  forms and a vectorized loop, the PTX of the single pipeline, and so does
  MLIR 21's fallback pass list on every installed `mlir-opt` (at O0 to O2
  too, for the examples); that 128-bit accesses, `mma.sync`, `ldmatrix`,
  `cp.async` and inline PTX survive at O0 to O2; that line information maps
  a known statement and a helper's operation to their Rust lines, locates
  every operation and changes no instruction; and that stage hooks change
  what they edit and nothing else. These tests are skipped when no
  `mlir-opt` is found; when `ptxas` is installed (or named by
  `$CUTE_PTXAS`), the sm_100a and sm_120 PTX of the vectorize hint is
  assembled with it. The tests that run every installed `mlir-opt` skip
  those older than LLVM 21 (such as Ubuntu's LLVM 19), whose pipelines lack
  options cute-rs uses; the version comes from `mlir-opt --version`.
* `tests/artifacts.rs` runs a fake `ptxas` script (the exact command line,
  the temporary directory removed, the old-toolkit and rejection errors), the
  flag-to-JIT mapping, and kept artifacts in a temporary directory (the Mac
  reports cubin and SASS as unavailable), the file names of variants of one
  kernel and debug mode; with a real `ptxas` it checks the cubin, that
  `--maxrregcount=32` lowers the register count `-v` reports, and that
  `nvdisasm` shows the Rust lines. `tests/logging.rs` writes each log level to
  a file and checks that nothing is formatted when logging is off.
  `tests/cubin.rs` (feature `cuda`) runs five kernels through the `ptxas` cubin
  and through the PTX JIT with identical results, `--maxrregcount` on the GPU,
  the driver-linker cubin without `ptxas`, the JIT info and error logs,
  deliberately invalid inline PTX, and the two `ptxas` 12.8 miscompiles.
* `tests/ptxas.rs` compiles registered kernels for targets no available GPU
  runs (the SM90 feature kernels, with the cluster registers and
  `aggr_smem_size`, for sm_90, sm_90a, sm_100a and sm_120a; the integer and
  bit instructions, the carry chains, the hand-written PTX and MLIR,
  `dynamic_smem_size`, `get_dyn_smem_size` and `total_smem_size`,
  `cp.async.mbarrier.arrive`, the ordered and cache-hinted loads and stores,
  prefetches and G2R, R2G and cotiled copies, and every warp-collective
  feature kernel (shuffles, reductions, `redux.sync`, `match.sync`,
  `bar.warp.sync`, short warps) for every target; `fmax` and `fmin` for
  every target from sm_86 on; the FP8 conversions for every target from
  sm_89 on; Float32 `redux.sync` and the UE8M0 conversions for sm_100a; and the
  packed half-precision, exp2 and conversion kernels for every target,
  their SM90 forms from sm_90 on; and the kernels over tensors of runtime
  extents, `dynamic_tiles` and `runtime_gemm` with runtime extents, for every
  target; the SM90 builds of the warp-specialised examples and the
  `cp_async_mbarrier_arrive` cluster kernel from sm_90 on) and
  assembles their PTX with NVIDIA's `ptxas`, failing on any error. It is
  skipped unless `ptxas` is on `PATH`.
* `tests/gpu.rs` runs every example on a real GPU and on the simulator and
  compares every output (the warp-specialised examples in their SM89
  builds; their SM90 builds and the cluster kernel are simulated and
  assembled only). Results must match bit for bit, except that
  `mma.sync` kernels on data that has to round only need to agree within the
  f32 summation error bound, because the GPU rounds differently from the
  simulator. It also runs every `cute_rs::math` function on the GPU (2^16
  inputs per function and type, every bit pattern of the 16-bit types for
  the unary functions): precise mode, the rounding modes, the `ftz` forms,
  `absi`, and `abs`, `neg` and `copysign` (on NaN payloads, alone in a
  kernel, on products, with constant signs and with their bits used as
  integers) must give the simulator's bits, and fast mode and the explicit
  approximations must stay within their documented bounds. It also runs
  every kernel at O0 with line information, loads a kernel with each JIT
  option, holds the kernels the simulator cannot run (inline PTX and MLIR
  operations through pointers, memory clobbers, `nvvm.read.ptx.sreg.nsmid`
  written as MLIR) to plain Rust, and, when the CUDA toolkit is installed,
  assembles the SM90 kernels with `ptxas` for sm_90a and sm_100a and
  checks with `nvdisasm -g -c` that the SASS shows the Rust lines. The packed half-precision
  operations run over every Float16 value against 32 partners with every
  option (and every BFloat16 value for BFloat16 fma), the Float32
  conversions over half a million bit patterns, and must give the
  simulator's bits; `ex2.approx.f16x2` runs on every input and must give
  one of the two Float16 values on either side of the exact result (the
  exact result itself when it is a Float16, and the correctly rounded one
  when that is zero or infinite). A
  kernel over tensors of runtime extents (`feature_kernels::dynamic_tiles`)
  and `runtime_gemm` with runtime extents are each compiled once and run
  at several problem sizes, against plain Rust, the simulator and, for the
  GEMM, the static-bound kernel's bits, on random small integers and on
  random values whose sums round. It runs
  a dynamic shared-memory region behind static buffers at launch sizes from
  512 bytes to the device's opt-in limit, through a window of exactly 48 KB
  (and checks that a word more than the limit is refused), and reads the
  shared-memory size registers, and the raw `%dynamic_smem_size` the launch
  passes, for 19 layouts, static, in the dynamic window and with a region,
  among them windows of exactly 128 bytes and 48 KB. The feature kernels
  it runs that spin on an mbarrier give up after a bounded number of polls
  and count it, so a lost arrival fails the test instead of hanging the GPU.
  Run it with `cargo test --features cuda --test gpu`. It is skipped when
  there is no GPU. Kernels run at the defaults plus the environment, so
  `CUTE_RS_COMPILER_OPT=--opt-level=0` runs the whole suite at O0.
* `tests/tensor_ssa.rs` checks what `TensorSsa` emits (a row-major 4x4
  Float32 `load_ssa` is four 16-byte loads, one scalar operation per
  element, nothing for broadcasting, sequential `max.NaN.f32` and add
  chains for reductions, the paired FP8 `cvt` and the Int8 and Int4 to
  BFloat16 fast paths), the build panics of its misuse, and
  `print_tensor`'s text. Its kernels (`feature_kernels::tensor_ssa_cases`:
  loads and stores, arithmetic and comparisons of every type, promotion,
  broadcasting, indexing, reductions, the conversion matrix, the Float64
  double-rounding regression, bitcasts and printing) run in
  `tests/features.rs` and `tests/gpu.rs` with the rest.
* `tests/numeric_types.rs` holds the type table to CuTe DSL's metadata, the
  generated promotion table to an independent implementation of CuTe
  DSL's rules (and mixed-type arithmetic to its types, statically), and
  every narrow float codec to a search over the format's encodings, for
  every encoding and an f32 sweep (ties, subnormals, the largest finite
  values, overflow, signed zeros, infinities, NaNs) in each rounding mode,
  with and without `.satfinite` and `.relu`.
* `tests/features.rs` runs a kernel for every scalar type, operation and
  intrinsic, for `Var`s, `carry_struct!` structs and the loop hints, for
  layouts with runtime extents and strides evaluated at runtime coordinates,
  and for tensors of launch-time extents tiled with `local_tile`, walked by
  a `for_range` over the runtime number of tiles and copied by a tiled copy
  under a bounds predicate (`tests/feature_kernels`, also at many extents
  from one built kernel), and holds the simulator to a reference in
  plain Rust (the carry chains against u128 arithmetic: 128-bit sums and
  differences of four u32 words, 256-bit ones of four u64 words with
  carries through every word, a 64x64->128 product from `mad_cc` and
  `madc`, chains inside loops and branches, and chains around
  divisions, warp collectives, the special-register reads and
  `cp.async.mbarrier.arrive` that keep the flag). The GPU test then holds the
  GPU to the simulator on the same kernels, except those needing SM90
  (`feature_kernels::sm90`), which are simulated and compiled for sm_90
  only, and Float32 `redux.sync` and the UE8M0 pairs
  (`feature_kernels::sm100a`), simulated and compiled for sm_100a; `fmax`
  and `fmin` (`feature_kernels::sm86`) run on GPUs from sm_86 on, and the
  FP8 conversions (`feature_kernels::sm89`: every Float16 value to E4M3FN
  and E5M2 with and without `.relu`, every byte back to Float16, an f32
  sweep with ties, NaNs, infinities and the saturation boundaries through
  each conversion, and every byte of every 8-bit format to Float32) from
  sm_89 on. The type-system kernels (Boolean and TFloat32 conversions, an
  MMA on TFloat32 fragments, mixed-type promotion, Int128 arithmetic at its
  edge values with 128-bit scalars and buffers, Int4 over all 16 values) are
  in `feature_kernels::all`. The warp collectives are checked against the PTX
  ISA's pseudo-code written again in the tests: shuffles of Int8, Uint16,
  Float16, BFloat16, Int32, Float32, Int64 and Float64 values in every
  kind, over the whole warp, in segments of 8 and 16 lanes, past the warp's
  ends and with member masks in divergent code (NaN payloads must arrive
  unchanged), and with per-lane operands from the data (also over 200
  random seeds); butterfly reductions over every group size; every integer
  `redux.sync` kind; `match.any` and `match.all` on 32- and 64-bit values;
  all of them over random partitions of the warp; `sync_warp` with
  half-warp masks; `fmax` and `fmin` in all eight combinations of `abs`,
  `nan` and `ftz` on every pair of signed zeros, infinities, NaNs (with
  payloads, negative, signaling), subnormals and extremes; and Float32
  `redux.sync` with `abs` and `nan`. The packed and scalar half-precision operations (every option, the tuple
  forms, predicates), the conversions and `pack`/`unpack` are checked
  against references written again from the PTX ISA in plain Rust (exact
  results from an f64 sum and its error), on tables of signed zeros,
  subnormals, extremes, ties, infinities and NaNs, on the input data and on
  random bits over many seeds; `exp2_packed_f16x2` and the int8 and int4
  conversions on every input. The simulator's own unit tests hold the
  half-precision instructions to such a reference on every Float16 and
  BFloat16 value against a set of partners, for each operation and option. The integer and bit kernels spread
  their data over every bit (the generated 64-bit inputs are below 2^48), so
  64-bit `mul_hi`, `bfe`, `bfi`, `clz` and `bfind` see negative values and
  set high bits, and they try `bfe` and `bfi` at the ISA's edges as
  constants, at runtime and one of each, including starts and lengths whose
  low byte is 0 (0x100, 0x200). Hand-offs through flags in every ordered
  form, every cache hint on every element type, strong vectors of 8- and
  16-bit elements, the prefetches, tiled G2R and R2G copies with each
  memory order and hint, and copies built by `make_cotiled_copy` run there
  too, and so on the GPU.

## Comparisons with NVIDIA's CuTe DSL

[`cutedsl-check/`](../cutedsl-check) asks NVIDIA's CuTe DSL 4.8.1 and cute-rs the same
questions. Python scripts in `cutedsl-check/reference/` make seeded calls in CuTe DSL and
record what it returns; the `cutedsl-check` binary makes the same calls in cute-rs and
compares. The recorded answers, and the PTX CuTe DSL emits, are the output of NVIDIA's package
and are not in this repository.

The results use the same categories throughout: the same answer; both refuse; "same map"
(written differently, the same function); CuTe DSL refuses and cute-rs answers; ill-posed
(cute-rs refuses, and a rule in `cutedsl-check/src/ill_posed.rs` that looks only at the call's
inputs says why CuTe DSL's answer is not what the operation defines); cute-rs refuses a
well-posed call; and different answers.

### Checking the layout algebra against CuTe DSL

Over two seeds of 20,500 calls each, 41,000 in all, no call gets a different answer and
cute-rs refuses no well-posed call. The second seed was recorded after the fixes described
below, so nothing was tuned on it.

| | Seed 20261126 | Seed 20261127 | Both |
| --- | ---: | ---: | ---: |
| The same answer, character for character | 18,475 | 18,470 | 36,945 |
| Both refuse | 1,552 | 1,569 | 3,121 |
| CuTe DSL refuses, cute-rs answers | 53 | 35 | 88 |
| Ill-posed: CuTe DSL answers, cute-rs refuses | 420 | 426 | 846 |
| cute-rs refuses a well-posed call | 0 | 0 | 0 |
| Different answers | 0 | 0 | 0 |

`reference/gen_layouts.py` draws seeded random calls of 41 layout operations, 500 of each
(`coalesce`, `composition`, `complement`, the inverses, the four divides, the six products,
`tile_to_shape`, `make_layout_tv`, `recast_layout`, slicing, swizzled layouts and the rest),
on layouts that are bijections, injections with gaps, or arbitrary, and records what CuTe DSL
prints for each. `cutedsl-check layouts` makes the same calls in cute-rs and compares the
text. These calls use static layouts with non-negative integer strides; the next subsection
covers the rest of the algebra.

"Both refuse" includes the calls that end CuTe DSL's process with a floating-point exception
(543 and 559, products and divides of overlapping layouts). There are four ill-posed rules:

* the complement of a layout that is not injective (73 and 96 calls). C++ CuTe refuses it with
  a static assertion; CuTe DSL returns extents of 0, such as `(0,0,0,2):(3,6,8,12)`;
* a composition for which CuTe builds a layout that is not the composition: some index gets an
  offset other than `lhs(rhs(i))` (192 and 181 calls). CuTe's divisibility condition lets
  through a stride that is smaller than a mode and does not divide it. cute-rs accepts such a
  stride only when the result is the composition, which it checks value by value, and refuses
  the rest; C++ CuTe and CuTe DSL return the wrong layout;
* an upcast by a ratio that a stride neither divides nor is divided by (87 and 82), and a
  downcast of a layout with no stride-1 mode (68 and 67). Both are static assertions in C++
  CuTe; CuTe DSL returns rounded values.

The first run found faults in cute-rs, now fixed: it refused 771 calls that CuTe DSL answers
(`complement` and `composition` wanted strides that divide each other, where CuTe only needs
them not to overlap, and every divide and product inherited that), answered 143 differently
(`left_inverse`, and compositions that run past the left-hand side's domain), and printed
2,205 answers differently though they were the same map (the stride of an extent-1 mode, and
products padded with extent-1 modes). `cutedsl_recorded_vectors` in `src/layout/tests.rs`
keeps 31 of the recorded calls in the ordinary test suite.

To record the answers again (Linux, no GPU needed) and compare:

```bash
pip install nvidia-cutlass-dsl==4.8.1
python cutedsl-check/reference/gen_layouts.py --seed 20261126 layouts.tsv
cargo run --release -p cute-rs-cutedsl-check -- layouts layouts.tsv --show 3
```

#### Negative strides, scaled-basis strides and runtime sizes

Three more recordings (seed 20261126) cover what the calls above leave out. None has a
different answer or a well-posed call that cute-rs refuses.

| | Calls | Same | Both refuse | Same map | DSL refuses | DSL crashes | Ill-posed | We refuse | Differ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Negative strides | 11,100 | 7,498 | 2,681 | 0 | 22 | 0 | 899 | 0 | 0 |
| Scaled-basis strides | 10,500 | 9,444 | 910 | 0 | 10 | 0 | 136 | 0 | 0 |
| Runtime sizes, at three sets of values | 1,890 | 1,498 | 186 | 42 | 7 | 2 | 155 | 0 | 0 |

The ill-posed calls with negative strides are mostly operations built on the complement of a
layout with a negative stride, for which CuTe DSL returns negative extents. The first run found
2,551 faults, now fixed: cute-rs wrongly refused 1,378 of the negative-stride calls and
answered 150 differently, and 794 and 229 of the basis calls. The causes were the cosize of a
layout with a negative stride (cute-rs follows CuTe DSL, which counts the stride's magnitude,
where C++ CuTe differs), compositions whose left-hand side has a negative or basis stride, the
complement of a basis layout, and the parser.

A traced CuTe DSL layout prints `?` for a value it does not know, so for runtime sizes
`gen_dynamic.py` compiles each call as a host function and runs it on the CPU with three sets
of values, and `cutedsl-check dynamic` evaluates cute-rs's expressions at the same values.
Composition and the divides follow C++ CuTe's step for step with runtime values
([limitations.md](limitations.md)). The 155 ill-posed runs are those where the separate modes
do not divide, which neither side checks at run time. The 42 in "same map" nest or merge
runtime modes differently and give the same function. The second seed gives 1,499 the same,
31 the same map, 110 ill-posed and none that differ. The same calls with the values written
as static integers agree throughout.

### Checking atoms and partitioning against CuTe DSL

Of 9,604 cases of which thread holds which element, 8,818 are the same and 549 refused by
both. No difference moves an element to another thread.

| | Cases |
| --- | ---: |
| same | 8,818 |
| both refuse | 549 |
| same map | 0 |
| DSL refuses | 63 |
| ill-posed | 169 |
| we refuse | 5 |
| differ | 0 |

What the differences were, and what is left:

* **The sparse A operand of tcgen05 (45, now the same):** CuTe DSL counts A in logical
  elements of a sparse type, `(128,32)` for K = 32, where cute-rs partitioned compressed A as
  a plain tensor of the stored type, `(M, K/2)`. The tcgen05 sparse atoms now partition A in
  logical K as CuTe DSL does; the PTX of the sparse kernels is unchanged. A sparse-typed A
  (`SparseTensor`) goes through `ThrMma::partition_a_sparse` and
  `TiledMma::make_fragment_a_sparse`, which make the fragment the compressed route makes.
* **Settled on a B200 (3):** the accumulator of an M = 64, one-CTA tcgen05 MMA with A in tensor
  memory, over more than one MMA tile. cute-rs put the second tile in lanes 16 to 31 (C++
  CuTe's interleaved `tmem_frg_1sm`), CuTe DSL in the columns after the first. The device
  wants A and the accumulator at the same lane and faults otherwise, and every A tile starts
  at lane 0, so CuTe DSL's placement is the one that runs. cute-rs now takes it when A is in
  tensor memory, and the three cases are the same.
* **`tcgen05.MmaMXF8F6F4Op` with an 8-bit MN-major B and N = 216 (5, we refuse):** CuTe DSL
  and C++ CuTe take N in steps of 8 there. A B200 does not: with an 8-bit MN-major B it
  rejects an N that is not a multiple of 16
  ([the shapes a tcgen05 MMA accepts](#the-shapes-a-tcgen05-mma-accepts)), so cute-rs
  refuses these.
* **ill-posed (169):** six rules in `cutedsl-check/src/ill_posed.rs`, most of them a tiled copy
  that holds too few values for its atom, which C++ CuTe refuses with an assertion.

The cases (`cutedsl-check/reference/gen_atoms.py`, `cutedsl-check atoms`) are the thread-value
layouts of the MMA atoms of sm_80, sm_89, sm_90a, sm_100a and sm_120a and of the copy atoms,
tiled MMAs and tiled copies with their tilers, fragments and per-thread partitions, and
`local_tile`, `local_partition` and the divides on tensors.

Two faults of form were found in cute-rs and fixed: a tiled MMA's thread mode was nested
(`((4,8,4),2)` for `(4,8,4,2)`), and `partition_fragment_a` of a tcgen05 MMA with A in tensor
memory gave a register fragment instead of the tensor-memory one. The change to CuTe DSL's
forms was checked on 11,481 kernel IRs of the test suites: 485 changed (register order only),
all 21,377 simulated launches are bit-identical, and the PTX of the changed kernels is
identical or differs only in the order of register moves.

Descriptor fragments in shared memory, the TMA atoms and `make_tmem_copy` need real tensors or
descriptors, so they are recorded separately (below).

#### TMA atoms, descriptor fragments and tensor-memory copies

For 137 TMA atoms the recording has 1,112 lines: 984 the same, 128 ill-posed and none
different. For WGMMA partitions and descriptor fragments, tcgen05's shared-memory layouts,
descriptor fragments and accumulators, and `make_tmem_copy` it has 743 lines: 707 the same, 36
refused by both, none written differently.

`gen_tma.py` takes real tensors from PyTorch on the GPU machine (tracing for sm_90a and
sm_100a, compiling without launching). The TMA atoms cover five element types, row- and
column-major, ragged, padded and 3-d tensors, every SM90 shared-memory layout atom, loads,
stores, and multicast to 2 and 4 CTAs. For each it records the atom's type, its layouts, the
partitions of the first and last CTA, and the tensor map CuTe DSL encodes (rank, dimensions,
strides, box and swizzle, read out of the compiled host code). The ill-posed lines are 16
atoms over 8-bit tensors whose row stride is not a multiple of 16 bytes, for which CuTe DSL
encodes another stride (128 bytes for 136) without a word.

One fault was found and fixed: tcgen05's `tile_to_mma_shape` left the stage count as two
modes, `(1,S)`, where CuTe has one, so all 27 tcgen05 shared-memory layouts and their
descriptors differed in form.

On 2026-12-01 the comparison was extended to every field of the tensor map (data type,
interleave, swizzle, fill, L2 promotion, element strides and, for im2col, the corners, channels
and pixels) and to im2col, gather4 and scatter4, and reduction stores: 276 cases, 2,745
recorded lines. No fault was found in cute-rs. 2,110 lines are the same, 200 ill-posed (the
stride rule above, and reductions that PTX does not define for the element type, such as
`.inc` on Float16, which CuTe DSL emits and cute-rs refuses), 22 refused by one side or
crashing CuTe DSL, and 413 differ, each read:

* 192 PTX lines in spelling only (`.shared::cta` against `::cluster`; CuTe DSL always writes
  `.L2::cache_hint`).
* 78 im2col tensors and partitions, the same map in another form: CuTe DSL folds the map from
  coordinates to operands into the tensor, cute-rs applies it when the copy is issued.
* 34 lines of Int32 and Int64 reduction stores: CuTe DSL's tensor map has the unsigned type,
  cute-rs's the signed one, which a signed minimum or maximum needs.
* 109 gather lines: CuTe DSL's kernel issues one `gather4` for each row and passes that one
  index four times; cute-rs passes four indices to an instruction, as the PTX ISA describes it.

The card was an sm_120 one, on which the driver encodes tensor maps, so the decoding could be
checked against it for the first time: `cuTensorMapEncodeTiled` and `cuTensorMapEncodeIm2col`
give CuTe DSL's 128 bytes for all 273 maps but for three fields CuTe DSL fills differently in
every map (a bit of word 1 set, the box's bytes and the swizzle span left at zero). cute-rs's
descriptors, encoded by the driver, give CuTe DSL's bytes for 239 of 256 maps; the other 17 are
the integer type above. Details are in `cutedsl-check/README.md`.

#### The shapes a tcgen05 MMA accepts

A sweep of 14,592 `tcgen05` MMA atoms records which instruction shapes CuTe DSL builds: 4,344
the same, 8,608 refused by both, 96 that only CuTe DSL refuses, 168 ill-posed and 1,376 that
only cute-rs refuses. Of the 1,376, 1,216 are forms cute-rs does not model (a CTA pair, FP6 or
FP4 operands or a sparse A in tensor memory; sparse MMAs of other than 128 rows per CTA) and 160
are `MmaMXF8F6F4Op` with an 8-bit MN-major B and an N that a B200 rejects (below).

The sweep covers every operation, CTA group, A source and pair of major modes, two or three
element types, M of 64, 128 and 256, and N from 8 to 256 in steps of 8. On N's step CuTe DSL
and C++ CuTe's static assertions disagree with each other for several forms, so the question
was put to a B200 on 2026-12-01 with hand-written instructions
(`tests/gpu_tcgen05_n_steps.rs`, 76 shapes). A shape either writes columns 0 to N - 1 of the
accumulator's lanes and nothing else, or the launch fails with an illegal-instruction error:

* One CTA, N up to 256. Int8 with a K-major B takes N of 8, 16, 24 or 32 and, above 32,
  multiples of 16. An 8-bit MN-major B (Int8, F8F6F4, MXF8F6F4) takes multiples of 16.
  Everything else takes steps of 8: F8F6F4 and MXF8F6F4 with a K-major B, and Float16 with A
  in shared or tensor memory and either major of B.
* A CTA pair with M = 256: steps of 16, and of 32 with an 8-bit MN-major B. A pair with
  M = 128 was not probed.

Of the shapes in dispute the device sides with CuTe DSL on five and with C++ CuTe on one. And
`MXF8F6F4` with an 8-bit MN-major B and N = 24 is rejected by the device though both accept
it. cute-rs's atoms and `prims`, which disagreed with each other on Int8, now take what the
device takes, and the simulator refuses a shape the device rejects.

### Comparing the examples' instructions with CuTe DSL's

56 kernels of 40 examples were compared, on sm_80, sm_89, sm_90, sm_90a and sm_100a. No
difference was found to be a fault.

| | Kernels |
| --- | ---: |
| Agree | 19 |
| Differ in spelling only (`barrier.sync` for `bar.sync`, a default modifier written out) | 7 |
| Differ in the order of blocks only | 6 |
| Differ otherwise | 24 |

`cutedsl-check/reference/gen_ptx.py` has CuTe DSL compile NVIDIA's examples for each target
architecture and keeps the PTX; `cutedsl-check ptx` writes cute-rs's PTX for the ports;
`cutedsl-check/reference/cmp_ptx.py` compares the special instructions of each pair of
kernels (the MMAs, `cp.async` and bulk copies, `mbarrier` operations, fences, `ldmatrix` and
`stmatrix`, barriers, cluster and `griddepcontrol` instructions, `setmaxnreg`): which occur,
with which modifiers, and in what order within each loop body, after undoing loop unrolling.

The 24 were read one by one, not classified mechanically. They are differences the ports make
on purpose and say so (no predication and no shared-memory epilogue in `tensorop_gemm`, a wait
for the TMA store before the CTA exits, a 2-d TMA where the DSL's has a batch mode, a
whole-CTA barrier for a named one) or other ways of writing the same thing (a plain two-CTA
TMA load for a multicast one with a one-CTA mask). In every GEMM the MMAs per main-loop
iteration are equal, and every fence, wait and barrier CuTe DSL emits has a counterpart. Where
cute-rs behaves differently it does more: it releases a remote `mbarrier` arrive with cluster
scope (in the Blackwell ports; the Hopper ports arrive at CTA scope, as the originals do),
waits for TMA stores before exit, and emits the `tcgen05` thread-sync fences and
`tcgen05.wait::ld`, which CuTe DSL's PTX for these examples does not contain. Two kernels lack
the `.minnctapersm 1` hint. [`cutedsl-check/README.md`](../cutedsl-check/README.md) has the
kernel-by-kernel table.

The `cute_ext` examples are among them: their compile entry points ignore the environment
variables that keep the PTX and take options instead. There CuTe DSL does three things the
ports do not: it prefetches its tensor maps (`prefetch.tensormap`), its pipelines wait and
arrive `.relaxed`, and it initialises barriers from several lanes.

The multimem all-reduce was compared later, on a machine with two GPUs: its special
instructions agree in kind and count (32 `multimem.ld_reduce`, 32 `multimem.st`, one
`multimem.red`, one `bar.sync` and one compare-and-swap, whose `.relaxed` cute-rs writes out
and CuTe DSL leaves to the default).

Not compared: the examples that port no DSL kernel.

#### The pipeline classes

All six pipeline classes, compiled alone, have the same special instructions as CuTe DSL's.
The examples use the classes in some ways only, so `gen_pipes.py` compiles six small kernels,
one per class (`PipelineAsync`, `PipelineCpAsync`, `PipelineTmaAsync`, `PipelineTmaUmma`,
`PipelineUmmaAsync`, `PipelineAsyncUmma`), each with four stages and a producer that acquires,
commits and runs its tail and a consumer that waits and releases; `cutedsl-check pipes` writes
the same kernels from cute-rs. Two differ in where the producer's loop and tail are placed,
and the only instructions found on one side only are `elect.sync` and the `tcgen05` fences.

Two pipelines that move data (`PipelineCpAsync` with `cp.async` copies, `PipelineTmaAsync`
with TMA loads) have the same special instructions but for spelling. CuTe DSL builds
`PipelineCpAsync` for sm_90 or later only, so its outputs were compared on an H100: 1, 4 and
9 tiles, identical bit for bit, and the simulator agrees.

### Tile schedulers

`StaticPersistentTileScheduler` agrees on all 1,320 recorded lines, after one fix: the
unswizzled cluster layout gave an extent-1 mode a stride other than 0. The lines are 1,008
host configurations (grid shape and cluster layout), 72 runs on an sm_89 GPU that record the
tile coordinates each CTA is given (`gen_sched.py`, `cutedsl-check sched`), and 240 lines from
an H100 in clusters of 2x1, 1x2, 2x2, 4x1 and 1x4, padding tiles included (312 lines from
GPUs in all).

The grouped-GEMM scheduler agrees on all 216 recorded lines (1 to 40 groups, three cluster
shapes).

The CLC scheduler agrees on 468 of 960 host lines and 348 of 576 lines of tiles. Every
difference is a swizzle that does not divide the clusters, where cute-rs departs from CuTe DSL
on purpose (`ClcDynamicPersistentTileSchedulerParams::get_grid_shape`). CuTe DSL launches too
few clusters there, and in 220 of the 228 schedules that differ some tiles are never handed
out; cute-rs's list of tiles begins with CuTe DSL's in every one. The CLC loop itself needs
sm_100, so it is compared by its PTX only.

### Comparing the examples' outputs with CuTe DSL's

On an RTX 2000 Ada, 87 of 94 runs are identical to CuTe DSL's bit for bit and 7 differ in
rounding for a known reason. On an H100, 194 of 221 runs are identical and 27 differ in
rounding for a known reason; every Hopper GEMM case is identical but five that take `erf`.
On a B200, all 51 runs of four Blackwell examples are identical. The comparison found two
faults in the ports, both fixed.

`cutedsl-check/reference/gen_outputs.py` runs NVIDIA's examples under CuTe DSL 4.8.1 on a GPU
with seeded inputs and keeps the inputs and the outputs; `cutedsl-check outputs` (built with
`--features cuda`) runs the ports on the same inputs on the same GPU and compares the outputs
bit for bit.

#### On an RTX 2000 Ada

The 15 ports whose original that GPU (sm_89) can run, 92 cases and 94 runs (`runtime_gemm`
also runs `tensorop_gemm`'s Float16 cases):

| | Runs |
| --- | ---: |
| Identical bit for bit | 87 |
| Differ in rounding, for a known reason | 7 |
| Differ otherwise | 0 |

The seven: `block_reduce` and `red` on random floating-point data (four cases), where the
warps' atomic `red`s land in an order neither side fixes (a later run had one of them
identical); `call_bypass_dlpack` (two cases, one ulp in under 0.2% of the elements), whose
port has a stand-in GEMM, as its header says; and `cta_norm`'s Float32 RMSNorm at N = 1024
(one ulp in 675 of 8192 elements), where the two compilers fuse a sum's first two terms into
an FMA in the other order. In each, the two sides' errors against a float64 reference are
equal or within the bound for a sum in any order.

The fault: `cta_norm` took a correctly rounded `rsqrt` where the example's `cute.rsqrt`
compiles to `rsqrt.approx.f32`, and up to 24% of its Float32 outputs differed from CuTe DSL's
in the last bits. The port now takes the approximation.

The smallest case of each group is also simulated: 36 of 46 equal the GPU. The other ten are
the places where the GPU's arithmetic is not IEEE arithmetic in a fixed order: tensor-core
MMAs (the simulator is nearer the float64 reference, for FP8 inputs by four orders of
magnitude), FMA contraction, which the simulator does not do, and `rsqrt.approx`, which it
rounds correctly.

Not compared on the Ada card: `warp_named_barrier`, `pipeline_software_fill` and
`cp_async_mbarrier_arrive_cta` (CuTe DSL does not compile the originals for sm_89),
`redux_sync`'s kernels 2 to 4 (sm_100), kernels that only print, and every Blackwell example,
which needs an sm_100 GPU. (`ts_copy_persistent_skip_tile`, whose port copied Float32 where the
tutorial copies Float16, was corrected afterwards and is identical on the Ada.)

#### On an H100

The H100 run adds what needs sm_90: `hopper_gemm` (26 cases over the dtypes, major modes,
tiles and cluster shapes), `hopper_persistent_gemm` (12), `hopper_fmha` (14), the TMA and
pipeline tutorials, `programmatic_dependent_launch`, `rmsnorm_cluster` in real clusters, and
the three examples above that CuTe DSL does not compile for sm_89. That is 26 examples and 183
runs (the 94 above and 89 more).

The 20 that differ in rounding are the five kinds above, one more atomic sum, and the
log-sum-exp of the 14 FMHA cases, where cute-rs's precise `log` and CUDA's `logf` round a few
arguments differently (1 to 4% of the rows, by one or two ulp; the two sides' errors against
float64 are equal or within a fifth of each other, and the attention output itself is
identical in all 14).

The fault: `hopper_fmha` took the approximate logarithm for the log-sum-exp where the original
takes the precise one, and a fifth to a half of the rows differed. The port now takes the
precise one.

A rerun of the same recordings on the present code (2026-11-30, on another H100) gave 161
identical and 22 in rounding: two atomic sums of `block_reduce` moved from identical to within
the bound for a sum in any order, and nothing else moved, down to the number of differing
elements in each case.

The three ports written after the first run were then compared, on 35 cases:

| Port | Cases | Identical |
| --- | ---: | ---: |
| `hopper_fp8_2xacc_gemm` | 10 | 10 |
| `hopper_grouped_gemm` | 16 | 16 |
| `hopper_fp8_gelu_persistent_gemm`, polynomial GELU | 4 | 4 |
| `hopper_fp8_gelu_persistent_gemm`, erf GELU | 5 | 0 |

The five differ in the rounding of `erf`: CuTe DSL compiles `cute.erf` to CUDA's `erff`, and
cute-rs's `math::erf` is another algorithm. Between 0.5 and 2% of the elements differ, by one
ulp where the result is not tiny; in the case measured against float64, cute-rs is the nearer
in 987 of 1,428. With the `cp.async` pipeline's three cases (identical), that is 221 runs on an
H100: 194 identical, 27 in rounding.

The same ports pass device tests of their own in `tests/gpu_hopper.rs` (tiles, cluster shapes,
element types, both descriptor-update modes of the grouped GEMM, a group with K = 0, 40
groups, and 100 launches in a row with every result checked).

The simulator was run on the same cases. Under the Hopper tensor-core model it gives the
H100's bits in 42 of the 46 runs of the Ada's cases, in 33 of the 44 groups of sm_90 cases
and in 16 of the 18 groups of the new ports' cases; under the default model, in 36, 16 and 1.
What still differs is FMA contraction and the approximate `rsqrt`, `exp2`, `lg2` and `rcp`
(the norms and the FMHA), which the simulator does not imitate. The same contraction is why
the two polynomial-GELU cases differ in a third to a half of their outputs: every x at or
below -3.5 takes the polynomial's value at -3.5, which is -6.0e-8 as written (clipped to 0)
and +3.0e-8 with the device compiler's fused multiply-adds, so the device returns a small
multiple of x where the simulator returns -0. The saved inputs and outputs confirm it
(`cutedsl-check/README.md`).

The simulator can also fuse as the toolchain does (`SimOptions::fp_contract`, or
`CUTE_RS_SIM_FP_CONTRACT=on`; off by default, and nothing changes with it off). It is LLVM's
NVPTX backend that fuses, when it lowers the kernel to PTX: the PTX already holds `fma.rn`
wherever a multiplication feeds an addition in the same block, and the mode follows LLVM's
rule for which product of two is taken. With it on, the two polynomial-GELU cases are the
H100's bit for bit, and the three counts above are 43 of 46, 32 of 44 and 15 of 18, against 42,
32 and 13 with it off on the same day's code. What still differs then is the approximate
functions, one atomic sum, and three erf-GELU groups: their recordings were made with the
earlier `math::erf`, so they compare a device running one algorithm with a simulator running
another until they are recorded again on an H100. The mode's limits: a block is a region of
the kernel's IR, which LLVM's unrolling and hoisting can change; whatever `ptxas` fuses across
blocks afterwards is not imitated; and the rule was read from LLVM 21, while the H100 builds
used LLVM 22.

#### On a B200

On 2026-11-30 four Blackwell examples were compared the same way on a B200, in Float16 with
random inputs. All 51 runs are identical to CuTe DSL's bit for bit:

| Port | Cases | Identical |
| --- | ---: | ---: |
| `blackwell_fp16_gemm` (the tutorial's `fp16_gemm_0` to `_4`, with `3_1`) | 18 | 18 |
| `blackwell_dense_gemm` (one CTA, a CTA pair, 2 x 2 with multicast; Float16 and Float32 C, both majors of C, ragged sizes) | 21 | 21 |
| `cute_ext_dense_gemm_persistent` (1SM, 2SM, 2 x 2, preferred and fallback clusters) | 9 | 9 |
| `blackwell_nvfp4_gemm` (UE4M3 scale factors) | 3 | 3 |

On 2026-12-01, on another B200 and with `elect.sync` in the kernels, the 51 runs were recorded
and compared again, all identical, and 95 runs of six more examples for the first time:

| Port | Cases | Identical | Rounding |
| --- | ---: | ---: | ---: |
| `blackwell_nvfp4_gemm` with UE8M0 scale factors | 3 | 3 | 0 |
| `blackwell_mixed_input_gemm` (Int4 A, both majors, one and two CTAs) | 24 | 24 | 0 |
| `custom_epilogue_dense_gemm` | 17 | 17 | 0 |
| `activation_custom_epilogue_dense_gemm` | 26 | 14 | 12 |
| `synthetic_custom_epilogue_dense_gemm` | 14 | 14 | 0 |
| `rmsnorm_cluster` | 11 | 11 | 0 |

The 12 are the `gelu`, `silu`, `sigmoid` and `tanh` epilogues: `cute_rs::math`'s `exp` and `tanh`
are other instruction sequences than CuTe DSL's. `nvfp4_gemm_1`, `fp16_gemm_5` and `_6` and
the rest of `blackwell/kernel` have no port.

The simulator ran the 65 smallest of these runs. Under its Blackwell model 31 are the device's
bit for bit; with fused multiply-adds as well (`CUTE_RS_SIM_FP_CONTRACT=on`) 61 are. The other
four are `rmsnorm_cluster`, in the last bit, where the kernel takes `rsqrt.approx`.

The simulator ran the smallest case of each of the 19 groups. Under its Blackwell tensor-core
model it gives the B200's bits in all 19; under the default model, in the NVFP4 GEMM only (the
Float32 outputs differ in 53 to 84% of their elements and the Float16 ones in about 0.1%).


## The simulator against real GPUs

### Checking the simulator against a GPU

Every kernel the test suite simulates can also be run on a GPU and the buffers compared. On a
B200, 20,161 of 21,132 kernel runs gave exactly the simulator's buffers; on an H100, 19,312 of
20,206 (the core package, under the Hopper tensor-core model). [Results on a B200](#results-on-a-b200) and [Results on an H100](#results-on-an-h100)
say what the rest are and which of them were faults in the simulator.

With the `cuda` feature, set `CUTE_RS_CROSSCHECK_GPU` to a log file:

```bash
CUTE_RS_CROSSCHECK_GPU=/tmp/crosscheck.log cargo test --release --features cuda
```

Each successful `Kernel::simulate` (or `simulate_with`) then compiles the kernel for GPU 0,
runs it there on the arguments as they were before the simulation, and appends one line to
the log: `SAME` when every buffer equals the simulator's bit for bit, `DIFF` with the
argument, the number of differing elements and (for floats) the largest difference, `SKIP`
when the device cannot run the kernel (with the reason), or `FAIL` when the launch failed.
Nothing panics, and the tests' own results are unchanged, so the whole simulator suite
becomes a check of the simulator's model of that GPU.

A kernel that never returns on the device cannot be cancelled, and every later launch waits
behind it. A launch with no answer after `CUTE_RS_CROSSCHECK_TIMEOUT` seconds (60 by
default, 0 for no limit) gets a `HANG` line and the process ends, which loses the rest of
that test binary. A second run of the same command into the same log skips the kernels with
a `HANG` line and so covers what the first run lost; use `--no-fail-fast` so the other test
binaries run. (The limit was added after the runs below and has not run on a GPU yet: its
timer and its reading of the log are tested, the ending of a process with a kernel still
running is not.)
(`cute_rs::cuda::crosscheck` describes what can legitimately differ.)

`CUTE_RS_CROSSCHECK_DUMP=<directory>` also saves the buffers of every kernel that differs
(before the run, from the device and from the simulator). With
`CUTE_RS_CROSSCHECK_REPLAY=<directory>` such a directory stands in for the device on any
machine: a simulated kernel that has a saved run with the same inputs is compared with what
the device gave then, which is how a correction to the simulator is checked without the GPU.

### Random kernels

9,000 seeded random kernels on an RTX 2000 Ada found five faults in the simulator, all fixed.
12,000 more on an H100, with sm_90's instructions added, found none. In every value that
still differs, the cause is known.

`tests/random_kernels.rs` builds small kernels from a seed: scalar arithmetic, conversions
and the PTX integer and floating-point instructions on every type, branches and loops,
`cp.async`, shared memory and atomics, shuffles, votes, `ldmatrix`, and `mma.sync` of every
kind an sm_89 GPU has, on inputs that mix edge values (zeros, infinities, NaNs, denormals,
extreme integers) with random ones. A plain `cargo test` simulates 300 of them in about two
seconds. With `CUTE_RS_CROSSCHECK_GPU` the same test compares each with the device, and
`CUTE_RS_RANDOM_SEED`, `CUTE_RS_RANDOM_START` and `CUTE_RS_RANDOM_COUNT` choose a larger run:

```bash
CUTE_RS_RANDOM_SEED=4 CUTE_RS_RANDOM_COUNT=3000 CUTE_RS_CROSSCHECK_GPU=log CUTE_RS_CROSSCHECK_DUMP=dump \
    cargo test --release --features cuda --test random_kernels random_kernels
CUTE_RS_RANDOM_TRIAGE=dump cargo test --release --test random_kernels triage -- --nocapture
```

The second command reads the saved buffers, follows each differing value back through the
kernel to the first instruction that differs, and prints a table by cause.

On the Ada the simulator refused none of the kernels that the generator holds valid. The five
faults, each now with a test that holds the device's values:

* `mma.sync` gave an operand's NaN payload where the tensor cores give the canonical NaN;
* a sparse `mma.sync` multiplied the pruned elements of A by B, so an infinity in B made a NaN;
* `mma.sync` rounded each product to Float32 before adding it, so two products past
  Float32's range gave NaN where the device gives an infinity;
* a Float64 NaN converted to Float16 lost its payload;
* a 128-bit value yielded by an `if` that splits its warp lost its high word.

Most kernels hold at least one instruction whose result may differ, so with the corrected
simulator 1,937 of the last 3,000 kernels still differ somewhere, in 168,209 values. Every one
is accounted for:

| Cause | Values that differ first | Values that follow from them | Kernels |
| --- | ---: | ---: | ---: |
| Approximate instructions (`sin`, `cos`, `rsqrt`, `ex2`, `lg2`, `tanh`, `rcp`, ...) | 68,249 | 34,808 | 1,160 |
| Float to integer out of range or of a NaN (undefined in LLVM) | 46,761 | 0 | 1,119 |
| A NaN that LLVM computes when it compiles | 9,189 | 1,479 | 242 |
| `MIN / -1` (undefined in LLVM) | 3,584 | 0 | 29 |
| Tensor-core rounding and overflow | 2,054 | 0 | 177 |
| Which of several Float64 NaN operands is returned | 171 | 50 | 76 |
| The compiler chain, the driver's compiler or LLVM ([below](#where-the-tools-do-not-do-what-the-ptx-says)) | 1,110 | 754 | 117 |
| Unexplained | 0 | 0 | 0 |

The simulator does not report the two undefined cases: it saturates the conversion and wraps
the division, where a device gives whatever the compiled code happens to do.

On the H100 the same generator gives the same picture: of seed 4's 3,000 kernels 1,928 differ
somewhere, every value attributed, and the approximate instructions return the Ada's values
bit for bit. The tensor cores are not the same on the two GPUs. The H100's `mma.sync` with a
Float16 accumulator gives the simulator's results where the Ada's differed, and where a sum of
TF32 products overflows part-way the H100 returns the exact sum (0 for max * 2 + max * -2) and
the Ada an infinity.

With `CUTE_RS_RANDOM_ARCH=sm_90` the generator adds what sm_90 has: BFloat16 `add`, `sub` and
`ex2`, `s8` to BFloat16, `stmatrix`, `mbarrier` initialisation, arrivals, `expect_tx` and
waits, BFloat16 atomics, and `elect`, `activemask` and named barriers. Two seeds of 3,000
kernels each leave nothing unexplained, and of the added instructions only `ex2.approx`
differs.

Not generated: CuTe layouts and the typed copy and MMA atoms (the kernels are raw IR), masked
loads with pass-through values, warp operations under a partial mask, clusters and TMA, and
what needs sm_100. (`wgmma` is generated for sm_90a, as described under the tensor-core
model.)

### The tensor-core model

With the matching model the simulator reproduces all 175,680 values of the Ada's seed-4 run,
the 2,054 differing `mma.sync` values among them, and every `mma.sync` and `wgmma` value the
H100 gave in its runs.

The model was fitted to the operands and results that the random-kernel runs saved: one rule
with two sets of parameters. In one step the hardware adds the accumulator and a block of
exact products: every term is lined up to the largest exponent in the block (for a product,
the sum of its factors' exponents) and cut toward zero a fixed number of bits below it; the
cut terms are summed exactly and the sum rounded once, toward zero for a Float32 accumulator
(past the range it becomes an infinity) and to nearest even for a Float16 one. NaN results
are canonical. The Ada takes blocks of 8 products of Float16 or BFloat16, 4 of TF32 and 16 of
FP8, cut 24 bits down (13 for FP8); the H100 takes one block of 16, or 8 of TF32, cut 25 bits
down. Float64 `mma.sync` is a chain of fused multiply-adds on both.

The H100 has no FP8 `mma.sync` of its own, which is why no block rule fitted it. `ptxas`
expands the instruction for sm_90, as its machine code shows: A and B are converted to Float16
exactly, two Float16 MMAs sum the products from zero (those with `k % 4 < 2`, then the rest),
and C is added last, rounded to nearest even. Modelled so, every FP8 value the H100 gave is
reproduced: 139,392 of 139,392 in a run aimed at them, and the 35 the first fit left.

`wgmma` follows the same rule on the H100, with one block for the whole instruction: 16
products of Float16 or BFloat16 cut 25 bits below the largest, or 32 products of FP8 cut 13
bits below, with a Float32 sum that keeps 13 bits of fraction, so the accumulator loses its
low bits even when every product is zero. The integer kinds are exact. The data came from a
generator of `wgmma` kernels (`CUTE_RS_RANDOM_ARCH=sm_90a`: every kind the builder offers,
operands from shared memory or registers, N from 8 to 256, one to four k-blocks, exact and
inexact values). Seed 21, 3,000 kernels, ran on an H100 with none refused or failed, and the
model reproduces all 6,777,344 `wgmma` values of the 1,690 kernels that have one, in each of
the 15 kinds.

`tcgen05` on a B200 follows the same rule, with one block for the whole instruction: 16
products of Float16 or BFloat16, 8 of TF32 or 32 of FP8, each cut 25 bits below the largest; a
Float32 sum is cut toward zero and a Float16 sum rounded to nearest even. The data came from
a generator of tcgen05 kernels (`CUTE_RS_RANDOM_ARCH=sm_100a`: Float16 and BFloat16 with
either accumulator, TF32, FP8 and 8-bit integers, M = 64 and 128). Of 3,000 kernels of seed 4,
2,976 ran, 1,819 of them with tcgen05 MMAs, and the model (`Blackwell`) reproduces all
14,667,264 of their values and all 80,192 `mma.sync` values of the run. A B200's `mma.sync`
follows the H100's rule, not the Ada's: over the sm_89 and sm_90 generators' kernels no value
differs under the Hopper model, and 172 and 118 do under the Ada's. Not generated then: the
block-scaled kinds, FP6 and FP4, A in tensor memory and CTA pairs.

A generator for those forms (`CUTE_RS_RANDOM_TCGEN05_FORMS=all`) ran on a B200 on 2026-12-01:
2,984 kernels of seed 22, none of which crashed or hung the device. Replayed from their saved
buffers under the Blackwell model as it stood, every dense kernel (698), every kernel with A
in tensor memory (289) and every CTA pair of a kind already fitted is the device's bit for
bit. The other forms gave three more rules:

* FP6 and FP4 operands of `kind::f8f6f4` follow the FP8 rule: all 233 kernels and their
  1,650,176 values.
* `kind::mxf8f6f4` multiplies each product by its two scale factors exactly and cuts the
  instruction's 32 scaled products as one block, 25 bits below the largest: all 185 kernels
  and 2,125,824 values.
* `kind::mxf4` and `kind::mxf4nvf4`: the rule found is not exact. The products of each scale
  block are summed exactly and scaled; the block sums and C are cut toward zero 35 bits below
  the largest exponent among C and the blocks that have a nonzero product. That reproduces
  125 of 193 kernels. In the other 68, 2,294 of the 2,324,480 values are one unit in the last
  place off, in either direction. A probe of one large and one small block on a B200 would
  settle it.

Sparse MMAs were not generated.

`SimOptions::mma_model` (or `CUTE_RS_SIM_MMA`) chooses the model: `Ada` (the default, since
the tests that name a device name that one), `Hopper`, `Blackwell`, or `Sequential`, what the
simulator did before. Either model on the other GPU's run leaves several hundred values different. As a
check on data the fit never saw, the H100's saved run of `runtime_gemm`, tens of thousands of
outputs from long chains of `mma.sync`, is reproduced bit for bit by the Hopper model, where
the sequential one left 13,349 and 29,458 values different. `wgmma` takes the fitted rule
under the Hopper model only; under the others it sums in order of K in Float32, as before.
`tcgen05` takes its rule under the Blackwell model only.

### Where the tools do not do what the PTX says

In nine patterns found by the random kernels, the device's result is not the one the simulator
computes from the PTX, and the difference traces back to the compilers, not to cute-rs or the
simulator. The device code in those runs was made by the driver's own compiler (driver
595.112.07, which reports CUDA 13.2), or by LLVM 22 for the PTX. A runner
(`tests/gpu_toolchain_quirks.rs`) then loaded each reproducer on an H100 three ways: through
the driver, and as `ptxas` 12.8 output at `-O3` and at `-O0`. All seven patterns it can run
show through the driver and at `-O3`, with the same values, and none shows at `-O0`. So they
are made by the optimising compiler, which the driver and `ptxas` appear to share; the
hardware runs the unoptimised code as the PTX says. Six of the nine give a result the PTX
ISA's text leaves no other choice of; the page does not call the other three faults (a pair
the ISA does not say outright wraps, LLVM's semantics, an unspecified NaN).
[toolchain-quirks.md](toolchain-quirks.md) has each
with its inputs, values and a reproducer. Where it names a mechanism ("folded") that is an
inference from the device's values; no disassembly was saved for it. In brief:

* `abs.s16` or `neg.s16` of -32768, then `cvt.s32.s16` or another signed use: the device gave
  +32768 and the like;
* `add.s32` then `sub.sat.s32` of the same operand (also `sub` then `add.sat`, and `mad24.hi`
  then `sub.sat`): the device returned the operand, where the simulator wraps the addition
  first. The ISA does not say outright that `add` wraps, so this is not called a defect;
* `lop3.b32` with one operand given twice, then an `or`: the device gave `a | b`;
* `sin.approx` or `cos.approx` of an infinity or a NaN, compared with a value outside
  [-1, 1]: the device's comparison was true;
* `fma.rn.bf16x2` of constant signed zeros: seen only inside generated kernels, with no
  reproducer;
* LLVM, an integer converted to Float16 and then to Float32 or Float64: the PTX has no
  Float16 step, so 65536 stays 65536 where the program gives infinity;
* sm_90 only: a `cvt.rzi.s16` or `.s8` result in a following signed use. A kernel reduced to
  69 lines shows it in the machine code: the low half of a register is filled from the
  conversion, the stale upper half kept, and all 32 bits compared;
* `abs.f32` of a NaN then `cvt.f64.f32` (sm_90): the NaN keeps its sign and payload, because
  the optimiser folds the `abs` into the conversion. The ISA leaves the NaN of `abs.f32`
  unspecified, so this is a difference the simulator does not reproduce, not a fault;
* sm_90 only: `bfe.u32` of a constant with a start past the width, in one generated kernel,
  reduced to 54 lines. It appears at every optimisation level but `-O0`, so the compiler
  makes it; what in its machine code is wrong has not been found.

The first six were first seen on the Ada, the last three on the H100; the first four show on
the H100 too. On a B200 all seven that can be run show in the same way, with optimisation
and not without, the two sm_90 ones also when compiled for sm_100. Its random run turned up
one more candidate, not yet reduced: a `cvt.rzi.s32.f32` of a clamped 43.4375 inside a branch
gave -76.

## Checking the JAX and TVM-FFI bindings under the real libraries

On an RTX 2000 Ada with apache-tvm-ffi 0.1.16 and jax 0.12.1, all 31 TVM-FFI checks pass, and
the 21 JAX checks pass in each of three modes (the default handler, the `nograph` handler,
and XLA's command-buffer flags). Other versions are untried.

The Rust tests of `cute_rs::xla_ffi` and `cute_rs::tvm_ffi` call the handlers with call frames
built in this repository. [`scripts/bindings-check`](../scripts/bindings-check) calls them
through the libraries themselves on a GPU: `tvm_ffi.load_module` on torch CUDA tensors, and
`jax.ffi.register_ffi_target` with `jax.ffi.ffi_call`, comparing results with numpy and torch.
The checks cover results for several shapes, strided views and empty tensors, scalar
arguments and attributes, errors reaching Python as exceptions that name the argument (wrong
dtype, shape, rank, device, count), use after an error, global registration, calls from
several threads, and for TVM-FFI that the call runs on the framework's current stream.

The JAX run found one fault: XLA registers a handler by calling it once with a metadata
request, which the handlers ignored, so registration failed under jaxlib 0.12.1. They now
answer it. `jax.vmap` over a call is not supported.

XLA does record the call in a CUDA graph. The handlers count their launches and how many
were made while XLA's stream was capturing: over eight executions of a jitted function of six
calls, the first makes 6 launches directly, the next two make 6 each under capture, and the
last five make none, the graph being replayed, with right results on new inputs. With the
`nograph` handler, or without `CUSTOM_CALL` among XLA's command-buffer types, every execution
launches 6 and none is captured. A function of fewer than five calls is never captured,
which is XLA's `--xla_gpu_graph_min_graph_size`.

## Checking the FlashInfer ports against FlashInfer

On an RTX 2000 Ada (SM89) with FlashInfer 0.7.5, all 1,092 outputs of the `cute-flashinfer`
ports over 18 modules agree with FlashInfer's (584 of them bit for bit). The comparison found
three faults in the ports, since fixed: NaN from single decode with a sliding window, NaN from
a causal prefill split into chunks, and the large-vocabulary top-k sampling path drawing
another token than FlashInfer's.

[`flashinfer-check/`](../flashinfer-check) gives FlashInfer itself and the ports the same
inputs on the same GPU and compares what they return, so the expected output is FlashInfer's
and not a reference written beside the port.
[Its README](../flashinfer-check/README.md#results) has the table, the rules and what is not
compared.

## Speed

On an RTX 2000 Ada the Ampere tensor-core GEMM, and on an H100 the Hopper GEMMs and the FMHA,
now run level with CuTe DSL 4.8.1's builds of the originals. In both cases the earlier gap was
parts of the originals' designs that the ports had left out, not code generation, and nothing
in the compiler was changed. On a B200 the tutorial tcgen05 GEMMs are within 5% of CuTe DSL's
builds and the dense and `cute_ext` persistent GEMMs within 6%; there most of an earlier gap
was code generation, how the issuing thread is chosen
([Speed of the Blackwell kernels](#speed-of-the-blackwell-kernels-on-a-b200)).

### Speed of the Ampere GEMMs on an RTX 2000 Ada

Medians in milliseconds; rounds repeat within about 2%. The card runs at its 70 W limit.

| Kernel | Size | cute-rs before | cute-rs now | CuTe DSL's build | cuBLAS |
| --- | --- | ---: | ---: | ---: | ---: |
| `tensorop_gemm`, Float16 to Float32 | 2048^3 | 0.456 | 0.420 | 0.451 | 0.40 |
| | 4096^3 | 6.33 | 3.64 | 3.80 | 3.94 to 4.02 |
| | 8192^3 | 67.7 | 30.3 | 31.4 | 29.4 to 29.8 |
| `tensorop_gemm`, BFloat16 | 4096^3 | 6.34 | 3.55 | 3.70 | 3.84 to 3.95 |
| `tensorop_gemm`, Float8E4M3FN | 4096^3 | 1.91 | 1.96 | 2.04 | 2.08 |
| `ampere_sgemm`, Float32 | 2048^3 | 2.50 | 2.50 | 2.55 | 2.99 |
| | 4096^3 | 21.2 | 21.2 | 22.0 | 23.3 |

(cuBLAS: `torch.matmul` with a Float16 result and `torch.mm` with a Float32 one; `_scaled_mm`
for FP8; Float32 with TF32 off for `ampere_sgemm`.)

`cutedsl-check`'s `gemm_speed` binary times the ports and `reference/time_gemms.py` times CuTe
DSL 4.8.1's builds of the originals and cuBLAS (through `torch`) on the same shapes: CUDA
events around each launch, 20 warm-up and 100 timed launches, the two sides in alternating
rounds.

"Before" is the port as it was: at 4096^3 it took two thirds longer than the original. It had
left out three parts of the original's design: its block rasterization (neighbouring blocks
share their A and B tiles in the L2 cache; on a card with little memory bandwidth this alone
took 6.3 ms to about 4.1), its register pipeline (the `ldmatrix` of the next k-block issued
before the MMAs of the current one), and its permutation of B, which loads four matrices per
`ldmatrix`. With these the port's main loop has the original's 64 MMAs and 24 `ldmatrix` per
K tile. `ampere_sgemm` compiles to essentially the same main loop as the original and needed
nothing.

### Speed of the Hopper kernels on an H100

Timed next to CuTe DSL 4.8.1's builds of the same examples on 2026-11-29 (`gemm_speed` and
`time_gemms.py`, as on the Ada card above: 20 warm-up and 100 timed launches, the two sides in
alternating rounds). This card was capped at 310 W, which makes every time about twice that
of the first H100 run below, so compare within this table only. Medians in milliseconds;
GEMMs are 8192^3 Float16 with a Float32 accumulator, the FMHA is batch 4, 16 heads, 4,096
tokens, head dimension 64.

| Kernel | cute-rs before | cute-rs now | CuTe DSL's build | cuBLAS or SDPA |
| --- | ---: | ---: | ---: | ---: |
| Dense GEMM, tile 128x256, cluster 2x1 | 3.38 | 2.96 | 2.86 to 2.96 | 2.87 |
| Dense GEMM, tile 128x128, cluster 2x1 | 4.64 to 4.69 | 3.54 | 3.64 to 3.68 | |
| Dense GEMM, tile 128x256, cluster 1x2 | 3.37 | 2.95 to 3.01 | 3.01 to 3.06 | |
| Persistent GEMM, 128x256, 2x1, swizzle 4 | 3.28 to 3.30 | 2.93 | 2.95 to 3.12 | |
| Persistent GEMM, 128x256, 2x1, swizzle 1 | 3.49 to 3.54 | 3.16 to 3.29 | 3.16 | |
| FMHA, causal | 0.79 to 0.81 | 0.66 | 0.67 to 0.70 | 0.69 to 0.79 |
| FMHA, not causal | 0.96 to 0.99 | 1.05 to 1.06 | 1.10 to 1.15 | 1.33 to 1.45 |

So the ports now run level with CuTe DSL's builds and, at the larger tile, with cuBLAS. The
main loops already had the same four `wgmma` per K tile and the same register counts as the
originals. The gap came from two differences from the originals:

* How a stage is handed back to a peer CTA (the clustered GEMMs, 12 to 15%).
  `PipelineTmaAsync::consumer_release` arrived on the peer's barrier with
  `mbarrier.arrive.release.cluster`, and on sm_90 ptxas puts `MEMBAR.ALL.CTA` and
  `MEMBAR.ALL.GPU` in front of every such arrive. CuTe DSL and CUTLASS arrive at CTA scope,
  with no barrier. The Hopper ports now do the same (`peer_release_cta_scope`; the library's
  default is unchanged). The CTA-scope arrive is formally too weak under the PTX memory model
  to order the consumer's reads before the peer's next TMA write, and the simulator's race
  detector says so under some schedules once stages are reused; the ports'
  `peer_release_cluster_scope` field gives the cluster-scope arrive back.
* How the FMHA waits (causal, about 18%). The original makes every mbarrier wait a
  `try_wait` with a 10 ms suspend-time hint, which the port had left out
  (`pipeline::with_wait_time_limit`). The non-causal case got about 4% slower with it and
  stays ahead of CuTe DSL's build.

`.minnctapersm 1`, which the originals set and the ports lacked, lets ptxas honour
`setmaxnreg` in the 256-thread persistent kernel, but buys no measurable time. The changed
kernels were launched 300 to 500 times per configuration on the device with every result
checked, and their outputs are the ones compared with CuTe DSL's
[above](#comparing-the-examples-outputs-with-cute-dsls).

A validation pass of the code as published after these changes (`scripts/gpu-validate.sh`, on
the same H100) passed: the 7 Hopper device tests and all 2,015 tests of the workspace. In that
pass's own timings, where the card ran faster than in the table, the dense GEMM took 2.11 ms
and the persistent GEMM 1.86 ms against 2.52 ms for cuBLAS.

A validation pass on 2026-11-30, on an H100 SXM and with the three newest ports in the tree
(commit 8f43aa9), passed too: the 11 Hopper device tests and all 2,076 tests of the workspace. Its
timings on that card: the dense GEMM 1.35 ms, the persistent GEMM 1.24 ms and cuBLAS 1.45 ms;
the FMHA 0.55 ms and PyTorch's attention 0.53 ms.

The three ports written afterwards, timed on 2026-11-30 against CuTe DSL's builds on an H100
SXM (8192 x 8192 x 8192; the grouped GEMM 8 groups of 4096 x 4096 x 4096; medians of 100
launches, two alternating rounds):

| Kernel | cute-rs | CuTe DSL's build |
|---|---|---|
| FP8 2xAcc GEMM, tile 128 x 128, cluster 1 x 2 | 1.91 ms | 2.43 ms |
| FP8 2xAcc GEMM, tile 128 x 256, cluster 2 x 1 | 2.68 ms | 2.82 ms |
| FP8 GELU GEMM, polynomial GELU, tile 128 x 128 | 0.99 ms | 1.09 ms |
| FP8 GELU GEMM, polynomial GELU, tile 128 x 256, cluster 2 x 1 | 0.85 ms | 0.83 ms |
| FP8 GELU GEMM, erf GELU, tile 128 x 128 | 6.57 ms | 1.15 ms |
| FP8 GELU GEMM, erf GELU, tile 128 x 256, cluster 2 x 1 | 3.60 ms | 0.80 ms |
| Grouped GEMM, tile 128 x 128 | 2.11 ms | 2.27 ms |
| Grouped GEMM, tile 128 x 256, cluster 2 x 1 | 1.56 ms | 1.52 ms |

The erf GELU was about five times slower, and that was the library's `math::erf`: msun's
algorithm with every branch evaluated and selected, five divisions and an `exp` per element,
128 lines of PTX where CUDA's `erff` is about 20. The Float32 `math::erf` has been rewritten
since (an odd polynomial below 1 and `1 - 2^L(x)` above, no division): 35 lines, or 25 in
its fast mode, and at most 1.143 ulp from the true value over all 2^32 inputs (the sweep is
the ignored test in `tests/erf_f32.rs`). The table's two erf rows were measured before that.

**Timed again on 2026-12-01**, on another H100 SXM, with the new `erf` and with `elect.sync`
for the issuing thread ([below](#speed-of-the-blackwell-kernels-on-a-b200)). Four alternating
rounds; minimum and median, in milliseconds:

| Kernel | cute-rs | CuTe DSL's build |
|---|---|---|
| Dense GEMM, tile 128 x 256, cluster 2 x 1 | 1.42 / 1.48 | 1.42 / 1.54 |
| Dense GEMM, tile 128 x 128, cluster 2 x 1 | 1.66 / 1.86 | 1.67 / 1.84 |
| Dense GEMM, tile 128 x 256, cluster 1 x 2 | 1.44 / 1.52 | 1.44 / 1.56 |
| Persistent GEMM, swizzle 4 | 1.41 / 1.54 | 1.43 / 1.47 |
| Persistent GEMM, swizzle 1 | 1.43 / 1.50 | 1.43 / 1.51 |
| FP8 2xAcc GEMM, tile 128 x 128 | 1.87 / 1.92 | 2.45 / 2.52 |
| FP8 2xAcc GEMM, tile 128 x 256, cluster 2 x 1 | 2.65 / 2.68 | 2.75 / 2.82 |
| FP8 GELU GEMM, polynomial GELU, tile 128 x 128 | 0.93 / 1.05 | 1.03 / 1.08 |
| FP8 GELU GEMM, polynomial GELU, tile 128 x 256 | 0.75 / 0.82 | 0.75 / 0.82 |
| FP8 GELU GEMM, erf GELU, tile 128 x 128 | 1.00 / 1.10 | 1.07 / 1.11 |
| FP8 GELU GEMM, erf GELU, tile 128 x 256 | 0.80 / 0.83 | 0.78 / 0.84 |
| Grouped GEMM, tile 128 x 128 | 1.81 / 2.10 | 2.07 / 2.25 |
| Grouped GEMM, tile 128 x 256 | 1.46 / 1.60 | 1.46 / 1.53 |
| FMHA, causal | 0.37 / 0.37 | 0.50 / 0.51 |
| FMHA, not causal | 0.59 / 0.60 | 0.72 / 0.74 |

The GPU was shared with a test run during the GEMM rounds, and single medians moved by up to
15%; the FMHA rows are from rounds on an idle GPU.

The erf GELU GEMM is now level with CuTe DSL's build: 1.10 ms where it took 6.57. `elect.sync`
moves no time on Hopper that can be measured (with it and without: the FMHA 0.79 and 0.78 ms,
the dense GEMM 1.67 and 1.69, the grouped GEMM 1.82 and 1.89).

The FMHA rows are after one more change. On this card the port as it was stood level in the
causal case (0.51 ms) and 9% behind in the other (0.78 against 0.72 ms). Its softmax computed
2^x with `ex2.approx.f32`, where the original asks for the fast-math form and CuTe DSL's PTX
has `ex2.approx.ftz.f32`. Without `.ftz`, ptxas guards every exponential against subnormals:
154 `FSETP` and 368 `FMUL` in the kernel's machine code, against 24 and 108 with it. With the
original's instruction the port takes 0.59 and 0.37 ms. CuTe DSL's build is then the slower
one, and its machine code has a cost of its own: its `max` propagates NaNs, a compare and a
select each, where the port's is one instruction. The 14 output cases are as before the
change, the attention output identical to CuTe DSL's in all of them.

The first H100 run (2026-11-26), before these changes and with CuTe DSL not timed, measured
at 8192 x 8192 x 8192, Float16 operands and result, Float32 accumulator, timed as on the B200;
cuBLAS is `torch.matmul` and the attention reference is PyTorch's
`scaled_dot_product_attention`. There the Hopper GEMM took about 50% longer than cuBLAS and
the FMHA about 30% longer than PyTorch's attention:

| Kernel | cute-rs | Reference |
|---|---|---|
| Dense GEMM, cluster 2 x 1 | 2.23 ms (494 TFLOP/s) | cuBLAS 1.47 ms (748 TFLOP/s) |
| Dense GEMM, cluster 1 x 2 | 2.21 ms (499 TFLOP/s) | |
| Persistent GEMM | 2.15 ms (511 TFLOP/s) | |
| FMHA, causal, batch 4, 16 heads, 4,096 tokens, head dimension 64 | 0.69 ms (199 TFLOP/s) | PyTorch 0.52 ms (262 TFLOP/s) |

### Speed of the Blackwell kernels on a B200

On 2026-11-30 the Blackwell ports were timed beside CuTe DSL 4.8.1's builds of the originals
on a B200, as on the H100: 8192 x 8192 x 8192 in Float16 on the same random inputs, 20
warm-up and 100 timed launches, the two sides in alternating rounds. The GPU was shared with
other work in turns and medians moved by up to 10% between rounds, so the table gives minima,
in milliseconds:

| Kernel | cute-rs | CuTe DSL's build |
|---|---|---|
| Tutorial GEMM `fp16_gemm_0` | 0.90 | 0.86 |
| Tutorial GEMM `fp16_gemm_1` | 0.90 | 0.80 |
| Tutorial GEMM `fp16_gemm_2` | 0.78 | 0.79 |
| Tutorial GEMM `fp16_gemm_3` | 0.77 | 0.77 |
| Tutorial GEMM `fp16_gemm_3_1` | 0.76 | 0.76 |
| Tutorial GEMM `fp16_gemm_4` | 0.73 | 0.71 |
| Dense GEMM, one CTA | 1.37 | 1.12 |
| Dense GEMM, CTA pair | 1.44 | 0.98 |
| Dense GEMM, 2 x 2 with multicast | 1.64 | 1.07 |
| `cute_ext` persistent GEMM, 1SM | 2.08 | 1.94 |
| `cute_ext` persistent GEMM, 2SM | 2.21 (6.22 before the fix below) | 1.96 |
| `cute_ext` persistent GEMM, 2SM, 2 x 2 | 2.60 (7.05 before) | 2.34 |
| `cute_ext` persistent GEMM, preferred and fallback clusters | 1.97 | 1.86 |
| cuBLAS (`torch.matmul`) | | 0.69 |

**The tutorial GEMMs are level** with CuTe DSL's builds from `fp16_gemm_2` on. The 15 to 30%
gap in the first B200 run ([below](#results-on-a-b200)) was a difference of measurement: there
CuTe DSL's side was timed on all-ones inputs over 20 launches.

**The `cute_ext` GEMM in CTA pairs was three times slower, and is fixed.** The second CTA's
producer told the leader that its loads were issued with `mbarrier.arrive.release.cluster`.
The compiler puts a full memory barrier before that arrive, which waits for the thread's TMA
loads to land, so the pair ran one k-tile at a time: more stages changed nothing, and the
time per k-tile did not depend on the tile. CuTe DSL's arrive is relaxed, and the port's now
is too (`src/cute_ext/pipeline_ops.rs`; that thread writes nothing the consumer reads). About
10% remained that day.

**The dense GEMM was 23 to 45% slower, and the cause was not found that day.** What the
measurements show: the gap is in the time one CTA takes in its main loop (a single wave of one
CTA per SM is 1.3 times slower); it grows as the tile shrinks, and at the tutorial's 128 x 256
tile the port is within 9%, as tutorial 0 is, whose main loop is the same; both sides scale
alike from 148 to 592 CTAs, so neither fits more CTAs on an SM. Ruled out by measurement: the
stage count, tile, cluster and grid (the same as the original's), the fence inside the
`try_wait` loop, the L2 promotion of the tensor maps, a fence before the producer's arrive,
and a peer arrive like the one above. The two sides' PTX main loops are alike, but the
machine code is 1,288 instructions against 664.

**A cause in the machine code, found on 2026-12-01.** `elect_one` was
emitted as a test for the lowest active lane, which works on every target. `ptxas` cannot tell
that only one lane passes that test, so it wrapped each instruction behind it (a TMA load,
`tcgen05.mma`, `tcgen05.commit`) in a loop over the lanes that might: seven such loops in every
k-tile of the dense GEMM. Of the 624 extra instructions 284 are in the main loop (427 against
143) and 387 in the epilogue (556 against 169). With `elect.sync`, which CuTe DSL emits, the
loops are gone: the k-tile loop is 96 instructions where it was 195 (CuTe DSL's build: 78),
and the kernel 960 where the current code gave 1,264. cute-rs now emits `elect.sync` over the active lanes
for sm_90 and newer. On an sm_120 card it elects the lowest active lane in each of 15 cases
(whole and partial warps, blocks of fewer than 32 threads; `tests/gpu_elect.rs`), which is the
lane the earlier test picked. On an H100 the Hopper device tests pass with it and no time
moves ([above](#speed-of-the-hopper-kernels-on-an-h100)); on a B200 it closes most of the gap
(below).

The rest of the difference is the epilogue. The port stores each converted element to shared
memory by itself, and LLVM merges 8 of every 32 into one 128-bit store, where CuTe DSL's build
stores 16-byte vectors. Storing vectors (`autovec_copy`) brings the kernel to 704
instructions. With LLVM 21 the tutorial GEMM's PTX then stored the accumulators' Float32 bits
without the conversion that is in the IR. The cause was found afterwards: LLVM 21's NVPTX
backend drops the conversion when it stores a vector of converted values (`fptrunc` of a
Float32 vector to Float16 or BFloat16) with an alignment under 8 bytes, and cute-rs gave
every vector store to shared memory its element's alignment. A user's own `autovec_copy` of
converted values could meet the same fault. Such stores now carry the vector's alignment
(`tests/narrowing_vector_store.rs` reads the PTX for the conversions), and the epilogue
stores vectors. That form has not run on a GPU; LLVM 22 and 23 were not affected.

**Timed on a B200 on 2026-12-01**, in four alternating rounds. Minimum, in milliseconds;
medians were 10 to 15% above the minima on both sides, and a test run shared the GPU in two of
the rounds:

| Kernel | cute-rs on 2026-11-30 | cute-rs | CuTe DSL's build |
|---|---|---|---|
| Tutorial GEMM `fp16_gemm_0` | 0.90 | 0.88 | 0.85 |
| Tutorial GEMM `fp16_gemm_1` | 0.90 | 0.82 | 0.79 |
| Tutorial GEMM `fp16_gemm_2` | 0.78 | 0.78 | 0.77 |
| Tutorial GEMM `fp16_gemm_3` | 0.77 | 0.75 | 0.74 |
| Tutorial GEMM `fp16_gemm_3_1` | 0.76 | 0.77 | 0.74 |
| Tutorial GEMM `fp16_gemm_4` | 0.73 | 0.73 | 0.69 |
| Dense GEMM, one CTA | 1.37 | 1.14 | 1.11 |
| Dense GEMM, CTA pair | 1.44 | 1.03 | 0.97 |
| Dense GEMM, 2 x 2 with multicast | 1.64 | 1.10 | 1.08 |
| Dense GEMM, one CTA, tile 128 x 64 | | 1.77 | 1.68 |
| Dense GEMM, one CTA, tile 128 x 256 | | 0.89 | 0.98 |
| `cute_ext` persistent GEMM, 1SM | 2.08 | 2.06 | 1.94 |
| `cute_ext` persistent GEMM, 2SM | 2.21 | 1.98 | 1.94 |
| `cute_ext` persistent GEMM, 2SM, 2 x 2 | 2.60 | 2.42 | 2.34 |
| `cute_ext` persistent GEMM, preferred and fallback clusters | 1.97 | 1.91 | 1.87 |

So `elect.sync` was most of it: the dense GEMM is 2 to 6% behind CuTe DSL's build where it was
23 to 45%, and 9% ahead at the 128 x 256 tile. What was tried on the rest, each timed against
CuTe DSL's build:

* the epilogue's vector stores (above): 0 to 3%. The multicast case reaches parity; the pair
  does not move;
* the main loop written as the original's, with its prefetch loop and `try_wait` peeks:
  nothing;
* `.L2::cache_hint` on the TMA loads, and 32-bit descriptor offset adds, as CuTe DSL's PTX has
  them: 2% or less together, which is within the noise of the rounds;
* the 10 ms hint the original gives its `try_wait`: 3 to 7% slower, on the pair and on
  `cute_ext`.

The k-tile loop is still 96 machine instructions against 78. The port keeps pipeline state in
per-thread registers where CuTe DSL's build has it in uniform ones, and it has more `tcgen05`
fences. Which of these the remaining 2 to 6% is, is not known.

A validation pass of the commit with these changes (e189dca, `scripts/gpu-validate.sh` on that
B200) passed: the 9 Blackwell device tests and all 2,087 tests of the workspace. Its timings,
taken with the GPU to itself, are lower than the table's for the same kernels: 0.62, 0.63 and
0.61 ms for `fp16_gemm_3`, `3_1` and `4`, 1.48 ms for the dense GEMM's CTA pair, and 0.70 ms
for cuBLAS.

## The hardware runs

### Results on a B200

One rented B200 (sm_100a, driver 595.112, LLVM 22.1, `ptxas` 12.8 installed), on 2026-11-25. The
Blackwell device tests pass. The simulator gave the device's buffers in 15,140 of 15,522 kernel
runs, and the run found errors in the simulator, all corrected or now refused. The Blackwell
GEMMs are slower than CuTe DSL's builds.

**Device tests.** `tests/gpu_blackwell.rs` and `tests/gpu_blackwell_more.rs` pass: the dense
GEMM (one CTA, a CTA pair, a pair with multicast), the tutorial GEMMs (plain, warp-specialised,
persistent, with cluster launch control and with preferred and fallback clusters), the
mixed-input and NVFP4 GEMMs, the custom-epilogue, `cute_ext` persistent and task-scheduling
GEMMs and the TMA copy. `tests/gpu_blackwell_soak.rs` passes too: every configuration launched
200 times on one shape and once on about ten more, each result equal to the CPU reference.

**Simulator against device.** Of the simulated kernels the device could run, 15,140 runs gave
exactly the simulator's buffers and 382 did not; 2,522 were skipped (built for another
architecture, mostly sm_110a, sm_90a and sm_120a) and 3 failed to launch (the scatter4 store
twice, and a shared-memory size above the device's limit). The suite was run with
`CUTE_RS_CROSSCHECK_GPU` over 80 of the 119 test files: the GPU-only ones ran on their own,
and the last 19, which cover features already run on an SM89 GPU, were left out.

Most of the differences are of kinds that are not errors (the order a cluster scheduler works
in, approximate instructions, NaN payloads, rounding inside the tensor cores, memory read
without being written, TMA descriptor bytes). The ones that were errors are in
[limitations.md](limitations.md): `ldmatrix`'s 4-bit unpacking, `fma` with `oob` on NaN
operands, `aggr_smem_size` and a negative coordinate in the scatter4 store are corrected (the
first three checked against the device's saved outputs with `CUTE_RS_CROSSCHECK_REPLAY`), and
a CTA pair's block-scaled MMA with M = 128 was refused until its scale-factor layout was
known, which the second run found (below).
One more became a rule: an MN-major tcgen05 operand must pair `MN_SW128_32B` with 32-bit
elements and the other MN-major layouts with narrower ones (the device read the other
pairings as zeros), and the descriptor now refuses the rest.

**Speed** at 8192 x 8192 x 8192, Float16 operands and result, Float32 accumulator. The
tutorial GEMMs run level with cuBLAS, but CuTe DSL's builds of the same examples are faster.
cute-rs is the fastest of 10 launches, timed on the host; CuTe DSL 4.8.1 is the same example
run by NVIDIA's package, an average over 20 launches from CUDA events (Python's launch
overhead included); cuBLAS is `torch.matmul`.

| Kernel | cute-rs | CuTe DSL | cute-rs takes longer by |
|---|---|---|---|
| Tutorial GEMM, static persistent scheduler (`fp16_gemm_3`) | 0.68-0.70 ms (1,580-1,608 TFLOP/s) | 0.53 ms | 29-31% |
| Tutorial GEMM, cluster launch control (`fp16_gemm_3_1`) | 0.69-0.70 ms | 0.60 ms | 15-16% |
| Tutorial GEMM, preferred and fallback clusters (`fp16_gemm_4`) | 0.67-0.68 ms | 0.56 ms | 20-21% |
| Dense GEMM, one CTA | 1.43-1.45 ms | 1.03 ms | 39-42% |
| Dense GEMM, CTA pair | 1.55-1.57 ms | 0.85 ms | 82-83% |
| Dense GEMM, CTA pair with multicast | 1.72-1.75 ms | 0.97 ms | 78-81% |
| cuBLAS | 0.70 ms (1,571 TFLOP/s) | | |

The NVFP4 GEMM takes 0.46-0.52 ms in cute-rs (about 2,100 TFLOP/s); CuTe DSL's example
reports 0.21 ms, but with a cold cache and a different iteration count, so the two are not
like for like. Raising LLVM's loop-unrolling limit (which unrolls the TMA load loops)
changed none of the cute-rs times. A second run on 2026-11-30
([Speed of the Blackwell kernels](#speed-of-the-blackwell-kernels-on-a-b200)) timed both
sides alike: the tutorial GEMMs are level, and the dense GEMM's gap is real and still open.

**Again on 2026-11-30**, on another B200, with all 128 test binaries of the core package and
the simulator as corrected since: 19,883 runs identical, 707 different, 1 failed to launch (a
kernel oversized on purpose) and 1,368 skipped. No difference is of a new kind. Against the
first run, test for test: the scatter4 kernels now run and agree (32 of 32); 17 kernels went
from identical to different, all `tensorop_gemm` (tensor-core rounding under the default
model; under the Blackwell model all 32 of its launches are identical) and `cta_norm`, which
takes the approximate `rsqrt` since; and the rest of the new differences are tests that are new
or that ran for the first time (the random kernels, the compiler-pattern reproducers, kernels
holding device addresses, and kernels that are racy on purpose).

Three things the first run left open were settled on this one, each by a probe kept in
`tests/gpu_tcgen05_probe.rs`:

* **Where a block-scaled MMA reads its scale factors.** Every factor byte of both CTAs was
  written separately and the device's results decoded, for one CTA and for pairs of four
  shapes. Each factor is read from the 32-lane sub-partition that holds the accumulator's
  element: index `i` at lane `i % 32`, column `i / 32`. For A's factors `i` is the row within
  the CTA. For B's it is the column, and for a pair's M = 128 it is counted within its half of
  N. One rule reproduces all 851,968 reads, and explains the first run's result. The simulator
  read four copies and required them to agree; it now reads each sub-partition's own, and a
  pair's M = 128 MMA runs in it.
* **Where an M = 64 accumulator may sit.** With A in shared memory the device takes the
  accumulator at lane 16. With A in tensor memory, A and the accumulator must be at the same
  lane (both 0 or both 16); otherwise the launch fails with a misaligned-address error. The
  simulator accepts and reports the same, and the atoms follow
  ([above](#checking-atoms-and-partitioning-against-cute-dsl)).
* **The scatter4 store**, corrected after the first run, agrees.

**A third run on 2026-12-01**, on another B200, with `elect.sync` in every kernel (commit
b3a9991): `scripts/gpu-validate.sh` passed, the 6 and 3 Blackwell device tests and all 2,138
tests of the workspace. The core package's suite against the device, under the default model
as before: 20,161 of 21,132 kernel runs identical, 968 different and 3 failed to launch. Kernel
for kernel against the second run, what is new is 247 more of the suite's random kernels
(their generator has been extended since), the tests written since, and two launches that
failed, which were the day's two findings:

* **A block-scaled MMA wants its scale factors at an even column of tensor memory.**
  `make_tmem_layout_sfb` for a CTA pair with M = 128 and N = 64 put every second k-block at an
  odd column, and the launch failed with a misaligned-address error; N of 128 and 256 ran and
  gave the reference. A probe of 13 placements (`sf_column_offsets` in
  `tests/gpu_tcgen05_probe.rs`): an odd column of A's or B's factors fails, for one CTA and
  for a pair, and even ones run. For N = 64 the layout now pads B's factors to 128 rows, as it
  does for one CTA, and the simulator refuses an odd column. All six library cases give the
  reference on the device, and of the 14,464 addresses the library can produce none is odd.
* **Which N a tcgen05 MMA takes**
  ([above](#the-shapes-a-tcgen05-mma-accepts)).

The compiler patterns show as on the earlier B200, and the tenth candidate again with the
driver's JIT only ([toolchain-quirks.md](toolchain-quirks.md)). The `.ws` scale-factor layouts
have no instruction to probe: neither cute-rs nor C++ CuTe has a weight-stationary
block-scaled MMA, and `ptxas` (CUDA 12.8) refuses `tcgen05.mma.ws` with either block-scaled
kind ("Arguments mismatch for instruction 'tcgen05.mma.ws'").

### Results on an H100

One rented H100 (sm_90, driver 595.112, LLVM 22.1, `ptxas` 12.8 installed), on 2026-11-26: the first
time the Hopper kernels ran on a Hopper GPU. The Hopper device tests pass. The simulator gave
the device's buffers in 18,998 of 20,237 completed kernel runs, and none of the differences is
an error in a kernel or in the simulator. The speed measurements are under
[Speed](#speed-of-the-hopper-kernels-on-an-h100).

**Device tests.** `tests/gpu_hopper.rs` passes: the WGMMA dense GEMM (clusters, every major
mode, two warpgroups, batches, Float16, BFloat16, FP8 and 8-bit integers, whole numbers and
fractions), the persistent GEMM with the device's cluster count, and the FMHA forward. The
first run of the whole suite gave 1,950 passes and 4 failures, none of them a fault in a
kernel, and all four pass since the corrections:

* A GEMM with a Float16 accumulator over K = 1024 was outside the test's tolerance. The
  simulator and the device give the same bits for it; it is the f64 reference that does not
  round at every MMA. The tolerance now allows for that rounding, and a simulator test covers
  the long K (`float16_accumulator_over_a_long_k`).
* The driver refused the packed 4- and 6-bit tensor-map types, which a test expected it to
  take: they came with sm_100. The test now expects the refusal below sm_100, and the error
  says which GPU they need.
* `MulticastGroup::new` failed for one device. The driver makes a team of 2, 4 or 8 devices
  and refuses a team of one (the error a single B200 gave), so a team of one is now refused
  with that reason.
* A timing-stability test saw one slow launch while another job was using the GPU. It passed
  when run again.

**Simulator against device.** The whole test suite, the FlashInfer ports included, was run
with `CUTE_RS_CROSSCHECK_GPU`. Of 20,370 kernel runs the device was given, 18,998 gave exactly
the simulator's buffers, 1,239 did not, and 133 failed to launch (120 with the packed 4- and
6-bit tensor-map types and 10 with a preferred cluster shape, which need sm_100; 2 multicast
kernels on one GPU; 1 above the device's shared-memory limit). 2,049 more were skipped (built
for another architecture, or using an instruction this GPU lacks). Of the kernels that are
Hopper's own (WGMMA, the GEMMs, the FMHA), 597 runs were identical and 49 differed.

None of the differences is an error. They are of these kinds:

* approximate instructions (`ex2.approx`, `lg2.approx`, `tanh.approx`, `rsqrt.approx`, the
  fast `sin`, `cos`, `tan` and `pow`) and what is computed from them. 769 of the differences
  are in the FlashInfer ports, and all but their top-k and routing ones (below) are of this
  kind: a few steps of the output type, 0.004 at most. So are the FMHA's 48;
* rounding inside the tensor cores: `mma.sync` with a Float32 accumulator differs from the
  simulator's sum in the last digits, and one FP8 WGMMA GEMM by up to 0.007 on values up to
  25. The Float16 and BFloat16 WGMMA kernels gave the simulator's bits, on fractions too;
* values that hold addresses or driver encodings: tensor-map descriptor bytes, and WGMMA
  descriptors (the device's shared memory starts 1,024 bytes up);
* results that depend on the order threads run in: pipeline tokens, a compare-and-swap race,
  the order of an unsorted top-k or routing result, and which of several tied scores a top-k
  selection keeps;
* NaN payloads.

One kernel never finishes on the device: `no_back_pressure` of `tests/schedules.rs`, which is
faulty on purpose (its producer laps the consumer, which the test shows the simulator
reporting). The cross-check had no time limit then, so that test file was run test by test
with one.

**Again on 2026-11-29.** The core package's suite was cross-checked again on an H100, with the
simulator as corrected since: 18,924 runs identical, 707 different, 142 failed to launch and
1,724 skipped (for the same package on the 26th: 18,261, 470, 133 and 2,037). The 447
differences in tests that existed then are the same ones, test for test. The rest are the
random-kernel batch (187, all attributed as [above](#random-kernels)), kernels whose result
depends on the order threads run in (54), `cta_norm`, which now takes the approximate `rsqrt`
(15), FP8 `mma.sync` kernels that were skipped then and run now (3), and the TF32 sum
described under random kernels (1). Nothing that agreed then differs now for another reason,
and the 46 FP8 kernels that were skipped then all agree.

**Again on 2026-11-30**, on another H100, with the Hopper tensor-core model
(`CUTE_RS_SIM_MMA=hopper`): 19,281 runs identical, 750 different, 142 failed to launch and
1,725 skipped. Matched test for test with the 29th, 26 kernels went from different to
identical, all of them tensor-core kernels (every `tensorop_gemm` run, `runtime_gemm`, the FP8
`hopper_gemm`, 11 random kernels and others), and none went the other way. Every Hopper GEMM
output and every `wgmma` kernel is now identical. The differences that are new come from
tests that are new: the grouped GEMM's tensor-map workspace, which holds device addresses (45;
its outputs agree), the compiler-pattern reproducers (7), device vectors checked under the
other models on purpose (26), and more kernels whose result depends on the order threads run
in. `hopper_fmha` keeps the 47 differences of one ulp it had.

**Again on 2026-12-01**, on another H100 SXM, with `elect.sync` in every Hopper kernel (commit
8efb0a1): `scripts/gpu-validate.sh` passed, the 11 Hopper device tests and all 2,137 tests of
the workspace. Its timings: the dense GEMM 1.32 ms, the persistent GEMM 1.24 ms, cuBLAS 1.42 ms.
The outputs were compared with CuTe DSL's builds again, recorded afresh: 217 runs and none in
fault. Every run of the dense, persistent, FP8 2xAcc and grouped GEMMs is identical (64 runs);
the five erf GELU cases differ by rounding, as before; the FMHA's attention output is
identical in all 14 and its log-sum-exp differs by rounding, as before. The simulator, with
the Hopper model and fused multiply-adds, gives the device's bits in all 18 of the FP8 2xAcc,
FP8 GELU and grouped GEMM runs it was given (16 without the fusing).

The core package's suite was compared with the card again, under the Hopper tensor-core model
as on 2026-11-30: 19,312 of 20,206 kernel runs gave the simulator's buffers exactly (19,281 of
20,173 then), 753 differed and 141 failed to launch, for the reasons given above. Kernel for
kernel, the only differences that are new are in tests written since: the fast mode of the
Float32 `erf`, which takes `ex2.approx` (one step, in under 1% of the values; the precise mode
is the simulator's bit for bit), and the two tests of the simulator's FMA mode, which differ
by design with the mode off. A validation pass of the commit with the FMHA change (ecef1b1)
passed as well: the 11 Hopper device tests and all 2,138 tests of the workspace. In its
timings the FMHA took 0.42 ms and PyTorch's attention 0.54 ms.

### Multicast memory on two H100s

A pair of H100s joined by NVLink (sm_90, driver 595.112), on 2026-11-30: the first time
multicast memory was made and the `multimem` instructions ran on GPUs.
`tests/gpu_multicast.rs` holds the tests; it skips, with a note, on a machine without two
such GPUs.

* `multimem.ld_reduce` (add) of Float32, Float16 and BFloat16 at 128, 64 and 32 bits, each
  followed by a `multimem.st` of the same width, from each GPU in turn. Every word on both
  replicas is the simulator's, bit for bit, on random values, subnormals, signed zeros and
  sums that overflow.
* All four forms of `multimem.red` (release or relaxed, system or GPU scope). From one GPU at
  a time, both replicas are the simulator's; with both GPUs making 100 launches each at once,
  every slot on both replicas ends at exactly 800 more.
* The all-reduce example with both ranks running at once and its inputs and outputs in
  multicast groups: every rank's output is the sum, for 32 x 256 and for 1024 x 1024.
* Misuse. A group of no bytes, of one device, or of one device named twice is refused, and so
  is a launch whose multicast range is shorter than its parameter or that passes host buffers
  for a multicast parameter. A group's size is rounded up to the driver's granularity, 2 MiB
  on this pair.

One fault in the simulator was found and fixed: the NaN of a sum. For every case tried (a NaN
on either replica or both, whatever its sign and payload, a NaN and an infinity, and +inf with
-inf) the device returns one NaN, `0x7fffffff` for Float32 and `0x7fff` for Float16 and
BFloat16, where the simulator kept the first NaN's sign and payload. Two faults in the
library's checks, both in the list above: one device named twice reached the driver, which
answered with an unknown error, and host buffers passed for a multicast parameter were
uploaded into ordinary memory and the kernel run on them, which PTX leaves undefined.

Not covered: groups of more than two GPUs; the order of the additions, which two ranks cannot
show; the FP8 forms, which need sm_100; repeated all-reduce calls that reuse the same flags;
and CuTe DSL's original run beside the port, which needs NVSHMEM (its instructions were
compared, [above](#comparing-the-examples-instructions-with-cute-dsls)).

A validation pass of the commit with these tests (999ff24, `scripts/gpu-validate.sh` on that
pair) passed: the 5 multicast tests, the 11 Hopper device tests and all 2,082 tests of the
workspace.

### Results on an RTX PRO 4000 Blackwell

An sm_120 card (driver 595.112, CUDA 12.8, LLVM 22), on 2026-12-01. The workspace's tests with
the `cuda` feature: 2,123 passed and none failed; the Hopper and datacenter-Blackwell device
tests skip on it.

It was also the first run of the simulator against an sm_120 device
(`CUTE_RS_CROSSCHECK_GPU`, all the core package's tests, on the code as it was before the fix
below): 18,666 of 19,339 kernel runs gave the simulator's buffers exactly, 672 differed, 1
failed to launch (a kernel oversized on purpose) and 2,922 were skipped for instructions the
card lacks. One kernel never returns on the device, as on the H100: `no_back_pressure` of
`tests/schedules.rs`, whose pipeline is wrong on purpose and which the simulator completes
under its default schedule. The comparison had no time limit then, so the two tests that
launch it were stopped by hand. Test for test against the B200 and H100 runs, the differences are of
the known kinds (approximate functions, fused multiply-adds, sums whose order is not fixed,
kernels that are racy on purpose, the compiler-pattern reproducers) but for one.

One fault in the simulator was found and fixed: the sparse block-scaled warp MMA
(`mma.sp.sync` with `.block_scale`), an sm_120 instruction that had not run on a device. The
simulator read the sparsity metadata where the 16-bit sparse MMA has it. The device reads the
field of chunk `c` (0 to 15; a chunk is four 8-bit elements or eight FP4 values) of row `r`
from lane `4 (r mod 8) + r / 8 + 2 (c / 8)`, nibble `c mod 8`: in each group of four lanes,
lane 0 holds the first eight fields of row g, lane 1 those of row g + 8, and lanes 2 and 3
the last eight of the two rows. A probe that flips one field at a time gave the rule
(`tests/gpu_sm120_mma.rs`), and with it the three kernels of `tests/prims_mma.rs` are the
device's bit for bit, where nearly every value differed. The A and B fragments, the expansion
of the kept elements and the scale factors were right, and the block-scaled warp MMAs that
are not sparse agreed before any change. Not probed: sparsity selectors other than 0, which
cute-rs refuses.

`elect.sync` was checked on this card too
([above](#speed-of-the-blackwell-kernels-on-a-b200)).

## Testing the tests

On the layout code, the tests fail on, or hang on, 93 of 116 sampled changes that compile, and
on the simulator 51 of 67. Tests were then added for most of the rest, as described below.

This was measured with [cargo-mutants](https://mutants.rs), which makes one small change to
the source at a time (an operator swapped, a function body replaced by a constant) and runs
the tests.

* The layout code: a one-in-twelve sample spread across `src/layout/` (148 changes), run
  against the unit tests and `tests/layout_extras.rs`. 32 did not compile; of the other 116
  the tests failed on 83, hung on 10 and still passed on 23. Tests were then added for 21 of
  those 23, each checked to fail with its change applied; the other two changes cannot alter
  any result. An earlier block of 178 changes, all in `src/layout/basis.rs`, left 17
  undetected, nearly all in `Ratio`, which had no test of its own and now has.
* The simulator: a one-in-a-hundred sample spread across `src/sim/` (70 changes, 3 of which
  did not compile), run against the whole test suite. The tests failed on 51 of the 67 and
  still passed on 16. The run also made 18 changes that drop a field from an error report (its
  source location, block or step count), and 10 of those went unnoticed. Tests were added for
  23 of these 26; the other three cannot alter any result.
* The atoms have not been sampled this way.

```bash
cargo install cargo-mutants
cargo mutants -p cute-rs --file 'src/layout/**/*.rs' --sharding round-robin --shard 0/12 -- --lib --test layout_extras
```
