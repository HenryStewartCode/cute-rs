# cute-rs

[![CI](https://github.com/HenryStewartCode/cute-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/HenryStewartCode/cute-rs/actions/workflows/ci.yml)

**Find the bugs in a GPU kernel on a laptop, before it runs on a GPU.**

cute-rs is a Rust library for writing GPU kernels with the building blocks of NVIDIA's
[CuTe](https://github.com/NVIDIA/cutlass/tree/main/include/cute) and CuTe DSL, with a
simulator that runs those kernels on the CPU and checks them as it goes. It reports what a GPU
keeps to itself: a shared-memory race, a read before an asynchronous copy has finished, an
access out of bounds or misaligned, a barrier that can never complete. Each report names the
Rust source line. The same kernel then compiles to PTX and runs on an NVIDIA GPU.

> **Experimental, and mostly machine-written.** Nearly all of cute-rs was written by an AI
> model (Anthropic's Claude, through Claude Code), directed by one person. At about 305,000
> lines of Rust it is more than anyone has read line by line, so judge it by what it has been
> checked against, not by its size. [What has been checked](#what-has-been-checked) lists the
> comparisons with NVIDIA's CuTe DSL, with FlashInfer and with real GPUs, and what has not
> been checked. Reviews and bug reports are welcome.

## A mistake a GPU can hide

[`examples/missing_wait.rs`](examples/missing_wait.rs) stages data through shared memory with
`cp.async`, and each thread then reads a value that another thread copied. One call is left
out:

```rust
copy(&tiled, &thr.partition_s(&src), &thr.partition_d(&smem));
cp_async_commit_group();
// cp_async_wait_group(0);        <- left out
sync_threads();
let i = (t + 1) % 32 * 4;
dst.store(i, smem.load(i));
```

```text
$ cargo run --example missing_wait
Without cp_async_wait_group, copies completing as late as they may (the default):
  examples/missing_wait.rs:40:27: block (0,0,0) thread (0,0,0): reads smem0[4] while a cp.async is still writing it (missing cp_async_wait_group?)

The same kernel, copies completing at once:
  no error, and the output is right

With the wait, under every schedule and both ways of completing copies:
  no error, and the output is right
```

The second run is why this kind of mistake costs so much to find. When the copy happens to
finish in time, the kernel gives the right answer, so a run that passes proves little. The
simulator completes each copy as late as the kernel allows, which finds the read every time,
and `simulate_all_orders` tries other thread schedules as well. None of it needs a GPU or a
CUDA installation.

## A statement for every input

The simulator can also follow how each output is computed from the inputs, and then one run
speaks for every input at that size. [`examples/prove_gemm.rs`](examples/prove_gemm.rs)
shows that a small GEMM writes each element of `c` once and sums exactly the right products,
and catches a version that stops one k-block early:

```text
$ cargo run --example prove_gemm
The GEMM:
  no branch, loop bound, address, mask or barrier depends on the input data
  `c` (256 Float32): 256 written once
each element of `c` is written exactly once
every element of `c` (256) is, read as a real number, the sum of exactly the products specified (8192 in all), each once, and nothing else; summation order and rounding are not part of this statement

The same GEMM stopping one k-block early:
refuted: `c`[0]: expected the sum of 32 products, but 8 of them are missing: a[24]*b[384], a[25]*b[400], a[26]*b[416], a[27]*b[432] and 4 more
  last written by `store` at examples/prove_gemm.rs:46:11, block (0,0,0) thread (0,0,0)
```

(The output is shortened here.) This is a symbolic run of one path, at fixed sizes, under
the simulator's model of each instruction. It says which products are summed, not how the
sum rounds, and nothing about the compiler or the GPU that run the kernel afterwards. A
kernel whose branches or addresses depend on its data is reported as outside the method, not
proved. [docs/verification.md](docs/verification.md) lists exactly what is and is not
established.

## What it is

You write GPU kernels as ordinary Rust, using the same building blocks as NVIDIA's
[CuTe](https://github.com/NVIDIA/cutlass/tree/main/include/cute) and CuTe DSL: hierarchical
layouts and their algebra, tensors over global, shared and register memory, and copy and
MMA atoms tiled across threads. A built kernel can be

* **simulated on the CPU** by a checking simulator, which reports shared-memory races,
  missing waits, out-of-bounds and misaligned accesses and barriers that cannot complete,
  each with the Rust source line;
* **lowered to MLIR** using only upstream dialects;
* **compiled to PTX** with a stock `mlir-opt` (no CUDA toolkit needed);
* **run on an NVIDIA GPU** through the CUDA driver API (the `cuda` feature).

```rust
use cute::prelude::*;

const N: usize = 1024;

let kernel = Kernel::builder("scale").block_dim([256, 1, 1]).build(|| {
    let x = param_tensor::<f32>("x", Layout::col_major(N));
    let y = param_tensor::<f32>("y", Layout::col_major(N));
    let i = block_idx().x * 256 + thread_idx().x;
    y.store(i, x.load(i) * 2.0);
});

let mut args = vec![KernelArg::f32((0..N).map(|i| i as f32).collect()), KernelArg::f32(vec![0.0; N])];
kernel.simulate(LaunchConfig::new([4, 1, 1], [256, 1, 1]), &mut args).unwrap();
assert_eq!(args[1].as_f32()[10], 20.0);

println!("{}", kernel.to_mlir());
```

cute-rs follows the API of CuTe DSL 4.8.1; [the mapping](docs/cutedsl-mapping.md) lists each
feature and its counterpart. How closely it behaves like CuTe DSL is known only where the two
have been run side by side: the layout algebra, the atoms, the tile schedulers, and the
instructions and outputs of the example kernels. [What has been checked](#what-has-been-checked) has those numbers, the
runs on real GPUs, and the parts that rest on cute-rs's own tests alone.

## Getting started

You need:

* Rust 1.88 or newer (edition 2024).
* To produce PTX: `mlir-opt` from an LLVM with the NVPTX backend. LLVM 22 or newer is
  recommended (some Hopper and Blackwell kernels need it; 21 works for the rest). On macOS
  `brew install llvm`; on Debian or Ubuntu the `mlir-<version>-tools` package from
  apt.llvm.org. Set `CUTE_MLIR_OPT` if it is not found on its own.
* To run on a GPU: Linux, an NVIDIA driver and an SM80 or newer GPU. `libcuda` is loaded at
  run time, so building needs no CUDA installation.

```bash
cargo test                                        # the simulator, MLIR and PTX tests
cargo run --example missing_wait                  # the simulator finding a missing wait
cargo run --example prove_gemm                    # a GEMM shown right for every input
cargo run --example elementwise_add               # an example, on the simulator
cargo run --example run_on_gpu --features cuda    # the same pipeline on a real GPU
```

To use it from another crate (the library is called `cute`):

```toml
[dependencies]
cute-rs = { git = "https://github.com/HenryStewartCode/cute-rs" }
```

## What has been checked

cute-rs has a counterpart for each feature of CuTe DSL 4.8.1 except three left out by design:
the `frontend-next` tracing frontend, and `cute-ext`'s compiler pipeline and entry points
(cute-rs builds kernels from Rust closures instead).
[docs/cutedsl-mapping.md](docs/cutedsl-mapping.md) lists them one by one. Having a counterpart
is not the same as being right, and how well each part has been checked varies. This section
says how. [docs/testing.md](docs/testing.md) has the methods and the full results.

### Against things written independently of cute-rs

| What | Compared with | Result |
| --- | --- | --- |
| The layout algebra | CuTe DSL 4.8.1, on 41,000 seeded random calls over two seeds ([`cutedsl-check/`](cutedsl-check)) | No call gets a different answer: 36,945 identical character for character, 3,121 refused by both, and the rest refused by one side for a stated reason. Negative strides, scaled-basis strides and runtime sizes show no difference either. [Details](docs/testing.md#checking-the-layout-algebra-against-cute-dsl) |
| Atoms and partitioning: which thread holds which element | CuTe DSL 4.8.1, on 9,604 cases over five architectures | 8,823 identical and 549 refused by both; none differs. The last differences were the form of a sparse operand, now CuTe DSL's, and a tensor-memory placement that a B200 settled: CuTe DSL's is the one that runs, and cute-rs now takes it. cute-rs refuses 5 that CuTe DSL accepts. TMA atoms (1,112 lines) and descriptor fragments (743) show no difference. [Details](docs/testing.md#checking-atoms-and-partitioning-against-cute-dsl) |
| The special instructions the examples emit | CuTe DSL 4.8.1's PTX for the same examples: 56 kernels on five architectures, and the six pipeline classes | 19 kernels agree and 13 differ only in spelling or block order. The other 24 were read one by one and no fault was found. The pipeline classes emit the same instructions. [Details](docs/testing.md#comparing-the-examples-instructions-with-cute-dsls) |
| The tile schedulers | CuTe DSL 4.8.1, on host configurations and on runs on an Ada GPU and an H100 | The static scheduler agrees on all 1,320 lines after one fix, the grouped scheduler on all 216. The CLC scheduler differs only where cute-rs departs from CuTe DSL on purpose. [Details](docs/testing.md#tile-schedulers) |
| The numbers the examples compute | CuTe DSL 4.8.1's builds of the same examples, on the same inputs and GPU | On an RTX 2000 Ada, 87 of 94 runs identical bit for bit; on an H100, 194 of 221. The rest differ in rounding for known reasons. Two faults in the ports were found and fixed. On a B200, all 51 runs of four Blackwell examples are identical. [Details](docs/testing.md#comparing-the-examples-outputs-with-cute-dsls) |
| The FlashInfer ports ([`flashinfer/`](flashinfer)) | FlashInfer itself, on the same inputs, on an SM89 GPU ([`flashinfer-check/`](flashinfer-check)) | All 1,092 outputs agree within the rule stated for each, 584 of them bit for bit. Three faults in the ports were found and fixed. [Details](docs/testing.md#checking-the-flashinfer-ports-against-flashinfer) |
| The simulator | Real GPUs: each kernel the test suite simulates is also run on the device | On a B200, 19,883 of 20,591 kernel runs give the simulator's bytes exactly; on an H100, 19,281 of 20,173; on an sm_120 card, 18,666 of 19,339. The B200 and sm_120 runs found errors in the simulator, all corrected. [Details](docs/testing.md#checking-the-simulator-against-a-gpu) |
| The simulator, on kernels nobody wrote | 9,000 seeded random kernels on an RTX 2000 Ada and 12,000 on an H100 | Five faults found in the simulator, all on the Ada, and fixed. Every value that still differs has a known cause. [Details](docs/testing.md#random-kernels). [Nine patterns where the device's result is not the simulator's because of the compiler chain (the driver's compiler or LLVM), six of them against the PTX ISA's text, with reproducers](docs/toolchain-quirks.md) |
| The simulator's tensor-core model | The `mma.sync`, `wgmma` and `tcgen05` results saved from those runs | One fitted rule, with parameters per GPU, reproduces every `mma.sync` value of the Ada's run and every `mma.sync` and `wgmma` value of the H100's (6.8 million `wgmma` values), and every `tcgen05` value of a B200's (14.7 million). [Details](docs/testing.md#the-tensor-core-model) |
| The generated PTX | NVIDIA's assembler, `ptxas` | It assembles for every target architecture except SM107, which no released CUDA toolkit assembles yet. |

### On real GPUs

| Architecture | Hardware tested | Status |
| --- | --- | --- |
| SM80 / SM89 (Ampere, Ada) | an SM89 GPU | The full GPU suite passes |
| SM120 (consumer Blackwell) | RTX 5090, RTX PRO 4000 Blackwell | The full GPU suite passes, including TMA, the SM120 MMAs and the block-scaled warp MMAs ([details](docs/testing.md#results-on-an-rtx-pro-4000-blackwell)) |
| SM90 (Hopper) | H100 | The Hopper device tests pass: the WGMMA GEMMs with clusters, every major mode, Float16, BFloat16, FP8 and 8-bit integers, the persistent GEMM and the FMHA forward ([details](docs/testing.md#results-on-an-h100)); multicast memory on a pair of H100s |
| SM100 (datacenter Blackwell) | B200 | The Blackwell device tests pass (tcgen05 GEMMs with and without CTA pairs, mixed-input, NVFP4, custom epilogues, task scheduling), as does a 200-launch stress test of each ([details](docs/testing.md#results-on-a-b200)) |
| SM103 / SM107 (Blackwell Ultra, Rubin) | none | Never run. Checked by the simulator and `ptxas` only (SM107 by the simulator only) |

The device tests compare each kernel's output with a CPU reference. `scripts/gpu-validate.sh`
does a whole validation pass on a GPU machine in one go (it installs Rust and `mlir-opt`, runs
the architecture's suite, then the full suite, then the timings, and packs the results), and
`scripts/pod-run.sh` drives it on a rented machine over SSH.

Speed: on an RTX 2000 Ada the Ampere tensor-core GEMM, and on an H100 the Hopper GEMMs and the
FMHA, run level with CuTe DSL's builds of the originals, and the H100 GEMM at its larger tile
level with cuBLAS ([details](docs/testing.md#speed)). One exception, when measured, was the
FP8 GELU GEMM with the erf activation (see Known gaps). On a B200 the tutorial
tcgen05 GEMMs are level too and the `cute_ext` persistent GEMM is within about 10%; the dense
GEMM example is slower (see Known gaps).

### By its own tests only

The other tests, about 1,850 of them, were written together with the code they test. They
compare kernels with CPU references and `cute::math` with a double-double reference, and they
catch regressions, but they are weaker evidence than the comparisons above: the three faults
in the FlashInfer ports had passed them. In particular:

* Whether a feature behaves as CuTe DSL's does has been judged from CuTe DSL's documentation
  and examples, not by running the two side by side, everywhere except the comparisons in the
  table above.
* `hopper_fp8_gelu_persistent_gemm` with the erf GELU was about five times slower on an H100
  than CuTe DSL's build of the original, because of the library's `math::erf`. That function
  has been rewritten at about a quarter of the cost, but the kernel has not been timed on an
  H100 since. With the polynomial GELU the two builds are level.
* Multicast memory (`MulticastGroup`) has run on one pair of NVLink-connected H100s
  ([details](docs/testing.md#multicast-memory-on-two-h100s)). Groups of more than two GPUs
  and the FP8 forms have not run, and CuTe DSL's original all-reduce was not run beside the
  port.
* The JAX (`xla_ffi`) and TVM-FFI bindings have been called through the real libraries with
  one version of each (jax 0.12.1, apache-tvm-ffi 0.1.16) on one GPU
  ([scripts/bindings-check](scripts/bindings-check)), where XLA was also seen to record the
  call in a CUDA graph. Other versions are untried.

### Known gaps

* On a B200 the port of the dense tcgen05 GEMM example is 23 to 45% slower than CuTe DSL's
  build of it (8192 x 8192 x 8192, Float16). The gap is in one CTA's main loop and grows as
  the tile shrinks. A cause was found in the machine code afterwards (how the one issuing
  thread is chosen) and changed, but it has not been timed on a B200 since, and the Hopper
  and Blackwell device tests have not been rerun with the change
  ([docs/testing.md](docs/testing.md#speed-of-the-blackwell-kernels-on-a-b200)).
* The Hopper GEMM ports hand a stage back to a peer CTA with a CTA-scope `mbarrier` arrive, as
  CuTe DSL's examples do. By the PTX memory model that is too weak, and the simulator's race
  detector reports it under some schedules, though it is what NVIDIA ships and it ran
  correctly on the device. The cluster-scope arrive is one field away and 12 to 15% slower.
* A CTA pair's block-scaled MMA with M = 128: the library now lays out B's scale factors
  where a B200 was seen to read them, and such a GEMM gives the reference in the simulator,
  but no kernel staged this way has run on a B200 yet.
* The JIT disk cache refuses a directory other users can write to, which includes network
  volumes that report mode 777; point `CUTE_RS_CACHE_DIR` at local disk there.
* With sizes known only at run time, cute-rs writes some layouts in another form than CuTe DSL
  (it merges and drops modes it can prove). The function is the same
  ([docs/limitations.md](docs/limitations.md)).

[docs/limitations.md](docs/limitations.md) lists each feature's smaller gaps.

## Size, and where to start reading

| Part | Lines of Rust |
| --- | ---: |
| The library, `src/` | 148,000 |
| Its tests, `tests/` | 93,000 |
| The examples, `examples/` | 25,000 |
| The FlashInfer ports and their check, `flashinfer/` and `flashinfer-check/` | 33,000 |
| The comparison with CuTe DSL, `cutedsl-check/` | 5,000 |
| All tracked `.rs` files | 305,000 |

The figures are `wc -l` over the tracked `.rs` files (`git ls-files '*.rs'`) on 29 November
2026, comments, blank lines and tests included. The public history starts with one large
commit because the project was developed in a private repository and first published, as a
snapshot, on 24 November 2026.

To see what the simulator does, run the two demos above,
[`missing_wait`](examples/missing_wait.rs) and [`prove_gemm`](examples/prove_gemm.rs), and
read [docs/verification.md](docs/verification.md) for what a symbolic run does and does not
establish. In the code, good places to start are [`src/layout/layout.rs`](src/layout/layout.rs)
(the layout algebra, the part most directly comparable with CuTe),
[`examples/tensorop_gemm.rs`](examples/tensorop_gemm.rs) (a complete tensor-core kernel),
[`src/sim/`](src/sim) (the simulator) and [`src/backend/mlir.rs`](src/backend/mlir.rs) (code
generation). [docs/crate-layout.md](docs/crate-layout.md) maps the rest.

If you know CuTe, CUTLASS or CUDA and something here looks wrong, please open an issue. A
kernel that the simulator accepts and a GPU does not, or a call that CuTe DSL answers
differently, is exactly the kind of report that is wanted.

## Examples

There are 59 examples in [`examples/`](examples); [docs/examples.md](docs/examples.md)
describes them all. A few places to start:

| Example | What it shows |
|---|---|
| [`missing_wait`](examples/missing_wait.rs) | The simulator finding a `cp.async` copy that is read without `cp_async_wait_group`. |
| [`prove_gemm`](examples/prove_gemm.rs) | A symbolic run: a small GEMM shown right for every input, and a faulty one refuted. |
| [`prove_blackwell_gemm`](examples/prove_blackwell_gemm.rs) | The same for Blackwell tcgen05 GEMMs, one of them on a CTA pair. |
| [`elementwise_add`](examples/elementwise_add.rs) | CuTe DSL's first tutorial: a naive kernel, then a tiled one with vector copies. |
| [`sgemm`](examples/sgemm.rs) | CuTe's `sgemm_2`: a GEMM with tiled copies into shared memory and no tensor cores. |
| [`tensorop_gemm`](examples/tensorop_gemm.rs) | An SM80 tensor-core GEMM: `mma.sync`, a `cp.async` pipeline and `ldmatrix`. |
| [`single_warp_pipeline`](examples/single_warp_pipeline.rs) | The kernel this project started from: one warp and a double-buffered `cp.async` pipeline. |
| [`tma_copy`](examples/tma_copy.rs) | CuTe DSL's TMA tutorial: a TMA load and a TMA store over one shared-memory layout. |
| [`hopper_gemm`](examples/hopper_gemm.rs) | CuTe DSL's Hopper dense GEMM: TMA loads, clusters and warpgroup MMAs. |
| [`blackwell_fp16_gemm`](examples/blackwell_fp16_gemm.rs) | CuTe DSL's Blackwell tutorial GEMM: tcgen05 MMAs with the accumulator in tensor memory. |
| [`run_on_gpu`](examples/run_on_gpu.rs) | Compiles the tensor-core GEMM, runs it on a real GPU and checks it (needs `--features cuda`). |

The newest ports are of CuTe DSL's three Hopper examples that had none:
[`hopper_fp8_2xacc_gemm`](examples/hopper_fp8_2xacc_gemm.rs),
[`hopper_fp8_gelu_persistent_gemm`](examples/hopper_fp8_gelu_persistent_gemm.rs) and
[`hopper_grouped_gemm`](examples/hopper_grouped_gemm.rs). On an H100 they pass their device
tests, and 30 of their 35 compared outputs are identical to CuTe DSL's; the other five differ
in the rounding of `erf`.

The [`flashinfer/`](flashinfer) crate (`cute-flashinfer`) is a larger body of kernels written
with cute-rs: ports of FlashInfer's attention, sampling and normalization kernels.
[`flashinfer-check/`](flashinfer-check) runs them and FlashInfer itself on the same inputs and
compares the outputs ([results](flashinfer-check/README.md#results)).

## How it works

A kernel is a Rust closure passed to `Kernel::build`. Running the closure records the kernel
as an intermediate representation; layouts, tilings and atoms are worked out while it runs,
the way C++ CuTe works them out at compile time. From that one representation:

1. a **validator** checks it against the target architecture;
2. the **simulator** runs it on the CPU, thread by thread, and checks every access;
3. the **MLIR emitter** writes it in upstream dialects, which `mlir-opt` lowers to PTX;
4. the **CUDA launcher** (the `cuda` feature) loads the PTX and runs it on the device.

[docs/how-it-works.md](docs/how-it-works.md) goes through each step.

## Documentation

| | |
|---|---|
| [How it works](docs/how-it-works.md) | Kernel arguments, the builder, the simulator and the code generator |
| [Symbolic runs](docs/verification.md) | What `Kernel::prove` establishes for every input at a fixed size, and what it does not |
| [CuTe DSL to cute-rs](docs/cutedsl-mapping.md) | CuTe DSL's features and their cute-rs counterparts: start here if you know CuTe DSL |
| [Examples](docs/examples.md) | What each example shows |
| [Compile options](docs/compile-options.md) | Optimization levels, line information, option strings and environment variables |
| [Runtime and interop](docs/runtime.md) | Streams, graphs, export to C, TVM-FFI, JAX, external functions and host tensors |
| [Testing](docs/testing.md) | How to run the tests, what each suite covers, and the comparisons with CuTe DSL, FlashInfer and real GPUs |
| [Toolchain quirks](docs/toolchain-quirks.md) | Nine patterns where the device's result is not the simulator's because of the compiler chain (the driver's compiler or LLVM), six of them against the PTX ISA's text, with reproducers |
| [Hopper](docs/hopper.md) | TMA, warpgroup MMAs, distributed shared memory and the pipelines |
| [Blackwell and Rubin](docs/blackwell.md) | tcgen05 MMAs, tensor memory, CTA pairs, cluster launch control and block scaling |
| [The primitives layer](docs/primitives.md) | Typed descriptors and the instruction-level API |
| [cute_ext](docs/cute-ext.md) | The experimental extension layer |
| [Limitations](docs/limitations.md) | Each feature's known gaps |
| [Layout of the crate](docs/crate-layout.md) | Where things are in `src/` |

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

The precise `cute::math` expansions in `src/math/` are ported from FreeBSD's
msun (Sun's fdlibm). Each of those files keeps Sun Microsystems' permissive
copyright notice, which applies to that code.

Parts of cute-rs are ported from NVIDIA CUTLASS's CuTe C++ library, the
layout code of its CuTe compiler, its `fast_math.h` and its BSD-3-Clause example programs (see
[Third-party code](#third-party-code)). NVIDIA's copyright notices and
BSD-3-Clause license, which apply to that code, are in
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).

cute-rs is an independent project. It is not affiliated with or endorsed by
NVIDIA.

Unless you explicitly state otherwise, any contribution intentionally submitted
for inclusion in the work by you, as defined in the Apache-2.0 license, shall
be dual licensed as above, without any additional terms or conditions.

## Third-party code

Parts of cute-rs port algorithms and tables from NVIDIA's CuTe C++ library
(`include/cute` in CUTLASS 4.8.1), from `include/cutlass/fast_math.h`, from the layout code of its CuTe compiler
(`cutlass_compiler/cutegen`) and from its example programs: the CuTe tutorial
`examples/cute/tutorial/sgemm_2.cu` and the CuTe DSL examples in
`examples/python/CuTeDSL`, which `examples/sgemm.rs`,
`examples/elementwise_add.rs`, `examples/ampere_sgemm.rs`,
`examples/tensorop_gemm.rs` and the other examples port or follow.
All of these are under the BSD-3-Clause license.
[THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) has NVIDIA's copyright
notices and the license text, and lists the files and functions each port
comes from; each file with ported code also says so at its top.

NVIDIA's Python CuTe DSL package, `python/CuTeDSL` in CUTLASS, is under
NVIDIA's EULA rather than BSD-3-Clause. cute-rs took only API names and
semantics from it: no code, docstrings or message text.
