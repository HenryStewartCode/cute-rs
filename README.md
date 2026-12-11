# cute-rs

[![CI](https://github.com/HenryStewartCode/cute-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/HenryStewartCode/cute-rs/actions/workflows/ci.yml)

**Find the bugs in a GPU kernel on a laptop, before it runs on a GPU.**

cute-rs is a Rust library for writing kernels for NVIDIA GPUs, with a simulator that runs
them on the CPU and checks them as they run. The simulator reports what a GPU keeps to
itself: a shared-memory race, a read before an asynchronous copy has finished, an access out
of bounds or misaligned, a barrier that can never complete. Each report names the line of
your Rust source. The same kernel then compiles to PTX and runs on the GPU.

Its building blocks are those of NVIDIA's
[CuTe](https://github.com/NVIDIA/cutlass/tree/main/include/cute), the layout and tensor
library at the core of CUTLASS, and of CuTe DSL, its Python form.

> **Experimental, and mostly machine-written.** Nearly all of cute-rs was written by an AI
> model (Anthropic's Claude, through Claude Code), directed by one person. At about 316,000
> lines of Rust it is more than anyone has read line by line, so judge it by what it has been
> checked against, not by its size: [How far to trust it](#how-far-to-trust-it) says what
> that is, and what is still unchecked. There is no release yet, and the interface may still
> change. Reviews and bug reports are welcome.

## A mistake a GPU can hide

[`examples/missing_wait.rs`](examples/missing_wait.rs) stages data through shared memory with
`cp.async`, an asynchronous copy, and each thread then reads a value that another thread
copied. The example builds the kernel twice, with and without the call that waits for the
copies:

```rust
copy(&tiled, &thr.partition_s(&src), &thr.partition_d(&smem));
cp_async_commit_group();
if wait {
    cp_async_wait_group(0);
}
sync_threads();

// The next thread's first value.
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
and `simulate_all_orders` tries other thread schedules as well.

## Try it

The simulator needs only a current stable Rust: no GPU, no CUDA and no LLVM. cute-rs has no
third-party dependencies, and the first build of a demo takes about half a minute on a
laptop.

```bash
git clone https://github.com/HenryStewartCode/cute-rs
cd cute-rs
cargo run --example missing_wait      # the report above
cargo run --example prove_gemm        # a matrix multiply checked for every input (below)
cargo run --example elementwise_add   # NVIDIA's first CuTe DSL tutorial, on the simulator
```

## What a kernel looks like

A kernel is a Rust closure. Building it records what each thread does, and the result can be
simulated, compiled, or both:

```rust
use cute_rs::prelude::*;

const N: usize = 1024;

let kernel = Kernel::builder("scale").block_dim([256, 1, 1]).build(|| {
    let x = global_parameter_tensor::<f32>("x", Layout::col_major(N));
    let y = global_parameter_tensor::<f32>("y", Layout::col_major(N));
    let i = block_idx().x * 256 + thread_idx().x;
    y.store(i, x.load(i) * 2.0);
});

// Run it on the CPU, with every access checked.
let mut args = vec![KernelArg::f32((0..N).map(|i| i as f32).collect()), KernelArg::f32(vec![0.0; N])];
kernel.simulate(LaunchConfig::new([4, 1, 1], [256, 1, 1]), &mut args).unwrap();
assert_eq!(args[1].as_f32()[10], 20.0);

// The same kernel as MLIR, one step before PTX.
println!("{}", kernel.to_mlir());
```

Real kernels are written with CuTe's parts: hierarchical layouts and their algebra, tensors
over global, shared and register memory, and copy and matrix-multiply (MMA) atoms tiled
across threads. [`examples/tensorop_gemm.rs`](examples/tensorop_gemm.rs) is a complete
tensor-core matrix multiply written that way.

## One run that covers every input

The simulator can also follow how each output is computed from the inputs, and then one run
speaks for every input at that size. [`examples/prove_gemm.rs`](examples/prove_gemm.rs)
shows that a small matrix multiply (GEMM) writes each element of `c` once and sums exactly
the right products, and catches a version that stops one k-block early:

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

## What is in it

cute-rs is for people who write CUDA kernels by hand and want them checked before they reach
a GPU, and for people who know CuTe and want it in Rust.

* **The simulator**, which checks every access of every thread, can repeat the run under
  other thread schedules, and names the source line of what it finds.
* **A code generator** that writes a kernel as MLIR in upstream dialects, which a stock
  `mlir-opt` lowers to PTX. No CUDA toolkit is needed.
* **A launcher** that runs the PTX on a GPU through the CUDA driver (the `cuda` feature).
* **The instructions of four GPU generations**: Ampere and Ada (`mma.sync`, `cp.async`,
  `ldmatrix`), Hopper (TMA, `wgmma`, clusters, `mbarrier` pipelines), and datacenter and
  consumer Blackwell (`tcgen05` with tensor memory, block-scaled formats).
* **CuTe DSL's API**: a counterpart for each feature of CuTe DSL 4.8.1 except three left out
  by design. [The mapping](docs/cutedsl-mapping.md) lists them one by one.
* **59 examples**, most of them ports of NVIDIA's CuTe and CuTe DSL examples, among them a
  matrix multiply for each generation and Hopper attention.
* **Ports of [FlashInfer](https://github.com/flashinfer-ai/flashinfer)'s** attention,
  sampling and normalization kernels, in a separate crate ([`flashinfer/`](flashinfer)).

## How far to trust it

Having a feature is not the same as having it right. The strongest evidence is where cute-rs
was run beside something written independently of it:

| What | Compared with | Result |
| --- | --- | --- |
| The layout algebra | CuTe DSL 4.8.1, on 41,000 random calls | No call gets a different answer |
| Which thread holds which element | CuTe DSL 4.8.1, on 9,604 cases over five architectures | No case differs |
| The results the examples compute | CuTe DSL's builds of the same examples, on the same inputs and GPU | Identical bit for bit in 87 of 94 runs on an RTX 2000 Ada, 194 of 221 on an H100 and 51 of 51 on a B200; the rest differ in rounding, for known reasons |
| The speed of the matrix-multiply and attention ports | The same builds | Level or faster on an RTX 2000 Ada and an H100; within 6% on a B200 |
| The simulator | Real GPUs, running each kernel the test suite simulates | The same bytes in 20,161 of 21,132 runs on a B200 and 19,312 of 20,206 on an H100; the results say what the rest are |
| The simulator, on kernels nobody wrote | 21,000 random kernels on two GPUs | Five faults found in the simulator and fixed; every value that still differs has a known cause |
| The FlashInfer ports | FlashInfer itself, on the same inputs and GPU | All 1,092 outputs agree within the rule stated for each, 584 of them bit for bit |

The GPU families it has run on:

| GPU family | Tested on | Status |
| --- | --- | --- |
| Ampere and Ada (SM80, SM89) | an RTX 2000 Ada | The full GPU suite passes |
| Consumer Blackwell (SM120) | an RTX 5090, an RTX PRO 4000 Blackwell | The full GPU suite passes |
| Hopper (SM90) | H100s | The Hopper device tests pass |
| Datacenter Blackwell (SM100) | B200s | The Blackwell device tests pass |
| Blackwell Ultra and Rubin (SM103, SM107) | nothing | Never run. Checked by the simulator, and SM103 by NVIDIA's assembler |

What that leaves:

* Everything not in the first table rests on the project's own tests (the suite has nearly
  2,000), written together with the code they test. That is weaker evidence: three faults in
  the FlashInfer ports had passed those tests and were found only by the comparison.
* GPU runs are made by hand on rented machines, the latest on 1 December 2026. The checks
  that run on every commit use the simulator, MLIR and PTX, not a GPU.
* Nobody outside the project has reviewed it yet.

[docs/evidence.md](docs/evidence.md) has every comparison in full, and
[docs/testing.md](docs/testing.md) the methods and the results of each GPU run.

### Found along the way

Comparing the simulator with real GPUs also turned up nine instruction patterns where the
GPU's result is not the simulator's because of what the compilers after cute-rs made of the
PTX (NVIDIA's compiler, or once LLVM), not because of the kernel. In six of them the result
contradicts the PTX specification. [docs/toolchain-quirks.md](docs/toolchain-quirks.md) has
each pattern, the PTX files and a test that runs them.

### Known gaps

* On a B200, two of the matrix-multiply ports are 2 to 6% slower than CuTe DSL's builds, and
  the cause is not known.
* The simulator's rule for how a B200 rounds one family of 4-bit formats (FP4 block-scaled
  MMAs) is not exact: some results are one unit in the last place off.
* The Hopper matrix-multiply ports follow NVIDIA's examples in a barrier pattern that the
  simulator's race detector reports under some schedules. It ran correctly on an H100.
* There is no release on crates.io yet.

[docs/evidence.md](docs/evidence.md#known-gaps) has the rest, and
[docs/limitations.md](docs/limitations.md) each feature's smaller gaps.

## Using it in your own project

```toml
[dependencies]
cute-rs = { git = "https://github.com/HenryStewartCode/cute-rs" }
```

In code the library is `cute_rs`. What you need depends on how far you go:

| To | You need |
| --- | --- |
| Simulate, check and print MLIR | A current stable Rust (edition 2024). It is built and tested with Rust 1.99; older releases have not been tried |
| Compile to PTX | `mlir-opt` from an LLVM with the NVPTX backend. LLVM 22 or newer is recommended (some Hopper and Blackwell kernels need it; 21 works for the rest). On macOS `brew install llvm`; on Debian or Ubuntu the `mlir-<version>-tools` package from apt.llvm.org. Set `CUTE_MLIR_OPT` if it is not found on its own |
| Run on a GPU | Linux, an NVIDIA driver and an SM80 or newer GPU, with the `cuda` feature. `libcuda` is loaded at run time, so building needs no CUDA installation |

```bash
cargo run --example run_on_gpu --features cuda   # compile a tensor-core GEMM, run it on a GPU, check it
cargo test                                       # the simulator, MLIR and PTX tests (most of an hour)
```

## Examples

[docs/examples.md](docs/examples.md) describes all 59. A few places to start:

| Example | What it shows |
|---|---|
| [`missing_wait`](examples/missing_wait.rs) | The simulator finding a `cp.async` copy that is read without `cp_async_wait_group`. |
| [`prove_gemm`](examples/prove_gemm.rs) | A symbolic run: a small GEMM shown right for every input, and a faulty one refuted. |
| [`elementwise_add`](examples/elementwise_add.rs) | CuTe DSL's first tutorial: a naive kernel, then a tiled one with vector copies. |
| [`single_warp_pipeline`](examples/single_warp_pipeline.rs) | The kernel this project started from: one warp and a double-buffered `cp.async` pipeline. |
| [`tensorop_gemm`](examples/tensorop_gemm.rs) | An SM80 tensor-core GEMM: `mma.sync`, a `cp.async` pipeline and `ldmatrix`. |
| [`tma_copy`](examples/tma_copy.rs) | CuTe DSL's TMA tutorial: a TMA load and a TMA store over one shared-memory layout. |
| [`hopper_gemm`](examples/hopper_gemm.rs) | CuTe DSL's Hopper dense GEMM: TMA loads, clusters and warpgroup MMAs. |
| [`blackwell_fp16_gemm`](examples/blackwell_fp16_gemm.rs) | CuTe DSL's Blackwell tutorial GEMM: tcgen05 MMAs with the accumulator in tensor memory. |
| [`run_on_gpu`](examples/run_on_gpu.rs) | Compiles the tensor-core GEMM, runs it on a real GPU and checks it (needs `--features cuda`). |

## How it works

A kernel is a Rust closure passed to `Kernel::build`. Running the closure records the kernel
as an intermediate representation; layouts, tilings and atoms are worked out while it runs,
the way C++ CuTe works them out at compile time. From that one representation:

1. a **validator** checks it against the target architecture;
2. the **simulator** runs it on the CPU, thread by thread, and checks every access;
3. the **MLIR emitter** writes it in upstream dialects, which `mlir-opt` lowers to PTX;
4. the **CUDA launcher** (the `cuda` feature) loads the PTX and runs it on the device.

[docs/how-it-works.md](docs/how-it-works.md) goes through each step. To read the code, good
places to start are [`src/layout/layout.rs`](src/layout/layout.rs) (the layout algebra, the
part most directly comparable with CuTe), [`src/sim/`](src/sim) (the simulator) and
[`src/backend/mlir.rs`](src/backend/mlir.rs) (code generation).
[docs/crate-layout.md](docs/crate-layout.md) maps the rest.

## Documentation

| | |
|---|---|
| [How it works](docs/how-it-works.md) | Kernel arguments, the builder, the simulator and the code generator |
| [Symbolic runs](docs/verification.md) | What `Kernel::prove` establishes for every input at a fixed size, and what it does not |
| [CuTe DSL to cute-rs](docs/cutedsl-mapping.md) | CuTe DSL's features and their cute-rs counterparts: start here if you know CuTe DSL |
| [Examples](docs/examples.md) | What each example shows |
| [What has been checked](docs/evidence.md) | Every comparison with CuTe DSL, FlashInfer and real GPUs, what rests on the project's own tests, the known gaps and the size of each part |
| [Testing](docs/testing.md) | How to run the tests, what each suite covers, and the results of each GPU run |
| [Toolchain quirks](docs/toolchain-quirks.md) | Nine patterns where the device's result is not the simulator's because of the compilers, six of them against the PTX specification, with reproducers |
| [Limitations](docs/limitations.md) | Each feature's known gaps |
| [Compile options](docs/compile-options.md) | Optimization levels, line information, option strings and environment variables |
| [Runtime and interop](docs/runtime.md) | Streams, graphs, export to C, TVM-FFI, JAX, external functions and host tensors |
| [Hopper](docs/hopper.md) | TMA, warpgroup MMAs, distributed shared memory and the pipelines |
| [Blackwell and Rubin](docs/blackwell.md) | tcgen05 MMAs, tensor memory, CTA pairs, cluster launch control and block scaling |
| [The primitives layer](docs/primitives.md) | Typed descriptors and the instruction-level API |
| [cute_ext](docs/cute-ext.md) | The experimental extension layer |
| [Layout of the crate](docs/crate-layout.md) | Where things are in `src/` |

## Feedback

If you know CuTe, CUTLASS or CUDA and something here looks wrong, please open an issue. A
kernel that the simulator accepts and a GPU does not, or a call that CuTe DSL answers
differently, is exactly the kind of report that is wanted.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

The precise `cute_rs::math` expansions in `src/math/` are ported from FreeBSD's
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
