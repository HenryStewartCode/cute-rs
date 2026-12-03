# What has been checked

cute-rs has a counterpart for each feature of CuTe DSL 4.8.1 except three left out by design:
the `frontend-next` tracing frontend, and `cute-ext`'s compiler pipeline and entry points
(cute-rs builds kernels from Rust closures instead).
[cutedsl-mapping.md](cutedsl-mapping.md) lists them one by one. Having a counterpart
is not the same as being right, and how well each part has been checked varies. This page
says how. [testing.md](testing.md) has the methods and the full results.

## Against things written independently of cute-rs

| What | Compared with | Result |
| --- | --- | --- |
| The layout algebra | CuTe DSL 4.8.1, on 41,000 seeded random calls over two seeds ([`cutedsl-check/`](../cutedsl-check)) | No call gets a different answer: 36,945 identical character for character, 3,121 refused by both, and the rest refused by one side for a stated reason. Negative strides, scaled-basis strides and runtime sizes show no difference either. [Details](testing.md#checking-the-layout-algebra-against-cute-dsl) |
| Atoms and partitioning: which thread holds which element | CuTe DSL 4.8.1, on 9,604 cases over five architectures | 8,818 identical and 549 refused by both; none differs. The last differences were the form of a sparse operand, now CuTe DSL's, and a tensor-memory placement that a B200 settled: CuTe DSL's is the one that runs, and cute-rs now takes it. cute-rs refuses 5 that CuTe DSL accepts and a B200 rejects. TMA atoms (1,112 lines) and descriptor fragments (743) show no difference. [Details](testing.md#checking-atoms-and-partitioning-against-cute-dsl) |
| The special instructions the examples emit | CuTe DSL 4.8.1's PTX for the same examples: 56 kernels on five architectures, and the six pipeline classes | 19 kernels agree and 13 differ only in spelling or block order. The other 24 were read one by one and no fault was found. The pipeline classes emit the same instructions. [Details](testing.md#comparing-the-examples-instructions-with-cute-dsls) |
| The tile schedulers | CuTe DSL 4.8.1, on host configurations and on runs on an Ada GPU and an H100 | The static scheduler agrees on all 1,320 lines after one fix, the grouped scheduler on all 216. The CLC scheduler differs only where cute-rs departs from CuTe DSL on purpose. [Details](testing.md#tile-schedulers) |
| The numbers the examples compute | CuTe DSL 4.8.1's builds of the same examples, on the same inputs and GPU | On an RTX 2000 Ada, 87 of 94 runs identical bit for bit; on an H100, 194 of 221. The rest differ in rounding for known reasons. Two faults in the ports were found and fixed. On a B200, all 51 runs of four Blackwell examples are identical. [Details](testing.md#comparing-the-examples-outputs-with-cute-dsls) |
| The FlashInfer ports ([`flashinfer/`](../flashinfer)) | FlashInfer itself, on the same inputs, on an SM89 GPU ([`flashinfer-check/`](../flashinfer-check)) | All 1,092 outputs agree within the rule stated for each, 584 of them bit for bit. Three faults in the ports were found and fixed. [Details](testing.md#checking-the-flashinfer-ports-against-flashinfer) |
| The simulator | Real GPUs: each kernel the test suite simulates is also run on the device | On a B200, 20,161 of 21,132 kernel runs give the simulator's bytes exactly; on an H100, 19,312 of 20,206; on an sm_120 card, 18,666 of 19,339. The B200 and sm_120 runs found errors in the simulator, all corrected. [Details](testing.md#checking-the-simulator-against-a-gpu) |
| The simulator, on kernels nobody wrote | 9,000 seeded random kernels on an RTX 2000 Ada and 12,000 on an H100 | Five faults found in the simulator, all on the Ada, and fixed. Every value that still differs has a known cause. [Details](testing.md#random-kernels). [Nine patterns where the device's result is not the simulator's because of the compiler chain (the driver's compiler or LLVM), six of them against the PTX ISA's text, with reproducers](toolchain-quirks.md) |
| The simulator's tensor-core model | The `mma.sync`, `wgmma` and `tcgen05` results saved from those runs | One fitted rule, with parameters per GPU, reproduces every `mma.sync` value of the Ada's run and every `mma.sync` and `wgmma` value of the H100's (6.8 million `wgmma` values), and every `tcgen05` value of a B200's (14.7 million). [Details](testing.md#the-tensor-core-model) |
| The generated PTX | NVIDIA's assembler, `ptxas` | It assembles for every target architecture except SM107, which no released CUDA toolkit assembles yet. |

## On real GPUs

| Architecture | Hardware tested | Status |
| --- | --- | --- |
| SM80 / SM89 (Ampere, Ada) | an SM89 GPU | The full GPU suite passes |
| SM120 (consumer Blackwell) | RTX 5090, RTX PRO 4000 Blackwell | The full GPU suite passes, including TMA, the SM120 MMAs and the block-scaled warp MMAs ([details](testing.md#results-on-an-rtx-pro-4000-blackwell)) |
| SM90 (Hopper) | H100 | The Hopper device tests pass: the WGMMA GEMMs with clusters, every major mode, Float16, BFloat16, FP8 and 8-bit integers, the persistent GEMM and the FMHA forward ([details](testing.md#results-on-an-h100)); multicast memory on a pair of H100s |
| SM100 (datacenter Blackwell) | B200 | The Blackwell device tests pass (tcgen05 GEMMs with and without CTA pairs, mixed-input, NVFP4, custom epilogues, task scheduling), as does a 200-launch stress test of each ([details](testing.md#results-on-a-b200)) |
| SM103 / SM107 (Blackwell Ultra, Rubin) | none | Never run. Checked by the simulator and `ptxas` only (SM107 by the simulator only) |

The device tests compare each kernel's output with a CPU reference. `scripts/gpu-validate.sh`
does a whole validation pass on a GPU machine in one go (it installs Rust and `mlir-opt`, runs
the architecture's suite, then the full suite, then the timings, and packs the results), and
`scripts/pod-run.sh` drives it on a rented machine over SSH.

Speed: on an RTX 2000 Ada the Ampere tensor-core GEMM, and on an H100 the Hopper GEMMs and the
FMHA, run level with CuTe DSL's builds of the originals or faster, and the H100 GEMM at its
larger tile level with cuBLAS ([details](testing.md#speed)). On a B200 the tutorial
tcgen05 GEMMs are within 5% of CuTe DSL's builds and the dense and `cute_ext` persistent GEMMs
within 6% (see [Known gaps](#known-gaps)).

## By its own tests only

The other tests, about 1,850 of them, were written together with the code they test. They
compare kernels with CPU references and `cute_rs::math` with a double-double reference, and they
catch regressions, but they are weaker evidence than the comparisons above: the three faults
in the FlashInfer ports had passed them. In particular:

* Whether a feature behaves as CuTe DSL's does has been judged from CuTe DSL's documentation
  and examples, not by running the two side by side, everywhere except the comparisons in the
  table above.
* Multicast memory (`MulticastGroup`) has run on one pair of NVLink-connected H100s
  ([details](testing.md#multicast-memory-on-two-h100s)). Groups of more than two GPUs
  and the FP8 forms have not run, and CuTe DSL's original all-reduce was not run beside the
  port.
* The JAX (`xla_ffi`) and TVM-FFI bindings have been called through the real libraries with
  one version of each (jax 0.12.1, apache-tvm-ffi 0.1.16) on one GPU
  ([scripts/bindings-check](../scripts/bindings-check)), where XLA was also seen to record the
  call in a CUDA graph. Other versions are untried.

## Known gaps

* On a B200 the port of the dense tcgen05 GEMM example is 2 to 6% slower than CuTe DSL's
  build of it (8192 x 8192 x 8192, Float16), and the `cute_ext` persistent GEMM 2 to 6%. It
  was 23 to 45% until the one issuing thread was chosen with `elect.sync`. What is left is
  not explained
  ([testing.md](testing.md#speed-of-the-blackwell-kernels-on-a-b200)).
* The Hopper GEMM ports hand a stage back to a peer CTA with a CTA-scope `mbarrier` arrive, as
  CuTe DSL's examples do. By the PTX memory model that is too weak, and the simulator's race
  detector reports it under some schedules, though it is what NVIDIA ships and it ran
  correctly on the device. The cluster-scope arrive is one field away and 12 to 15% slower.
* The simulator's rule for how a B200 rounds an FP4 block-scaled MMA (`mxf4`, `mxf4nvf4`) is
  not exact: some results are one unit in the last place off
  ([testing.md](testing.md#checking-the-simulator-against-a-gpu)).
* The JIT disk cache refuses a directory other users can write to, which includes network
  volumes that report mode 777; point `CUTE_RS_CACHE_DIR` at local disk there.
* With sizes known only at run time, cute-rs writes some layouts in another form than CuTe DSL
  (it merges and drops modes it can prove). The function is the same
  ([limitations.md](limitations.md)).

[limitations.md](limitations.md) lists each feature's smaller gaps.

## Size

| Part | Lines of Rust |
| --- | ---: |
| The library, `src/` | 150,000 |
| Its tests, `tests/` | 101,000 |
| The examples, `examples/` | 25,000 |
| The FlashInfer ports and their check, `flashinfer/` and `flashinfer-check/` | 33,000 |
| The comparison with CuTe DSL, `cutedsl-check/` | 7,000 |
| All tracked `.rs` files | 316,000 |

The figures are `wc -l` over the tracked `.rs` files (`git ls-files '*.rs'`) on 3 December
2026, comments, blank lines and tests included. The public history starts with one large
commit because the project was developed in a private repository and first published, as a
snapshot, on 24 November 2026.
