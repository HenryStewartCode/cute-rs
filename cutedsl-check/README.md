# cutedsl-check

Asks NVIDIA's CuTe DSL and cute-rs the same questions and compares the answers. So far it
covers the layout algebra (with static, negative, scaled-basis and runtime strides and extents),
atoms and partitioning (which thread holds which element), the tcgen05 instruction shapes, the
special instructions in the PTX of the example kernels and of small kernels for each pipeline
class, the static persistent tile scheduler, and what the example kernels that run on an sm_89
GPU compute.

## How it works

1. `reference/gen_layouts.py` draws seeded random calls of 41 layout operations (500 of each
   by default) and records what CuTe DSL prints for each: a layout, a number, a tuple, `ERR`
   where it raises an error, or `CRASH` where the call ends its Python process. The cases are
   drawn before CuTe DSL is asked anything, so a seed always gives the same calls.
2. `cutedsl-check layouts FILE` makes the same calls in cute-rs, prints each answer the way
   CuTe DSL does, and compares the two texts.

```bash
pip install nvidia-cutlass-dsl==4.8.1      # Linux; no GPU needed
python cutedsl-check/reference/gen_layouts.py --seed 20261126 layouts.tsv
cargo run --release -p cute-rs-cutedsl-check -- layouts layouts.tsv --show 3
```

The recorded answers are the output of NVIDIA's package and are not kept in this repository.

## Reading the table

Each call lands in one column:

| Column | Meaning |
| --- | --- |
| same | Both answer, with the same text |
| both refuse | Both refuse the call (CuTe DSL with an error or a crash) |
| same map | Both answer with layouts that print differently but send every index to the same offset |
| DSL refuses | CuTe DSL raises an error; cute-rs answers |
| DSL crashes | The call ends CuTe DSL's process; cute-rs answers |
| ill-posed | CuTe DSL answers and cute-rs refuses, and a rule in `src/ill_posed.rs` that looks only at the call's inputs says the call is ill-posed |
| we refuse | CuTe DSL answers and cute-rs refuses, with no such rule |
| differ | Both answer, differently |

The exit status is 1 if any call is in "same map", "we refuse" or "differ". `--show N` prints
up to N examples of each column but the first two.

The ill-posed rules are: the complement of a layout that is not injective; a composition for
which CuTe builds a layout that is not the composition (some index gets an offset other than
`lhs(rhs(i))`, or another tuple for a layout with basis strides); an upcast by a ratio that a
stride neither divides nor is divided by; a downcast of a layout with no stride-1 mode; an
operation that needs non-negative offsets (complement, the products and divides built on it,
left inverse, `make_layout_tv`, a swizzle) given a negative stride on a mode of extent above 1;
and a composition whose right-hand side sends an index below 0 of a left-hand side of several
modes. `src/ill_posed.rs` says for each which assertion of C++ CuTe refuses it, or that none
does.

## Results

With CuTe DSL 4.8.1, 500 calls of each operation:

| | Seed 20261126 | Seed 20261127 |
| --- | ---: | ---: |
| same | 18,475 | 18,470 |
| both refuse | 1,552 | 1,569 |
| same map | 0 | 0 |
| DSL refuses | 53 | 35 |
| DSL crashes | 0 | 0 |
| ill-posed | 420 | 426 |
| we refuse | 0 | 0 |
| differ | 0 | 0 |

The first run, on the first seed, had 771 calls in "we refuse", 143 in "differ" and 2,205 in
"same map". Those were faults in cute-rs and are fixed; the second seed was recorded after the
fixes. [docs/testing.md](../docs/testing.md#checking-the-layout-algebra-against-cute-dsl) says
what they were.

### Negative and scaled-basis strides

`--strides signed` draws the same calls with some strides negated (at least one non-zero stride
per call; the operations whose arguments hold no layout are left out); `--strides basis` gives
the first layout of each call scaled-basis strides (`1@0`, `2@1@0`: the identity's, compact ones
per mode, or random ones whose mode paths fit one coprofile), for the 35 operations that take a
layout. Seed 20261126, 300 calls of each operation:

```bash
python cutedsl-check/reference/gen_layouts.py --per-op 300 --strides signed layouts-signed.tsv
python cutedsl-check/reference/gen_layouts.py --per-op 300 --strides basis layouts-basis.tsv
```

| | Negative strides | Basis strides |
| --- | ---: | ---: |
| same | 7,498 | 9,444 |
| both refuse | 2,681 | 910 |
| same map | 0 | 0 |
| DSL refuses | 22 | 10 |
| DSL crashes | 0 | 0 |
| ill-posed | 899 | 136 |
| we refuse | 0 | 0 |
| differ | 0 | 0 |

The first comparison had 1,378 calls in "we refuse" and 150 in "differ" with negative strides,
and 794 and 229 with basis strides. Fixed in cute-rs: the cosize of a negative stride counts its
magnitude, as CuTe DSL's does (C++ CuTe's `layout(size - 1) + 1` does not); a static negative
stride counts as static where an operation needs a static layout; a composition whose
left-hand side has negative or basis strides is kept when it is exact although a stride does
not divide a mode; the complement of a basis layout takes the cotarget for the first leaf of the
coprofile and 1 for the others, nested like the coprofile (cute-rs gave each leaf the whole
cotarget); the layout parser reads negative strides. Most negative-stride calls in "ill-posed"
are complements, products and swizzles of negative offsets (706), for which CuTe DSL gives
negative extents or swizzles a negative address.

### Runtime extents and strides

A traced CuTe DSL layout prints `?` for a runtime value, so `reference/gen_dynamic.py` makes each
call a `@cute.jit` host function of `Int32` arguments, run on the CPU, that prints its answer
with `cute.printf`. It takes the calls `gen_layouts.py` draws for 21 operations, makes some of
their leaves runtime arguments (`%k`), and records the answer as traced (which entries are
static, with what is known of them: `?{div=8}`) and the answer for three sets of values (the
drawn ones and two drawn again), with CuTe DSL's answer to the same call made with those values
as static integers. `cutedsl-check dynamic FILE` makes the same calls in cute-rs with runtime
values: its traced answer is the symbolic one, its answer for a set of values that answer's
expressions evaluated with them.

```bash
python cutedsl-check/reference/gen_dynamic.py --per-op 30 layouts-dynamic.tsv
cargo run --release -p cute-rs-cutedsl-check -- dynamic layouts-dynamic.tsv --show 3
```

With CuTe DSL 4.8.1 (seed 20261126, 630 calls, 1,890 runs); this check does not pass clean:

| | Traced | With values |
| --- | ---: | ---: |
| same | 496 | 1,455 |
| both refuse | 61 | 186 |
| same map | 0 | 96 |
| DSL refuses | 3 | 7 |
| DSL crashes | 0 | 2 |
| ill-posed | 0 | 120 |
| we refuse | 11 | 0 |
| differ | 59 | 24 |

"ill-posed" here includes 88 runs whose values CuTe DSL refuses when they are static (an extent
a stride does not divide, which neither side checks at run time). The same calls made with the
values as static integers give no difference at all (1,800 calls: 1,471 same, the rest both
refuse, ill-posed or refused by CuTe DSL alone). What differs is how each side treats a runtime
extent: CuTe DSL keeps a mode for each runtime extent and computes its pieces at run time,
cute-rs merges where it can prove the merge and assumes that a runtime extent is a multiple of
what is composed into it. So the traced answers differ in nesting and in which entries are
static, 96 runs give the same map written differently, and 19 of the 24 runs that differ (the
other 5 are ill-posed at those values) compose past a runtime extent that the values make
smaller than cute-rs assumes. The 11 traced calls cute-rs refuses are ill-posed at the drawn
values (non-injective complements, inexact compositions), which a traced line does not record.

## Atoms and partitioning

`reference/gen_atoms.py` records, for the MMA atoms of sm_80, sm_89, sm_90a, sm_100a and
sm_120a, the copy atoms, tiled MMAs and tiled copies, and tensor partitioning: the
thread-value layouts, tilers, fragment layouts and what `partition_*` gives a thread. It
traces each architecture with `CUTE_DSL_ARCH`, so it needs no GPU. `cutedsl-check atoms
FILE` replays the cases in cute-rs.

```bash
python cutedsl-check/reference/gen_atoms.py atoms.tsv
cargo run --release -p cute-rs-cutedsl-check -- atoms atoms.tsv --show 3
```

With CuTe DSL 4.8.1 (seed 20261127, 9,604 cases). This check does not pass clean:

| | Cases |
| --- | ---: |
| same | 7,875 |
| both refuse | 549 |
| same map | 762 |
| DSL refuses | 63 |
| ill-posed | 170 |
| we refuse | 5 |
| differ | 180 |

No difference found moves an element to another thread. What remains:

* **same map (762):** the same assignment written differently. An extent-1 mode has stride 0
  in one and a product in the other; for the single-thread mode of the tcgen05 atoms and for
  WGMMA's C with N = 8, cute-rs follows C++ CuTe, which CuTe DSL differs from; the value mode
  of the transposed `ldmatrix` and `stmatrix` atoms is nested differently.
* **differ (180):** the order of a fragment's rest modes (73: cute-rs lays a fragment out
  column-major, CuTe DSL by the partition's strides, so a thread holds the same elements in
  another register order); `partition_shape_*` under a nested permutation (64: cute-rs follows
  C++ CuTe); the sparse A operand of tcgen05, which cute-rs partitions in its compressed
  `(M, K/2)` form (32); and the tiler of a tiled copy with an extent-1 mode (11).
* **we refuse (5):** `tcgen05.MmaMXF8F6F4Op` with an 8-bit MN-major B and N = 216. cute-rs
  wants N to be a multiple of 16; CuTe DSL and C++ CuTe take a multiple of 8.
* **ill-posed (170):** six rules in `cutedsl-check/src/ill_posed.rs`, most of them a tiled copy
  that holds too few values for its atom, which C++ CuTe refuses with an assertion.

Two faults of form were found in cute-rs and fixed: a tiled MMA's thread mode was nested
(`((4,8,4),2)` for `(4,8,4,2)`), and `partition_fragment_a` of a tcgen05 MMA with A in tensor
memory gave a register fragment instead of the tensor-memory one.

Not recorded, because CuTe DSL needs real tensors or descriptors to build them: descriptor
fragments in shared memory, the TMA atoms and `make_tmem_copy`.

### tcgen05 instruction shapes

`gen_atoms.py --umma-sweep` asks CuTe DSL, traced for sm_100a, whether it builds each tcgen05 MMA
atom: every MMA operation, CTA group, A source and pair of major modes, two or three element
types each, M of 64, 128 and 256, and N from 8 to 256 in steps of 8 (14,592 atoms).

```bash
python cutedsl-check/reference/gen_atoms.py --umma-sweep umma-sweep.tsv
cargo run --release -p cute-rs-cutedsl-check -- atoms umma-sweep.tsv
```

| same | both refuse | DSL refuses | ill-posed | we refuse |
| ---: | ---: | ---: | ---: | ---: |
| 4,472 | 8,608 | 96 | 168 | 1,248 |

Of "we refuse", 1,056 are forms cute-rs does not model (a CTA pair with A in tensor memory, FP6
and FP4 A in tensor memory, sparse MMAs with A in tensor memory) and 160 are sparse MMAs of
other than 128 rows per CTA, which it does not model either; the other 32 are `MmaMXF8F6F4Op` with A
in tensor memory, an 8-bit MN-major B and N an odd multiple of 8, which CuTe DSL accepts and for
which C++ CuTe has no instruction (cute-rs keeps the doubled step there). The 168 ill-posed are
Int8 MMAs whose N C++ CuTe refuses. Compared with the static assertions of C++ CuTe
(`include/cute/arch/mma_sm100_umma.hpp`, `include/cute/atom/mma_traits_sm100.hpp`), CuTe DSL and
C++ CuTe disagree on some forms (A in tensor memory with M = 128, Int8 N, the M of a CTA pair's
MXF8F6F4 MMA, sparse N); cute-rs follows one of them there. Fixed: with A in shared memory,
`MmaMXF8F6F4Op` takes N in steps of 8 (16 for a pair) with an 8-bit MN-major B, as both do.

## Special instructions in the example kernels

`reference/gen_ptx.py` runs NVIDIA's CuTe DSL examples (BSD-3-Clause, from
`examples/python/CuTeDSL` of CUTLASS v4.8.1) with `CUTE_DSL_ARCH` and `CUTE_DSL_KEEP_PTX`, and
keeps the PTX of each kernel they compile; `cutedsl-check ptx DIR` builds the cute-rs ports of
the same examples in the same configuration and writes their PTX; `reference/cmp_ptx.py DIR`
compares the two. It needs a CUDA GPU of any architecture (the examples put their tensors on
it); an architecture the GPU lacks only makes the launch fail after the PTX is written.

```bash
python cutedsl-check/reference/gen_ptx.py --examples cutlass/examples/python/CuTeDSL ptx/
cargo run --release -p cute-rs-cutedsl-check -- ptx ptx/
python cutedsl-check/reference/cmp_ptx.py ptx/ --details ptx/details.txt
```

Only the special instructions are compared (MMA, TMA and other asynchronous copies, mbarrier,
fences, `ldmatrix`/`stmatrix`, barriers, cluster instructions, `griddepcontrol`, `setmaxnreg`,
`redux`, atomics), with equivalent spellings made the same. CuTe DSL unrolls runtime loops and
peels iterations where cute-rs emits each loop once, so each kernel is compared as its list of
outermost loops and straight-line runs, with unrolled copies, peeled iterations and spin-wait
loops normalised away; `cmp_ptx.py`'s docstring has the rules. Its verdicts: `agree`, `form`
(same instructions, other spellings or immediates), `layout` (same instructions, blocks
duplicated or nested differently), `differs` (read by hand). The recorded PTX is NVIDIA's
output and is not kept in this repository.

With CuTe DSL 4.8.1 (sm_80, sm_89, sm_90, sm_90a and sm_100a; no ported example targets
sm_120a), 50 kernels of 36 examples: 18 agree, 6 differ in form only and 5 in layout only.
The 21 the tool marks `differs` were read by hand. Instructions differ only where the port
or the library is documented to differ, or where one side spells the same operation another
way. Every fence, wait and barrier of the DSL kernels has its counterpart in cute-rs (in three
kernels a whole-CTA barrier for a named or cluster one), and the MMAs per main-loop iteration
are the same in every GEMM.

| Kernel | Arch | Class | Why |
| --- | --- | --- | --- |
| elementwise_add, elementwise_apply, elementwise_add_autotune, export_to_c (2), fp4_x2_tensor, ts_copy_grid_stride, ts_copy_persistent_skip_tile | sm_80, sm_89 | agree | no special instructions on either side |
| ampere_sgemm, red, redux_sync (4), cta_norm, programmatic_dependent_launch (2), async_pipeline.synced | sm_80 - sm_100a | agree | |
| block_reduce, cp_async_mbarrier_arrive.cta, pipeline_software_fill, async_pipeline (2), rmsnorm_cluster | sm_80 - sm_100a | form | `barrier.sync`/`bar.sync`, the default `.acquire.cta`; rmsnorm's `cp.async` source size is a register (predicated) in cute-rs |
| warp_named_barrier, cp_async_mbarrier_arrive.cluster, ts_copy_tma, blackwell_fp16_gemm.0, .1 | sm_90 - sm_100a | layout | warp roles' blocks duplicated or ordered differently; `setmaxnreg` set once per warpgroup |
| tensorop_gemm, runtime_gemm | sm_80 | by design | 3 stages for 4, no register pipelining, no predication, no shared-memory epilogue (THIRD-PARTY-NOTICES.md); B is read with `ldmatrix.x2` (two per DSL `x4`) |
| call_bypass_dlpack | sm_80 | by design | a one-element-per-thread GEMM stands in for `TensorOpGemm` (docs/examples.md) |
| cooperative_launch | sm_80 | by design | the port counts arrivals with a relaxed atomic where the DSL prints; `atom.add` on a generic address in the DSL, `.global` in cute-rs |
| tma_copy, tma_transpose | sm_90 | by design | cute-rs commits and waits for the TMA store before the CTA exits (commented in the examples); the DSL does not wait |
| hopper_gemm | sm_90a | form | the remote `mbarrier.arrive` is `.release.cluster` in cute-rs, the default `.release.cta` in the DSL |
| hopper_persistent_gemm | sm_90a | by design | `setmaxnreg.inc` 248 for 232 with one MMA warpgroup (examples/hopper_persistent_gemm.rs); the arrive scope as hopper_gemm |
| hopper_fmha | sm_90a | by design | the DSL's spin-limited waits are left out (examples/hopper_fmha.rs); Q and O are 4-d tensors (5-d in the DSL); cute-rs drains the TMA stores before exit |
| ts_merge_copy | sm_90a | form | B's TMA box is 1-d (2-d `(1, 128)` in the DSL); a CTA barrier for the 1-CTA cluster barrier at the end |
| blackwell_dense_gemm.1cta, .2cta, blackwell_nvfp4_gemm, synthetic/activation/custom_epilogue_dense_gemm | sm_100a | by design | no batch mode `L`: 2-d TMA for 3-d; named barrier 2 and per-warp accumulator release (examples' headers); `.scale_vec::4X` for `.block16`; the EFC ports sync the CTA once (`bar.sync 0`) where the DSL syncs per pipeline and with named barrier 1 over all 224 threads |
| blackwell_fp16_gemm.2, .3, .3_1, .4 | sm_100a | form | with a `(2, 1)` cluster the 2-CTA TMA load is the plain one (`cluster_shape_to_tma_atom`), the DSL's the multicast one with a one-CTA mask; CLC also reads the z coordinate; the arrive scope as hopper_gemm |
| ts_gemm_simple | sm_100a | by design | the TaskManager's TMEM allocator publishes with `bar.sync 0` where the tutorial uses named barriers 2 and 3 (examples/ts_gemm_simple.rs) |

On every Blackwell kernel cute-rs also has `tcgen05.fence::before/after_thread_sync` around
barriers and `tcgen05.wait::ld` after TMEM loads, and `elect_one` is not `elect.sync`
(docs/blackwell.md, docs/limitations.md); the CuTe DSL 4.8.1 PTX of these examples has
neither fence, and `tcgen05.wait::ld` only in ts_gemm_simple.

Not compared: `all_reduce_two_shot_multimem` (the DSL example needs `cuda.core` and several
GPUs), `blackwell_mixed_input_gemm` (the DSL example launches a conversion kernel built for the
target before compiling the GEMM), and `cute_ext_memcpy`, `cute_ext_sgemm` and
`cute_ext_dense_gemm_persistent` (`cute_ext.compile` builds for the GPU present and keeps no
PTX); `gen_ptx.py`'s `NOT_COMPARED` lists the examples with no DSL kernel to compare.

## Pipelines and the tile scheduler

`reference/gen_pipes.py` compiles, with `CUTE_DSL_ARCH` and `CUTE_DSL_KEEP_PTX`, one small
kernel for each of six pipeline classes (`PipelineAsync`, `PipelineCpAsync` on sm_90,
`PipelineTmaAsync` on sm_90a, `PipelineTmaUmma`, `PipelineUmmaAsync` and `PipelineAsyncUmma`
on sm_100a): four stages, `n` iterations of producer acquire and commit and of consumer wait and
release, and the producer tail. `cutedsl-check pipes DIR` writes the same kernels written with
cute-rs, and `cmp_ptx.py --pairs gen_pipes DIR` compares them.

```bash
python cutedsl-check/reference/gen_pipes.py pipes/
cargo run --release -p cute-rs-cutedsl-check -- pipes pipes/
python cutedsl-check/reference/cmp_ptx.py --pairs gen_pipes pipes/
```

With CuTe DSL 4.8.1: four `form` and two `layout` (`PipelineTmaAsync` and `PipelineTmaUmma`: the
same instructions, LLVM placing the producer's loop and tail in other blocks). Apart from
`elect.sync` and the tcgen05 fences, which cute-rs emits by design (above), each operation is
the same instructions on both sides.

`reference/gen_sched.py` records, for `StaticPersistentTileScheduler`, the grid
`get_grid_shape` gives and the params' cluster layout for 1,008 host configurations (problem,
cluster shape, swizzle, raster order, active clusters), and the tiles each CTA is given, from a
kernel run on the GPU (one-CTA clusters, 72 configurations). `cutedsl-check sched FILE` computes
the same, the kernel in cute-rs's simulator. With CuTe DSL 4.8.1 all 1,080 lines are the same.
Found and fixed: the unswizzled cluster layout gives an extent of 1 the stride 0, as CuTe DSL's
does.

```bash
python cutedsl-check/reference/gen_sched.py sched.tsv
cargo run --release -p cute-rs-cutedsl-check -- sched sched.tsv
```

## Kernel outputs

`reference/gen_outputs.py` runs NVIDIA's example kernels on seeded inputs on the GPU present and
keeps the inputs and outputs (raw little-endian files and a `case.txt` naming the example, its
parameters and each tensor's type and shape); `cutedsl-check outputs DIR` runs the cute-rs port
of each case on the same inputs on the same GPU and compares the outputs element by element. It
needs the `cuda` feature. The script calls each example's own `@cute.jit` host function or kernel
class with its tensors instead of the example's `main`; examples compiled with `--enable-tvm-ffi`
are compiled without it, and the `cute_ext` examples, which launch with sm_80's shared-memory
capacity as dynamic shared memory, are given sm_89's. The example files are not changed.

```bash
python cutedsl-check/reference/gen_outputs.py --examples cutlass/examples/python/CuTeDSL outputs/
cargo run --release -p cute-rs-cutedsl-check --features cuda -- outputs outputs/
```

Where the bits differ, both sides are measured against a float64 reference computed from the
inputs. A difference counts as explained only when the port is documented to compute the value
another way and its largest error is at most twice CuTe DSL's; sums whose order neither side
fixes (`red` from many threads) are held instead to the bound on any order of summation. Any
other difference is a fault and makes the exit status 1. The smallest case of each group is also
run in the simulator, and the simulator's outputs compared with the GPU's (reported only). The
ports are compiled with FMA contraction on, as CuTe DSL compiles; `--no-fp-contract` turns it
off. The recorded files are NVIDIA's output and are not kept in this repository.

With CuTe DSL 4.8.1 on an RTX 2000 Ada (sm_89), 92 cases, 94 runs of 15 ports: 87 bit-identical, 7 differ
in the last bits for a documented reason, no fault.

| Example | Cases | Result |
| --- | --- | --- |
| elementwise_add, elementwise_add_autotune (64- and 128-bit copies) | Float32, 1024x1024, 300x512, 17x130, 1024x512, 3x12 | identical |
| elementwise_apply | add, sub, mul, truediv, floordiv, leaky_relu on Float32; add, mul on Float16 and BFloat16; 256x512 | identical |
| tensorop_gemm, runtime_gemm (same DSL kernel, Float16 only) | Float16, BFloat16, E4M3, E5M2 A and B, Float32 C; 256x256x256, 384x128x512 | identical |
| ampere_sgemm | A/B/C majors m-n-n, k-k-n, k-n-m; 256x256x64, 144x112x37, 520x392x301 | identical |
| cta_norm | LayerNorm, RMSNorm on Float16, BFloat16, Float32; N = 1024 (128 threads), 1528 (64 threads) | identical but one: RMSNorm Float32 N = 1024, 675 of 8192 elements one ulp apart |
| rmsnorm_cluster (one CTA per row on sm_89) | Float16, BFloat16, Float32; 64x4096, 7x1000 | identical |
| block_reduce | add, max, min on Int32, Float32, Float16; max, min on BFloat16; the example's data and random data | identical but the Float32 and Float16 sums of random data |
| red | Int32 sum and max, Float32 sum; 4096 and 1000 elements; the example's data and random data | identical but the Float32 sums of random data |
| redux_sync (kernel 1) | the eight integer reductions | identical |
| cute_ext_memcpy | 136x7x9, 256x128x2, 1000x65x3 | identical |
| cute_ext_sgemm | 64x32x32x2, 128x64x200x3 | identical |
| call_bypass_dlpack | 256x128x64x2, 512x256x128x4 | 63 and 743 Float16 outputs one ulp apart |
| ts_copy_grid_stride | 1000 and 100,000 Int16 | identical |

The differences:

* **cta_norm, RMSNorm Float32, N = 1024:** both sides compile with FMA contraction. A thread's sum
  of squares is `0 + x0^2 + x1^2 + ...`; LLVM folds the `0 +` and contracts the rest as
  `fma(x0, x0, x1^2)`, CuTe DSL's NVVM as `fma(x1, x1, fma(x0, x0, 0))`, so in some rows the
  sum, and with it every output, is one ulp off. Both sides' largest error against float64 is
  the same (1.26e-6).
* **block_reduce and red, sums of random floating-point data:** each warp's (or thread's) value is
  added with `red` in the order the atomics land, on both sides, so two runs of one side can
  differ too. Both sides stay well inside the bound for any order.
* **call_bypass_dlpack:** a one-element-per-thread GEMM (an f32 FMA chain over K) stands in for
  the tutorial's `TensorOpGemm` (docs/examples.md); the Float32 sums round differently before the
  Float16 conversion. Both sides' largest error against float64 is the same.

Found and fixed: `cta_norm` computed `rsqrt(var / N + eps)` correctly rounded, where the
example's `cute.rsqrt` is `rsqrt.approx.f32`; up to a quarter of the Float32 outputs and one
Float16 output differed. The port now uses `rsqrt.approx.f32`
(`tests/mlir.rs`, `cta_norm_rsqrt_is_the_approximation`).

The simulator equals the GPU on 36 of the 46 runs it simulated. It differs where the GPU's
arithmetic is not IEEE in a fixed order: the tensor-core MMAs (tensorop_gemm, runtime_gemm,
cute_ext_sgemm; the simulator sums the products in Float32, closer to float64 than the GPU), FMA
contraction (cta_norm LayerNorm; the simulator does not contract) and `rsqrt.approx` (cta_norm
RMSNorm, rmsnorm_cluster Float32; the simulator rounds it correctly).

Not compared: `warp_named_barrier`, `pipeline_software_fill` and `cp_async_mbarrier_arrive_cta`
(the DSL examples do not compile for sm_89: their mbarrier waits need sm_90), `redux_sync`
kernels 2 to 4 (sm_100 only in the example), `fp4_x2_tensor` and `cooperative_launch` (the DSL
kernels print and write no tensor), `ts_copy_persistent_skip_tile` (the port copies Float32
where the tutorial copies Float16), and the Hopper and Blackwell examples.

## What it does not cover

Basis strides are drawn only for the first layout of a call, with integer scales; runtime
values only for 21 operations, and the comparison of traced answers is of their text. The
pipeline kernels move no data, and the other schedulers (CLC, grouped) are not compared; nor
are clusters of more than one CTA on a GPU. Beyond these, the atoms, the special instructions
of the example kernels and the outputs of those that run on sm_89, nothing is compared: not
what the Hopper and Blackwell kernels compute, and not the rest of the code generated.
