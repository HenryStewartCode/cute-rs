# cutedsl-check

Asks NVIDIA's CuTe DSL and cute-rs the same questions and compares the answers. So far it
covers the layout algebra (with static, negative, scaled-basis and runtime strides and extents),
atoms and partitioning (which thread holds which element), the tcgen05 instruction shapes, TMA
atoms and the tensor maps CuTe DSL encodes for them, shared-memory descriptor fragments and
TMEM copies, the special instructions in the PTX of the example kernels and of small kernels
for each pipeline class (some of them moving data), the static persistent, cluster launch
control and grouped GEMM tile schedulers, and what the example kernels that run on an sm_89 or
an sm_90 GPU compute.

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
static, with what is known of them: `?{div=8}`; the line also carries the values drawn,
`trace=...`) and the answer for three sets of values (the drawn ones and two drawn again), with
CuTe DSL's answer to the same call made with those values as static integers. `cutedsl-check
dynamic FILE` makes the same calls in cute-rs with runtime values: its traced answer is the
symbolic one, its answer for a set of values that answer's expressions evaluated with them.

```bash
python cutedsl-check/reference/gen_dynamic.py --per-op 30 layouts-dynamic.tsv
cargo run --release -p cute-rs-cutedsl-check -- dynamic layouts-dynamic.tsv --show 3
```

With CuTe DSL 4.8.1, 630 calls and 1,890 runs for each seed; this check does not pass clean:

| | Seed 20261126, traced | with values | Seed 20261130, traced | with values |
| --- | ---: | ---: | ---: | ---: |
| same | 511 | 1,498 | 511 | 1,499 |
| both refuse | 61 | 186 | 77 | 240 |
| same map | 0 | 42 | 0 | 31 |
| DSL refuses | 3 | 7 | 2 | 6 |
| DSL crashes | 0 | 2 | 0 | 3 |
| ill-posed | 11 | 155 | 10 | 110 |
| we refuse | 0 | 0 | 0 | 1 |
| differ | 44 | 0 | 30 | 0 |

Composition on runtime values walks the modes of the left-hand side as C++ CuTe's
`composition_impl` does and computes at run time what it cannot decide when the kernel is built,
as CuTe DSL does; no runtime extent is taken to be a multiple of anything it is not provably a
multiple of. So with values nothing differs. The runs in "ill-posed" are of three kinds (seed
20261126, then seed 20261130): 88 and 64 whose values CuTe DSL refuses when they are static (an
extent a stride does not divide, which neither side checks at run time), 18 and 12 complements
of layouts that are not injective, and 49 and 34 whose values make the call ill-posed on the
modes the runtime values keep apart (`Class::RuntimeIndivisible`): runtime extents and strides
keep apart modes that the static call merges, and on the separate modes C++ CuTe's composition
fails its divisibility conditions or is not the composition at those values. Neither side checks
that at run time and both compute a layout there (CuTe DSL divides the extent left to place with
floor, cute-rs rounds it up), so these runs are refused for cute-rs and not compared. The rule
takes the modes as C++ CuTe merges them, static ones only, and only the composition, divides and
products, which compose a layout with runtime leaves. The one run in "we refuse" (seed 20261130)
is a `tiled_product` whose tiler has a mode `?:3` that composition meets at a static mode of
extent 4: C++ CuTe's weak divisibility condition admits the step, whose result is not the
composition unless the runtime extent is 1, which it is in that run; cute-rs refuses such a step
when the kernel is built, since it cannot check the result.

The traced answers and the "same map" runs differ in form only, in two ways where cute-rs proves
what CuTe DSL leaves to run time. cute-rs drops a mode whose runtime extent it proves to be 1
(`min(m, m)` is `m`, `ceil_div(m, m)` and `ceil_div(1, m)` are 1) and prints a stride it proves
static as a number (28 and 19 of the traced differences are only that: the same tree, with a
number or a larger divisor where CuTe DSL prints `?`); and `coalesce`, and composition's
`coalesce_x`, merge modes they prove contiguous, a static mode into a runtime one after it when
`s0 * d0 == d1` (`(8,?):(8,64)` to `(8*?):8`) and runtime modes whose strides chain, where C++
CuTe and CuTe DSL merge only static modes. Both forms compute the same offsets; cute-rs's need
fewer runtime divisions, and a merge can make a composition defined that is not defined on the
separate modes. The traced calls cute-rs refuses are ill-posed at the values drawn: 6 and 4
complements of layouts that are not injective, and 5 and 6 compositions with a static step that
C++ CuTe's weak divisibility condition admits and that is not the composition at those values
(cute-rs refuses such a step unless it can check the result value by value, which runtime values
prevent). Files recorded before the drawn values were written on the traced lines (a bare
`trace`) are still read; their traced refusals are counted as "we refuse".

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

With CuTe DSL 4.8.1 (seed 20261127, 9,604 cases), no case differs:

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
  (`docs/testing.md`, the shapes a tcgen05 MMA accepts), so cute-rs
  refuses these.
* **ill-posed (169):** six rules in `cutedsl-check/src/ill_posed.rs`, most of them a tiled copy
  that holds too few values for its atom, which C++ CuTe refuses with an assertion.

Faults of form found in cute-rs and fixed: a tiled MMA's thread mode was nested
(`((4,8,4),2)` for `(4,8,4,2)`), and `partition_fragment_a` of a tcgen05 MMA with A in tensor
memory gave a register fragment instead of the tensor-memory one. Later, these forms were brought
to CuTe DSL's (each keeps every element on the same thread; where C++ CuTe differs, cute-rs
follows CuTe DSL and says so in a comment):

* A and B register fragments (`partition_fragment_a/b`, `make_fragment_a/b`) order their modes
  after the first by the partition's strides (C++ `make_fragment_like`), so a thread holds the
  same elements in another register order; C fragments (`partition_fragment_c`,
  `make_fragment_c` of a partition, a layout or a shape) are compact column-major whatever the
  partition's strides. Extent-1 modes of fragments have stride 0.
* `partition_shape_A/B/C` gives each mode after the first as one extent (`((2,2),2,4)`; C++
  CuTe keeps a nested permutation's `(2,2)`).
* The thread mode of a one-CTA tcgen05 atom has stride M (or N) (`(1,(128,64)):(128,(1,128))`;
  C++ CuTe's is `_0`); WGMMA's C for N = 8 has no extent-1 mode (`((4,8,4),(2,2))`; C++ CuTe's
  `CLayout_64x8` has `(2,2,1)`).
* The register side of the transposed `ldmatrix` and `stmatrix` atoms starts its value mode with
  `1:1` (`((4,8),(1,2)):((16,1),(1,8))`).
* A tiled copy's tiler writes a one-element mode `1:0`.
* TMEM fragments keep a nested rest mode of the partition (`(2,2)`) and give extent-1 modes
  stride 0.

The TMA atoms, the descriptor fragments in shared memory and `make_tmem_copy`, which CuTe DSL
builds only from real tensors, are compared by `gen_tma.py` (below).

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
| 4,344 | 8,608 | 96 | 168 | 1,376 |

Of "we refuse", 1,056 are forms cute-rs does not model (a CTA pair with A in tensor memory, FP6
and FP4 A in tensor memory, sparse MMAs with A in tensor memory) and 160 are sparse MMAs of
other than 128 rows per CTA, which it does not model either; the other 160 are `MmaMXF8F6F4Op` with
an 8-bit MN-major B and N an odd multiple of 8 (16 for a pair), which CuTe DSL accepts and a
B200 rejects with an illegal-instruction error (`docs/testing.md`, the shapes a tcgen05 MMA
accepts). The 168 ill-posed are
Int8 MMAs whose N C++ CuTe refuses. Compared with the static assertions of C++ CuTe
(`include/cute/arch/mma_sm100_umma.hpp`, `include/cute/atom/mma_traits_sm100.hpp`), CuTe DSL and
C++ CuTe disagree on some forms (A in tensor memory with M = 128, Int8 N, the M of a CTA pair's
MXF8F6F4 MMA, sparse N); a B200 was asked on 2026-12-01 (`tests/gpu_tcgen05_n_steps.rs`), and cute-rs follows the
device.

### TMA atoms, descriptor fragments and TMEM copies

`reference/gen_tma.py` makes TMA atoms with `cpasync.make_tiled_tma_atom` for PyTorch tensors on
the GPU (through `from_dlpack`), traced for sm_90a and compiled, not launched, with a kernel
that issues them: 137 atoms of Float16, BFloat16, Float32, Int8 and Float8E4M3FN tensors, row-
and column-major, ragged (200x136), padded and batched (3-D), with shared-memory layouts from
the eight SM90 layout atoms (`make_smem_layout_atom`, so no swizzle and the 32-, 64- and 128-byte
swizzles) tiled with `tile_to_shape`, plain ones and a 3-D tile, loads, stores and multicast
loads to 2 and 4 CTAs. For each it records the atom's MLIR type (the box's bits, `tma_gbasis`,
`tma_format`), the thread-value layouts, the TMA tensor, what `tma_partition` gives the first
and the last CTA of the multicast group, and the tensor map. CuTe DSL encodes a static tensor's
tensor map itself, in the host code, so its 128 bytes are constants of the compiled host
function; `gen_tma.py` reads them from the IR and decodes the rank, global extents, byte
strides, box and swizzle (its docstring has the bit layout, found by changing one parameter at a
time; the driver cannot encode a tensor map on an sm_89 GPU, so there is nothing to check the
decoding against but the parameters). `cutedsl-check tma FILE` makes the same atoms in cute-rs
while it builds a kernel, and compares the descriptor cute-rs encodes at a launch.

`gen_tma.py --frag` records, from kernels traced for sm_90a and sm_100a, the partitions and
descriptor fragments (`make_fragment_A/B`) of warpgroup MMAs with A and B in shared memory (four
element types, three pairs of major modes, N = 64 and 256, one and two MMA warpgroups, every
layout atom), the tcgen05 `make_smem_layout_a/b`, descriptor fragments and accumulators
(`make_fragment_C`) of `make_trivial_tiled_mma` (Float16, BFloat16, TFloat32; three pairs of
majors; 128x64, 128x256 and 64x128 tiles), and `make_tmem_copy` of `Ld32x32bOp` atoms over the
tutorial GEMM's epilogue subtiles: its thread-value layout, tiler and two threads' `partition_S`
of the accumulator and `partition_D` of a coordinate tensor.

```bash
python cutedsl-check/reference/gen_tma.py tma.tsv --words tma-words.txt
python cutedsl-check/reference/gen_tma.py --frag frag.tsv
cargo run --release -p cute-rs-cutedsl-check -- tma tma.tsv
cargo run --release -p cute-rs-cutedsl-check -- tma frag.tsv
```

With CuTe DSL 4.8.1 on the RTX 2000 Ada:

| | TMA atoms | Fragments and TMEM copies |
| --- | ---: | ---: |
| same | 984 | 707 |
| both refuse | 0 | 36 |
| same map | 0 | 0 |
| ill-posed | 128 | 0 |
| differ | 0 | 0 |

* **ill-posed (128, 16 atoms):** Int8 and Float8 tensors of 136 and 200 columns, whose row
  stride is not a multiple of 16 bytes, which `cuTensorMapEncodeTiled` requires. CuTe DSL
  encodes the stride in units of 16 bytes and drops the remainder (136 bytes becomes 128), so
  its tensor map reads other rows than the tensor's; cute-rs refuses the atom
  (`TmaStrideNot16` in `src/ill_posed.rs`).
* **both refuse (36):** `Ld32x32bOp` copies of M = 64 accumulators, and repetitions wider than
  the subtile.

Found and fixed: `tile_to_mma_shape` (and so the tcgen05 `make_smem_layout_a/b/c`) left the
stage mode as `(1,2):(0,S)` where CuTe DSL, like C++ CuTe's `tile_to_shape`, coalesces it to
`2:S` (`tests/blackwell_layouts.rs`, `tile_to_mma_shape_stages_are_one_mode`); all 27 tcgen05
shared-memory layouts and their descriptor fragments differed in that nesting.
The extent-1 modes of the M = 64 accumulators (`make_fragment_C`) had stride 1 where CuTe DSL
has 0; they now have 0.

**Extended on 2026-12-01** (recorded on an sm_120 card). `gen_tma.py` now makes three
families of atoms (tiled, im2col, and gather4 and scatter4) and the reduction stores, 276
cases, and decodes every field of the tensor map: data type, interleave, swizzle with its atom
variant, fill, L2 promotion, element strides, the upper bits of the strides, and the im2col
corners, channels and pixels. Its docstring has the bit layout. `--driver` encodes each
decoded map again with the driver (`cuTensorMapEncodeTiled`, `cuTensorMapEncodeIm2col`), which
an sm_120 card allows, and `--check-ours` does the same for the descriptors cute-rs made.

```bash
python cutedsl-check/reference/gen_tma.py tma.tsv --words tma-words.txt --driver -j 8 > driver.txt
CUTEDSL_CHECK_TMA_DUMP=ours-map.tsv cargo run --release -p cute-rs-cutedsl-check --bin cutedsl-check -- tma tma.tsv
python cutedsl-check/reference/gen_tma.py --check-ours ours-map.tsv --words tma-words.txt
```

| | lines |
| --- | ---: |
| same | 2,110 |
| ill-posed | 200 |
| CuTe DSL refuses or crashes | 9 |
| we refuse | 13 |
| differ | 413 |

No fault was found in cute-rs. What differs:

* **Spelling in the PTX (192 lines):** `.shared::cta` against `::cluster`, and CuTe DSL always
  writes `.L2::cache_hint`.
* **Im2col tensors and partitions (78):** CuTe DSL folds the map from coordinates to operands
  into the tensor; cute-rs applies it when it issues the copy. With CuTe DSL's nested
  coordinates renamed and extent-1 modes dropped the layouts are the same; the tool does not do
  that renaming, so it counts them as differing.
* **Int32 and Int64 reduction stores (34):** CuTe DSL's tensor map has the unsigned type,
  cute-rs's the signed one. A minimum or maximum of signed values needs the signed type.
* **Gather4 and scatter4 (109):** the atom's reported box is (columns, 1) in CuTe DSL and
  (columns, tile rows) in cute-rs, whose tensor map has (columns, 1) too. CuTe DSL's kernel
  issues one `gather4` for each row and passes that row's index four times; cute-rs passes
  four indices to an instruction. cute-rs's partition wants the tile's modes grouped first.
* **ill-posed (200):** the stride rule above, and 40 reductions that PTX does not define for
  the element type (`.inc` on Float16, say), which CuTe DSL emits and cute-rs refuses
  (`TmaReductionType`).
* **we refuse (13):** a multicast gather to 2 CTAs, where CuTe DSL splits the box.
* **CuTe DSL refuses or crashes (9):** a static im2col load crashes it when it builds the
  copy, so the im2col load's PTX was taken from a build with runtime extents and strides; a
  row-contiguous tensor for a gather is refused.

The driver gives CuTe DSL's 128 bytes for all 273 maps, but for three fields CuTe DSL fills
differently in every map: it sets bit 1 of word 1 and leaves words 8 (the box's bytes) and 9
(the swizzle span) at zero. cute-rs's descriptors, encoded by the driver, give CuTe DSL's bytes
for 239 of 256 maps; the other 17 are the integer type above.

CuTe DSL's on-disk cache of compiled functions returned one case's function for another
during this work (the kept PTX had another case's reduction). Every recorder that compiles
now sets `CUTE_DSL_DISABLE_FILE_CACHING=1`. The PTX, pipeline, scheduler and
runtime-size comparisons were recorded again without the cache: every recording is the same as
before but `cooperative_launch`, whose sm_80 launch fails on the sm_120 card used before its
second kernel is recorded, and no count in this file changed. The output recordings were not
made again: they were compared bit for bit with the ports' outputs, which another case's
function would not pass.

What is printed differently and normalised by `cutedsl-check tma`, not counted: CuTe DSL's
composed layouts swizzle byte addresses and cute-rs's element offsets, so cute-rs's shared-memory
layouts are printed with the swizzle restated on bytes (`Swizzle::to_bytes`); cute-rs keeps the
zero origin of a TMA tensor as one `0`, printed as `(0,0)`. The tensor map's data-type field is
not compared: it holds the driver API's code for Float16, Float32 and Uint8, but 10 for
BFloat16, where the API's is 9 (the type is compared by name in `tma.type`). Bit 21 of the
second word is set only for tensors of more than 64 KiB, possibly an L2 promotion that CuTe DSL
chooses by size (cute-rs always asks for 128-byte promotion, as C++ CuTe does); it is not
decoded. The tensor-map fill, interleave and element strides are not decoded either.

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
sm_120a), 54 kernels of 39 examples: 18 agree, 7 differ in form only and 5 in layout only.
The 24 the tool marks `differs` were read by hand. Instructions differ only where the port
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
| tensorop_gemm, runtime_gemm | sm_80 | by design | no predication, no shared-memory epilogue (THIRD-PARTY-NOTICES.md); the MMAs and `ldmatrix` per K tile are equal (64 and 24) |
| call_bypass_dlpack | sm_80 | by design | a one-element-per-thread GEMM stands in for `TensorOpGemm` (docs/examples.md) |
| cooperative_launch | sm_80 | by design | the port counts arrivals with a relaxed atomic where the DSL prints; `atom.add` on a generic address in the DSL, `.global` in cute-rs |
| tma_copy, tma_transpose | sm_90 | by design | cute-rs commits and waits for the TMA store before the CTA exits (commented in the examples); the DSL does not wait |
| hopper_gemm | sm_90a | form | the DSL's TMA copies carry `.L2::cache_hint`; the remote `mbarrier.arrive` is the DSL's CTA-scope one since the port's `peer_release_cta_scope` |
| hopper_persistent_gemm | sm_90a | by design | `setmaxnreg.inc` 248 for 232 with one MMA warpgroup (examples/hopper_persistent_gemm.rs); the DSL's text holds the producer loop twice |
| hopper_fp8_2xacc_gemm | sm_90a | by design | `setmaxnreg.inc` 248 for 232 with one MMA warpgroup; two more `wgmma.fence`s (3 for the DSL's 1: one after each promotion's reads of `accum_temp`, which PTX asks for and the example omits; ptxas adds the same `warpgroup.arrive` to the DSL's code); the DSL's text holds the producer loop twice and peels the first k-tile; TMA copies with `.L2::cache_hint`, `mapa` on `.u32`; the MMAs (16), waits (`wait_group` 1 and 0 per k-tile), promotions' adds and stores equal |
| hopper_fp8_gelu_persistent_gemm | sm_90a | by design | `setmaxnreg.inc` 248 for 232; the DSL's text holds the K loop twice (32 raw MMAs, 16 once normalised), cute-rs emits it once; TMA copies with `.L2::cache_hint`; the epilogue's `stmatrix`, stores and fences equal |
| hopper_grouped_gemm (1x1 and 2x1) | sm_90a | by design | `setmaxnreg.inc` 248 for 232; one more `fence.proxy.tensormap::generic.release` (3 for 2: the MMA warp releases its initialisation of the A and B descriptors before the named barrier, examples/hopper_grouped_gemm.rs); `tensormap.replace` of the 3 dimensions and 2 strides in use (the DSL replaces all 5 and 4); the non-multicast loads without `.tile` and with `.L2::cache_hint` in the DSL (an NVVM op against a `copy`); everything else equal: 19 `bar.sync`, 7 `bar.warp.sync`, 10 bulk commits, 3 acquires, 12 `mbarrier.init`, the group search's shuffles |
| hopper_fmha | sm_90a | by design | Q and O are 4-d tensors (5-d in the DSL); cute-rs drains the TMA stores before exit |
| ts_merge_copy | sm_90a | form | B's TMA box is 1-d (2-d `(1, 128)` in the DSL); a CTA barrier for the 1-CTA cluster barrier at the end |
| blackwell_dense_gemm.1cta, .2cta, blackwell_nvfp4_gemm, synthetic/activation/custom_epilogue_dense_gemm | sm_100a | by design | no batch mode `L`: 2-d TMA for 3-d; named barrier 2 and per-warp accumulator release (examples' headers); `.scale_vec::4X` for `.block16`; the EFC ports sync the CTA once (`bar.sync 0`) where the DSL syncs per pipeline and with named barrier 1 over all 224 threads |
| blackwell_fp16_gemm.2, .3, .3_1, .4 | sm_100a | form | with a `(2, 1)` cluster the 2-CTA TMA load is the plain one (`cluster_shape_to_tma_atom`), the DSL's the multicast one with a one-CTA mask; CLC also reads the z coordinate; the remote `mbarrier.arrive` is `.release.cluster` in cute-rs, the default `.release.cta` in the DSL |
| ts_gemm_simple | sm_100a | by design | the TaskManager's TMEM allocator publishes with `bar.sync 0` where the tutorial uses named barriers 2 and 3 (examples/ts_gemm_simple.rs) |

On every Blackwell kernel cute-rs also has `tcgen05.fence::before/after_thread_sync` around
barriers and `tcgen05.wait::ld` after TMEM loads, and `elect_one` is not `elect.sync`
(docs/blackwell.md, docs/limitations.md); the CuTe DSL 4.8.1 PTX of these examples has
neither fence, and `tcgen05.wait::ld` only in ts_gemm_simple.

The `cute_ext` examples compile through `cute.experimental.compile` and
`cute.experimental.jit`, which ignore `CUTE_DSL_KEEP_PTX` and `CUTE_DSL_DUMP_DIR` and build for
the GPU present; given the options `--gpu-arch ARCH --keep-ptx` they build for ARCH and keep the
PTX in the compiled function's `artifacts.PTX`. The mixed-input GEMM launches a conversion
kernel before it compiles the GEMM, which built for sm_100a fails first on another GPU. Runs
with `compile` set in `gen_ptx.py` handle both: the compile calls on the kernel named get the
two options and their PTX is written out, and for the mixed-input GEMM `CUTE_DSL_ARCH` is left
unset, so that the conversion is built for the GPU present and runs. Six more kernels, read by
hand:

| Kernel | Arch | Class | Why |
| --- | --- | --- | --- |
| cute_ext_memcpy | sm_80 | agree | no special instructions on either side |
| cute_ext_sgemm | sm_80 | layout | the same instructions per K tile; the port is built for a static K and unrolls it, the DSL loops over a runtime K; the DSL's `cp.async` carries its source size (4, the copy size) |
| cute_ext_dense_gemm_persistent.1sm, .2sm | sm_100a | by design | 2-d TMA for 3-d (no batch mode), the producers' tails drain their pipelines (both in the example's header); the DSL prefetches the three tensor maps (`prefetch.tensormap`), the port does not; the `cute_ext` pipelines' waits and arrives are `.relaxed` where cute-rs's are the default acquire and release; the DSL initialises the barriers from several lanes |
| blackwell_mixed_input_gemm.m_scale, .k_scale | sm_100a | by design | 2-d TMA for 3-d, no `setmaxnreg` (the warps keep their budget), other named-barrier ids (all in the example's header); the DSL initialises its 64 or 94 barriers unrolled where cute-rs loops |

Not compared: `all_reduce_two_shot_multimem` (the DSL example needs `cuda.core` and several
GPUs); `gen_ptx.py`'s `NOT_COMPARED` lists the examples with no DSL kernel to compare.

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

Three more kernels move data or schedule tiles: `pipe.cp_async.data` (sm_90: a producer warp
copies each tile with 16-byte `cp.async` and commits it with `cp.async.mbarrier.arrive.noinc`, a
consumer warp reads the stage and writes `2 x + i`), `pipe.tma_async.data` (sm_90a: TMA loads of
64x64 Float16 tiles through a `PipelineTmaAsync`, a consumer warp summing columns) and
`sched.clc` (sm_100a: the CLC scheduler's loop, a worker warp walking tiles and a scheduler
warp issuing `clusterlaunchcontrol.try_cancel` through a one-stage `PipelineClcFetchAsync`). The
two data pipelines are `form` (the DSL's `cp.async` carries its source size, its TMA load an L2
cache hint). `sched.clc` differs only where the DSL's `PipelineClcFetchAsync` arrives on its
barriers through the cluster window (`mapa`, `.shared::cluster`) where cute-rs, for a one-CTA
cluster, arrives on the CTA's own; and NVVM drops the scheduler warp's `get_first_ctaid` queries,
whose coordinates that warp does not use, where cute-rs keeps them. CuTe DSL builds
`PipelineCpAsync` for sm_90 and later only, so the cp.async kernel's output could not be compared
on the RTX 2000 Ada; on an sm_90 GPU `gen_pipes.py` saves it under `OUT_DIR/cases/` and
`cutedsl-check outputs OUT_DIR/cases` compares it. On an H100 its three cases (1, 4 and 9 tiles of
random Float32) are bit-identical to CuTe DSL's, and the simulator gives the same output. The
TMA-UMMA and UMMA pipelines with data are the tutorial GEMMs `blackwell_fp16_gemm.0` and
`ts_gemm_simple` of the table above.

```bash
python cutedsl-check/reference/gen_pipes.py pipes/ pipe.cp_async.data
cargo run --release -p cute-rs-cutedsl-check --features cuda -- outputs pipes/cases
```

`reference/gen_sched.py` records, for `StaticPersistentTileScheduler`, the grid
`get_grid_shape` gives and the params' cluster layout for 1,008 host configurations (problem,
cluster shape, swizzle, raster order, active clusters), and the tiles each CTA is given, from a
kernel run on the GPU: 72 configurations in one-CTA clusters (`tiles` lines), and on an sm_90 GPU
240 in clusters of 2x1, 1x2, 2x2, 4x1 and 1x4 CTAs (`ctiles` lines: six problems, among them
ones whose M or N is not a multiple of the cluster's, swizzle 1 and 2, both raster orders, 2
and 5 active clusters), where each CTA of a cluster records its own tiles, padding tiles
included. `cutedsl-check sched FILE` computes the same, the kernel in cute-rs's simulator with
the same clusters. With CuTe DSL 4.8.1 on an H100 all 1,320 lines are the same (on the RTX 2000
Ada, without the clustered lines, all 1,080). Found and fixed: the unswizzled cluster layout
gives an extent of 1 the stride 0, as CuTe DSL's does.

```bash
python cutedsl-check/reference/gen_sched.py sched.tsv
cargo run --release -p cute-rs-cutedsl-check -- sched sched.tsv
```

`--only host|device|clusters|clc|grouped` records one kind of line and `--cluster 2x1` the
clustered lines of one shape, so that a shared GPU is held in short runs; the files can be
concatenated.

`--only clc` and `--only grouped` record the cluster launch control scheduler and the grouped
GEMM's, each from `cutlass.utils` and, with `--examples`, from the examples' `helpers` package
that cute-rs ports. For CLC: the params' cluster layout and `get_grid_shape` for 480
configurations (ten problems, six cluster shapes, swizzles 1 to 4, both raster orders), and the
tile `initial_work_tile_info` gives each CTA of the grid, from a kernel run on the GPU, for 288.
A CLC query's answer is the first CTA of a cancelled cluster, which the scheduler maps with the
same function, so these tiles are every tile a schedule can hand out; which cluster is
cancelled is the hardware's choice, and the query needs sm_100 (its PTX is compared above). For
the grouped scheduler: 216 runs of a one-warp kernel walking its tiles (`tile_idx`, the group,
the tile's M and N in it, the group's shape and K tiles), over four sets of groups (one group;
three; four with a K = 0 and a 1x1x1 group; 40 groups of ragged shapes, more than a warp has
lanes), three cluster shapes, two CTA tiles, 1, 3 and 8 active clusters, with and without
`use_cached_problem_shapes`. Both schedulers take a CTA's place in its cluster from its block
index, so the kernels run without clusters on the RTX 2000 Ada.

```bash
python cutedsl-check/reference/gen_sched.py --only clc --examples cutlass/examples/python/CuTeDSL sched-clc.tsv
python cutedsl-check/reference/gen_sched.py --only grouped --examples cutlass/examples/python/CuTeDSL sched-grouped.tsv
cargo run --release -p cute-rs-cutedsl-check -- sched sched-clc.tsv
```

| | `clc_grid` | `clc_tiles` | `grouped` |
| --- | ---: | ---: | ---: |
| same | 468 | 348 | 216 |
| differ | 492 | 228 | 0 |

Every line that differs is swizzled (swizzle 2, 3 or 4 that does not divide the clusters along
the swizzled mode), and the same for both copies of the scheduler: CuTe DSL launches the
clusters of the unpadded problem (`get_grid_shape`'s z), which its padded cluster layout then
maps partly onto padding clusters, so 220 of the 228 schedules leave real tiles unvisited
(problem (3,2,1), swizzle 2 along N: tile (2,1,0) is never handed out, (3,0,0), past M, is).
cute-rs launches the padded layout's clusters (documented on
`ClcDynamicPersistentTileSchedulerParams::get_grid_shape`); its list of tiles starts with
CuTe DSL's in every line.

## Kernel outputs

`reference/gen_outputs.py` runs NVIDIA's example kernels on seeded inputs on the GPU present and
keeps the inputs and outputs (the cases that need sm_90 are skipped on an older GPU) (raw little-endian files and a `case.txt` naming the example, its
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

Both take case names or prefixes of them (`hopper_gemm.f16`); `gen_outputs.py --list` prints
the names. On a GPU shared with other work, `outputs --no-sim` holds it only while the ports
compile and run, and a later `outputs --sim-only` simulates the smallest case of each group and
compares the simulator with the GPU outputs that run saved, without touching the GPU.

Where the bits differ, both sides are measured against a float64 reference computed from the
inputs. A difference counts as explained only when the port is documented to compute the value
another way and its largest error is at most twice CuTe DSL's; sums whose order neither side
fixes (`red` from many threads) are held instead to the bound on any order of summation. Any
other difference is a fault and makes the exit status 1. The smallest case of each group is also
run in the simulator, and the simulator's outputs compared with the GPU's (reported only). The
ports are compiled with FMA contraction on, as CuTe DSL compiles; `--no-fp-contract` turns it
off. The recorded files are NVIDIA's output and are not kept in this repository.

With CuTe DSL 4.8.1 on an RTX 2000 Ada (sm_89), 95 cases, 97 runs of 16 ports: 90 bit-identical, 7 differ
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
| ts_copy_persistent_skip_tile | Float16, 6x256 (2 skipped tiles), 256x512 (4) and 33x640 (3); the tutorial's tiles are 128 columns and one CTA each, the port's 64 columns on 3 persistent CTAs | identical |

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

On the RTX 2000 Ada the examples that need sm_90 were not compared (the DSL's mbarrier waits
of `warp_named_barrier`, `pipeline_software_fill` and `cp_async_mbarrier_arrive_cta` need sm_90);
they are below.

### On an H100

With CuTe DSL 4.8.1 on an H100 PCIe (sm_90, 114 SMs): the 94 runs above and 89 that need sm_90,
183 runs of 26 ports. 163 are bit-identical and 20 differ in the last bits for a documented
reason: the kinds above, and the log-sum-exp of the 14 `hopper_fmha` cases (below), whose
attention output is bit-identical in all 14.

The Ada's cases give the same verdicts on the H100 but for `block_reduce`, whose random Float32
and Float16 sums came out identical this time (the order of the `red`s is not fixed): 89
identical, 5 rounding (`cta_norm` RMSNorm Float32 N = 1024 with the same 675 elements,
`call_bypass_dlpack` with 50 and 639, `red` Float32 random with 1 of 1 each).

Rerun on 2026-11-30 with the present code (after the changes to the atoms' forms, the layouts
with runtime sizes and the tcgen05 layouts) on an H100 SXM (sm_90, 132 SMs), on the same
recorded inputs and NVIDIA outputs: 183 runs, 161 bit-identical, 22 rounding, no fault. Every
run gives the verdict and the count of differing elements it gave before except two, both sums
whose order neither side fixes: `block_reduce` BFloat16 random (sm_90 cases) and Float16
random (the Ada's cases), identical before, now 6 of 16 sums apart, each within the bound for
any order of summation (the `red` sums of `block_reduce` BFloat16 of the example's data and of
`red` Float32 random differ as before, by other amounts).

| Example | Cases | Result |
| --- | --- | --- |
| hopper_gemm (`dense_gemm.py`) | Float16 A/B with Float32 or Float16 accumulator and Float16 or Float32 C; BFloat16; E4M3 x E4M3 to Float16, E4M3 x E5M2 to Float32, E5M2 x E5M2 to E5M2; Int8 x Int8 to Int32, Uint8 x Int8 to Float16; majors kkn, mnm, mkn, knm, kkm; tiles 128x128, 128x256 (two MMA warpgroups), 64x64, 64x128, 128x64; clusters 1x1, 2x1, 1x2, 2x2; 26 problems from 64x128x160 to 1024x1024x1024, ragged ones (1000x776x520, 520x392x264) and batches (L = 3, 4) | identical (26 of 26) |
| hopper_persistent_gemm (`dense_gemm_persistent.py`) | Float16, tile 128x128 in 2x1 clusters with swizzle 2 rastering along M, 128x128 in 1x2 with swizzle 1 along N, 128x256 in 1x1 with swizzle 4; 384x256x128, 1024x1024x512, 2000x1032x264x2, each with 3 active clusters or the device's | identical (12 of 12) |
| hopper_fmha (`fmha.py`) | Float16 and BFloat16, head dimension 64 and 128, tiles 64x128 and 64x64, static and persistent, no mask, residual, causal, a (64, 32) window and causal with the end of Q aligned with the end of K; GQA; 14 problems from 1x128x128 (2 heads) to 2x1024x1024 (8 heads) | O identical in all 14; the log-sum-exp differs by 1 or 2 Float32 ulp in 21% to 57% of its rows: FAULT, below |
| warp_named_barrier, pipeline_software_fill | 2 and 4 stages, 8 and 16 tiles, random Float32 | identical |
| cp_async_mbarrier_arrive | `_cta.py`; `_cluster.py` (2-CTA cluster) | identical (of the cluster port's output, the 8 elements the example writes: the port writes each CTA's whole tile from its own shared memory, the example CTA 1's from distributed shared memory) |
| tma_copy (`tma_v0.py`), tma_transpose (`tma_v1.py`) | Float16; 512x128, 256x256, 200x144, 1000x2000; 128x128, 256x128, 144x208, 1024x2048 | identical |
| ts_copy_tma, ts_merge_copy | 6x256, 256x512; 1024 and 8192 elements, B through TMA and not | identical |
| programmatic_dependent_launch | 256x256, 1000x1024, both kernels with `use_pdl` (the port's copy w back to the host between them) | identical |
| rmsnorm_cluster in clusters | the example's cluster sizes on sm_90: Float16 8x24576 (2 CTAs), 4x131072 (8); BFloat16 8x32768 (2); Float32 8x49152 (2), 3x131072 (4) | identical |
| block_reduce, BFloat16 sums (`red` of BFloat16 needs sm_90) | the example's data and random data | identical |

The log-sum-exp: CuTe DSL's `tail` computes it as `s_max * scale_softmax + _math.log(sum)`,
which it compiles to the precise `logf` (an inlined polynomial; its PTX has no `lg2`). The port
took `Value::ln` (`lg2.approx.f32` times ln 2) there, which this comparison showed as a fault:
21 to 57% of the rows differed and the port's largest error against float64 was up to twice
CuTe DSL's. It now takes `cute_rs::math::log(sum, false)`. What is left is cute-rs's precise `log`
(fdlibm's algorithm) rounding a few arguments the other way from CUDA's `logf`: 1 to 4% of the
rows (3 of 256 to 480 of 16,384) by one or two ulp, the port's largest error at most 1.18 times
CuTe DSL's and equal in half the cases.

On 2026-12-01 every case of this section was recorded again on another H100 SXM, with the
file cache off, and compared with the ports as they are now (`elect.sync`, the new `erf`):
217 runs with the Ada's cases, the same verdicts as before, none in fault.

The three Hopper ports that had only run in the simulator were recorded on an H100 SXM
(sm_90, 132 SMs) on 2026-11-30: 35 cases, all with the device's `max_active_clusters` or 3
clusters, so that clusters walk several tiles. 30 are bit-identical and 5 differ in the last
bits for a documented reason; no fault.

| Example | Cases | Result |
| --- | --- | --- |
| hopper_fp8_2xacc_gemm (`dense_gemm_fp8_2xacc.py`) | E4M3 A and B, D Float16, Float32 or E4M3; tiles 128x128, 128x256 (two MMA warpgroups), 64x64, 128x64; clusters 1x2, 2x1, 2x2, 1x1; promotion intervals 4, 8, 12 (a residue) and 16; scales 1, 0.5 x 2, 0.25 x 0.5, 1.5 x 0.75; swizzle 1 and 2, both raster orders; 10 problems from 128x128x128 to 1024x1024x1024 and K up to 2048, ragged ones (1000x776x528) and a batch (L = 2) | identical (10 of 10) |
| hopper_fp8_gelu_gemm (`dense_gemm_fp8_gelu_persistent.py`) | `erf_gelu` and `poly11_gelu`; E4M3, E4M3 x E5M2, E5M2 and Float16 A and B; C Float16, BFloat16, Float32; majors kkn and (Float16) mnm; tiles 128x128, 128x256, 64x128, 128x64 in 1x1, 2x1, 1x2 and 2x2 clusters; a scale of 1 and scales whose product is not (`apply_scale`); 9 problems from 256x256x256 to 2048x1024x768x2 | identical with `poly11_gelu` (4 of 4); with `erf_gelu` 0.5 to 2% of C differ in the last bits (5 of 5, below) |
| hopper_grouped_gemm (`grouped_gemm.py`) | Float16 to Float16 or Float32, E4M3 to Float16, Int8 to Int32; majors kkn and mnm; tiles 128x128, 128x256, 64x64, 64x128 in 1x1, 2x1, 1x2, 2x2 clusters; both tensor-map update modes (`SMEM`, `GMEM`); sets of groups: 3 ragged ones (48x128x192 to 256x192x64), 4 large ones (to 1024x1024x512, and 8x8x16), one with K = 0, 40 groups (more than the scheduler's search window) | identical (16 of 16) |

The erf GELU: CuTe DSL compiles `cute.erf` to CUDA's `erff` (one polynomial and
`ex2.approx`, inlined: its PTX has no call), and cute-rs's `math::erf` is msun's algorithm.
They round some arguments the other way. A Float16 C of magnitude 10^-3 or more differs by
one unit in the last place (14 to 402 elements a case); the rest of the differences (431 to
19,046) are where 1 + erf(x) cancels (x below about -3) and the result is below 10^-3, at most
4.8e-7 apart. In the case with Float16 inputs and a Float32 C, where the GEMM is nearly exact
and the error of each element against the float64 GELU means something, 1,428 of 65,536
elements differ, cute-rs's is the closer in 987 of them, and the largest errors among them
are 9.0e-6 (cute-rs) and 9.3e-6 (CuTe DSL). The whole outputs' largest errors are the same on
both sides in every case, set by the GEMM: the FP8 tensor cores sum products with fewer bits
than Float32 (the reason for the 2xAcc example), so neither build's output meets
`dense_gemm_fp8_gelu_persistent.py`'s own tolerance for fractional FP8 inputs with K in the
hundreds (`tests/gpu_hopper.rs` checks the FP8 cases on small integers).

The grouped GEMM's groups each pass the example's alignment check (every contiguous extent a
multiple of 16 bytes). A group that does not (M = 130 with M-major A or C) gives wrong tiles
on the device; the simulator refuses it (a tensor map whose stride is not a multiple of 16
bytes), as the example's host refuses it.

The simulator ran the smallest case of each group of the sm_90 cases: it equals the GPU on the
integer GEMMs and the copies, pipelines and PDL kernels, and differs on every floating-point
WGMMA GEMM (4 to 127 of the Float16, BFloat16 and E5M2 outputs, 22% of the E4M3 GEMM's Float16
ones, most Float32 ones: the tensor cores do not sum in Float32 one product at a time, the
simulator does), on FMHA (the simulator rounds `exp2`, `lg2` and `rcp` correctly), on the
clustered RMSNorms (`rsqrt.approx`, as on the Ada) and in one element of a BFloat16 sum (the
order of the `red`s).

In the rerun the simulator, with its default tensor-core model (the Ada's), equals the H100 on
36 of the 46 runs of the Ada's cases, 16 of the 44 groups of sm_90 cases and 1 of the 18 groups
of the three newer ports (the Int8 grouped GEMM). With `CUTE_RS_SIM_MMA=hopper`, whose fitted
rules cover `wgmma` and the H100's FP8 `mma.sync`, it equals the H100 on 42 of 46, 33 of 44 and
16 of 18. What still differs under that model: FMA contraction and `rsqrt.approx` (`cta_norm`,
`rmsnorm_cluster`, the clustered RMSNorms), the approximate `exp2`, `lg2` and `rcp` of FMHA
(the simulator rounds them correctly), and the two polynomial-GELU cases simulated (21,407 and
29,992 of 65,536 outputs). Those two are FMA contraction as well, made visible by the clip:
every x at or below -3.5 takes the polynomial's value at -3.5, which is -6.0e-8 evaluated as
written (clipped to 0, so the simulator returns -0) and +3.0e-8 with each Horner step fused,
as the device's compiler fuses them (so the device returns 3.0e-8 x). Recomputed from the
saved inputs, 21,336 and 29,890 elements have x at or below -3.5; none of the device's outputs
there is zero, and in the BFloat16 case 21,335 of them are x times the fused constant.

Not compared: `redux_sync` kernels 2 to 4 (sm_100 only in the example), `fp4_x2_tensor` and
`cooperative_launch` (the DSL kernels print and write no tensor), `async_pipeline` (a notebook)
and `all_reduce_two_shot_multimem` (several GPUs).

### On a B200

With CuTe DSL 4.8.1 on a B200 (sm_100, 148 SMs), on 2026-11-30: the first comparison of the
Blackwell ports with NVIDIA's builds. There are 51 cases of 4 ports, recorded by
`gen_outputs.py` (its sm_100 cases, which it skips on older GPUs; the WGMMA cases run only on
sm_90) and run by `cutedsl-check outputs`. All 51 are bit-identical, with no rounding
difference and no fault. The inputs are normal Float16 values, except for the NVFP4 GEMM, whose
A and B take every E2M1 code and whose UE4M3 scale factors run from 0.25 to 3.25. The ragged
problems check that both sides clip the same partial tiles. The persistent kernels run with the
device's `max_active_clusters`.

| Example | Cases | Result |
| --- | --- | --- |
| blackwell_fp16_gemm (tutorial `fp16_gemm_0.py` to `fp16_gemm_4.py`) | `fp16_gemm_0` (1 CTA, 128x256 tiles) and `fp16_gemm_1` (CTA pair, 2x1 cluster, multicast) on whole tiles: 128x256x64 to 1024x1024x1024. `fp16_gemm_2` (warp-specialized, TMA store), `fp16_gemm_3` (static persistent), `fp16_gemm_3_1` (CLC) and `fp16_gemm_4` (preferred 2x4 and fallback 2x1 clusters, CLC), each on 256x256x128 (512x1024x128 for `fp16_gemm_4`), 1000x1528x520 and 2048x2048x1024 | identical (18 of 18) |
| blackwell_dense_gemm (`dense_gemm.py`, `use_tma_store`) | One CTA with 128x128 tiles; a CTA pair with 256x128 tiles in 2x1 and 2x2 (multicast) clusters. Float16 and Float32 C; N-major C and (Float16) M-major C. 21 problems from 128x128x64 to 2048x2048x1024, including ragged ones (200x136x200, 264x264x136, 1000x776x520, 1000x1528x520) | identical (21 of 21) |
| cute_ext_dense_gemm_persistent (`cute_ext/blackwell/dense_gemm/dense_gemm_persistent.py`) | Float32 D. The port's four configurations: 1SM 128x64 in 1x1; 2SM 256x64 in 2x1 and 2x2; 1SM in 1x2 preferred and 1x1 fallback clusters with swizzle 2 rastering along N. Problems 256x128x128, 200x104x72, 1000x776x520, 2048x2048x1024 | identical (9 of 9) |
| blackwell_nvfp4_gemm (`nvfp4_gemm_0.py`, called on pointers as its `utils.run` calls it) | Float4E2M1FN A and B, UE4M3 scale factors in CUTLASS's blocked layout, Float16 C; 128x256x256, 256x512x512, 1024x1024x2048 | identical (3 of 3) |

The simulator ran the smallest case of each of the 19 groups. With its Blackwell tensor-core
model (`CUTE_RS_SIM_MMA=blackwell`, fitted on the same day from random kernels) it equals the
B200 on all 19. With the default model it equals the B200 on the NVFP4
GEMM. On the Float16 outputs it differs in 0.02% to 0.12% of elements (12 to 648 a case), each
side's largest error against float64 being the same to three digits. On the Float32 outputs
(dense GEMM Float32 C, cute_ext D) it differs in 53% to 84% of elements, its largest error 1.2
to 1.7 times the device's: the tensor cores do not sum in Float32 one product at a time, and
the default model does, as with WGMMA on the H100.

Not compared on Blackwell: the mixed-input GEMM (the port is reduced: build-time sizes and its
own Int4 and scale layouts); the UE8M0 NVFP4 variant (`nvfp4_gemm_0.py` fixes UE4M3);
`nvfp4_gemm_1.py`, `fp16_gemm_5.py` and `fp16_gemm_6.py` (not ported); the EFC examples;
`dense_gemm.py` without the TMA store, with batches, or with Float8/Int8/TF32 inputs or M-major
A and B (not ported); the rest of `blackwell/kernel` (attention, grouped, blockwise, conv,
distributed, MoE).

On 2026-12-01, on another B200: the 51 runs above again, all identical, and 95 runs of six more
groups (the mixed-input GEMM, the UE8M0 NVFP4 variant, the three EFC examples and
`rmsnorm_cluster`): 83 identical, and 12 that differ by rounding, the `gelu`, `silu`,
`sigmoid` and `tanh` epilogues of the activation example. `gen_outputs.py --compile-only
sm_100a` traces and compiles each case with CuTe DSL and stops before the launch, so the
recorder's side can be checked without the GPU.

Rerun (on the pod, results under `gpu-results/b200-20261130/ports/outputs/`):

    python reference/gen_outputs.py --examples CUTEDSL_EXAMPLES rec \
        blackwell_fp16_gemm blackwell_dense_gemm cute_ext_dense_gemm_persistent blackwell_nvfp4_gemm
    cutedsl-check outputs rec --no-sim
    cutedsl-check outputs rec --sim-only

### Speed on a B200

`gemm_speed` and `reference/time_gemms.py` also time the Blackwell GEMMs, named alike:
`bwtut.G.MxNxK` (the tutorial `fp16_gemm_G.py`, G `0`, `1`, `2`, `3`, `3_1`, `4`),
`bwdense.V.MxNxK` (`dense_gemm.py` with the TMA store, V `1cta` 128x128, `2cta` 256x128 in 2x1,
`mc` 256x128 in 2x2) and `bwext.V.MxNxK` (cute_ext's persistent GEMM with Float32 D, V `1sm`,
`2sm`, `mc`, `fb`, the port's four configurations); K-major Float16 A and B uniform in [-1, 1),
row-major C, the device's `max_active_clusters`, each kernel launched 20 times and then 100
times between CUDA events, under a GPU lock, in alternating rounds with NVIDIA's builds and
`torch.matmul` (cuBLAS). At 8192 x 8192 x 8192 on 2026-11-30 (ms, median and minimum; the
medians move by up to 10% between rounds on this shared, power-limited GPU, the minima much
less):

| Kernel | cute-rs | CuTe DSL 4.8.1 |
| --- | --- | --- |
| `fp16_gemm_0` | 0.997 / 0.903 | 0.946 / 0.857 |
| `fp16_gemm_1` | 1.007 / 0.899 | 0.918 / 0.803 |
| `fp16_gemm_2` | 0.926-0.977 / 0.781-0.789 | 0.792 / 0.785 |
| `fp16_gemm_3` | 0.875-0.939 / 0.771-0.779 | 0.880 / 0.767 |
| `fp16_gemm_3_1` | 0.885 / 0.758 | 0.760 / 0.756 |
| `fp16_gemm_4` | 0.811 / 0.734 | 0.736 / 0.708 |
| dense GEMM, one CTA | 1.581-1.605 / 1.372-1.379 | 1.199-1.200 / 1.115-1.118 |
| dense GEMM, CTA pair | 1.618-1.640 / 1.449 | 1.090-1.149 / 0.970-1.000 |
| dense GEMM, CTA pair, 2x2 multicast | 1.675 / 1.636 | 1.163 / 1.069 |
| cute_ext persistent, 1SM | 2.190 / 2.083 | 2.091 / 1.940 |
| cute_ext persistent, 2SM (before the fix below) | 6.229 / 6.222 | 2.074 / 1.962 |
| cute_ext persistent, 2SM (relaxed producer arrivals) | 2.288 / 2.220 | 2.074 / 1.962 |
| cute_ext persistent, 2SM, 2x2 multicast (before) | 7.077 / 7.048 | 2.399 / 2.335 |
| cute_ext persistent, 2SM, 2x2 multicast (relaxed) | 2.640 / 2.593 | 2.399 / 2.335 |
| cute_ext persistent, 1SM, 1x2 preferred and 1x1 fallback | 1.980 / 1.971 | 1.893 / 1.858 |
| cuBLAS (`torch.matmul`, Float16 C) | | 0.694-0.769 / 0.685-0.695 |

The tutorial GEMMs are level by their minima (`fp16_gemm_2` to `_4` within 0-4%); their medians
differ by more than the rounds repeat, and the 2026-11-25 gap (0.68 against 0.53 ms) came from
NVIDIA's builds being timed on `torch.ones` inputs and averaged over 20 launches.

**The 2SM cute_ext GEMM** was three times slower at every size (2048^3, 8192x8192x1024,
8192^3), and its time did not move with 8 mainloop stages instead of 4 (NVIDIA's fell from 2.07
to 1.56 ms) nor with a 256x128 tile (the same time per k-tile): the pair ran one k-tile at a
time. The cause: the TMA producer of the non-leader CTA arrives on the leader's full barrier
with `mbarrier.arrive.release.cluster`, before which `ptxas` puts a `MEMBAR.ALL.GPU`, which
waits for that thread's TMA loads to land before the next k-tile is issued. NVIDIA's cute_ext
arrivals are relaxed. The TMA and CLC producers' peer arrivals are now relaxed
(`src/cute_ext/pipeline_ops.rs`; their thread wrote nothing the other side reads, the loads'
bytes complete the phase): 2SM 6.23 to 2.29 ms (NVIDIA 2.07), 2x2 multicast 7.08 to 2.64 ms
(NVIDIA 2.40), the 1SM configurations unchanged; with 8 stages 2.12 ms against NVIDIA's 1.57, so
the pair now runs ahead but less far than NVIDIA's. The rest (about 10%) is not explained; the
epilogue's releases of the accumulator to the leader are still cluster-scope releases from
every thread (once per tile), a candidate not measured.

**The dense GEMM** (non-persistent, one tile a CTA) is 23-45% slower by the minima, and the
gap is in the main loop: timed at K = 512, 2048 and 8192, the time per k-tile is 1.8 times
NVIDIA's (one CTA: 0.35 against 0.19 us a k-tile a wave), the fixed cost per tile 1.3 times
(3.4 against 2.7 us). Stage count, tile, cluster and grid are the original's for the same
options. The PTX main loops match NVIDIA's instruction for instruction (TMA loads, `try_wait`
peeks, MMAs, commits; the DSL's TMA loads carry `.L2::cache_hint` with policy 0); the SASS of
the one-CTA kernel is 1,288 instructions against 664, with 17 `ELECT`s against 8 (the MMAs are
issued under an `activemask` election, not `elect.sync`), which is where to look next. Tried
and measured without effect (not kept): moving the `tcgen05.fence::after_thread_sync` that
follows each mbarrier wait out of the `try_wait` spin loop, so that `ptxas` emits its
backing-off wait (NVIDIA's SASS has 11 `NANOSLEEP`s against cute-rs's 1); 256-byte L2 promotion
in the TMA descriptors; no `tcgen05.fence::before_thread_sync` before the producer's
`arrive.expect_tx` (the MMAs are issued by the same warp; 0.404 ms at 8192x8192x2048 either
way). The gap grows as the tile shrinks, with the tile count: at 8192x8192x2048 (one CTA,
`bwdense.1cta+tMxN`) 128x256 0.244 against 0.224 ms (as our tutorial `fp16_gemm_0`, the same
main loop on a 128x256 tile: 0.240 against 0.220), 128x128 0.404 against 0.248, 128x64 0.766
against 0.355. The two ports' PTX main loops are alike (prologue loads, try_wait, expect_tx, two
TMA loads, four MMAs, commit); `fp16_gemm_2` to `_4`, which are level, are persistent and
warp-specialised, so the cost looks tied to each CTA's start and end or to the main loop of a
small tile on a non-persistent grid, not yet separated. It is not co-residency: grids of
exactly 148, 296 and 592 one-CTA 128x128 tiles (K = 8192) take 0.054, 0.101 and 0.195 ms in
cute-rs and 0.041, 0.072 and 0.136 ms in NVIDIA's build, both about doubling per doubling, so
one wave of CTAs is already 1.3 times slower (0.42 against 0.32 us a k-tile). Saved logs, SASS
and the tried patch:
`gpu-results/b200-20261130/ports/speed/`.

## What it does not cover

Basis strides are drawn only for the first layout of a call, with integer scales; runtime
values only for 21 operations, and the comparison of traced answers is of their text. The
tensor maps are compared field by field, but of static tensors only (and CuTe DSL's static
im2col load does not build, so that PTX is of a build with runtime extents); the CLC scheduler is compared on the host, by the tiles it starts each CTA on and by
its PTX, not in a run. Beyond these, the atoms, the special instructions of the example kernels and the
outputs of those that run on sm_89, sm_90 and sm_100, nothing is compared: not the rest of the
code generated.
