# Symbolic runs: statements for every input

`Kernel::prove` runs a kernel in the simulator once and returns statements that hold for
every value of its input buffers, at the launch configuration, buffer sizes and scalar
arguments of that run. It is a symbolic execution of one path, not a general verifier:
it either establishes that every value of the inputs takes the path it ran (and then
reports what that path computes), or it reports the decisions that depend on the data and
proves nothing.

```rust
use cute::sim::symbolic::Expr;

let proof = kernel.prove(launch, &inputs, &SimOptions::default())?;
proof.written_exactly_once("c")?;
proof.is_sum_of_products("c", |e| {
    let (i, j) = (e / n, e % n);
    (0..k).map(|l| vec![Expr::input("a", i * k + l), Expr::input("b", l * n + j)]).collect()
})?;
```

`cargo run --example prove_gemm` prints a proof for a small GEMM and the refutation of one
that skips its last k-block. `tests/symbolic.rs` proves an element-wise kernel, a `cp.async`
copy and a TMA copy exactly, and the Ampere (`mma.sync`) and Hopper (`wgmma`) GEMMs of
`examples/` as sums of products.

## How it works

Beside every register value of every thread and every byte of global, shared and local
memory, the run keeps a term: how the value was computed from the input elements
(`a[3]`, `a[3]*b[5] + c[0]`), or nothing if it does not depend on them. Each element of a
parameter buffer starts as its own input term. The concrete simulation is unchanged and
supplies the values that do not depend on the inputs; each instruction has a transfer
function that computes its results' terms from its operands' terms. The inputs' concrete
values are only used to run the kernel; the statements below do not depend on them.

## What is established

**1. Data independence.** At every instruction the run checks that the operands that decide
control flow, which memory is touched or which threads take part have no term: branch conditions (`if_`, `while_carry`), loop
bounds and steps, every address and index, predicates of predicated loads, stores and
copies, warp masks, shuffle sources, barrier ids and thread counts, mbarrier operands,
descriptors and coordinates of TMA copies and warpgroup MMAs, integer divisors and shift
amounts, assumed properties (`assume`), values promised warp-uniform, the conditions of
device assertions, and the condition of a select one of whose operands a masked load left
undefined. When all of them hold, every value of the inputs makes the kernel take
the same path, touch the same addresses, and run in the same interleaving under the same
schedule. The checks the simulator made along that path (bounds, alignment, uninitialised
reads, races and missing waits under that schedule, barriers and mbarriers, the order of
asynchronous operations) therefore come out the same for every input, and so does what
the path computes, as a function of the inputs.

If one of these operands has a term, the kernel is outside what this method proves.
`prove` returns `ProveError::DataDependent` listing each such decision: source location,
block and thread, what the value decides, its term, and the input elements it mentions.
No proof is returned. A value that comes from an instruction the run does not model is
treated as possibly input-dependent and reported the same way, naming that instruction.

A simulation error is returned as it is (`ProveError::Simulation`), with the message
`simulate_with` gives: a kernel with a missing wait fails exactly as it does under the
plain simulator.

**2. Coverage.** For each parameter buffer, how many times each element was written.
`written_exactly_once` and `written_times` compare those counts with what the caller
expects (zero for elements the kernel must leave alone); `writes_agree` checks that the
writes of an element written more than once had the same term. A write is one thread's
store of the element in one instruction (the two 8-byte halves of a 16-byte store count
once), or one landing of an asynchronous copy (TMA store, bulk copy to global memory).

**3. The function computed.** The final term of every element, compared with a
specification given as `Expr`s over input elements:

* `equals` compares terms exactly: the same operations in the same order on the same
  elements. Terms keep the floating-point structure: additions, multiplications,
  negations and multiply-adds as such (the two operands of one addition or
  multiplication may come in either order, which IEEE 754 arithmetic allows up to the
  payload a NaN result carries; associativity is not used, so `(a + b) + c` and
  `a + (b + c)` differ), conversions between floating-point
  types (widening, narrowing, the tensor core's TFloat32 truncation) as conversion nodes,
  and each element of an `mma.sync` or `wgmma` as one node holding its accumulator and its
  products in the order of K. An exact match fixes the rounding as well, as the IR and the
  simulator define each operation: it is the check for copies and element-wise kernels.
* `is_sum_of_products` reads the final term as a polynomial over the real numbers:
  every addition, multiplication, multiply-add and MMA sum is taken as exact and in any
  order and grouping, and every conversion between floating-point types as the identity.
  It establishes which products are summed into each element, each the number of times
  listed (once each, for a GEMM), and that nothing else is added. It establishes nothing
  about floating-point rounding, summation order, overflow, infinities and NaNs, or the
  precision of the accumulator; the conversions it read as the identity are listed in its result, each
  marked exact (a widening such as Float16 to Float32) or a rounding (such as the Float32
  accumulator narrowed to Float16 at the end of the Hopper GEMM).

A failed check returns a `Counterexample`: the output element, the term found, the term
expected (for a sum, the products missing or extra), and the instruction, source location,
block and thread of the last write to the element.

## Instruction models

Exact transfer functions (the result's term is built from the operands' terms):

* register moves: bitcasts, `make_warp_uniform`, `assume`, selects with an input-free
  condition, loop-carried values, the results of `if`, the operand fences of `wgmma`,
  `shfl.sync` (from the source lane the instruction reads);
* `Pack` and `Unpack` of byte-sized parts, and any load of bytes that several stores
  wrote (the bytes are reassembled, and a value split and put back together is the value);
* loads and stores of every width, predicated or not, to global, shared (including another
  CTA's) and local memory;
* `cp.async`, `cp.async.bulk` (global to shared, shared to a peer CTA, shared to global
  without `.cp_mask`), `st.async`, and TMA tile loads (multicast included) and stores of
  byte-sized elements, each landing its captured bytes when the concrete copy lands;
* `ldmatrix` (the 16-bit and 8-bit forms without unpacking) and `stmatrix`, through the
  same PTX ISA fragment layouts the simulator uses;
* floating-point addition, subtraction, multiplication, negation, multiply-add and
  conversions between floating-point types;
* dense `mma.sync` and `wgmma.mma_async` (A from shared memory or registers, B from
  shared memory), element by element through the fragment and descriptor layouts.

Opaque but deterministic (a term naming the operation, its types and modifiers, equal only
to the same operation on equal terms): the other unary and binary operations, comparisons,
integer arithmetic on input values, the PTX float, integer and half-precision helpers,
`cvt` with modifiers, inline PTX and MLIR operations run through their simulation
functions, selects with an input-dependent condition, and atomics and reductions (each
new value is the operation on the old one and the operand, in the order the simulator ran
them).

Not modelled (their results are unknown values, which make a proof of a value that uses
them fail and a decision that uses them be reported): votes, `match` and `redux.sync` over
input-dependent operands, block-scaled and sparse `mma.sync`, extended-
precision carry chains on input values, all `tcgen05` instructions and tensor memory,
`multimem`, external device functions without a traced body, cluster launch control
responses, `ldmatrix` with unpacking, sub-byte TMA elements, TMA reduce stores, and
`cp.async.bulk` with a byte mask. A write the run does not model leaves its bytes unknown.
`Proof::unmodelled` lists the instructions that produced unknown values.

## What is not established

* **Other sizes.** A proof is for the launch configuration, buffer sizes and scalar
  arguments of the run. Buffers named in `ProveOptions::fixed` (index tables, masks) are
  constants of the run too: their values are part of the hypothesis.
* **Other schedules.** The data-independence argument covers the schedule the simulator
  ran. `prove_all_orders` runs the four schedules `simulate_all_orders` runs (round-robin
  and run-to-block, each with late and early completion of asynchronous operations) and
  requires every buffer to end with the same terms and write counts under all four; it
  says nothing of other interleavings a GPU may produce. The race and wait checks are the
  simulator's, with their documented scope.
* **Floating-point rounding**, beyond what an exact `equals` fixes: a sum of products
  holds over the real numbers only.
* **The model.** Terms are computed from the simulator's model of each instruction, the
  PTX ISA's layouts as the simulator implements them. Nothing here checks the compiler,
  `ptxas`, the driver or the hardware: the MLIR, PTX and machine code are not examined
  (whether compiled code keeps the rounding of each operation of the IR, rather than
  contracting a multiplication and an addition into one multiply-add, say, is outside a
  proof), and a mistake in a transfer function, or in the simulator, would carry into a
  proof.

## Cost

When `Kernel::prove` is not called, the hooks reduce to a test that the shadow store is
absent at each instruction, memory access and value move, and the simulator runs as
before. A symbolic run keeps a term id per register value per thread and per byte of
memory, an input term per element of each parameter buffer, and an arena of terms (each
MMA element is one node). Against a plain simulation of the same launch (release build):

| kernel | simulate | prove |
|---|---|---|
| `tensorop_gemm`, 128x128x64 | 11 ms | 85 ms |
| `hopper_gemm` (Float16 C), 128x128x256 | 0.33 s | 0.64 s |
| `elementwise_add` tiled, 300x512 | 12 ms | 0.21 s |

The element-wise kernel does little arithmetic per element, so setting up the input terms
of its 460,800 elements dominates.
