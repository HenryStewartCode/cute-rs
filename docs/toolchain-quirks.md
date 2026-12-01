# Toolchain quirks seen in the random-kernel runs

The random-kernel runs of 2026-11-29 ([testing.md](testing.md#random-kernels)) compared the
simulator with an RTX 2000 Ada and an H100 on generated kernels. In nine patterns the
device's result was not the one the simulator computes from the PTX, and the difference
traced back to what the compilers made of that PTX (or, once, of the LLVM IR before it),
not to cute-rs or the simulator. This page gives, for each, the instructions, the inputs,
the value the PTX ISA defines, the value the device gave, the machine code where it was
saved, where it was seen, and how sure the evidence is. They are observations of particular
instruction sequences; only where the ISA's text leaves one result possible is a pattern
called a fault, and that is said for each. A tenth, from the B200 run of 2026-11-30, is a
candidate only (seen once, not reduced; [10](#10-candidate-sm_100a-cvtrzis32f32-of-a-clamped-value-in-a-branch)).

The PTX files are in [`scripts/toolchain-quirks/`](../scripts/toolchain-quirks/), with a
table of inputs and values; the runner is `tests/gpu_toolchain_quirks.rs`:

```bash
cargo test --release --features cuda --test gpu_toolchain_quirks -- --ignored --nocapture
```

It loads each file three ways, with the driver's JIT (as the recorded runs did) and as a
cubin from `ptxas` at `-O3` and at `-O0`, prints each pattern's defined and device values and
whether this device and toolchain show it, and does not fail when a pattern is absent. Each
file is the PTX that ran (with one exception, pattern 9, said there).

## On an H100 80GB HBM3, 2026-11-30

The runner on an H100 80GB HBM3 (sm_90, driver 595.112.07, CUDA 13.2; `ptxas` 12.8.93), its
log in `gpu-results/h100-20261130/sim/quirks/runner2.log`:

| # | Pattern | Driver JIT | `ptxas -O3` | `ptxas -O0` |
| --- | --- | --- | --- | --- |
| 1 | `abs.s16` of -32768, then `cvt.s32.s16` | shown | shown | not shown |
| 2 | `add.s32` that wraps, then `sub.sat.s32` | shown | shown | not shown |
| 3 | `lop3.b32` with a repeated operand, then `or` | shown | shown | not shown |
| 4 | `sin.approx` of inf or NaN, compared | shown | shown | not shown |
| 5 | `fma.rn.bf16x2` of constant signed zeros | not run (no PTX) | | |
| 6 | LLVM: integer to Float16 to Float32 | in the PTX | in the PTX | in the PTX |
| 7 | sm_90: `cvt.rzi.s16` result in a signed use | shown | shown | not shown |
| 8 | `abs.f32` of a NaN, then `cvt.f64.f32` | shown | shown | not shown |
| 9 | sm_90: `bfe.u32` of a constant | shown | shown | not shown |

Every pattern the runner can run shows on this device, with the driver's JIT exactly as with
`ptxas` 12.8 at `-O3` (the same values, element for element, where both were compared), and
none at `-O0`. So each is made by the optimising compiler that the driver's JIT and `ptxas`
share, not by the hardware executing the instructions as the PTX gives them: the same
hardware runs the `-O0` code right. (That the JIT and `ptxas` share it is an inference from
their identical results, not something either documents.) Patterns 1 to 4 were seen on the
Ada with the JIT; on the H100 they are now stand-alone too.

## On a B200, 2026-11-30

The same runner on a B200 (sm_100, driver 595.112.07, CUDA 13.2; `ptxas` 12.8), its log in
`gpu-results/b200-20261130/sim/new/quirks.log`. The PTX files are unchanged (7 and 9 target
sm_90), so the driver and `ptxas` compile them for sm_100 here:

| # | Pattern | Driver JIT | `ptxas -O3` | `ptxas -O0` |
| --- | --- | --- | --- | --- |
| 1 | `abs.s16` of -32768, then `cvt.s32.s16` | shown | shown | not shown |
| 2 | `add.s32` that wraps, then `sub.sat.s32` | shown | shown | not shown |
| 3 | `lop3.b32` with a repeated operand, then `or` | shown | shown | not shown |
| 4 | `sin.approx` of inf or NaN, compared | shown | shown | not shown |
| 5 | `fma.rn.bf16x2` of constant signed zeros | not run (no PTX) | | |
| 6 | LLVM: integer to Float16 to Float32 | in the PTX | in the PTX | in the PTX |
| 7 | `cvt.rzi.s16` result in a signed use | shown (14 of 14) | shown (14 of 14) | not shown |
| 8 | `abs.f32` of a NaN, then `cvt.f64.f32` | shown | shown | not shown |
| 9 | `bfe.u32` of a constant | shown (30 of 30) | shown (30 of 30) | not shown |

As on the H100, every runnable pattern shows with the JIT and at `-O3` and none at `-O0`.
Patterns 7 and 9, found with sm_90 code, also show when the same PTX is compiled for sm_100,
so they are not particular to the sm_90 code path. The random kernels for sm_100a found one
more case, now in the runner as candidate [10](#10-candidate-sm_100a-cvtrzis32f32-of-a-clamped-value-in-a-branch)
(seen once, not reduced): a `cvt.rzi.s32.f32` of a clamped value inside a branch gave -76
for 43.4375 through the driver's JIT; whether `ptxas -O0` shows it was not tried on that
rental.

## Where and with what

| | RTX 2000 Ada | H100 PCIe |
| --- | --- | --- |
| Device | sm_89, compute capability 8.9 | sm_90, compute capability 9.0 |
| PTX from | mlir-opt and LLVM 22 (22.1.8 in the pod's environment log of 2026-11-25) | Ubuntu LLVM 22.1.8 |
| Compiled to machine code by | the driver's JIT | the driver's JIT |
| Driver | 595.112.07 (nvidia-smi: CUDA 13.2), as the pod's log of 2026-11-25 records; the 2026-11-29 runs did not log it | 595.112.07 (CUDA 13.2), logged 2026-11-29 |
| `ptxas` on the machine | CUDA 12.8 (`cuda_12.8.r12.8/compiler.35583870_0`) | the same |

cute-rs leaves PTX to the driver unless `ptxas` is asked for (`CompileOptions::use_ptxas`),
and neither the cross-check nor the reproducers asked: every device value here comes from
code the driver's JIT compiled. `ptxas` 12.8 was used only to look at the machine code
(SASS) of two kernels and in the `bfe.u32` sweep on the Ada. Where this page shows SASS, it
is `ptxas` 12.8's for the same PTX, which is not necessarily what the JIT made.

On the H100 the cross-check compiled every generated kernel for sm_90a (the device's own
target), whether the generator made it with sm_89 instructions only or with sm_90 ones; the
reproducers were compiled for sm_90.

How sure, in three grades:

* **stand-alone**: reproduced in a small kernel of its own on a device;
* **generated only**: seen inside generated kernels, not in a small one;
* **one GPU**: not tried, or not reproduced, on the other GPU.

## 1. `abs.s16` or `neg.s16` of -32768, then a signed use

[`abs_i16_sext.ptx`](../scripts/toolchain-quirks/abs_i16_sext.ptx) (sm_89):

```
ld.global.b16   %rs1, [%rd6];
abs.s16         %rs2, %rs1;
cvt.s32.s16     %r5, %rs2;
st.global.b32   [%rd8], %r5;
```

Input 0x8000 (-32768): defined 0xffff8000, device 0x00008000 (+32768). The other rows
(32767, -1, 5) agree. The same run showed it with `neg.s16` then `cvt.s32.s16` (0x00008000),
`abs.s16` then `shr.s16 15` (defined 0xffff, device 0x0001), and `neg.s16` then
`max.s16` with 0x0f35 (defined 0x0f35, device 0x8000); `abs.s32` then `max.s32` was right.

The ISA does not say what `abs.s16` or `neg.s16` give for -32768, but whatever 16-bit value
they give, `cvt.s32.s16` sign-extends it and cannot give +32768, a 16-bit `shr.s16` by 15
gives 0 or -1, and `max.s16` of 0x0f35 and anything is at least 0x0f35. So the defined
results are unambiguous and these are faults. No SASS was saved.

Seen: Ada, stand-alone, 2026-11-29; in 111 generated kernels of seed 4 on the Ada, and in
generated kernels of every H100 run (about 115 per 3,000). **Stand-alone on the Ada and (2026-11-30)
on the H100.**

## 2. `add.s32` that wraps, then `sub.sat.s32` of the same operand

[`add_then_sub_sat.ptx`](../scripts/toolchain-quirks/add_then_sub_sat.ptx) (sm_89):

```
add.s32         %r2, %r3, %r8;
sub.sat.s32     %r1, %r2, %r3;
```

With `%r8` = x and `%r3` = d: x = 0x3fffff80, d = 0x7f000001 (x + d wraps to 0xbeffff81):
device 0x3fffff80; x = 0x7ffffff0, d = 0x20: device 0x7ffffff0; x = 3, d = 4: 3. The device
returns x, which is what `(x + d) - d` is in exact arithmetic. If `add.s32` wraps, the
saturating subtraction of the wrapped sum gives 0x80000000 in both rows, which the simulator
gives. The same run showed `sub.s32` then `add.sat.s32` (x = 0x80000010, d = 0x20: device
0x80000010, 0x7fffffff if the subtraction wraps) and `mad24.hi.s32` then `sub.sat.s32`.

The ISA gives `add` as `d = a + b` and says `.sat` "limits result to MININT..MAXINT (no
overflow)"; it does not state outright that the plain form wraps. Reading it so (the
destination is 32 bits, and `.sat` exists to avoid the wrap), the result is defined and the
device's is wrong; but since the text does not say it, this page does not call it a fault.
`docs/testing.md` says the pair "is folded to r8": the device's value is `r8`'s, but no SASS
was saved, so the folding is an inference.

Seen: Ada, stand-alone, 2026-11-29; in generated kernel rk_3_1509 (seed 3) on the Ada with
the same operands; on the H100 in rk_11_1920 (`sub.sat` of 0x7fffffe1 and -32: device
0x80000001, defined 0x7fffffff). **Stand-alone on the Ada and (2026-11-30) on the H100.**

## 3. `lop3.b32` with an operand given twice, then `or.b32`

[`lop3_or.ptx`](../scripts/toolchain-quirks/lop3_or.ptx) (sm_89):

```
lop3.b32        %r1, %r3, %r2, %r3, 0x9c;
or.b32          %r8, %r1, %r2;
```

With a = `%r3` and b = `%r2`: where the first and third inputs are equal, table 0x9c gives
b, so `%r1` = b and the `or` gives b. Rows (a, b) = (0xfffffffd, 0xffffffe0),
(0x7fffffff, 0xffffffe1), (0x12345678, 0x0f0f0f0f): defined 0xffffffe0, 0xffffffe1,
0x0f0f0f0f; device 0xfffffffd, 0xffffffff, 0x1f3f5f7f, which is a | b. `lop3` is defined
bit by bit by its table, so the result is unambiguous and this is a fault. No SASS was saved.

Seen: Ada, stand-alone, 2026-11-29; generated kernels on both GPUs (rk_4_354 on both,
rk_11_2211 and rk_11_988 on the H100, where the wrong value became a loop's trip count).
**Stand-alone on the Ada and (2026-11-30) on the H100.**

## 4. `sin.approx` or `cos.approx` of an infinity or a NaN, compared

[`sin_approx_gt.ptx`](../scripts/toolchain-quirks/sin_approx_gt.ptx) (sm_89):

```
sin.approx.ftz.f32  %r1, %r2;
setp.gt.f32         %p1, %r1, 0fC2C80000;   // -100
selp.b16            %rs1, 1, 0, %p1;
```

Inputs +inf, NaN, 1.0: defined false, false, true; device true, true, true. The ISA's table
of special values for `sin` gives NaN for -Inf, +Inf and NaN, and an ordered comparison with
a NaN operand is false, so the result is unambiguous and this is a fault. In generated kernel
rk_4_613 (Ada and H100) the same `sin.approx.ftz.f32` result is also stored: the device
stored the NaN (0x7fffffff) and the comparison of that value with -100 still gave true.
`docs/testing.md` says the comparison "is folded as if the result were always in range":
the values fit that (any value in [-1, 1] is above -100), but no SASS was saved, so how the
compiler got there is not shown. An H100 kernel (rk_11_1931) showed a Float16 comparison
with a NaN that came from `cos.approx` giving true as well.

Seen: Ada, stand-alone, 2026-11-29; generated kernel rk_4_613 on both GPUs.
**Stand-alone on the Ada and (2026-11-30) on the H100.**

## 5. `fma.rn.bf16x2` of constant signed zeros

No PTX was saved. In generated kernels the operands were constants (computed from constants
in the kernel), for instance rk_4_2938: `fma.rn.bf16x2` of 0x00008000 with itself three
times (lanes -0 and +0): defined 0x00000000, since (-0)(-0) + (-0) is +0 + -0, which is +0
when rounding to nearest; device 0x00008000. IEEE 754 leaves no other result. The same
instruction with the operands loaded at run time (`fma_bf16x2_zeros` in the Ada reproducers)
gave 0x00000000 for every combination of signed zeros, so the difference needs the
constants, and was most likely made at compile time; that is an inference.
`fma.rn.f16x2` with an operand used twice showed the same on the H100.

Seen: generated kernels on the Ada (3 of seed 4) and on the H100 (in every run). **Generated
only, on both GPUs; no reproducer in this folder.**

## 6. LLVM: an integer converted to Float16 and then to Float32 or Float64

[`bf16_i32_f16_f32.ptx`](../scripts/toolchain-quirks/bf16_i32_f16_f32.ptx) (sm_89). The
program cute-rs gave LLVM converts a BFloat16 to Int32, the Int32 to Float16, and that to
Float32. The PTX LLVM 22 made has no Float16 step:

```
cvt.f32.bf16      %r5, %rs1;
cvt.rzi.s32.f32   %r6, %r5;
cvt.rn.f32.s32    %r7, %r6;
```

For 65536.0 the program gives +inf (65536 is past Float16's largest finite value, 65504, and
rounds to infinity); the PTX gives 65536.0, which is what the Ada returned. The BFloat16 to
Int64 to Float16 to Float64 chain was folded the same way. The other inputs of the recorded
run (-inf, ±9.2e18) are out of Int32's or Int64's range, where LLVM's conversion is
undefined. The fold is consistent with LLVM taking an integer that came from a BFloat16
(8 significant bits) to fit Float16 exactly, which holds for its precision and not for its
range. This page does not call it a fault: it rests on LLVM's IR semantics (the LangRef), not
on the PTX ISA. The device does what the PTX says; the runner reports that, and
`llvm_int_through_half` (no GPU needed) compiles the program with the local LLVM and says
whether the fold is still made. With LLVM 21.1.8 (Homebrew) on 2026-11-29 it was.

Seen: in the PTX of a stand-alone kernel (Ada run, 2026-11-29), and in one generated
kernel of seed 4 on both GPUs. **Stand-alone; it is in the PTX, so it does not depend on
the GPU.**

## 7. sm_90: a `cvt.rzi.s16` (or `.s8`) result in a following signed use

[`rk_4_2911.ptx`](../scripts/toolchain-quirks/rk_4_2911.ptx) (sm_90), a generated kernel:

```
max.bf16          %rs28, %rs12, %rs27;      // clamp to [-32768, 32767] as BFloat16
min.bf16          %rs30, %rs28, %rs29;
cvt.rzi.s16.bf16  %rs4, %rs30;
...
setp.lt.s16       %p2, %rs1, %rs4;
setp.ge.s16       %p3, %rs1, %rs4;
```

In thread 3 the converted value is 68 and `%rs1` is 0, so `c <= y` is false; the device gave
true, and in thread 1 (c = -32768, y = 22947) false where it is true: 14 Bool outputs of 448
in argument 5 (listed in the runner). A 16-bit comparison of these values has one result, so
this is a fault. `ptxas` 12.8's SASS for this PTX (not necessarily the JIT's) does the
comparison in 32 bits on a register whose upper half was not set from the conversion:

```
/*0c70*/  F2I.S16.BF16.TRUNC.NTZ R48, R48 ;
/*0c80*/  HMNMX2.BF16_V2 R6, R8.H0_H0, ... ;        // R6's upper half: a BFloat16 value
/*0ca0*/  PRMT R21, R38, 0xbb32, RZ ;                // the other operand, sign-extended
/*0d30*/  PRMT R6, R48, 0x7610, R6 ;                 // low half from the conversion, upper half kept
/*0d50*/  ISETP.GE.AND P0, PT, R21, R6, PT ;         // 32-bit signed compare
/*0d60*/  ISETP.GE.AND P2, PT, R21, R6, PT ;
```

Other kernels: rk_4_1374 (`mul.wide.s16` of a converted value, 24 outputs), rk_4_1704
(`cvt.s32.s16`, 8), rk_11_2631 (Int8 widened to Int32 with upper bits from elsewhere:
0x7f became 0xc295007f). The same generated kernels compiled for sm_89 and loaded on the
same H100 (so also compiled by its JIT) were right in those outputs (rk_4_2911: 0 of 448,
rk_4_1704: 0). Small kernels with the same conversions followed by `cvt.s32.s16`,
`mul.wide.s16` or a compare in a loop, compiled for sm_90, were right on the H100.

Seen: H100, 2026-11-29, in the cross-check (sm_90a) and in a separate run of the kernel
compiled for sm_90 (`rk_4_2911.ptx` is that build; its PTX was written with the same
options, not captured from the run).

On the H100 80GB HBM3 (2026-11-30) the same file gives all 14 wrong values with the driver's
JIT and with the `ptxas` 12.8 cubin at `-O3`, and none with the cubin at `-O0`. A reducer
deleting PTX lines while the wrong values stayed (it kept the conversion, the compare, the
store and every instruction they depend on) brought the kernel from 300 lines to 69, and the
SASS of that kernel shows the fault on paper:

```
/*0480*/  PRMT R16, R27, 0x7610, R16 ;           // low half from an earlier F2I, upper half kept
/*0550*/  PRMT R3, R20, 0x9910, RZ ;             // %rs1 sign-extended to 32 bits
/*0560*/  F2I.S16.BF16.TRUNC.NTZ R2, R2 ;        // cvt.rzi.s16.bf16
/*0590*/  PRMT R16, R2, 0x7610, R16 ;            // low half from it, upper half still kept
/*05b0*/  ISETP.GE.AND P0, PT, R3, R16, PT ;     // setp.ge.s16 done as a 32-bit compare
```

The compare reads all 32 bits of R16, whose upper half is not the sign extension of the
converted value, so the SASS itself computes the wrong result whatever the hardware does: a
fault of the optimising compiler that `ptxas` and (by their identical values) the driver's
JIT share. The reduced kernel still holds unrelated code and reads registers it never sets,
so it is kept with the run's results (`gpu-results/h100-20261130/sim/s16/s16.tgz`), not
added here as a reproducer. Small kernels written by hand with the same conversion and
compare stayed right, as on 2026-11-29: the register allocation that packs the converted
value into the low half of a register in use is what makes it, and that has not been
produced in a short kernel. **Generated only (reduced, not stand-alone); H100 only;
compiler fault shown in the SASS.**

## 8. `abs.f32` of a NaN, then `cvt.f64.f32`

[`abs_f32_to_f64.ptx`](../scripts/toolchain-quirks/abs_f32_to_f64.ptx) (sm_90):

```
abs.f32         %r1, %r2;
cvt.f64.f32     %rd7, %r1;
```

| Input | Device | Simulator |
| --- | --- | --- |
| 0x7fa00001 | 0x7ffc000020000000 | 0x7fffffffe0000000 |
| 0xffa00001 | 0xfffc000020000000 | 0x7fffffffe0000000 |
| 0x7fc00001 | 0x7ff8000020000000 | 0x7fffffffe0000000 |
| 0xffc01234 | 0xfff8024680000000 | 0x7fffffffe0000000 |
| 0x7fffffff | 0x7fffffffe0000000 | 0x7fffffffe0000000 |

The device's value is the conversion of the input itself, quieted, sign and payload kept,
as if the `abs` were not there. Stored on its own, the same `abs.f32` gave 0x7fffffff for
every one of these inputs on the H100. The ISA's notes for `abs` say "For `abs.f32`, `NaN`
input yields unspecified `NaN`", so a negative NaN is an allowed result, and this is **not a
fault**: it is a difference from the value the instructions give one at a time, which is why
the simulator's canonical NaN and the device's differ. Seen with the sm_90 target in the
reproducer, and in rk_11_2043 in both H100 cross-check runs of seed 11 (sm_90a). Not tried on
the Ada.

How it comes about is now shown (H100 80GB HBM3, 2026-11-30). `ptxas` 12.8 at `-O3` folds the
`abs` into the conversion as an operand modifier:

```
/*00b0*/  F2F.F64.F32 R4, |R2| ;
```

and at `-O0` keeps it apart:

```
/*0250*/  FADD R2, -RZ, |R2| ;
/*0270*/  F2F.F64.F32 R2, R2 ;
```

The `-O3` cubin and the driver's JIT give the values in the table; the `-O0` cubin gives
0x7fffffffe0000000 for every NaN row, the simulator's value (`FADD` returns the canonical
NaN). So the conversion's `|x|` modifier passes a NaN through with its sign and payload (the
conversion quiets it), where `FADD` gives the canonical NaN: both are NaNs the ISA allows.

Seen: H100, stand-alone, 2026-11-29 and 2026-11-30. **Stand-alone; H100 only; mechanism
shown in the SASS.**

## 9. sm_90: `bfe.u32` of a constant

[`rk_11_1741.ptx`](../scripts/toolchain-quirks/rk_11_1741.ptx) (sm_90), a generated kernel:

```
mov.b32     %r29, 1;
bfe.u32     %r62, %r29, %r30, %r31;       // start %r30 and length %r31 computed per thread
lop3.b32    %r32, %r29, %r29, %r29, 0x9b; // the same constant register again
```

The ISA takes the low 8 bits of start and length; for a start past bit 31 the result is
filled with the sign bit, 0 for `.u32`. In thread 5 start and length are 0xffffffff:
defined 0, device 1; in 25 other threads the device gave 0 where the defined value is 1.
30 outputs of argument 10 differ, all of them this instruction's (listed in the runner).
The ISA leaves one result, so the run's values are a fault, of the compiler or of the
hardware. It is the compiler's, as the end of this section shows.

`ptxas` 12.8's SASS for sm_90 expands the `bfe` and passes the shifted value through a
uniform register, while the `lop3` of the same constant rewrites the uniform register that
held it:

```
/*09d0*/ PRMT R34, R6, 0x7604, R9 ;
/*09e0*/ UMOV UR6, 0x1 ;
/*0a00*/ IMAD.U32 R33, RZ, RZ, UR6 ;
/*0a10*/ PRMT R32, RZ, 0x4, R34 ;
/*0a50*/ SHF.R.U32.HI R32, RZ, R32, R33 ;
/*0a90*/ R2UR UR4, R32 ;
/*0b00*/ ULOP3.LUT UR6, UR6, 0x1, UR6, 0x9b, !UPT ;
/*0be0*/ IMAD.U32 R38, RZ, RZ, UR4 ;
/*0bf0*/ PRMT R17, RZ, 0x5, R34 ;
/*0c30*/ SGXT.U32 R17, R38, R17 ;
```

This was first read as giving the defined value; it does not (see the end of this section).
The sm_89 build keeps the constant in a general
register. On the Ada, an sm_89 version of the kernel and four small kernels (the constant
with and without the `lop3`, with the length the bit reverse of the start) over 65,536
start and length pairs gave the defined value, from `ptxas` 12.8.93 and from the driver's
JIT. A one-instruction kernel with the same operands was right on the H100 as well.

This file is the kernel compiled for sm_90; the cross-check run that showed the values
compiled the same kernel for sm_90a, whose PTX was not saved (it differs at least in the
`.target` line). Seen: H100, 2026-11-29.

On the H100 80GB HBM3 (2026-11-30), with the start taken from the input (the H100's computed
starts, as on the Ada): the driver's JIT, `ptxas` 12.8 at `-O3`, `-O2` and `-O1`, for sm_90
and for sm_90a, all give the same 30 wrong values; `-O0` gives none. The four small kernels
of the Ada sweep (the constant with and without the `lop3`, the length the bit reverse of the
start), built for sm_90, gave the defined value for all 65,536 start and length pairs, from
the JIT and from `ptxas`. Storing the `bfe`'s operands and result to a buffer of their own
made the fault go away. A reducer that kept the `bfe`, its store and everything they depend
on brought the kernel from 325 lines to 54 body lines (still with unrelated code and
registers read before they are set); its SASS has the same shape as before: the constant in
`UR8` (`UMOV UR8, 0x1`, `MOV R13, UR8`), the `lop3` rewriting `UR8` in the next instruction
(`ULOP3.LUT UR8, UR8, 0x1, UR8, 0x9b`), `SHF.R.U32.HI R6, RZ, R6, R13`, `R2UR UR6, R6`,
`IMAD.U32 R4, RZ, RZ, UR6`, `SGXT.U32 R21, R4, R21`. Read with
every register per thread it gives the defined value, which is how it was read then.

**Settled on 2026-12-01, on another H100: the machine code is wrong.** `R2UR` copies the
shifted value, which differs from thread to thread, into a uniform register, and a uniform
register holds one value for the whole warp. Read that way, the code gives every thread of a
warp lane 0's shifted value, cut to the thread's own length, and that reproduces all 128
device outputs of every faulty build: the JIT, `-O1`, `-O2` and `-O3` of the kernel, both
reductions, and the sm_80 and sm_89 PTX built for sm_90. The per-thread reading taken above
fits 98 of the 128. (All 32 lanes were active, so lane 0 cannot be told from the lowest active
lane.) The `R2UR` of the shift's result is in every build that is wrong and in none that is
right: `-O0` has none, and neither has code built for sm_80, sm_86 or sm_89. So `ptxas` takes
a per-thread value for one that is the same across the warp, and the H100 runs what it is
given. In the smallest kernel, a `bfe` source that is not a constant, or taking away the
`lop3` of the same constant or a `sqrt.rz.f64`, removes the `R2UR`. Which rule of `ptxas`
misjudges the value is not known, nor whether a newer `ptxas` has it.

[`bfe_uniform.ptx`](../scripts/toolchain-quirks/bfe_uniform.ptx) is the smallest reproducer:
93 body lines, no register read before it is written, run on `rk_11_1741`'s buffers. On the
H100 it is wrong through the JIT and at `ptxas -O3`, in the same 30 values, and right at
`-O0`. **Reduced; H100 only; a fault of the compiler.**

## 10. Candidate, sm_100a: `cvt.rzi.s32.f32` of a clamped value in a branch

**Seen on two B200s, with the driver's JIT only; not reduced.** [`rk_4_909.ptx`](../scripts/toolchain-quirks/rk_4_909.ptx)
(sm_100a), a generated kernel (seed 4, index 909, `CUTE_RS_RANDOM_ARCH=sm_100a`), in the
random-kernel run on the B200 of 2026-11-30 and again when that kernel was run alone there
(`gpu-results/b200-20261130/sim/rk/rk-909/`, with its saved buffers). The file is the PTX of
the kernel made on that pod with the run's toolchain and options; the run loaded it with the
driver's JIT. On 2026-12-01, on another B200, the runner showed it again through the JIT
(20 of 20 recorded elements) and not from `ptxas` 12.8, at `-O3` or at `-O0`: the driver's
compiler makes it and `ptxas` 12.8 does not. The instructions around the results that differ:

```
@%p6 bra    $L__BB0_5;
...
max.f32     %r55, %r45, 0fCF000000;    // %r45: a value computed from the inputs
min.f32     %r56, %r55, 0f4EFFFFFF;
cvt.rzi.s32.f32 %r58, %r56;            // %r58 also holds an input on the other path
st.global.b32 [%rd15+48], %r58;
bra.uni     $L__BB0_6;
$L__BB0_5:
...
$L__BB0_6:
st.global.b32 [%rd15+52], %r58;
```

Each thread `t` writes these at elements `14 t + 12` and `14 t + 13` of argument 7 (Int32).
In thread 3 `%r45` is 43.4375 (0x422dc000): defined 43, device -76 (0xffffffb4) in both
elements. 221 elements of argument 7 differ from the simulator's, all of them these two of
some thread; the triage of the run traces 106 roots to the conversion. Several of the
device's values are values the simulator gives another thread (thread 7's elements hold
0x7fffff80, thread 4's defined value), which points at the wrong register or the wrong
thread's value rather than at the conversion itself; that is a reading of the saved buffers,
not checked. The other differences of the kernel are not this pattern: 192 elements of
argument 7 at `14 t + 8` that the device never wrote (LLVM dropped the store of an unclamped
conversion of an out-of-range value, which LLVM makes poison) and 150 one-ulp differences of
approximate instructions in argument 6.

The runner checks the first 20 of the 221 elements and reports all three ways of loading the
file. What would settle it: whether `ptxas -O0` gives the defined values (then, as for 1 to
9, the optimising compiler makes it), and a reduction of the kernel. **Generated only, not
reduced; B200 only; through the driver's JIT only.**

## Summary

| # | Pattern | Evidence | Fault by the ISA's text? |
| --- | --- | --- | --- |
| 1 | `abs`/`neg.s16` of -32768, then signed use | stand-alone (Ada, H100) | yes |
| 2 | `add.s32` that wraps, then `sub.sat.s32` | stand-alone (Ada, H100) | not stated: the ISA does not say outright that `add` wraps |
| 3 | `lop3.b32` with a repeated operand, then `or` | stand-alone (Ada, H100) | yes |
| 4 | `sin`/`cos.approx` of inf or NaN, compared | stand-alone (Ada, H100) | yes |
| 5 | `fma.rn.bf16x2` of constant signed zeros | generated only (both); no PTX saved | yes (IEEE 754 rounding of signed zeros) |
| 6 | LLVM: integer to Float16 to Float32 folded | in the PTX (stand-alone) | not judged: LLVM's semantics, not the ISA's |
| 7 | sm_90: `cvt.rzi.s16` result in a signed use | generated only (reduced); H100 only; the SASS compares 32 bits | yes, of the compiler |
| 8 | `abs.f32` of a NaN, then `cvt.f64.f32` | stand-alone; H100 only; the `abs` folded into `F2F` as `\|x\|` | no: the ISA leaves the NaN unspecified |
| 9 | sm_90: `bfe.u32` of a constant | reduced to 93 lines; H100 only; only optimised code, which puts a per-thread value in a uniform register | yes, of the compiler |
| 10 | candidate, sm_100a: `cvt.rzi.s32.f32` of a clamped value in a branch | generated only, seen on two B200s, not reduced; B200 only; the driver's JIT only, not `ptxas` 12.8 | not judged yet |

On the H100 every pattern the runner runs shows with the driver's JIT and with `ptxas -O3`,
and none with `ptxas -O0` ([above](#on-an-h100-80gb-hbm3-2026-11-30)).
