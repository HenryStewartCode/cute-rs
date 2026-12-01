#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Record NVIDIA CuTe DSL's answers to layout-algebra calls whose extents,
strides or integer arguments are only known at run time.

    python gen_dynamic.py [--seed N] [--per-op N] [--sets N] OUT.tsv

Needs the `nvidia-cutlass-dsl` package (4.8.1 was used) on Linux; no GPU.
A traced CuTe DSL layout prints `?` for a runtime value, so each case is a
`@cute.jit` host function of `Int32` arguments, compiled once and run on the
CPU with several sets of values, that prints its answer with `cute.printf`.
The cases are the calls `gen_layouts.py` draws (same seed, same operations),
with some leaves of their arguments made runtime arguments, written `%k` (the
k-th argument). Each case gives one line for the answer as traced
(`trace=...`, with the drawn values, which the answer does not depend on:
which entries are static and which `?`) and one for each set of values
(`vals=...`: the first set is the values of the call `gen_layouts.py` drew,
the others are drawn again), with, as `static=...`, what CuTe DSL answers
to the same call made with those values as static integers. `CRASH` marks
a set the process died on, `ERR` a call CuTe DSL refused. `cutedsl-check dynamic OUT.tsv` makes the same
calls in cute-rs with runtime values and compares both.
"""

import argparse
import ctypes
import os
import random

# CuTe DSL's file cache can hand back another case's compiled function, so it is off.
os.environ["CUTE_DSL_DISABLE_FILE_CACHING"] = "1"

import cutlass
import cutlass.cute as cute

import gen_layouts as gl

ARGS = 10  # runtime arguments of a case at most
VALUES = 12  # indices `values` evaluates
EXTENTS = [1, 2, 2, 3, 4, 4, 5, 6, 8]
STRIDES = [1, 1, 2, 3, 4, 6, 8, 12, 16]


class Var:
    """The k-th runtime argument, standing for a leaf whose value was `v`."""

    def __init__(self, k, v, kind):
        self.k, self.v, self.kind = k, v, kind

    def __str__(self):
        return f"%{self.k}"


# For each operation, which arguments get runtime leaves: for a layout `s`
# (its extents), `d` (its strides) or `sd`; a tuple or integer `t`.
DYNAMIC = {
    "size": ["sd"],
    "cosize": ["sd"],
    "coalesce": ["sd"],
    "flatten": ["sd"],
    "values": ["sd"],
    "idx2crd": ["t", "t"],
    "crd2idx": ["t", "sd"],
    "composition": ["sd", "sd"],
    "complement": ["", "t"],
    "logical_divide": ["sd", ""],
    "zipped_divide": ["sd", ""],
    "tiled_divide": ["sd", ""],
    "flat_divide": ["sd", ""],
    "logical_product": ["", "sd"],
    "blocked_product": ["", "sd"],
    "raked_product": ["", "sd"],
    "zipped_product": ["", "sd"],
    "tiled_product": ["", "sd"],
    "flat_product": ["", "sd"],
    "tile_to_shape": ["", "t", ""],
    "make_ordered_layout": ["t", ""],
}


def dynamize(rng, op, args):
    """The arguments with some leaves made runtime arguments, at least one."""
    slots = []  # (argument, part, leaf index)
    for a, ((kind, x), which) in enumerate(zip(args, DYNAMIC[op])):
        if kind == "L":
            for part, tree in (("s", x[0]), ("d", x[1])):
                if part in which:
                    slots += [(a, part, j) for j in range(len(gl.flat(tree)))]
        elif kind in ("I", "T") and "t" in which:
            slots += [(a, "t", j) for j in range(len(gl.flat(x)))]
    if not slots:
        return None
    chosen = [s for s in slots if rng.random() < 0.4] or [rng.choice(slots)]
    rng.shuffle(chosen)
    chosen = chosen[:ARGS]
    number = {s: k for k, s in enumerate(sorted(chosen))}

    def sub(a, part, tree, kind):
        vals = gl.flat(tree)
        out = [Var(number[(a, part, j)], v, kind) if (a, part, j) in number else v for j, v in enumerate(vals)]
        return gl.like(tree, iter(out)) if isinstance(tree, tuple) else out[0]

    out = []
    for a, (kind, x) in enumerate(args):
        if kind == "L":
            out.append((kind, (sub(a, "s", x[0], "s"), sub(a, "d", x[1], "d"))))
        elif kind in ("I", "T"):
            out.append((kind, sub(a, "t", x, "t")))
        else:
            out.append((kind, x))
    return out


def variables(args):
    found = []
    for kind, x in args:
        trees = list(x) if kind == "L" else [x] if kind in ("I", "T") else []
        for t in trees:
            found += [v for v in gl.flat(t) if isinstance(v, Var)]
    return sorted(found, key=lambda v: v.k)


def value_sets(rng, vs, n):
    sets = [[v.v for v in vs]]
    for _ in range(n - 1):
        # Extents and strides are drawn from their pools; an integer argument
        # (a cotarget, an index, a coordinate, a target extent) is scaled.
        sets.append([
            rng.choice(EXTENTS) if v.kind == "s" else rng.choice(STRIDES) if v.kind == "d"
            else max(1, v.v) * rng.choice((1, 2, 3)) - rng.choice((0, 0, 1))
            for v in vs
        ])
    return sets


def bind(x, runtime):
    if isinstance(x, tuple):
        return tuple(bind(e, runtime) for e in x)
    if isinstance(x, Var):
        return runtime[x.k]
    return x


def dsl(arg, runtime):
    kind, x = arg
    if kind == "L":
        return cute.make_layout(bind(x[0], runtime), stride=bind(x[1], runtime))
    if kind == "LL":
        return tuple(cute.make_layout(s, stride=d) for s, d in x)
    return bind(x, runtime)


def call(op, args, runtime):
    if op == "values":
        lay = dsl(args[0], runtime)
        return tuple(lay(i) for i in range(VALUES))
    return gl.CALLS[op](*(dsl(a, runtime) for a in args))


libc = ctypes.CDLL(None)


def answer_case(op, args, sets, out_path):
    """In a child process: trace the case and run it with each set of
    values, writing `T text` lines to `out_path.t` and `R text` lines to
    `out_path.r` as it goes (`cute.printf` writes to the C stdout, which is
    sent there)."""
    fd = os.open(out_path + ".r", os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
    os.dup2(fd, 1)
    log = open(out_path + ".t", "w", buffering=1)

    @cute.jit
    def case(a0: cutlass.Int32, a1: cutlass.Int32, a2: cutlass.Int32, a3: cutlass.Int32, a4: cutlass.Int32,
             a5: cutlass.Int32, a6: cutlass.Int32, a7: cutlass.Int32, a8: cutlass.Int32, a9: cutlass.Int32):
        runtime = (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9)
        try:
            result = call(op, args, runtime)
        except Exception:
            log.write("T ERR\n")
            raise
        log.write("T " + gl.text(result) + "\n")
        cute.printf("R {}", result)

    for vals in sets:
        try:
            case(*(vals + [0] * (ARGS - len(vals))))
        except Exception:
            libc.fflush(None)
            os.write(1, b"R ERR\n")
            continue
        libc.fflush(None)
    log.close()
    os._exit(0)


class Answered(Exception):
    """Raised once the static call is answered, so that nothing is compiled."""


def static_answer(op, args, vals, out_path):
    """In a child process: the same call with the values as static integers, written to
    `out_path`."""
    runtime = tuple(vals) + (0,) * (ARGS - len(vals))

    @cute.jit
    def static():
        try:
            result = gl.text(call(op, args, runtime))
        except Exception:
            result = "ERR"
        with open(out_path, "w") as f:
            f.write(result)
        raise Answered()

    try:
        static()
    except BaseException:
        pass
    os._exit(0)


def record_static(op, args, sets, part):
    out = []
    for vals in sets:
        if os.path.exists(part):
            os.remove(part)
        pid = os.fork()
        if pid == 0:
            static_answer(op, args, vals, part)
        _, status = os.waitpid(pid, 0)
        if os.path.exists(part):
            with open(part) as f:
                out.append(f.read().strip() or "ERR")
            os.remove(part)
        else:
            out.append("CRASH" if os.WIFSIGNALED(status) else "ERR")
    return out


def record(cases, sets_of, part):
    results = []
    for n, (op, args) in enumerate(cases):
        sets = sets_of[n]
        pid = os.fork()
        if pid == 0:
            try:
                answer_case(op, args, sets, part)
            finally:
                os._exit(1)
        _, status = os.waitpid(pid, 0)
        lines = []
        for ext in (".t", ".r"):
            if os.path.exists(part + ext):
                with open(part + ext) as f:
                    lines += [l.rstrip("\n") for l in f]
                os.remove(part + ext)
        # The case is traced again for each set; the traces are the same.
        trace = next((l[2:] for l in lines if l.startswith("T ")), "ERR" if os.WIFEXITED(status) else "CRASH")
        runs = [l[2:] for l in lines if l.startswith("R ")]
        runs += ["CRASH"] * (len(sets) - len(runs))
        results.append((trace, runs, record_static(op, args, sets, part + ".s")))
        if n % 50 == 49:
            print(f"{n + 1} cases", flush=True)
    return results


def arg_text(arg):
    kind, x = arg
    if kind == "L":
        return gl.text(x[0]) + ":" + gl.text(x[1])
    if kind == "LL":
        return ";".join(gl.text(s) + ":" + gl.text(d) for s, d in x)
    return gl.text(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=20261126)
    ap.add_argument("--per-op", type=int, default=30)
    ap.add_argument("--sets", type=int, default=3)
    opts = ap.parse_args()

    cases, sets_of = [], []
    for k, (op, gen) in enumerate(gl.GENERATORS):
        if op not in DYNAMIC:
            continue
        rng = random.Random(opts.seed * 1000 + k)
        alt = random.Random(opts.seed * 1000 + k + 700_000)
        drawn = 0
        while drawn < opts.per_op:
            args = dynamize(alt, op, gen(rng))
            if args is None:
                continue
            cases.append((op, args))
            sets_of.append(value_sets(alt, variables(args), opts.sets))
            drawn += 1

    results = record(cases, sets_of, opts.out + ".part")
    with open(opts.out, "w") as f:
        f.write(f"# cute-dsl {getattr(cutlass, '__version__', '?')} seed {opts.seed} per-op {opts.per_op} dynamic\n")
        for (op, args), sets, (trace, runs, statics) in zip(cases, sets_of, results):
            fields = [op] + [arg_text(a) for a in args]
            drawn = "trace=" + ",".join(map(str, sets[0]))
            f.write("\t".join(fields + [drawn, "=>", trace]) + "\n")
            for vals, run, static in zip(sets, runs, statics):
                vals = "vals=" + ",".join(map(str, vals))
                f.write("\t".join(fields + [vals, "static=" + static, "=>", run]) + "\n")
    print(f"{len(cases)} cases, {sum(len(s) for s in sets_of)} runs -> {opts.out}")


if __name__ == "__main__":
    main()
