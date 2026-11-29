#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare the special instructions in CuTe DSL's and cute-rs's PTX for the same kernels.

    python cmp_ptx.py DIR [--details FILE] [--pairs MODULE] [NAME...]

DIR holds what `gen_ptx.py` recorded (RUN.dsl/*.ptx) and what `cutedsl-check
ptx DIR` wrote (NAME.rs.ptx). For each pair in gen_ptx.PAIRS the DSL kernel is
picked by its `.entry` name and compared with the cute-rs kernel. `--pairs
gen_pipes` takes the pairs of `gen_pipes.py` (the pipeline kernels, which
`cutedsl-check pipes DIR` writes) instead.

Only the special instructions are compared: MMAs (mma, wgmma, tcgen05), TMA and
other asynchronous copies (cp.async*, cp.reduce.async.bulk*, st.async,
prefetch), mbarrier, fences, ldmatrix/stmatrix, barriers, cluster instructions
(mapa, getctarank, clusterlaunchcontrol), griddepcontrol, setmaxnreg, redux,
atomics and multimem. Each becomes a key: its mnemonic with equivalent
spellings made the same (FORM below), plus, for the instructions in IMMEDIATES,
its integer immediates (barrier ids and thread counts, wait-group depths,
register counts, copy sizes, WGMMA scale flags).

The two compilers lay out and unroll loops differently (CuTe DSL unrolls runtime
loops a few times and peels iterations; cute-rs emits each runtime loop once), so
each kernel is read as a list of outermost loops (a backward branch closes one)
and straight-line runs, and:

* a loop whose only special instruction is `mbarrier.try_wait` (a wait) becomes
  one `wait:` key, and a probe `try_wait` just before the same wait is dropped;
* other inner loops are flattened into the outermost loop that holds them;
* a loop body that is a shorter body repeated k times is cut to one copy, and
  is then rotated to a fixed starting point (unrolling may start an iteration
  in the middle);
* the same loop, or the same run of two or more keys, repeated back to back is
  kept once (a single instruction repeated keeps its count);
* a run just before or after a loop that equals the loop's body (a peeled
  iteration) is dropped; loops with no special instruction vanish.

Verdicts, per kernel:

  agree      the normalised lists are equal, immediates and spellings included
  by design  as agree, but an instruction in BY_DESIGN appears on one side only
  form       equal once spellings are made the same and immediates ignored, or
             the same loops and straight-line keys in another block order
  layout     the same set of keys, in other counts or another nesting: blocks the
             compilers duplicate, rotate or merge differently (to be read by hand)
  differs    anything else: to be read by hand (--details shows both lists)
  missing    one side has no PTX for the kernel

The exit status is 1 if any kernel differs or is missing.
"""

import argparse
import collections
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SPECIAL = re.compile(
    r"^(wgmma|tcgen05|cp\.async|cp\.reduce\.async|mbarrier|fence|stmatrix|ldmatrix|setmaxnreg|barrier|bar\.|"
    r"griddepcontrol|prefetch|prefetchu|membar|tensormap|clusterlaunchcontrol|getctarank|mapa|mma\.|"
    r"st\.async|red\.|atom\.|multimem|redux|elect|st\.bulk)")

# Instructions that differ between the two by design, and where that is written down. They
# are counted but left out of the comparison.
BY_DESIGN = {
    "elect.sync": "cute-rs's elect_one picks the lowest active lane (activemask), docs/limitations.md",
    "tcgen05.fence::before_thread_sync": "cute-rs's backend puts it ahead of every barrier in kernels with TMEM "
                                         "loads or stores, docs/blackwell.md",
    "tcgen05.fence::after_thread_sync": "cute-rs's backend puts it behind every barrier and wait in kernels with "
                                        "TMEM loads or stores, docs/blackwell.md",
    "tcgen05.wait::ld.sync.aligned": "cute-rs waits for each TMEM load before its registers are read, "
                                     "docs/blackwell.md",
    "tcgen05.wait::st.sync.aligned": "cute-rs waits for each TMEM store, docs/blackwell.md",
}

# Instructions whose integer immediates are compared.
IMMEDIATES = re.compile(
    r"^(bar\.|barrier\.|setmaxnreg|wgmma\.wait_group|wgmma\.mma_async|cp\.async\.(ca|cg)|cp\.async\.wait_group|"
    r"cp\.async\.bulk\.wait_group|tcgen05\.(alloc|dealloc)|mbarrier\.init)")

DIRECTIVES = ("maxntid", "reqntid", "minnctapersm", "maxnreg", "reqnctapercluster", "explicitcluster",
              "maxclusterrank")


def form(op):
    """Spellings PTX treats as the same instruction (FORM)."""
    op = op.replace(".L2::cache_hint", "")
    op = re.sub(r"^barrier\.sync(\.aligned)?$", "bar.sync", op)
    op = re.sub(r"^barrier\.arrive(\.aligned)?$", "bar.arrive", op)
    op = re.sub(r"^barrier\.cta\.(sync|arrive)(\.aligned)?$", r"bar.\1", op)
    op = re.sub(r"\.shared(?=\.|$)", ".shared::cta", op)
    # The default semantics of mbarrier.try_wait / test_wait (.acquire.cta) and arrive (.release.cta).
    op = re.sub(r"^(mbarrier\.(try_wait|test_wait)(\.parity)?)\.acquire\.cta", r"\1", op)
    op = re.sub(r"^(mbarrier\.arrive(\.expect_tx)?)\.release\.cta", r"\1", op)
    # Qualifier order of the TMA loads' .cta_group / .multicast.
    if op.startswith("cp.async.bulk.tensor"):
        mods = [m for m in (".cta_group::2", ".cta_group::1", ".multicast::cluster") if m in op]
        for m in mods:
            op = op.replace(m, "")
        op += "".join(sorted(mods))
    # A CTA's own shared address in the shared::cluster window names the same bytes.
    op = re.sub(r"^(cp\.async\.bulk\.tensor\.\dd)\.shared::cluster\.global", r"\1.shared::cta.global", op)
    op = re.sub(r"^(cp\.async\.bulk)\.shared::cluster\.global", r"\1.shared::cta.global", op)
    op = re.sub(r"^mapa\.shared::cluster\.u(32|64)$", "mapa.shared::cluster", op)
    op = re.sub(r"^mapa\.u(32|64)$", "mapa", op)
    # A collector-buffer hint of tcgen05.mma (no effect on the result).
    op = op.replace(".collector::a::discard", "")
    # Two spellings of the block-scale vector size of tcgen05.mma (PTX ISA 8.8).
    op = re.sub(r"\.kind::mxf4nvf4\.block_scale\.scale_vec::4X", ".kind::mxf4nvf4.block_scale.block16", op)
    op = re.sub(r"\.kind::(mxf4|mxf4nvf4|mxf8f6f4)\.block_scale\.scale_vec::2X", r".kind::\1.block_scale.block32", op)
    op = re.sub(r"\.kind::mxf8f6f4\.block_scale\.scale_vec::1X", ".kind::mxf8f6f4.block_scale.block32", op)
    # Qualifier order of ldmatrix / stmatrix.
    op = re.sub(r"^(ld|st)matrix\.sync\.aligned\.(x\d)\.(m\d+n\d+)", r"\1matrix.sync.aligned.\3.\2", op)
    # The width of setmaxnreg's (immediate) operand.
    op = re.sub(r"^(setmaxnreg\.(inc|dec)\.sync\.aligned)\.u32$", r"\1", op)
    return op


INT = re.compile(r"^-?(0x[0-9a-fA-F]+|[0-9]+)$")


def immediates(rest):
    rest = re.sub(r"\[[^\]]*\]", "_", rest)
    rest = re.sub(r"\{[^}]*\}", "_", rest)
    out = [str(int(t, 0)) if INT.match(t) else "_" for t in (x.strip() for x in rest.split(","))]
    return tuple(out) if any(x != "_" for x in out) else ()


def key(op, rest):
    k = form(op)
    imm = immediates(rest) if IMMEDIATES.match(k) else ()
    return k + ("(" + ",".join(imm) + ")" if imm else "")


class Fn:
    def __init__(self, name, kind):
        self.name, self.kind, self.directives, self.shared, self.lines = name, kind, {}, [], []


def functions(text):
    """The `.entry` and `.func` bodies of a PTX file, with the module's shared variables."""
    fns, cur, depth, module_shared = [], None, 0, []
    for raw in text.splitlines():
        line = raw.split("//")[0].rstrip()
        s = line.strip()
        if cur is None:
            m = re.match(r"^(\.visible\s+|\.weak\s+)?\.(entry|func)\s+(\([^)]*\)\s*)?([\w$]+)", s)
            if m:
                cur, depth = Fn(m.group(4), m.group(2)), 0
                fns.append(cur)
            elif re.match(r"^(\.extern\s+)?\.shared\b", s):
                module_shared.append(s)
            if cur is None:
                continue
        for d in DIRECTIVES:
            m = re.match(rf"^\.{d}\b\s*(.*)", s)
            if m:
                cur.directives[d] = m.group(1).replace(" ", "")
        if re.match(r"^(\.extern\s+)?\.shared\b", s):
            cur.shared.append(s)
        depth += line.count("{") - line.count("}")
        cur.lines.append(line)
        if depth == 0 and "}" in line:
            cur = None
    for f in fns:
        f.module_shared = module_shared
    return fns


def statements(lines):
    """(kind, payload): ("label", name), ("bra", target), ("op", (mnemonic, rest)). Labels
    declared inside a `{ }` block (inline PTX) are local to it and renamed apart."""
    scopes, fresh, labels_in = [0], [0], collections.defaultdict(set)
    pending = []
    for line in lines:
        for tok in re.split(r"([{};])", line):
            if tok == "{":
                fresh[0] += 1
                scopes.append(fresh[0])
                continue
            if tok == "}":
                if len(scopes) > 1:
                    scopes.pop()
                continue
            st = tok.strip()
            if not st or tok == ";" or st.startswith("."):
                continue
            m = re.match(r"^([\w$]+):\s*(.*)$", st)
            if m:
                labels_in[scopes[-1]].add(m.group(1))
                pending.append(("label", (m.group(1), tuple(scopes))))
                st = m.group(2).strip()
                if not st:
                    continue
            st = re.sub(r"^@!?%?\w+\s+", "", st)
            m = re.match(r"^([a-z][\w.:]*)\s*(.*)$", st)
            if not m:
                continue
            op, rest = m.group(1), m.group(2)
            if op.startswith("bra"):
                pending.append(("bra", (rest.strip(), tuple(scopes))))
            else:
                pending.append(("op", (op, rest)))

    def qualify(name, sc):
        for s in reversed(sc):
            if name in labels_in[s]:
                return f"{s}:{name}"
        return f"?:{name}"

    for k, v in pending:
        if k == "label":
            yield ("label", f"{v[1][-1]}:{v[0]}")
        elif k == "bra":
            yield ("bra", qualify(*v))
        else:
            yield (k, v)


def is_wait(k):
    return isinstance(k, str) and k.startswith("mbarrier.try_wait")


def flat(t):
    """A loop body with inner loops flattened, wait loops turned into `wait:` keys."""
    out = []
    for x in t:
        if isinstance(x, tuple):
            body = flat(x[1])
            if body and all(is_wait(k) or k.startswith("wait:") for k in body):
                out.append("wait:" + body[0].removeprefix("wait:").split("(")[0])
            else:
                out += body
        else:
            out.append(x)
    return drop_probes(out)


def drop_probes(out):
    """A probe `try_wait` just before the wait on the same barrier kind is dropped."""
    return [k for i, k in enumerate(out)
            if not (is_wait(k) and i + 1 < len(out) and out[i + 1] == "wait:" + k.split("(")[0])]


def tree(fn):
    """The kernel as a list of keys (str) and outermost loops (("loop", [keys]))."""
    items = list(statements(fn.lines))
    label_at = {v: i for i, (k, v) in enumerate(items) if k == "label"}
    spans = sorted(((label_at[v], i) for i, (k, v) in enumerate(items)
                    if k == "bra" and v in label_at and label_at[v] < i), key=lambda s: (s[0], -s[1]))
    kept = []
    for a, b in spans:
        if all(not (a < x <= b < y or x < a <= y < b) for x, y in kept):
            kept.append((a, b))

    def build(lo, hi, spans):
        out, i, j = [], lo, 0
        while i <= hi:
            if j < len(spans) and spans[j][0] == i:
                a, b = spans[j]
                inner = [s for s in spans[j + 1:] if a <= s[0] and s[1] <= b]
                out.append(("loop", build(a, b, inner)))
                j += 1 + len(inner)
                i = b + 1
                continue
            k, v = items[i]
            if k == "op" and SPECIAL.match(v[0]) and form(v[0]) not in BY_DESIGN:
                out.append(key(*v))
            i += 1
        return out

    out = []
    for x in build(0, len(items) - 1, kept):
        if isinstance(x, tuple):
            body = flat(x[1])
            if body and all(is_wait(k) or k.startswith("wait:") for k in body):
                out.append("wait:" + body[0].removeprefix("wait:").split("(")[0])
            elif body:
                out.append(("loop", body))
        else:
            out.append(x)
    return drop_probes(out)


def primitive(seq):
    n = len(seq)
    for p in range(1, n // 2 + 1):
        if n % p == 0 and seq[:p] * (n // p) == seq:
            return seq[:p]
    return seq


def collapse(seq, min_unit):
    """Back-to-back repeats of a run of at least min_unit items kept once (a loop counts as a
    run); a run of one instruction repeated keeps its count."""
    changed = True
    while changed:
        changed = False
        n = len(seq)
        for size in range(n // 2, 0, -1):
            for i in range(0, n - 2 * size + 1):
                unit = seq[i:i + size]
                single = all(x == unit[0] for x in unit) and not isinstance(unit[0], tuple)
                if unit == seq[i + size:i + 2 * size] and not single and (
                        size >= min_unit or isinstance(seq[i], tuple)):
                    seq = seq[:i + size] + seq[i + 2 * size:]
                    changed = True
                    break
            if changed:
                break
    return seq


def rotate(body):
    """The rotation of a loop body that starts at its smallest key."""
    if not body:
        return body
    rots = [body[i:] + body[:i] for i in range(len(body))]
    return min(rots, key=lambda r: tuple(map(str, r)))


def normalise(t):
    out = []
    for x in t:
        if isinstance(x, tuple):
            out.append(("loop", collapse(primitive(x[1]), 2)))
        else:
            out.append(x)
    out = collapse(out, 2)
    changed = True
    while changed:
        changed = False
        for i, x in enumerate(out):
            if isinstance(x, tuple):
                body, k = x[1], len(x[1])
                if i >= k and out[i - k:i] == body:
                    out = out[:i - k] + out[i:]
                    changed = True
                    break
                if out[i + 1:i + 1 + k] == body:
                    out = out[:i + 1] + out[i + 1 + k:]
                    changed = True
                    break
    out = [("loop", tuple(rotate(x[1]))) if isinstance(x, tuple) else x for x in out]
    return collapse(out, 2)


def strip_imm(t):
    if isinstance(t, tuple):
        return ("loop", tuple(strip_imm(x) for x in t[1]))
    return t.split("(")[0]


def counts(fn):
    raw, by_design = collections.Counter(), collections.Counter()
    for k, v in statements(fn.lines):
        if k == "op" and SPECIAL.match(v[0]):
            (by_design if form(v[0]) in BY_DESIGN else raw)[v[0]] += 1
    return raw, by_design


def show(t, indent="    "):
    out = []
    for x in t:
        if isinstance(x, tuple):
            out.append(indent + "loop {")
            out += [indent + "  " + k for k in x[1]]
            out.append(indent + "}")
        else:
            out.append(indent + x)
    return out


def family(op):
    parts = op.split(".")
    if op.startswith("cp.async.bulk.tensor"):
        return "cp.async.bulk.tensor"
    if op.startswith(("cp.async.bulk", "cp.reduce.async.bulk")):
        return "cp.async.bulk"
    if op.startswith("mma.sp"):
        return "mma.sp"
    if parts[0] == "bar" or op.startswith(("barrier.sync", "barrier.arrive", "barrier.cta")):
        return "bar"
    if parts[0] in ("cp", "st", "red", "atom", "tcgen05", "wgmma", "mbarrier", "fence", "barrier",
                    "griddepcontrol", "multimem", "mma") and len(parts) > 1:
        return ".".join(parts[:2])
    return parts[0]


def compare(dsl_fn, rs_fn):
    ta, tb = normalise(tree(dsl_fn)), normalise(tree(rs_fn))
    (ra, da), (rb, db) = counts(dsl_fn), counts(rs_fn)
    spelled_alike = set(ra) == set(rb)
    if ta == tb and spelled_alike:
        verdict = "by design" if da != db else "agree"
    elif [strip_imm(x) for x in ta] == [strip_imm(x) for x in tb]:
        verdict = "form"
    else:
        sa = collections.Counter(strip_imm(x) for x in ta)
        sb = collections.Counter(strip_imm(x) for x in tb)
        if sa == sb:
            verdict = "form"
        else:
            verdict = "layout" if keyset(ta) == keyset(tb) else "differs"
    return verdict, ta, tb


def keyset(t):
    """The keys of a normalised list, loops opened, waits counted as their try_wait."""
    out = set()
    for x in t:
        for k in (x[1] if isinstance(x, tuple) else [x]):
            out.add(k.removeprefix("wait:").split("(")[0] if k.startswith(("wait:", "mbarrier.try_wait")) else k)
    return out


def pick(dsl_dir, regex, nth):
    entries = []
    for f in sorted(os.listdir(dsl_dir)) if os.path.isdir(dsl_dir) else []:
        if f.endswith(".ptx"):
            entries += [(f, fn) for fn in functions(open(os.path.join(dsl_dir, f)).read()) if fn.kind == "entry"]
    hits = [fn for f, fn in entries if re.search(regex, f"{f}:{fn.name}" if ":" in regex else fn.name)]
    return hits[nth] if len(hits) > nth else None, len(entries)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--details", help="write each kernel's normalised lists and counts here")
    ap.add_argument("--markdown", action="store_true", help="print the table as Markdown")
    ap.add_argument("--pairs", default="gen_ptx", choices=("gen_ptx", "gen_pipes"), help="the module that lists the pairs")
    ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    PAIRS = __import__(a.pairs).PAIRS
    pairs = [p for p in PAIRS if not a.names or p.name in a.names]
    rows, details, bad = [], [], 0
    for p in pairs:
        rs_path = os.path.join(a.dir, p.name + ".rs.ptx")
        dsl_fn, n_entries = pick(os.path.join(a.dir, p.run + ".dsl"), p.entry, p.nth)
        rs_fn = None
        if os.path.exists(rs_path):
            rs_fn = next((fn for fn in functions(open(rs_path).read()) if fn.kind == "entry"), None)
        if dsl_fn is None or rs_fn is None:
            why = "no DSL PTX" if dsl_fn is None else "no cute-rs PTX"
            if dsl_fn is None and n_entries:
                why = f"no DSL entry matches /{p.entry}/ (of {n_entries})"
            rows.append((p.name, "missing", why, ""))
            bad += 1
            continue
        verdict, ta, tb = compare(dsl_fn, rs_fn)
        (ca, da), (cb, db) = counts(dsl_fn), counts(rs_fn)
        fa, fb = collections.Counter(), collections.Counter()
        for k, v in (ca + da).items():
            fa[family(form(k))] += v
        for k, v in (cb + db).items():
            fb[family(form(k))] += v
        fams = sorted(set(fa) | set(fb), key=lambda k: (-(fa[k] + fb[k]), k))
        summary = ", ".join(f"{k} {fa[k]}|{fb[k]}" for k in fams) or "none"
        fca = collections.Counter(form(k) for k in ca.elements())
        fcb = collections.Counter(form(k) for k in cb.elements())
        note = []
        if set(fca) - set(fcb):
            note.append("only DSL: " + " ".join(sorted(set(fca) - set(fcb))))
        if set(fcb) - set(fca):
            note.append("only cute-rs: " + " ".join(sorted(set(fcb) - set(fca))))
        rows.append((p.name, verdict, summary, "; ".join(note)))
        bad += verdict == "differs"
        d = [f"== {p.name}: {verdict}", f"  DSL entry: {dsl_fn.name}", f"  cute-rs entry: {rs_fn.name}"]
        if dsl_fn.directives != rs_fn.directives:
            d.append(f"  directives: DSL {dsl_fn.directives} | cute-rs {rs_fn.directives}")
        sha, shb = dsl_fn.shared + dsl_fn.module_shared, rs_fn.shared + rs_fn.module_shared
        if sha or shb:
            d.append(f"  shared: DSL {sha} | cute-rs {shb}")
        for name, x in (("by design", da + db),):
            if x:
                d.append(f"  {name}: " + ", ".join(f"{k} {da[k]}|{db[k]}  ({BY_DESIGN[form(k)]})" for k in x))
        d.append("  counts (DSL|cute-rs): " + ", ".join(f"{k} {ca[k]}|{cb[k]}" for k in sorted(set(ca) | set(cb))))
        if verdict in ("layout", "differs"):
            ka, kb = keyset(ta), keyset(tb)
            if ka != kb:
                d.append("  keys only in DSL: " + " ".join(sorted(ka - kb)))
                d.append("  keys only in cute-rs: " + " ".join(sorted(kb - ka)))
        if verdict not in ("agree", "by design"):
            d.append("  DSL, normalised:")
            d += show(ta)
            d.append("  cute-rs, normalised:")
            d += show(tb)
        details.append("\n".join(d))
    if a.markdown:
        print("| Kernel | Verdict | Special instructions by family (DSL \\| cute-rs) |\n| --- | --- | --- |")
        for name, verdict, summary, note in rows:
            print(f"| {name} | {verdict} | {summary} |")
    else:
        w = max(len(r[0]) for r in rows) + 1
        print(f"{'kernel':<{w}} {'verdict':<9} special instructions by family (DSL|cute-rs)")
        for name, verdict, summary, note in rows:
            print(f"{name:<{w}} {verdict:<9} {summary}" + (f"\n{'':<{w}} {'':<9} {note}" if note else ""))
    tally = collections.Counter(r[1] for r in rows)
    print("\n" + ", ".join(f"{v}: {tally[v]}" for v in ("agree", "by design", "form", "layout", "differs", "missing")
                           if tally[v]))
    if a.details:
        with open(a.details, "w") as f:
            f.write("\n\n".join(details) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
