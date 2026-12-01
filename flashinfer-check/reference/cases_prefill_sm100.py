# SPDX-License-Identifier: Apache-2.0
"""The Blackwell (SM100) prefill: ragged batch prefill, Float16 and BFloat16, head dim 128.

The port (`flashinfer::prefill_sm100`) is the CUTLASS SM100 FMHA behind
`BatchPrefillWithRaggedKVCacheWrapper(backend="cutlass")`, which only runs on a Blackwell data-centre GPU
(B200). It computes the same attention as FlashInfer's `fa2` ragged prefill, which runs on any GPU, so
the reference here is the `fa2` kernel, generated on whatever GPU is at hand and carried to the B200
as files. The two multiply on tensor cores in different orders: `close` rules, on the output and on
the base-2 log-sum-exp, as for the other prefill cases.

The log-sum-exp needs care. `fa2` adds the probabilities after rounding them to the input type (its
output `lse` is off by up to about 2e-4 for Float16 and 2.4e-3 for BFloat16, from the exact value of its
own inputs), while the CUTLASS SM100 kernel, and the port, add them in Float32. So `lse` (FlashInfer's)
is held to a tolerance of the input type, and `lse_f64`, the log-sum-exp calculated from the same inputs
in Float64 on the GPU, which is what the Blackwell kernel should match closely, to a tight one. The
port is written to both; `lse_f64` is not a FlashInfer output.

What the port takes: ragged Q, K, V `[total, heads, 128]` (NHD, no pages), `num_qo_heads` a multiple
of `num_kv_heads`, causal (bottom-right aligned, `qo_len <= kv_len` per request) or not, every
`kv_len > 0`. It has no FP8, scales, windows, soft-cap, ALiBi or custom masks.
"""
import torch

import flashinfer
from common import Case

DEV = "cuda"
DTYPES = {"f16": torch.float16, "bf16": torch.bfloat16}
O_RULE = {"f16": "close:1e-3:2e-3", "bf16": "close:8e-3:1.6e-2"}
LSE_RULE = {"f16": "close:1e-3:0", "bf16": "close:8e-3:0"}  # fa2 rounds P before it sums
LSE_F64_RULE = "close:1e-4:1e-4"
HD = 128
HQ, HKV = 32, 8
# Queries scaled so that attention is peaked and the outputs are of order 0.1 to 1 (as in cases_prefill).
QS = 2.0


def indptr(lens):
    return torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), dtype=torch.int32, device=DEV)


def exact_lse(q, k, qo_lens, kv_lens, causal):
    """The base-2 log-sum-exp of every query row, in Float64: `[total_q, hq]`."""
    hq, hkv = q.shape[1], k.shape[1]
    out = torch.empty(q.shape[0], hq, dtype=torch.float64, device=DEV)
    qs = ks = 0
    for ql, kl in zip(qo_lens, kv_lens):
        mask = None
        if causal:
            mask = torch.arange(kl, device=DEV)[None, :] <= torch.arange(ql, device=DEV)[:, None] + kl - ql
        for h in range(hq):
            s = q[qs:qs + ql, h].double() @ k[ks:ks + kl, h // (hq // hkv)].double().T / HD**0.5
            if mask is not None:
                s = s.masked_fill(~mask, float("-inf"))
            out[qs:qs + ql, h] = torch.logsumexp(s, dim=1) / torch.log(torch.tensor(2.0, dtype=torch.float64))
        qs, ks = qs + ql, ks + kl
    return out


def ragged(tag, qo_lens, kv_lens, causal, suffix, hq=HQ, hkv=HKV, qs=QS):
    dt = DTYPES[tag]
    name = f"prefill_sm100_{tag}_{'c' if causal else 'n'}_h{hq}x{hkv}_{suffix}"
    c = Case(name, "prefill_sm100", dtype=tag, head_dim=HD, hq=hq, hkv=hkv, causal=causal, qo_lens=qo_lens,
             kv_lens=kv_lens, q_scale=qs)
    q = c.input("q", (torch.randn(sum(qo_lens), hq, HD, device=DEV) * qs).to(dt))
    k = c.input("k", torch.randn(sum(kv_lens), hkv, HD, device=DEV).to(dt))
    v = c.input("v", torch.randn(sum(kv_lens), hkv, HD, device=DEV).to(dt))
    qo_indptr, kv_indptr = indptr(qo_lens), indptr(kv_lens)
    c.input("qo_indptr", qo_indptr)
    c.input("kv_indptr", kv_indptr)
    ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD", backend="fa2")
    w.plan(qo_indptr, kv_indptr, hq, hkv, HD, causal=causal, q_data_type=dt, kv_data_type=dt)
    o, lse = w.run(q, k, v, return_lse=True)
    c.output("o", o, O_RULE[tag])
    c.output("lse", lse, LSE_RULE[tag])
    c.output("lse_f64", exact_lse(q, k, qo_lens, kv_lens, causal).float(), LSE_F64_RULE)
    return c


# Requests of different lengths: a one-token query, lengths off the 256-row Q tile and 128-key KV tile.
CAUSAL = ([77, 1, 130, 33], [300, 257, 130, 40])
FULL = ([50, 1, 19], [200, 333, 16])


def cases():
    for tag in ("f16", "bf16"):
        yield ragged(tag, *CAUSAL, True, "ragged4")
        yield ragged(tag, *FULL, False, "ragged3")

    # Lengths on and around the tile sizes (Q tile 256 = two halves of 128; K/V tile 128), one request.
    for n in (1, 127, 128, 129, 255, 256, 257, 512):
        yield ragged("f16", [n], [n], True, f"sq{n}", hq=4, hkv=1)
    for n in (129, 257, 512):
        yield ragged("bf16", [n], [n], True, f"sq{n}", hq=4, hkv=1)
    for kv in (1, 127, 128, 129):
        yield ragged("f16", [100], [kv], False, f"kv{kv}", hq=4, hkv=1)
    yield ragged("bf16", [100], [129], False, "kv129", hq=4, hkv=1)
    yield ragged("f16", [300], [100], False, "qogtkv", hq=4, hkv=1)
    # A causal request whose queries follow a cached prefix: query row i sees keys up to i + kv - qo.
    yield ragged("f16", [100], [400], True, "prefix", hq=8, hkv=8)
    yield ragged("bf16", [150, 70], [160, 75], True, "prefix2", hq=4, hkv=1)
    yield ragged("f16", [300], [900], True, "prefix", hq=4, hkv=2)

    # Heads: one, equal, and grouped by 2, 4, 8.
    yield ragged("f16", [130], [200], True, "g1", hq=1, hkv=1)
    yield ragged("f16", *CAUSAL, True, "g1", hq=8, hkv=8)
    yield ragged("f16", *CAUSAL, True, "g2", hq=16, hkv=8)
    yield ragged("f16", *CAUSAL, True, "g8", hq=32, hkv=4)
    yield ragged("bf16", *FULL, False, "g8", hq=32, hkv=4)
    yield ragged("bf16", *FULL, False, "g4", hq=8, hkv=2)

    # Many requests, more than one per persistent CTA, some of one token.
    qo = [1, 1, 1, 17, 64, 100, 255, 1, 3, 130, 2, 90]
    kv = [5, 129, 1000, 40, 64, 333, 300, 1, 17, 130, 700, 91]
    yield ragged("f16", qo, kv, True, "many12", hq=8, hkv=2)
    yield ragged("bf16", qo, kv, False, "many12", hq=8, hkv=2)

    # A long KV from few queries (a decode-like and a short-chunk prefill).
    yield ragged("f16", [8], [4000], True, "long", hq=8, hkv=2)
    yield ragged("f16", [1], [3000], False, "long", hq=8, hkv=2)
    yield ragged("bf16", [16], [2500], False, "long", hq=8, hkv=2)
    yield ragged("f16", [2048], [2048], True, "sq2048", hq=8, hkv=2)

    # Batches of a real size.
    yield ragged("f16", [1024, 512], [1024, 1536], True, "real")
    yield ragged("bf16", [1024, 512], [1024, 1536], True, "real")
    yield ragged("f16", [1024, 512], [1024, 1536], False, "real")
    yield ragged("bf16", [777, 256, 1], [800, 256, 1500], False, "real")

    # Nearly flat and very peaked softmax.
    yield ragged("f16", [200], [3000], False, "flat", hq=8, hkv=2, qs=0.25)
    yield ragged("f16", [200], [300], True, "peaked", hq=8, hkv=2, qs=6.0)
    yield ragged("bf16", [200], [300], True, "peaked", hq=8, hkv=2, qs=6.0)
