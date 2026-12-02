# cute-flashinfer

Ports of [FlashInfer](https://github.com/flashinfer-ai/flashinfer)'s kernels (attention,
sampling, normalisation, RoPE and others), written with
[cute-rs](https://github.com/HenryStewartCode/cute-rs). The library is named `flashinfer`.

Each kernel is built at run time and checked on cute-rs's simulator against an f64
reference. With the `cuda` feature it runs on an NVIDIA GPU. The crate documentation lists
every module, the FlashInfer kernel it follows, what is ported and what is not.

[`flashinfer-check`](https://github.com/HenryStewartCode/cute-rs/tree/main/flashinfer-check)
runs these kernels and FlashInfer itself on the same inputs and compares the outputs. On an
SM89 GPU all 1,092 outputs agree within the rule stated for each, 584 of them bit for bit;
its README has the results, the Blackwell prefill's on a B200 included.

The kernels are reimplementations. This crate is not FlashInfer and is not affiliated with
the FlashInfer project.

## Licence

Apache-2.0, FlashInfer's licence. Some files also translate NVIDIA CUTLASS (BSD-3-Clause)
and carry its notice. See `NOTICE` and `LICENSE-APACHE`.
