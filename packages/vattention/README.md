# vattention (experimental)

Experimental, borrowed Vulkan flash-attention shaders for attention experiments.

## Provenance / license

- The Vulkan flash-attention shader sources in `shaders/` are **borrowed from
  [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp)** (ggml Vulkan backend,
  `ggml/src/ggml-vulkan/vulkan-shaders/flash_attn*` and required includes).
- These borrowed shader files are distributed under the **same MIT license as the
  original ggml project**. See [`LICENSE`](./LICENSE) (ggml MIT license). Original
  copyright: Copyright (c) 2023-2026 The ggml authors.
- This package is an experimental vendor/borrow for local testing on this project;
  it is **not** an upstream ggml/llama.cpp release.

## AI-generated notice

This package (test harness, reference code, and packaging/docs added here) was
**AI-generated and may contain mistakes**. Review before relying on it. The borrowed
shader sources originate from upstream ggml/llama.cpp as noted above.

## Contents

- `shaders/` — borrowed ggml Vulkan flash-attention shaders (scalar/cm1/cm2/variants) + required includes.
- `attention_ref.py` — small AI-generated reference/chunked attention implementation used by tests.
- `tests/test_vattention.py` — test suite (reference correctness, chunking equivalence, shape cases inspired by upstream/logs, shader presence/compile smoke).

## Notes

- The coopmat (`VK_KHR_cooperative_matrix`) flash-attention path requires hardware/driver support; Gen9.5 (Iris Plus 655 / CFL GT3) reports `matrix cores: none` and does **not** expose the coopmat extension, so only the non-coopmat/scalar path is relevant there.
- For the current Fooocus/FramePack PyTorch pipeline this is not wired in; it is a borrowed reference/experiment.
