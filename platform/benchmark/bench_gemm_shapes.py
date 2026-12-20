#!/usr/bin/env python3
"""Exact-shape GEMM microbenchmarks for the FramePack transformer shapes.

Variants (bf16, GPU-resident weights):
  linear      F.linear(x, w)                      (current path)
  mm_t        torch.mm(x, w_t) with w_t pre-transposed contiguous
  compile     torch.compile(F.linear) wrapper
Backend selection via env TORCH_BLAS_PREFER_HIPBLASLT=1 (separate process).
"""
import json
import os
import time

import torch
import torch.nn.functional as F

os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
torch.manual_seed(0)

dev = "cuda"
x = torch.randn(17226, 3072, device=dev, dtype=torch.bfloat16)
w = torch.randn(3072, 3072, device=dev, dtype=torch.bfloat16)
wt = w.t().contiguous()


def bench(fn, iters=30):
    with torch.no_grad():
        for _ in range(3):
            y = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            y = fn()
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters * 1000
    flops = 2 * 17226 * 3072 * 3072 / 1e12
    return round(dt, 2), round(flops / (dt / 1000), 2)


res = {}
res["linear_ms_tflops"] = bench(lambda: F.linear(x, w))
res["mm_t_ms_tflops"] = bench(lambda: torch.mm(x, wt))
try:
    cf = torch.compile(lambda a, b: F.linear(a, b))
    res["compile_ms_tflops"] = bench(lambda: cf(x, w), iters=15)
except Exception as e:
    res["compile_error"] = f"{type(e).__name__}: {e}"
res["blas_prefer_hipblaslt"] = os.environ.get("TORCH_BLAS_PREFER_HIPBLASLT", "0")
print(json.dumps(res))
