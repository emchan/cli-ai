#!/usr/bin/env python3
"""Microbenchmark: DynamicSwap per-access weight copies vs GPU-copy cache.

Simulates the FramePack access pattern at the production GEMM shape:
20 CPU-resident bf16 Linear(3072x3072) weights, input [17226, 3072] bf16
on GPU, 5 steps. Each step accesses every weight once (as a transformer
block traversal does). Compares upstream DynamicSwapInstaller (copy on
every access) against the cache-patched installer from framepack-cli.py
(env FRAMEPACK_DYNAMIC_SWAP_CACHE=1, the default on CUDA/ROCm).

Usage (run twice, compare the JSON lines):
  FRAMEPACK_DYNAMIC_SWAP_CACHE=0 python platform/benchmark/bench_dynamic_swap.py
  FRAMEPACK_DYNAMIC_SWAP_CACHE=1 python platform/benchmark/bench_dynamic_swap.py
"""
import importlib.util
import json
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")

spec = importlib.util.spec_from_file_location(
    "framepack_cli", os.path.join(os.path.dirname(__file__), "..", "..", "packages", "framepack", "framepack-cli.py")
)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)

torch.manual_seed(0)
N_BLOCKS = 20
STEPS = 5


class Stack(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(
            [nn.Linear(3072, 3072, bias=False) for _ in range(N_BLOCKS)]
        )

    def forward(self, x):
        for blk in self.blocks:
            x = F.linear(x, blk.weight)
        return x


model = Stack().to(torch.bfloat16)  # CPU-resident, like DynamicSwap sources
cli.DynamicSwapInstaller.install_model(model, device=cli.gpu)
x = torch.randn(17226, 3072, device=cli.gpu, dtype=torch.bfloat16)

# Warmup (first access populates any cache; also triggers allocator growth).
with torch.no_grad():
    _ = model(x)
torch.cuda.synchronize()

torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(STEPS):
        y = model(x)
        del y
torch.cuda.synchronize()
dt = time.perf_counter() - t0

print(json.dumps({
    "cache": bool(getattr(cli, "_DYNAMIC_SWAP_CACHE", False)),
    "seconds_5_steps": round(dt, 3),
    "ms_per_step": round(dt / STEPS * 1000, 1),
    "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
}))
