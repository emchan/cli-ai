#!/usr/bin/env python3
"""Time host->device weight copies alone at the FramePack transformer shapes.

Separates the copy cost from GEMM cost so DynamicSwap's share of a step can be
estimated: copy_ms_per_step = sum over weights of pageable H2D time.
Shapes: HunyuanVideo packed transformer (hidden 3072, MLP 12288, 20 double
blocks, 40 single blocks; per-block linears approximated from the module list).
"""
import json
import time

import torch

HIDDEN = 3072
MLP = 12288
SHAPES = {
    "qkv_or_out": (HIDDEN, HIDDEN),
    "mlp_up": (MLP, HIDDEN),
    "mlp_down": (HIDDEN, MLP),
}
# Per-block linear count by type (double: q,k,v,add_q,add_k,add_v,to_out,to_add_out,ff up/down x2;
# single: q,k,v,proj_mlp,proj_out) - counts only, shapes below.
PER_DOUBLE = {"qkv_or_out": 8, "mlp_up": 2, "mlp_down": 2}
PER_SINGLE = {"qkv_or_out": 3, "mlp_up": 1, "mlp_down": 1}
N_DOUBLE, N_SINGLE = 20, 40
REPS = 5


def time_copy(shape, pinned):
    src = torch.randn(*shape, dtype=torch.bfloat16)
    if pinned:
        src = src.pin_memory()
    dst = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    dst.copy_(src, non_blocking=pinned)
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        dst.copy_(src, non_blocking=pinned)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], src.numel() * 2


out = {}
for pinned in (False, True):
    total_ms = 0.0
    total_bytes = 0
    per_shape = {}
    for name, shape in SHAPES.items():
        dt, nbytes = time_copy(shape, pinned)
        per_shape[name] = {"ms": round(dt * 1000, 2), "GBps": round(nbytes / dt / 1e9, 1)}
        count = N_DOUBLE * PER_DOUBLE[name] + N_SINGLE * PER_SINGLE[name]
        total_ms += dt * 1000 * count
        total_bytes += nbytes * count
    out["pinned" if pinned else "pageable"] = {
        "per_shape": per_shape,
        "copy_s_per_step_all_weights": round(total_ms / 1000, 2),
        "GB_per_step": round(total_bytes / 1e9, 2),
    }
print(json.dumps(out, indent=1))
