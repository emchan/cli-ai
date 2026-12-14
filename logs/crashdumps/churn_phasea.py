#!/usr/bin/env python3
"""Phase A: hold ~26 GiB live, then attempt big (4 GiB) allocations
that OOM cleanly (free GTT < 4 GiB), then exit."""
import torch
t = torch.empty(26 * 2**30 // 4, device="cuda")  # ~26 GiB
print(f"phase-a: held 26 GiB", flush=True)
for i in range(3):
    try:
        x = torch.empty(4 * 2**30 // 4, device="cuda")  # 4 GiB
        print(f"phase-a: alloc {i} unexpectedly succeeded", flush=True)
        del x
    except Exception as e:
        print(f"phase-a: alloc {i} OOM (clean): {type(e).__name__}", flush=True)
print("phase-a: done, exiting", flush=True)
