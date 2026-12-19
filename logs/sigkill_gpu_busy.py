"""GPU-busy workload for the SIGKILL wedge trigger.

Keeps VRAM/GTT occupied and churns allocations/page tables in a loop so a
SIGKILL mid-flight hits queue teardown while work is in flight (historical
gfx1103 wedge trigger: MES REMOVE_QUEUE failure -> GPU reset).
Run inside the cli-ai container; killed from outside with kill -9.
"""
import time

import torch

print("holding 8 x 1 GiB GTT...", flush=True)
held = [torch.empty(1024 * 1024 * 1024, device="cuda", dtype=torch.uint8) for _ in range(8)]
step = 0
t0 = time.time()
while True:
    a = torch.randn(2048, 2048, device="cuda")
    b = a @ a
    # churn: many short-lived allocations (page-table/allocator pressure)
    xs = [torch.randn(256, 256, device="cuda") for _ in range(24)]
    del xs, a, b
    torch.cuda.synchronize()
    step += 1
    if step % 50 == 0:
        print(f"step={step} elapsed={time.time()-t0:.1f}s", flush=True)
    time.sleep(0.02)
