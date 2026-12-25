#!/usr/bin/env python3
"""Check whether HSA_TOOLS_DISABLE_REGISTER=1 breaks torch-profiler GPU kernel
tracing on ROCm (kineto/roctracer). Compares kernel-event counts with/without."""
import json, os, sys, tempfile

import torch
from torch.profiler import profile, ProfilerActivity

assert torch.cuda.is_available()
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
# warm up outside profiling
for _ in range(3):
    y = x @ x
torch.cuda.synchronize()

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for _ in range(10):
        y = x @ x
    torch.cuda.synchronize()

trace = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
prof.export_chrome_trace(trace.name)
with open(trace.name) as f:
    data = json.load(f)
os.unlink(trace.name)

events = data.get("traceEvents", [])
kernel_events = [e for e in events if e.get("cat") == "kernel"]
gpu_memcpy = [e for e in events if e.get("cat") in ("gpu_memcpy",) or "memcpy" in str(e.get("name", "")).lower()]
names = sorted({e.get("name", "?") for e in kernel_events})[:5]
print(f"env HSA_TOOLS_DISABLE_REGISTER={os.environ.get('HSA_TOOLS_DISABLE_REGISTER', '<unset>')}")
print(f"total events={len(events)} kernel events={len(kernel_events)} gpu_memcpy={len(gpu_memcpy)}")
print(f"sample kernel names: {names}")
