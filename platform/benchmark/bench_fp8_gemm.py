#!/usr/bin/env python3
"""fp8 availability + GEMM probe on gfx1103 (RDNA3 / 780M APU).

Question: does the ROCm 7.2 / torch 2.14 stack expose fp8 GEMM (float8_e4m3fn /
_scaled_mm / hipblaslt) on gfx1103, and if so is it faster than bf16 at the
FramePack production shapes? The 780M is memory-BW-bound; fp8 weights are 1 byte
vs bf16's 2, so a memory-bound fp8 GEMM could be up to ~2x on the weight-stream
portion -- but only if the hardware/library path exists and is actually fast.

Run in-container:
  /work/build-gfx1103/torch-venv/bin/python3 platform/benchmark/bench_fp8_gemm.py
"""
import os
import sys

os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")

import torch

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("torch", torch.__version__, "hip", getattr(torch.version, "hip", None))
print("device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

# --- 1) fp8 dtype availability ---
for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"):
    dt = getattr(torch, name, None)
    print(f"dtype {name}: {'YES' if dt is not None else 'no'}")

# --- 2) _scaled_mm availability ---
has_scaled_mm = hasattr(torch, "_scaled_mm")
print("torch._scaled_mm:", "YES" if has_scaled_mm else "no")
if has_scaled_mm:
    try:
        import inspect
        print("  sig:", str(inspect.signature(torch._scaled_mm))[:200])
    except Exception as e:
        print("  sig err:", e)

# --- 3) can we even construct/convert to fp8 and matmul? ---
def try_fp8(M, N, K, dtype_name):
    dt = getattr(torch, dtype_name, None)
    if dt is None:
        return None
    try:
        x = torch.randn(M, K, device=DEV, dtype=torch.bfloat16).to(dt)
        w = torch.randn(N, K, device=DEV, dtype=torch.bfloat16).to(dt)
        scale = torch.ones((), device=DEV, dtype=torch.float32)
        if has_scaled_mm:
            try:
                out = torch._scaled_mm(x, w.t(), scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)
                return ("_scaled_mm", out.shape, out.dtype)
            except Exception as e:
                return ("_scaled_mm FAIL", repr(e)[:160])
        # fallback: plain matmul on fp8 dtype
        try:
            out = x @ w.t()
            return ("matmul", out.shape, out.dtype)
        except Exception as e:
            return ("matmul FAIL", repr(e)[:160])
    except Exception as e:
        return ("construct FAIL", repr(e)[:160])

for dtname in ("float8_e4m3fn", "float8_e5m2"):
    r = try_fp8(17962, 3072, 3072, dtname)
    print(f"fp8 probe {dtname} @ (M=17962,N=3072,K=3072):", r)
