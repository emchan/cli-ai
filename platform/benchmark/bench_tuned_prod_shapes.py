#!/usr/bin/env python3
"""Tuned-vs-stock AOTriton bench at production attention shapes.

Remaining item from the optimization list: the BUILD_FOR_TUNING
lib tied stock at S4096/H24/D128 (flash 25.5 vs 25.8 ms,
efficient 33.5 vs 33.6 ms). This script extends the comparison
to production-scale shapes: transformer packed attention
(1, 24, S, 128) bf16 at S = 8192 and the full 17226-token
production sequence, flash + efficient backends only.

Protocol (swap discipline, GPU-exclusive, one lib at a time):
  1. Run with the production lib in place
     (build-gfx1103/install/lib/libaotriton_v2.so.0.15.0,
     md5 3179fe9bbeaaf69ebb1d54e384143f6f) -> stock numbers.
  2. Swap in the tuned lib staged at
     build-gfx1103/install-tuning/lib/ (images symlink to
     build-gfx1103/build/aotriton-tuning/...), rerun -> tuned.
     Torch loads libaotriton via RPATH from install/lib, so
     LD_LIBRARY_PATH alone does NOT select the tuned lib.
  3. ALWAYS restore the production lib and verify md5 after.

Do NOT add a MATH-backend leg at large S: MATH SDPA at S4096
wedges this stack (pre-existing, reproduced with both libs).
Correctness: flash vs efficient max-abs err per shape (bf16
ULP-scale agreement expected; reference is per-head chunked
math computed in fp32 over 256-token query chunks).

Usage:
  python bench_tuned_prod_shapes.py [--shapes 4096,8192,17226]
Prints one JSON object per shape.
"""
import argparse
import json
import os
import time

os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
# Without this torch runtime-disables the flash/efficient AOTriton backends
# ("Memory Efficient attention has been runtime disabled" /
#  "Flash attention kernel not used") and every shape fails with
#  "No available kernel" (2026-12-21 first bench attempt, both legs).
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.nn.attention import SDPBackend, sdpa_kernel  # noqa: E402

torch.manual_seed(0)
H, D = 24, 128


def bench(fn, iters=3, warm=1):
    with torch.no_grad():
        for _ in range(warm):
            y = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            y = fn()
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / iters * 1000, 1), y


def ref_chunked(q, k, v, qchunk=256):
    # Per-head, query-chunked fp32 reference (bounded memory).
    outs = []
    for h in range(q.size(1)):
        parts = []
        for s in range(0, q.size(2), qchunk):
            qc = q[0, h, s:s + qchunk].float()
            sc = qc @ k[0, h].float().transpose(-1, -2) * (D ** -0.5)
            parts.append(torch.softmax(sc, -1) @ v[0, h].float())
        outs.append(torch.cat(parts, 0))
    return torch.stack(outs, 0).unsqueeze(0).to(q.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="4096,8192,17226")
    args = ap.parse_args()
    for S in [int(s) for s in args.shapes.split(",") if s.strip()]:
        q = torch.randn(1, H, S, D, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        res = {"S": S, "H": H, "D": D}
        with torch.no_grad():
            try:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
                    res["flash_ms"], y_flash = bench(
                        lambda: F.scaled_dot_product_attention(q, k, v))
            except Exception as e:
                res["flash_error"] = f"{type(e).__name__}: {str(e)[:120]}"
                y_flash = None
            try:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                    res["efficient_ms"], y_eff = bench(
                        lambda: F.scaled_dot_product_attention(q, k, v))
            except Exception as e:
                res["efficient_error"] = f"{type(e).__name__}: {str(e)[:120]}"
                y_eff = None
            if y_flash is not None and y_eff is not None:
                res["flash_vs_eff_maxerr"] = round(
                    (y_flash.float() - y_eff.float()).abs().max().item(), 6)
            if S <= 8192:  # keep the fp32 reference bounded/fast
                y_ref = ref_chunked(q, k, v)
                if y_flash is not None:
                    res["flash_vs_ref_maxerr"] = round(
                        (y_flash.float() - y_ref.float()).abs().max().item(), 6)
        print(json.dumps(res), flush=True)
        del q, k, v
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
