#!/usr/bin/env python3
"""Minimal self-contained GFX1103 (Radeon 780M) compute-load reproducer.

Triggers the MES / "unspecified launch failure" GPU wedge on the affected
stack with NO FramePack, NO model weights, NO input image: just dummy bf16
tensors and the production GEMM shapes. Run it on a box with the STOCK
(affected) GC 11.0.1 firmware blobs to reproduce; on known-good blobs it
should run clean.

Requirements: a torch build for gfx1103 (ROCm/HIP). Nothing else.

Usage:
  HSA_OVERRIDE_GFX_VERSION=11.0.3 python3 reproduce_minimal.py [--iters N]

Exit code 0 = no crash observed in this process; non-zero / a raised HIP
error = the wedge reproduced (capture `journalctl -b -k` for the
"MES failed to respond to msg=REMOVE_QUEUE" / "GPU reset" lines).
"""
import argparse
import os
import sys

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
import torch  # noqa: E402

# Production FramePack transformer GEMM shapes at the packed-sequence length.
SHAPES = [(17226, 3072, 3072), (17226, 3072, 12288), (17226, 12288, 3072)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50, help="compute bursts")
    ap.add_argument("--tokens", type=int, default=17226)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("no CUDA/HIP device visible", file=sys.stderr)
        return 2
    dev = torch.device("cuda")
    print(f"torch {torch.__version__} hip {torch.version.hip} "
          f"device {torch.cuda.get_device_name(0)}", flush=True)

    crashes = 0
    for i in range(1, args.iters + 1):
        try:
            # Dummy weights (no real model): allocate + GEMM + free churn.
            xs = [torch.randn(args.tokens, k, device=dev, dtype=torch.bfloat16)
                  for k in (3072, 12288)]
            for x, (m, n, k) in zip(xs, SHAPES):
                w = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
                y = x @ w.t()
                del w, y
            del xs
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except RuntimeError as e:  # HIP errors surface as RuntimeError
            msg = str(e)
            crashes += 1
            print(f"[iter {i}] CRASH: {msg[:200]}", flush=True)
            if "unspecified launch failure" in msg.lower():
                print("WEDGE REPRODUCED: unspecified launch failure", flush=True)
                break
    print(f"crashes={crashes}/{args.iters}", flush=True)
    return 1 if crashes else 0


if __name__ == "__main__":
    sys.exit(main())
