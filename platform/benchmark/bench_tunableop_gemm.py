#!/usr/bin/env python3
"""TunableOp A/B microbench at the FramePack production GEMM shapes (gfx1103).

PyTorch TunableOp (PYTORCH_TUNABLEOP_ENABLED) can pick faster GEMM solutions
than the default rocBLAS/hipBLASLt selection. Runtime tuning is
pathologically slow (~27 min over the prod shapes), so the workflow is:
tune once into a CSV, persist it in the repo, load it with TUNING=0.

Legs run as SEPARATE PROCESSES (TunableOp env is read at torch import):
  --leg base    TunableOp off (default selection).
  --leg tuned   PYTORCH_TUNABLEOP_ENABLED=1, TUNING=0, FILENAME=$TUNABLEOP_CSV
  --leg tune    TunableOp enabled with TUNING=1 -> writes a fresh CSV
                (path via --csv or $TUNABLEOP_CSV); use to regenerate the
                persisted CSV after a driver/library change.

Shapes mirror the production transformer linears at the packed-sequence
length: hidden=3072, mlp=12288 (4x). --tokens defaults to 17226 (the
attention-shape convention); the existing tuned CSV was recorded at 17962,
so run both to see which one the CSV hits.

Usage:
  python3 bench_tunableop_gemm.py --leg base --tokens 17226
  TUNABLEOP_CSV=/path.csv python3 bench_tunableop_gemm.py --leg tuned
  python3 bench_tunableop_gemm.py --leg tune --csv /tmp/fresh.csv
"""
import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", default=os.environ.get("LEG", "base"),
                    choices=["base", "tuned", "tune"])
    ap.add_argument("--tokens", type=int, default=17226)
    ap.add_argument("--csv", default=os.environ.get("TUNABLEOP_CSV", ""))
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    # TunableOp env must be set BEFORE torch import.
    # NOTE: TunableOp inserts the device ordinal before the final '.' in
    # PYTORCH_TUNABLEOP_FILENAME unless the path contains a '%d' token
    # (aten/src/ATen/cuda/tunable/Tunable.cpp SetFilename). So a path
    # 'foo.csv' resolves to 'foo0.csv'; use '%d' to control placement.
    def _resolve(p):
        # TunableOp substitutes '%d' with the device ordinal; if absent it
        # inserts the ordinal before the final '.' itself. Use '%d' so the
        # resolved name is deterministic: tunableop-gfx1103-%d.csv -> ...-0.csv
        if p and "%d" not in p:
            base, dot, ext = p.rpartition(".")
            if dot:
                p = f"{base}-%d.{ext}"
        return p

    if args.leg == "tuned":
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
        os.environ["PYTORCH_TUNABLEOP_TUNING"] = "0"
        if args.csv:
            os.environ["PYTORCH_TUNABLEOP_FILENAME"] = _resolve(args.csv)
        os.environ.setdefault("PYTORCH_TUNABLEOP_VERBOSE", "1")
    elif args.leg == "tune":
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "1"
        os.environ["PYTORCH_TUNABLEOP_TUNING"] = "1"
        os.environ["PYTORCH_TUNABLEOP_FILENAME"] = _resolve(
            args.csv or "/tmp/tunableop_fresh.csv")
        os.environ.setdefault("PYTORCH_TUNABLEOP_VERBOSE", "1")
    else:
        os.environ["PYTORCH_TUNABLEOP_ENABLED"] = "0"

    os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
    os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
    import torch  # noqa: E402
    import torch.nn.functional as F  # noqa: E402

    torch.manual_seed(0)
    dev = "cuda"
    T = args.tokens
    shapes = [
        ("square", (T, 3072), (3072, 3072)),
        ("up", (T, 3072), (12288, 3072)),
        ("down", (T, 12288), (3072, 12288)),
    ]
    out = {"leg": args.leg, "tokens": T, "results": {}}
    for name, xshape, wshape in shapes:
        x = torch.randn(*xshape, device=dev, dtype=torch.bfloat16)
        w = torch.randn(*wshape, device=dev, dtype=torch.bfloat16)
        with torch.no_grad():
            for _ in range(3):
                y = F.linear(x, w)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.iters):
                y = F.linear(x, w)
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / args.iters * 1000
        flops = 2 * xshape[0] * wshape[0] * xshape[1]
        out["results"][name] = {"ms": round(dt, 2),
                                "tflops": round(flops / (dt / 1000) / 1e12, 2)}
        del x, w, y
        torch.cuda.empty_cache()
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
