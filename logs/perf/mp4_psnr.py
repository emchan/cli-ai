#!/usr/bin/env python3
"""Frame-aligned PSNR between two mp4s.

Used as the quality gate for the queued TeaCache 0.20 full-run
(long tier ②): compare the rerun's big_waves...-int4bf16.mp4 against the
preserved era final demo (logs/perf/era-final-demo-20261219.mp4).

CPU-only (PyAV + numpy), safe to run while the GPU is busy.

Usage: python logs/perf/mp4_psnr.py A.mp4 B.mp4 [min_psnr_db]
Verdict: FAIL if any frame < min_psnr_db (default 35.0) or mean < min.
Self-test: identical input -> "identical" + PASS.
"""
import math
import sys

import av
import numpy as np


def frames(path):
    with av.open(path) as container:
        rate = container.streams.video[0].average_rate
        out = [f.to_ndarray(format="rgb24").astype(np.float64)
               for f in container.decode(video=0)]
    return out, float(rate) if rate else 0.0


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    a_path, b_path = sys.argv[1], sys.argv[2]
    min_psnr = float(sys.argv[3]) if len(sys.argv) > 3 else 35.0

    fa, ra = frames(a_path)
    fb, rb = frames(b_path)
    n = min(len(fa), len(fb))
    print(f"frames: A={len(fa)} ({a_path}) B={len(fb)} ({b_path}) compared={n}")
    print(f"fps: A={ra} B={rb}" + ("" if ra == rb else "  WARNING: fps differ"))
    if n == 0:
        print("VERDICT FAIL (no comparable frames)")
        return 1

    psnrs, identical = [], 0
    first_bad = None
    for i in range(n):
        mse = float(np.mean((fa[i] - fb[i]) ** 2))
        if mse == 0.0:
            identical += 1
            p = float("inf")
        else:
            p = 10.0 * math.log10(255.0 ** 2 / mse)
        psnrs.append(p)
        if first_bad is None and p < min_psnr:
            first_bad = i

    finite = [p for p in psnrs if p != float("inf")]
    if finite:
        mean = sum(finite) / len(finite)
        worst = min(psnrs)
        print(f"identical frames: {identical}/{n}")
        print(f"PSNR (finite frames): mean={mean:.2f} dB worst={worst:.2f} dB "
              f"min_frames<{min_psnr}dB={sum(1 for p in psnrs if p < min_psnr)}")
    else:
        mean = float("inf")
        print(f"identical frames: {identical}/{n} (all frames bit-identical)")

    if first_bad is not None:
        print(f"first frame below {min_psnr} dB: #{first_bad}")
        print("VERDICT FAIL")
        return 1
    print("VERDICT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
