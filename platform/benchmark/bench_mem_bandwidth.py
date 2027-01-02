#!/usr/bin/env python3
"""Fraction-of-peak memory bandwidth benchmark (torch; CUDA/ROCm portable).

Answers "what fraction of theoretical bandwidth does this box actually
achieve?" on three axes, each compared against a spec peak:

  dram   device DRAM streams, bf16, size sweep 1 MiB..1 GiB:
           memset  write-only          traffic = N
           copy    read + write        traffic = 2N
           triad   c = a + b           traffic = 3N
         Aggregate traffic GB/s per size (CUDA-event timed); derived
         read/write GB/s from the copy/triad equations (approximate -
         assumes reads and writes serialize). The sweep exposes the
         L2-resident -> DRAM-bound crossover (GA106 L2 = 4 MiB).
  pcie   H2D + D2H, pageable vs pinned, 1 MiB..1 GiB, wall-timed with
         sync; fraction of --pcie-peak-gbps (the runner derives that
         from nvidia-smi link gen/width).
  gemm   production-shape bf16 GEMM 17226x3072 @ 3072x3072: TFLOPS and
         achieved DRAM traffic GB/s (act read + weight read + out
         write; the 18.9 MiB weight matrix exceeds L2, so weight reads
         are DRAM-resident). Ties the roofline back to a real kernel.

Run (inside the cli-ai container; RTX 3060 example):
  /work/build-cuda/torch-venv/bin/python bench_mem_bandwidth.py \
      --peak-gbps 360 --pcie-peak-gbps 15.75 > bwtest.json
JSON -> stdout, human-readable table -> stderr.
Driver wrapper: logs/perf/bwtest_run_cuda.sh (evidence bundle + ncu
dram__ counters). No model load; ~1 min GPU time.
"""
import argparse
import json
import statistics
import sys
import time

import torch

MIB = 1 << 20
PROD_M, PROD_K, PROD_N = 17226, 3072, 3072


def time_events(fn, warmup=3, reps=7, batch=1):
    """Median per-call wall of fn via CUDA events (excludes launch overhead).

    batch > 1 runs fn back-to-back between the events and divides - used
    for small sizes where a single call would be launch/gap-bound rather
    than bandwidth-bound.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        s.record()
        for _ in range(batch):
            fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) / 1000.0 / batch)
    return statistics.median(ts)


def pct(gbps, peak):
    return f"{100.0 * gbps / peak:.1f}" if peak else "-"


def bench_dram(peak_gbps, sizes_mib):
    rows = []
    for mib in sizes_mib:
        nbytes = mib * MIB
        n = nbytes // 2  # bf16 elements
        a = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(n, dtype=torch.bfloat16, device="cuda")
        c = torch.empty_like(a)
        row = {"size_mib": mib}
        # batch small sizes so each timing window covers >= ~64 MiB of traffic
        batch = max(1, min(4096, (64 * MIB) // max(nbytes, 1)))
        t_memset = time_events(lambda: c.fill_(0.0), batch=batch)
        t_copy = time_events(lambda: c.copy_(a), batch=batch)
        t_triad = time_events(lambda: torch.add(a, b, out=c), batch=batch)
        for name, t, traffic in (
            ("memset", t_memset, nbytes),
            ("copy", t_copy, 2 * nbytes),
            ("triad", t_triad, 3 * nbytes),
        ):
            gbps = traffic / t / 1e9
            row[name + "_ms"] = round(t * 1000, 4)
            row[name + "_gbps"] = round(gbps, 1)
            row[name + "_pct_peak"] = pct(gbps, peak_gbps)
        # copy: t = N/R + N/W ; triad: t = 2N/R + N/W  =>  R = N/(t_t - t_c)
        if t_triad > t_copy > 0:
            r = nbytes / (t_triad - t_copy)
            w_denom = t_copy / nbytes - 1.0 / r
            row["derived_read_gbps"] = round(r / 1e9, 1)
            row["derived_write_gbps"] = (
                round(1.0 / w_denom / 1e9, 1) if w_denom > 0 else None
            )
        rows.append(row)
        del a, b, c
    return rows


def bench_pcie(pcie_peak_gbps, sizes_mib):
    rows = []
    for mib in sizes_mib:
        nbytes = mib * MIB
        n = nbytes // 2
        pageable = torch.randn(n, dtype=torch.bfloat16)
        pinned = pageable.pin_memory()
        d = torch.empty(n, dtype=torch.bfloat16, device="cuda")
        h_page = torch.empty(n, dtype=torch.bfloat16)
        h_pin = h_page.pin_memory()
        row = {"size_mib": mib}
        # batch small sizes so host/launch overhead doesn't dominate the window
        batch = max(1, min(4096, (64 * MIB) // max(nbytes, 1)))
        cases = (
            ("h2d_pageable", lambda: d.copy_(pageable)),
            ("h2d_pinned", lambda: d.copy_(pinned, non_blocking=True)),
            ("d2h_pageable", lambda: h_page.copy_(d)),
            ("d2h_pinned", lambda: h_pin.copy_(d, non_blocking=True)),
        )
        for name, fn in cases:
            # batch small sizes so host/launch overhead doesn't dominate
            for _ in range(2):
                fn()
            torch.cuda.synchronize()
            ts = []
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(batch):
                    fn()
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) / batch)
            t = statistics.median(ts)
            gbps = nbytes / t / 1e9
            row[name + "_ms"] = round(t * 1000, 4)
            row[name + "_gbps"] = round(gbps, 1)
            row[name + "_pct_pcie_peak"] = pct(gbps, pcie_peak_gbps)
        rows.append(row)
        del pageable, pinned, d, h_page, h_pin
    return rows


def bench_gemm(peak_gbps, reps=10):
    x = torch.randn(PROD_M, PROD_K, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(PROD_N, PROD_K, dtype=torch.bfloat16, device="cuda")
    wt = w.t().contiguous()
    t = time_events(lambda: torch.mm(x, wt), warmup=5, reps=reps)
    flops = 2.0 * PROD_M * PROD_K * PROD_N
    # act read + weight read + out write (bf16); w > L2 -> DRAM
    traffic = (PROD_M * PROD_K + PROD_K * PROD_N + PROD_M * PROD_N) * 2
    gbps = traffic / t / 1e9
    return {
        "shape": [PROD_M, PROD_K, PROD_N],
        "ms": round(t * 1000, 2),
        "tflops": round(flops / t / 1e12, 2),
        "achieved_gbps": round(gbps, 1),
        "pct_peak": pct(gbps, peak_gbps),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--peak-gbps", type=float, default=None,
                    help="device DRAM spec peak (3060: 360, 780M: 89.6)")
    ap.add_argument("--pcie-peak-gbps", type=float, default=None,
                    help="negotiated PCIe link peak (gen3 x16: 15.75)")
    ap.add_argument("--sizes-dram", default="1,4,16,64,256,1024",
                    help="comma-separated MiB sizes for DRAM sweep")
    ap.add_argument("--sizes-pcie", default="1,8,64,256,1024",
                    help="comma-separated MiB sizes for PCIe sweep")
    ap.add_argument("--gemm-only", action="store_true",
                    help="run only the GEMM section (ncu target mode)")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: cuda not available", file=sys.stderr)
        sys.exit(2)

    props = torch.cuda.get_device_properties(0)
    meta = {
        "device": props.name,
        "total_memory_gib": round(props.total_memory / (1 << 30), 1),
        "sm_count": props.multi_processor_count,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "peak_gbps": args.peak_gbps,
        "pcie_peak_gbps": args.pcie_peak_gbps,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    res = {"meta": meta}

    gemm = bench_gemm(args.peak_gbps)
    res["gemm"] = gemm
    print(
        f"[gemm {PROD_M}x{PROD_K}x{PROD_N} bf16] {gemm['ms']} ms  "
        f"{gemm['tflops']} TFLOPS  {gemm['achieved_gbps']} GB/s "
        f"({gemm['pct_peak']}% of peak)",
        file=sys.stderr,
    )
    if args.gemm_only:
        json.dump(res, sys.stdout, indent=2)
        print("", file=sys.stderr)
        return

    dram = bench_dram(args.peak_gbps,
                      [int(s) for s in args.sizes_dram.split(",")])
    res["dram"] = dram
    print(f"\n=== DRAM streams (peak {args.peak_gbps} GB/s, bf16) ===",
          file=sys.stderr)
    print(f"{'MiB':>6} {'memset':>18} {'copy':>18} {'triad':>18}  "
          f"{'der_R':>7} {'der_W':>7}", file=sys.stderr)
    for r in dram:
        print(
            f"{r['size_mib']:>6} "
            f"{r['memset_gbps']:>8} {r['memset_pct_peak']:>6}% "
            f"{r['copy_gbps']:>8} {r['copy_pct_peak']:>6}% "
            f"{r['triad_gbps']:>8} {r['triad_pct_peak']:>6}%  "
            f"{r.get('derived_read_gbps', '-'):>7} "
            f"{r.get('derived_write_gbps', '-'):>7}",
            file=sys.stderr,
        )

    pcie = bench_pcie(args.pcie_peak_gbps,
                      [int(s) for s in args.sizes_pcie.split(",")])
    res["pcie"] = pcie
    # Sanity: a large pinned H2D should land near the assumed link peak.
    # Outside [55%, 105%] -> the assumed gen/width is probably wrong
    # (idle nvidia-smi reports Gen1; the runner wakes the link first).
    big_pinned = [r["h2d_pinned_gbps"] for r in pcie
                  if r["size_mib"] >= 64 and r.get("h2d_pinned_gbps")]
    if big_pinned and args.pcie_peak_gbps:
        frac = max(big_pinned) / args.pcie_peak_gbps
        if frac > 1.05:
            print(f"WARN: pinned H2D {max(big_pinned):.1f} GB/s exceeds "
                  f"assumed PCIe peak {args.pcie_peak_gbps} GB/s "
                  f"({frac:.0%}) - link is faster than assumed "
                  f"(gen/width detection wrong)", file=sys.stderr)
        elif frac < 0.55:
            print(f"WARN: pinned H2D {max(big_pinned):.1f} GB/s is only "
                  f"{frac:.0%} of assumed PCIe peak "
                  f"{args.pcie_peak_gbps} GB/s - assumed peak may be too "
                  f"high (or a real platform issue)", file=sys.stderr)
    print(f"\n=== PCIe (peak {args.pcie_peak_gbps} GB/s) ===",
          file=sys.stderr)
    print(f"{'MiB':>6} {'h2d_page':>16} {'h2d_pinned':>16} "
          f"{'d2h_page':>16} {'d2h_pinned':>16}", file=sys.stderr)
    for r in pcie:
        print(
            f"{r['size_mib']:>6} "
            f"{r['h2d_pageable_gbps']:>7} {r['h2d_pageable_pct_pcie_peak']:>6}% "
            f"{r['h2d_pinned_gbps']:>7} {r['h2d_pinned_pct_pcie_peak']:>6}% "
            f"{r['d2h_pageable_gbps']:>7} {r['d2h_pageable_pct_pcie_peak']:>6}% "
            f"{r['d2h_pinned_gbps']:>7} {r['d2h_pinned_pct_pcie_peak']:>6}%",
            file=sys.stderr,
        )
    print("", file=sys.stderr)

    json.dump(res, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
