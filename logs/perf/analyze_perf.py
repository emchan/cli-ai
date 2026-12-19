#!/usr/bin/env python3
"""Analyze demo run sampler CSVs (gfx1103): stage timing, peaks, bottleneck."""
import csv, sys, os, datetime as dt
from pathlib import Path

BASE = Path(__file__).resolve().parent

def load(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append({k: int(v) for k, v in r.items()})
    return rows

def t(epoch):
    return dt.datetime.fromtimestamp(epoch).strftime("%H:%M:%S")

def active_segments(rows, thresh=50, min_len=10):
    segs, cur = [], None
    for r in rows:
        if r["gpu_busy_pct"] >= thresh:
            if cur is None:
                cur = [r, r]
            else:
                cur[1] = r
        else:
            if cur is None:
                continue
            if cur[1]["elapsed_s"] - cur[0]["elapsed_s"] >= min_len:
                segs.append(tuple(cur))
            cur = None
    if cur is not None and cur[1]["elapsed_s"] - cur[0]["elapsed_s"] >= min_len:
        segs.append(tuple(cur))
    return segs

def seg_stats(seg):
    a, b = seg
    n = 0
    busy = sclk = mclk = 0
    vram = gtt = ram = 0
    # resample rows between a and b (rows already loaded; approximate by endpoints + peaks via caller)
    return a, b

def window_stats(rows, a_epoch, b_epoch):
    sel = [r for r in rows if a_epoch <= r["epoch"] <= b_epoch]
    if not sel:
        return None
    busy = [r["gpu_busy_pct"] for r in sel]
    return {
        "n": len(sel),
        "busy_mean": sum(busy) / len(busy),
        "busy_max": max(busy),
        "sclk_mean": sum(r["sclk_mhz"] for r in sel) / len(sel),
        "sclk_max": max(r["sclk_mhz"] for r in sel),
        "mclk_mode": max(set(r["mclk_mhz"] for r in sel), key=[r["mclk_mhz"] for r in sel].count),
        "vram_peak": max(r["vram_used_mib"] for r in sel),
        "gtt_peak": max(r["gtt_used_mib"] for r in sel),
        "ram_peak": max(r["ram_used_mib"] for r in sel),
        "ram_avail_min": min(r["ram_avail_mib"] for r in sel),
    }

def fmt(s):
    if not s:
        return "  (no rows)"
    return (f"busy mean {s['busy_mean']:.0f}% max {s['busy_max']}% | "
            f"sclk mean {s['sclk_mean']:.0f} max {s['sclk_max']} MHz | mclk {s['mclk_mode']} | "
            f"VRAM peak {s['vram_peak']} MiB | GTT peak {s['gtt_peak']} MiB | "
            f"RAM peak {s['ram_peak']} MiB (avail min {s['ram_avail_min']})")

def main():
    files = sorted(BASE.glob("*-sampler.csv"))
    all_rows = []
    for p in files:
        rows = load(p)
        all_rows.extend(rows)
        print(f"\n== {p.name} ({len(rows)} rows, {t(rows[0]['epoch'])} -> {t(rows[-1]['epoch'])}) ==")
        print(f"   peaks: VRAM {max(r['vram_used_mib'] for r in rows)} MiB | "
              f"GTT {max(r['gtt_used_mib'] for r in rows)} MiB | "
              f"RAM {max(r['ram_used_mib'] for r in rows)} MiB | "
              f"busy {max(r['gpu_busy_pct'] for r in rows)}% | "
              f"sclk {max(r['sclk_mhz'] for r in rows)} | mclk {max(r['mclk_mhz'] for r in rows)}")
        for seg in active_segments(rows):
            a, b = seg
            st = window_stats(rows, a["epoch"], b["epoch"])
            print(f"   ACTIVE {t(a['epoch'])} -> {t(b['epoch'])} "
                  f"({b['elapsed_s'] - a['elapsed_s']}s): {fmt(st)}")

    # Named stage windows (epoch from *.start marker files where present)
    print("\n== named stages ==")
    def start(name):
        p = BASE / name
        return int(p.read_text().strip()) if p.exists() else None

    s1 = start("run1.start")
    if s1:
        # fooocus stage: run1 start -> beach.png mtime
        beach = BASE.parent.parent / "beach.png"
        if beach.exists():
            b_epoch = int(beach.stat().st_mtime)
            print(f"fooocus stage: {t(s1)} -> {t(b_epoch)} = {b_epoch - s1}s "
                  f"(incl. model downloads)")
            print("  " + fmt(window_stats(all_rows, s1, b_epoch)))
    ss = start("stable.start")
    if ss:
        wav = BASE.parent.parent / "stable-podman-gpu.wav"
        if wav.exists():
            w_epoch = int(wav.stat().st_mtime)
            print(f"stable-audio stage: {t(ss)} -> {t(w_epoch)} = {w_epoch - ss}s")
            print("  " + fmt(window_stats(all_rows, ss, w_epoch)))

if __name__ == "__main__":
    main()
