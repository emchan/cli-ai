#!/usr/bin/env python3
"""Summarize a full-weights FramePack profile run (stdout log + runtime log +
amd-perf CSV + per-section torch-profiler traces).

Usage: python3 platform/analyze_profile_run.py <trial-dir> [--runtime LOG.gz]
Writes human-readable text to stdout and profile-kernels-secN.csv into dir.
"""
import argparse
import csv
import gzip
import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime


def read_text_maybe_gz(path):
    if not path or not os.path.exists(path):
        return ""
    if path.endswith(".gz"):
        out = []
        try:
            with gzip.open(path, "rt", errors="replace") as f:
                while True:
                    line = f.readline()
                    if not line:
                        break
                    out.append(line)
        except Exception:
            pass
        return "".join(out)
    return open(path, errors="replace").read()


def parse_runtime_log(path, end_hms=None):
    txt = read_text_maybe_gz(path)
    # Clip samples at the mp4-save time (excludes post-run cleanup hangs).
    if end_hms:
        def hms(s):
            h, m, x = s.split(":")
            return int(h) * 3600 + int(m) * 60 + float(x)
        end_s = hms(end_hms)
        first_hdr = re.search(r"===== sample #\d+ (\S+) ", txt)
        start_s = hms(first_hdr.group(1).split("T")[-1][:8]) if first_hdr else 0
        def tsec(ts):
            t = hms(ts)
            return t + 86400 if t < start_s - 12 * 3600 else t
        cut = None
        for m in re.finditer(r"===== sample #\d+ (\S+) ", txt):
            ts = m.group(1).split("T")[-1]
            if tsec(ts[:8]) > end_s + 1:
                cut = m.start()
                break
        if cut is not None:
            txt = txt[:cut]

    ev = re.findall(r"(\d\d):(\d\d):(\d\d\.\d+) event STAGE: (.+)", txt)
    def sec(t):
        h, m, x = t
        return int(h) * 3600 + int(m) * 60 + float(x)
    stages = []
    prev = None
    for h, m, s, label in ev:
        cur = sec((h, m, s))
        if prev is not None:
            stages.append((prev[1], cur - prev[0]))
        prev = (cur, label)
    m = re.search(r"(\d\d):(\d\d):(\d\d\.\d+) event END", txt)
    if m:
        end = sec((m.group(1), m.group(2), m.group(3)))
        if prev:
            stages.append((prev[1], end - prev[0]))
    elif prev and end_hms:
        hh, mm, ss = end_hms.split(":")
        end = int(hh) * 3600 + int(mm) * 60 + float(ss)
        if end < prev[0]:
            end += 86400
        stages.append((prev[1], end - prev[0]))
    # telemetry samples from runtime log
    rss, ram_used, ram_avail, t_alloc, t_res = [], [], [], [], []
    cpu_proc, cpu_sys = [], []
    for m in re.finditer(r"memory: proc_rss=([\d.]+)GB \| proc_vms=[\d.]+GB \| ram ([\d.]+)/[\d.]+GB avail=([\d.]+)GB", txt):
        rss.append(float(m.group(1))); ram_used.append(float(m.group(2))); ram_avail.append(float(m.group(3)))
    for m in re.finditer(r"torch alloc=([\d.]+)GB reserved=([\d.]+)GB", txt):
        t_alloc.append(float(m.group(1))); t_res.append(float(m.group(2)))
    for m in re.finditer(r"^\s*cpu: system=([\d.]+|n/a)% process=([\d.]+|n/a)%", txt, re.M):
        try:
            cpu_sys.append(float(m.group(1))); cpu_proc.append(float(m.group(2)))
        except ValueError:
            pass
    return {"stages": stages, "rss": rss, "ram_used": ram_used, "ram_avail": ram_avail,
            "torch_alloc": t_alloc, "torch_reserved": t_res,
            "cpu_proc": cpu_proc, "cpu_sys": cpu_sys}


def parse_amd_perf(path, end_epoch=None):
    if not os.path.exists(path):
        return None
    rows = []
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            if end_epoch is not None:
                try:
                    ts = row.get("timestamp", "")
                    if ts and datetime.fromisoformat(ts).timestamp() > end_epoch:
                        continue
                except ValueError:
                    pass
            try:
                row["_elapsed"] = float(row.get("elapsed_s", "0"))
            except ValueError:
                continue
            rows.append(row)
    def stat(key, pred=lambda r: True):
        vals = []
        for row in rows:
            if not pred(row):
                continue
            try:
                vals.append(float(row[key]))
            except (ValueError, KeyError, TypeError):
                pass
        if not vals:
            return None
        vals.sort()
        return {"n": len(vals), "mean": sum(vals) / len(vals), "max": vals[-1],
                "p50": vals[len(vals) // 2], "min": vals[0]}
    active = lambda r: float(r.get("gpu_util_pct") or 0) >= 50
    out = {}
    for label, pred in (("all", lambda r: r["_elapsed"] > 0), ("active(util>=50%)", active)):
        out[label] = {}
        for k in ("gpu_util_pct", "power_w", "temp_edge_c", "sclk_mhz", "mclk_mhz",
                  "fclk_mhz", "socclk_mhz", "gtt_used_b", "vram_used_b",
                  "vram_total_b", "mem_available_b", "proc_read_b", "proc_write_b",
                  "cpu_util_pct", "cpu_freq_mhz", "proc_cpu_pct",
                  "gpu_mem_util_pct"):
            s = stat(k, pred)
            if s:
                out[label][k] = s
    return out


def parse_stdout_log(path):
    txt = open(path, errors="replace").read()
    # Final tqdm lines for each section: after each "Sampling N/N (100%)" header
    # tqdm prints one/two [MM:SS<..., X s/it] summaries; the last avg*N matches
    # the elapsed (outer bar).
    secs = []
    for block in txt.split("Sampling 25/25 (100%)")[1:]:
        chunk = block[:260]
        ms = re.findall(r"\[([0-9:]+)<[^,]*, ([0-9.]+)s/it\]", chunk)
        if ms:
            elapsed, avg = ms[-1]
            secs.append((25, elapsed, float(avg)))
    return {"sections": secs, "saved": re.findall(r"Saved .*", txt)}


def analyze_trace(path, out_csv):
    tr = json.load(open(path))
    events = tr if isinstance(tr, list) else tr.get("traceEvents", [])
    cpu = [e for e in events if e.get("ph") == "X" and e.get("cat") == "cpu_op"]
    ext2name = {}
    for e in cpu:
        ext = e.get("args", {}).get("External id")
        if ext is not None and ext not in ext2name:
            ext2name[ext] = e.get("name", "?")
    agg = defaultdict(lambda: [0, 0.0])
    for e in events:
        if e.get("ph") == "X" and e.get("cat") == "kernel":
            ext = e.get("args", {}).get("External id")
            nm = ext2name.get(ext, "<unmapped>")
            agg[nm][0] += 1
            agg[nm][1] += e.get("dur", 0)
    total = sum(v[1] for v in agg.values())
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["op", "kernel_calls", "gpu_time_s", "pct"])
        for nm, (c, d) in sorted(agg.items(), key=lambda x: -x[1][1]):
            w.writerow([nm, c, round(d / 1e6, 4), round(100 * d / total, 2) if total else 0])
    return total / 1e6, sorted(agg.items(), key=lambda x: -x[1][1])


def fmt_stat(s, unit="", scale=1.0):
    if not s:
        return "n/a"
    return f"mean={s['mean']*scale:.2f}{unit} p50={s['p50']*scale:.2f}{unit} max={s['max']*scale:.2f}{unit} (n={s['n']})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trial_dir")
    ap.add_argument("--runtime", default=None)
    args = ap.parse_args()
    d = args.trial_dir
    print("=" * 78)
    print("Full-weights FramePack profile summary:", d)
    meta = os.path.join(d, "profile-meta.txt")
    if os.path.exists(meta):
        print(open(meta).read().rstrip())
    print("=" * 78)

    stdout_log = os.path.join(d, "wedge-test.log")
    so = parse_stdout_log(stdout_log) if os.path.exists(stdout_log) else {}
    print("\n-- stdout stage / sampling --")
    if so.get("sections"):
        print("completed sections (Sampling N/N s/it avg):")
        for n, tm, sit in so["sections"]:
            print(f"  section {n}: elapsed={tm} avg={sit:.2f} s/it")
    for s in so.get("saved", []):
        print(" ", s)

    mp4 = os.path.join(d, "wedge-test.mp4")
    end_epoch = os.path.getmtime(mp4) if os.path.exists(mp4) else None
    end_hms = time.strftime("%H:%M:%S", time.gmtime(end_epoch)) if end_epoch else None
    if end_epoch:
        print(f"\nmp4 saved at UTC {end_hms} (epoch {end_epoch:.0f}); telemetry clipped there")
    rt = parse_runtime_log(args.runtime or os.path.join(d, "runtime-log.log.gz"), end_hms)
    print("\n-- stage wall times (runtime log) --")
    tot = sum(x for _, x in rt["stages"])
    for name, dur in rt["stages"]:
        if dur >= 0.05:
            print(f"  {dur:9.1f}s  {name}")
    print(f"  {'':9s}  total {tot:.1f}s ({tot/60:.1f} min)")
    if rt["rss"]:
        print("\n-- runtime-log telemetry --")
        print(f"  proc RSS (GB): max={max(rt['rss']):.1f} mean={sum(rt['rss'])/len(rt['rss']):.1f}")
        if rt["ram_used"]:
            print(f"  host RAM used (GB): max={max(rt['ram_used']):.1f} min-avail={min(rt['ram_avail']):.1f}")
        if rt["torch_alloc"]:
            print(f"  torch alloc (GB): max={max(rt['torch_alloc']):.1f} reserved max={max(rt['torch_reserved']):.1f}")
        if rt["cpu_proc"] and max(rt["cpu_proc"]) > 0:
            print(f"  process CPU% mean={sum(rt['cpu_proc'])/len(rt['cpu_proc']):.1f} max={max(rt['cpu_proc']):.1f}; "
                  f"system% mean={sum(rt['cpu_sys'])/len(rt['cpu_sys']):.1f} max={max(rt['cpu_sys']):.1f}")
        elif rt["cpu_sys"]:
            print(f"  system CPU% mean={sum(rt['cpu_sys'])/len(rt['cpu_sys']):.1f} max={max(rt['cpu_sys']):.1f} "
                  f"(process CPU not populated by runtime logger in this setup)")

    perf_path = os.path.join(d, "nvidia-perf.csv")
    if not os.path.exists(perf_path):
        perf_path = os.path.join(d, "amd-perf.csv")
    is_nvidia = os.path.basename(perf_path) == "nvidia-perf.csv"
    perf = parse_amd_perf(perf_path, end_epoch)
    if perf:
        print(f"\n-- {os.path.basename(perf_path)} telemetry (5 s samples) --")
        for label in ("all", "active(util>=50%)"):
            print(f"  [{label}]")
            p = perf[label]
            if "gpu_util_pct" in p: print("    gpu_util%:", fmt_stat(p["gpu_util_pct"]))
            if "power_w" in p: print("    power W:  ", fmt_stat(p["power_w"]))
            if "temp_edge_c" in p: print("    temp C:   ", fmt_stat(p["temp_edge_c"]))
            if "sclk_mhz" in p:
                print("    SM clock MHz:" if is_nvidia else "    sclk MHz: ", fmt_stat(p["sclk_mhz"]))
            if "mclk_mhz" in p:
                print("    mem clock MHz:" if is_nvidia else "    mclk MHz: ", fmt_stat(p["mclk_mhz"]))
            if "gtt_used_b" in p: print("    GTT used GB:", fmt_stat(p["gtt_used_b"], "GB", 1/2**30))
            if "vram_used_b" in p: print("    VRAM used GB:", fmt_stat(p["vram_used_b"], "GB", 1/2**30))
            if "vram_total_b" in p: print("    VRAM total GB:", fmt_stat(p["vram_total_b"], "GB", 1/2**30))
            if "mem_available_b" in p: print("    host MemAvailable GB:", fmt_stat(p["mem_available_b"], "GB", 1/2**30))
            if "cpu_util_pct" in p: print("    CPU util%: ", fmt_stat(p["cpu_util_pct"]))
            if "cpu_freq_mhz" in p: print("    CPU MHz:   ", fmt_stat(p["cpu_freq_mhz"]))
            if "proc_cpu_pct" in p: print("    proc CPU%: ", fmt_stat(p["proc_cpu_pct"]))
            if "gpu_mem_util_pct" in p: print("    GPU mem util%:", fmt_stat(p["gpu_mem_util_pct"]))

    traces = sorted([f for f in os.listdir(d) if f.startswith("step2-trace-sec") and f.endswith(".json")])
    print(f"\n-- torch profiler step-2 traces ({len(traces)}) --")
    for t in traces:
        csv_out = os.path.join(d, t.replace(".json", "-kernels.csv"))
        total, top = analyze_trace(os.path.join(d, t), csv_out)
        print(f"  {t}: kernel busy {total:.2f}s")
        for nm, (c, dur) in top[:12]:
            pct = 100.0 * dur / (total * 1e6) if total else 0.0
            print(f"    {dur/1e6:7.2f}s {pct:5.1f}% {c:5d}x {nm[:70]}")


if __name__ == "__main__":
    main()
