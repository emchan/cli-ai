#!/usr/bin/env python3
"""Analyze the step-2 chrome trace: memory ops, who calls them, critical path."""
import json
import sys
from collections import defaultdict

path = sys.argv[1]
with open(path) as f:
    tr = json.load(f)

evs = tr if isinstance(tr, list) else tr.get("traceEvents", [])
print("events:", len(evs))

by_name = defaultdict(list)
for e in evs:
    if e.get("ph") == "X":
        by_name[e["name"]].append(e)

for name in ("hipMemUnmap", "hipMemRelease", "hipMemMap", "hipMemAddressReserve",
             "hipMemset", "hipMemcpy", "hipMalloc", "hipFree"):
    lst = by_name.get(name, [])
    if lst:
        dur = sum(e.get("dur", 0) for e in lst)
        print(f"{name}: {len(lst)} calls, total {dur/1000:.2f} ms, max {max(e.get('dur',0) for e in lst)/1000:.2f} ms")

# critical-path check: are unmap/release overlapping kernels, or serializing?
# build kernel intervals (pid/tid GPU streams)
kern = [e for e in evs if e.get("ph") == "X" and e.get("cat") == "kernel"]
kern.sort(key=lambda e: e["ts"])
mem = [e for e in evs if e.get("ph") == "X" and e["name"] in ("hipMemUnmap", "hipMemRelease")]
print("kernel events:", len(kern), "mem events:", len(mem))

# GPU busy span vs unmap span
if kern and mem:
    ks, ke = min(e["ts"] for e in kern), max(e["ts"] + e.get("dur", 0) for e in kern)
    ms, me = min(e["ts"] for e in mem), max(e["ts"] + e.get("dur", 0) for e in mem)
    print(f"gpu span {ks/1e6:.3f}..{ke/1e6:.3f}s  mem span {ms/1e6:.3f}..{me/1e6:.3f}s")
    # overlap: fraction of mem time that coincides with kernel time
    import bisect
    kstarts = [e["ts"] for e in kern]
    kends = [e["ts"] + e.get("dur", 0) for e in kern]
    overl = 0.0
    for e in mem:
        t0, t1 = e["ts"], e["ts"] + e.get("dur", 0)
        i = bisect.bisect_right(kstarts, t1) - 1
        while i >= 0 and kends[i] > t0:
            overl += max(0, min(t1, kends[i]) - max(t0, kstarts[i]))
            i -= 1
    print(f"mem total {sum(e.get('dur',0) for e in mem)/1000:.1f} ms, overlap with kernels {overl/1000:.1f} ms")

# who calls hipMemUnmap: look at parent (call stack / user_annotation) via pid
pids = defaultdict(lambda: defaultdict(float))
for e in evs:
    if e.get("ph") == "X" and e["name"] in ("hipMemUnmap", "hipMemRelease", "aten::copy_"):
        pids[(e.get("pid"), e.get("tid"))][e["name"]] += e.get("dur", 0)
print("\nby pid/tid:")
for k, v in sorted(pids.items(), key=lambda x: -sum(x[1].values()))[:12]:
    print(" ", k, {a: round(b / 1000, 1) for a, b in v.items()})

# thread names
for e in evs:
    if e.get("ph") == "M" and e.get("name") == "thread_name":
        print("thread", e.get("pid"), e.get("tid"), e["args"].get("name"))
