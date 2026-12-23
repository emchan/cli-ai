#!/usr/bin/env python3
"""Deep-dive hipMemMap/hipMemUnmap: who, where, and whether on the critical path."""
import json
import sys
from collections import defaultdict

path = sys.argv[1]
with open(path) as f:
    tr = json.load(f)
evs = tr if isinstance(tr, list) else tr.get("traceEvents", [])

# group X events by pid/tid
threads = defaultdict(list)
for e in evs:
    if e.get("ph") == "X":
        threads[(e.get("pid"), e.get("tid"))].append(e)

print("=== threads by total duration ===")
for k, v in sorted(threads.items(), key=lambda x: -sum(e.get("dur", 0) for e in x[1]))[:8]:
    tot = sum(e.get("dur", 0) for e in v) / 1000
    print(f"  pid={k[0]} tid={k[1]}: {tot:9.1f} ms over {len(v)} events")

# hipMemMap detail on whichever thread carries it
for key, v in threads.items():
    maps = [e for e in v if e["name"] == "hipMemMap"]
    if not maps:
        continue
    tot = sum(e.get("dur", 0) for e in maps) / 1000
    print(f"\n=== hipMemMap on pid/tid {key}: {len(maps)} calls, {tot:.1f} ms ===")
    maps.sort(key=lambda e: e["ts"])
    # distribution
    durs = sorted(e.get("dur", 0) for e in maps)
    n = len(durs)
    print(f"  min {durs[0]/1000:.2f} p50 {durs[n//2]/1000:.2f} p90 {durs[int(n*.9)]/1000:.2f} max {durs[-1]/1000:.2f} ms")
    # are calls contiguous (blocking) or spread out?
    gaps = [maps[i+1]["ts"] - (maps[i]["ts"] + maps[i].get("dur", 0)) for i in range(n-1)]
    busy = sum(e.get("dur", 0) for e in maps)
    span = maps[-1]["ts"] + maps[-1].get("dur", 0) - maps[0]["ts"]
    print(f"  span {span/1000:.1f} ms, busy {busy/1000:.1f} ms, idle-in-span {(span-busy)/1000:.1f} ms")
    # args sample: what size is being mapped?
    args_seen = defaultdict(int)
    for e in maps[:2000]:
        a = e.get("args", {})
        args_seen[json.dumps(a, sort_keys=True)[:120]] += 1
    for a, c in sorted(args_seen.items(), key=lambda x: -x[1])[:5]:
        print(f"   args x{c}: {a}")

# overlap of hipMemMap with kernels on the GPU stream
kern = sorted([e for e in evs if e.get("ph") == "X" and e.get("cat") == "kernel"],
              key=lambda e: e["ts"])
print(f"\n=== kernels: {len(kern)} ===")
if kern:
    ks = min(e["ts"] for e in kern)
    ke = max(e["ts"] + e.get("dur", 0) for e in kern)
    kbusy = sum(e.get("dur", 0) for e in kern) / 1000
    print(f"  gpu span {(ke-ks)/1000:.1f} ms, kernel busy {kbusy:.1f} ms")
    maps = [e for e in evs if e.get("ph") == "X" and e["name"] == "hipMemMap"]
    if maps:
        ms, me = min(e["ts"] for e in maps), max(e["ts"] + e.get("dur", 0) for e in maps)
        print(f"  memmap span {(me-ms)/1000:.1f} ms ({(me-ms)/1e6:.3f}s)")
        # kernels entirely inside a map interval? i.e. map blocking GPU
        import bisect
        kstarts = [e["ts"] for e in kern]
        inside = 0
        for e in maps:
            t0, t1 = e["ts"], e["ts"] + e.get("dur", 0)
            i = bisect.bisect_left(kstarts, t0)
            if i < len(kern) and kern[i]["ts"] + kern[i].get("dur", 0) <= t1:
                inside += 1
        print(f"  map intervals containing a whole kernel: {inside}/{len(maps)}")
