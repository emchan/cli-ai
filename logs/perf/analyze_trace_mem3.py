#!/usr/bin/env python3
"""Decide if hipMemMap is on the critical path: GPU idle during long map calls,
and where the 69.5s of map time concentrates."""
import json
import sys

path = sys.argv[1]
with open(path) as f:
    tr = json.load(f)
evs = tr if isinstance(tr, list) else tr.get("traceEvents", [])

kern = sorted([e for e in evs if e.get("ph") == "X" and e.get("cat") == "kernel"],
              key=lambda e: e["ts"])
maps = sorted([e for e in evs if e.get("ph") == "X" and e["name"] == "hipMemMap"],
              key=lambda e: e.get("dur", 0), reverse=True)
tot = sum(e.get("dur", 0) for e in maps) / 1000
print(f"hipMemMap: {len(maps)} calls, {tot:.1f} ms total")
for k in (1, 10, 50, 100, 500, 1000):
    print(f"  top {k:4d} calls: {sum(e.get('dur',0) for e in maps[:k])/1000:9.1f} ms "
          f"({sum(e.get('dur',0) for e in maps[:k])/sum(e.get('dur',0) for e in maps)*100:.1f}%)")

# GPU busy coverage: build a merged busy interval list
busy = []
for e in kern:
    s, t = e["ts"], e["ts"] + e.get("dur", 0)
    if busy and s <= busy[-1][1]:
        busy[-1][1] = max(busy[-1][1], t)
    else:
        busy.append([s, t])
print(f"\nkernel busy total {sum(t-s for s,t in busy)/1000:.1f} ms")

# For the top 200 map calls: how much GPU idle happens inside them?
import bisect
starts = [s for s, _ in busy]
ends = [t for _, t in busy]

def idle_inside(t0, t1):
    i = bisect.bisect_right(starts, t0) - 1
    if i < 0:
        i = 0
    idle = 0.0
    cur = t0
    while i < len(busy) and busy[i][0] < t1:
        s, t = busy[i]
        if s > cur:
            idle += min(s, t1) - cur
        cur = max(cur, t)
        if cur >= t1:
            break
        i += 1
    if cur < t1:
        idle += t1 - cur
    return idle

tot_idle_in_top = 0.0
print("\ntop 12 hipMemMap calls (dur ms, GPU-idle inside ms):")
for e in maps[:12]:
    t0, t1 = e["ts"], e["ts"] + e.get("dur", 0)
    idl = idle_inside(t0, t1)
    tot_idle_in_top += idl
    print(f"  {e.get('dur',0)/1000:9.1f} ms  idle {idl/1000:8.1f} ms  at {(t0-busy[0][0])/1e6:7.2f}s into step")
idle_top200 = sum(idle_inside(e["ts"], e["ts"]+e.get("dur",0)) for e in maps[:200])
idle_all = sum(idle_inside(e["ts"], e["ts"]+e.get("dur",0)) for e in maps)
print(f"\nGPU idle inside top-200 maps: {idle_top200/1000:.1f} ms")
print(f"GPU idle inside ALL maps:     {idle_all/1000:.1f} ms")
print(f"GPU busy span: {(busy[-1][1]-busy[0][0])/1000:.1f} ms")

# total GPU idle across the whole step (gaps between kernels)
span = busy[-1][1] - busy[0][0]
idle_total = span - sum(t-s for s, t in busy)
print(f"GPU idle across whole step: {idle_total/1000:.1f} ms")
