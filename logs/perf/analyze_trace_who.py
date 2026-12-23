#!/usr/bin/env python3
"""Correlate hipMemMap/hipMemUnmap/aten::copy_ with the CPU op that issued them.

Chrome-trace runtime-API events carry args["External id"] which matches the
enclosing CPU op event (same External id on the python thread).
"""
import json
import sys
from collections import defaultdict

path = sys.argv[1]
with open(path) as f:
    tr = json.load(f)
evs = tr if isinstance(tr, list) else tr.get("traceEvents", [])

# index CPU ops by external id
by_ext = {}
for e in evs:
    if e.get("ph") == "X" and e.get("args", {}).get("External id") is not None:
        ext = e["args"]["External id"]
        # keep the outermost (largest dur) op per ext id
        prev = by_ext.get(ext)
        if prev is None or e.get("dur", 0) > prev.get("dur", 0):
            by_ext[ext] = e

# what issues each API
agg = defaultdict(lambda: [0, 0.0])  # api -> count, host ms
for e in evs:
    if e.get("ph") != "X":
        continue
    n = e["name"]
    if n not in ("hipMemMap", "hipMemUnmap", "hipMemRelease", "hipMemcpy",
                 "hipMemcpyAsync", "hipMemCreate", "hipHostAlloc", "hipHostRegister"):
        continue
    ext = e.get("args", {}).get("External id")
    parent = by_ext.get(ext)
    pname = parent["name"] if parent else "<none>"
    agg[(n, pname)][0] += 1
    agg[(n, pname)][1] += e.get("dur", 0)

print(f"{'api':16} {'issuing CPU op':55} {'count':>7} {'host ms':>10}")
for (api, parent), (c, ms) in sorted(agg.items(), key=lambda x: -x[1][1])[:25]:
    print(f"{api:16} {parent[:55]:55} {c:7d} {ms/1000:10.1f}")

# distribution of the long hipMemMap calls: which parents?
maps = [e for e in evs if e.get("ph") == "X" and e["name"] == "hipMemMap"]
long = [e for e in maps if e.get("dur", 0) > 100_000]  # >100ms
print(f"\nhipMemMap >100ms: {len(long)} of {len(maps)}")
agg2 = defaultdict(lambda: [0, 0.0])
for e in long:
    ext = e.get("args", {}).get("External id")
    parent = by_ext.get(ext)
    agg2[parent["name"] if parent else "<none>"][0] += 1
    agg2[parent["name"] if parent else "<none>"][1] += e.get("dur", 0)
for p, (c, ms) in sorted(agg2.items(), key=lambda x: -x[1][1]):
    print(f"  {p[:60]:60} {c:5d} {ms/1000:9.1f} ms")
