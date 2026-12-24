#!/usr/bin/env python3
"""Parse tqdm sampling lines from a longtier wedge-test.log into per-step times.

Usage: python3 logs/perf/step_times.py <log> [n_steps_to_report]
"""
import re
import sys

path = sys.argv[1]
keep = int(sys.argv[2]) if len(sys.argv) > 2 else 99

# tqdm line:  38%|███▊      | 3/8 [05:20<08:54, 106.83s/it]
pat = re.compile(r"\| (\d+)/(\d+) \[(\d+):(\d+)(?:<[^,]*)?, ([\d.]+)s/it")
steps = []
for m in pat.finditer(open(path, errors="replace").read()):
    n, total, mm, ss, avg = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5))
    steps.append((n, total, mm * 60 + ss, avg))

print(f"{'step':>6} {'cum_s':>8} {'step_s':>8} {'cum_avg':>8}")
prev_t = 0
for n, total, cum, avg in steps[-keep:]:
    print(f"{n:>3}/{total:<3} {cum:>8} {cum - prev_t:>8} {avg:>8.2f}")
    prev_t = cum
if len(steps) >= 3:
    t = [s[2] for s in steps]
    # marginal of last step vs baseline reference
    print(f"\nlast-step marginal: {t[-1] - t[-2]:.1f}s (avg over last 3: "
          f"{(t[-1] - t[-3]) / 2:.1f}s)")
