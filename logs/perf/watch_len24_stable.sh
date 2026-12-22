#!/usr/bin/env bash
# Chained watcher (2026-12-22): wait for the len24 length-A/B run to finish,
# report its evidence, then time the stable-audio WARM run (weights now cached
# in hf_downloads, deps pre-installed) to close queue item 4.
set -u
cd "$(dirname "$0")/../.."
START=$(date +%s)
while :; do
  grep -q '^done 2026' logs/perf/len24-run.log 2>/dev/null && break
  pgrep -f 'longtier_run.sh len24' >/dev/null 2>&1 || { grep -q '^done 2026' logs/perf/len24-run.log 2>/dev/null || echo "RUNNER GONE without done line @ $(date '+%H:%M:%S')"; break; }
  [ $(( $(date +%s) - START )) -gt 14400 ] && { echo "WATCHER TIMEOUT @ $(date '+%H:%M:%S')"; break; }
  sleep 120
done
echo "=== len24 finished @ $(date '+%H:%M:%S') ==="
grep -E 'resets_delta|mp4:|done 2026' logs/perf/len24-run.log | tail -4
echo "section ckpts: $(grep -c 'checkpoint saved' logs/perf/trials/longtier-len24/wedge-test.log 2>/dev/null)"
echo "=== stable-audio warm run (era cold ref: real 13m15s, gen 8 steps ~2.4s) ==="
[ -f logs/perf/stable-run.log ] && cp -n logs/perf/stable-run.log logs/perf/stable-run.log.era-cold
{ time bash logs/perf/stable_gpu.sh; } > logs/perf/stable-run-warm.log 2>&1
echo "STABLE_WARM_RC=$?"
grep -E '^real|^Saved:|STABLE_EXIT|it/s\]' logs/perf/stable-run-warm.log | tail -5
echo "=== CHAIN2 EXIT $(date -Is) ==="
