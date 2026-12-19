#!/usr/bin/env bash
# Bounded framepack retry loop (step-0 wedge lottery; the era's own logs
# show repeated step-0 deaths with rare wins). Stops on first success
# (mp4 produced or demo exit 0) or after MAX tries.
set -u
cd "$(dirname "$0")/../.."
MAX="${1:-12}"
OUT="big_waves_crashing_before_a_storm-31337-AMD780M-int4bf16.mp4"
for i in $(seq 1 "$MAX"); do
  echo "=== attempt $i start $(date +%H:%M:%S) ===" >> logs/perf/retry-loop.log
  rm -f "$OUT"
  { time ./demo.sh; } >> logs/perf/retry-loop.log 2>&1
  rc=$?
  echo "=== attempt $i rc=$rc $(date +%H:%M:%S) ===" >> logs/perf/retry-loop.log
  if [[ $rc -eq 0 && -s "$OUT" ]]; then
    echo "SUCCESS on attempt $i" >> logs/perf/retry-loop.log
    exit 0
  fi
done
echo "ALL $MAX attempts failed" >> logs/perf/retry-loop.log
exit 1
