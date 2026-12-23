#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# Generic long-tier runner (2026-12-21): same pattern as
# logs/crashdumps/trial_wedge_capture.sh but with VARIABLE CLI args and a
# configurable stop condition, because the long-tier items need things the
# step-6 harness hardcodes:
#   - 2-section runs (--seconds 2.0 -> 2 latent sections)
#   - full-to-completion runs (TeaCache full-run, structural timing)
#   - different latent-window sizes
#
# Usage:
#   EXTRA_ENV="K=V ..." PRESERVATION=20 STOP_AT="Sampling 6/25" \
#     ARGS="--seconds 2.0" bash logs/perf/longtier_run.sh <label>
#   STOP_AT=complete  -> run until the process exits (produce the mp4)
#   STOP_AT (default) -> "Sampling 6/25" like the era step-6 methodology
#
# Into logs/perf/trials/longtier-<label>/: wedge-test.log, amd-perf.csv,
# journal/dmesg tails, watcher.log (devcoredump poll).
set -u
LABEL="${1:?usage: longtier_run.sh <label>}"
PRESERVATION="${PRESERVATION:-20}"
STOP_AT="${STOP_AT:-Sampling 6/25}"
ARGS="${ARGS:-}"
IMAGE="${IMAGE:-/work/beach.png}"
EXTRA_ENV="${EXTRA_ENV:-}"
REPO="$PWD"
OUT="$REPO/logs/perf/trials/longtier-$LABEL"
mkdir -p "$OUT"
LOG=$OUT/wedge-test.log

# GPU exclusivity pre-flight (see 2026-12-20 orphan lesson).
if podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py'" >/dev/null 2>&1; then
  echo "ABORT: another framepack-cli is already running - refusing to start"
  exit 1
fi

RESETS_BEFORE=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
GTT_BEFORE=$(cat /sys/class/drm/${GPU_CARD}/device/mem_info_gtt_used 2>/dev/null || echo 0)
echo "=== longtier $LABEL start $(date -Is) pres=$PRESERVATION stop=[$STOP_AT] args=[$ARGS] extra=[$EXTRA_ENV] resets_before=$RESETS_BEFORE gtt_before=$GTT_BEFORE out=$OUT"

# 1) devcoredump watcher.
(
  END=$(( $(date +%s) + 7200 ))
  while [ "$(date +%s)" -lt "$END" ]; do
    for d in /sys/class/drm/card*/device/devcoredump/data; do
      if [ -e "$d" ]; then
        sudo -n cat "$d" > "$OUT/devcd.bin" 2>/dev/null
        sz=$(stat -c%s "$OUT/devcd.bin" 2>/dev/null || echo 0)
        if [ "$sz" -gt 100000 ]; then echo "$(date -Is) captured size=$sz" > "$OUT/watcher.log"; exit 0; fi
        rm -f "$OUT/devcd.bin"
      fi
    done
    sleep 2
  done
  echo "watcher timeout no capture" > "$OUT/watcher.log"
) &
WPID=$!

# 2) the run, in-container (built stack lives in /work there)
COUT="/work/${OUT#"$REPO"/}"
# shellcheck disable=SC2086
setsid ./cli-ai-podman.sh env \
  FRAMEPACK_MEMSTATS_LOG=1 CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 \
  HSA_OVERRIDE_GFX_VERSION=11.0.3 \
  $EXTRA_ENV \
  ROCM_PATH=/opt/rocm \
  LD_LIBRARY_PATH=/work/build-gfx1103/install/lib:/work/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib \
  /work/build-gfx1103/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py \
  $IMAGE "big waves crashing before a storm" \
  --gpu-memory-preservation "$PRESERVATION" --quantization int4 --seed 31337 \
  $ARGS \
  --output "$COUT/wedge-test.mp4" > "$LOG" 2>&1 &
PID=$!

# 3) perf recorder sidecar.
bash platform/benchmark/record-amd-perf.sh 5 0 "$OUT/amd-perf.csv" $PID > "$OUT/recorder.out" 2>&1 &
RPID=$!

# 4) stop condition
if [ "$STOP_AT" = "complete" ]; then
  wait "$PID"
  RC=$?
  echo "=== process exited rc=$RC (complete mode)"
else
  for i in $(seq 1 2160); do   # up to 720 min for long runs
    grep -q "$STOP_AT" "$LOG" 2>/dev/null && { echo "=== reached [$STOP_AT]"; break; }
    grep -q "AcceleratorError" "$LOG" 2>/dev/null && { echo "=== wedge detected"; sleep 5; break; }
    kill -0 $PID 2>/dev/null || { echo "=== process died"; break; }
    sleep 2
  done
fi

# 5) kill the trial for real: process group + in-container, then wait.
kill -TERM -- "-$PID" 2>/dev/null || kill -TERM $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -TERM -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
sleep 5
kill -9 -- "-$PID" 2>/dev/null || kill -9 $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -9 -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
for i in $(seq 1 15); do
  podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py .*wedge-test.mp4'" >/dev/null 2>&1 && sleep 2 || break
done
sleep 10
kill $WPID $RPID 2>/dev/null || true

# 6) evidence
journalctl -b -k --no-pager 2>/dev/null | tail -n 80 > "$OUT/journal-tail80.log" || true
sudo -n dmesg > "$OUT/dmesg.log" 2>/dev/null || true
RESETS_AFTER=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
echo "resets_delta=$((RESETS_AFTER-RESETS_BEFORE)) (before=$RESETS_BEFORE after=$RESETS_AFTER)"
echo "last memstats:"; grep "\[memstats\]" "$LOG" | tail -n 3
if [ -f "$OUT/wedge-test.mp4" ]; then ls -lh "$OUT/wedge-test.mp4" | awk '{print "mp4:", $5}'; else echo "mp4: none"; fi
echo "done $(date -Is) -> $OUT"
