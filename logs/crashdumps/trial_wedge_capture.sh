#!/usr/bin/env bash
# Combined wedge trial + crash capture (2026-12-15).
#
# Usage: EXTRA_ENV="K=V ..." bash logs/crashdumps/trial_wedge_capture.sh <label>
#
# Per trial, into /tmp/opencode/gtt/wedge-trial-<label>/:
#   - devcd.bin            tight-poll devcoredump capture (sudo cat)
#   - amd-perf.csv         record-amd-perf.sh sidecar (GTT/VRAM/util/Churn)
#   - wedge-test.log       attempt log incl. [memstats] snapshots
#                          (cumulative alloc/free bytes, current/peak,
#                          reserved, segments, blocks - last snapshot
#                          before a wedge is the failure-time state)
#   - journal-tail80.log, dmesg.log, wedge-context.txt
# Stops the attempt at Sampling 6/25, on AcceleratorError, or process exit.
set -u
LABEL="${1:-trial}"
PRESERVATION="${PRESERVATION:-20}"
# Repo-relative (bind-mounted at /work in-container): post-reinstall the
# torch-venv interpreter is in-container-only (home=/opt/miniforge3), so
# the CLI must launch via cli-ai-podman.sh; host tools (journal/sudo/
# recorder) and the container share this path.
OUT="$PWD/logs/perf/trials/wedge-trial-$LABEL"
mkdir -p "$OUT"
LOG=$OUT/wedge-test.log
RESETS_BEFORE=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
echo "=== wedge trial $LABEL preservation=$PRESERVATION extra_env=[$EXTRA_ENV] resets_before=$RESETS_BEFORE start $(date -Is) out=$OUT"

# 0) GPU exclusivity pre-flight: an orphaned framepack-cli from a previous
# trial would silently contend with this one (seen 2026-12-20).
if podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py'" >/dev/null 2>&1; then
  echo "ABORT: another framepack-cli is already running - refusing to start"
  exit 1
fi

# 1) Tight devcoredump watcher.
(
  END=$(( $(date +%s) + 1800 ))
  while [ "$(date +%s)" -lt "$END" ]; do
    for d in /sys/class/drm/card*/device/devcoredump/data; do
      if [ -e "$d" ]; then
        sudo -n cat "$d" > "$OUT/devcd.bin" 2>/dev/null
        sz=$(stat -c%s "$OUT/devcd.bin" 2>/dev/null || echo 0)
        if [ "$sz" -gt 100000 ]; then
          echo "$(date -Is) captured size=$sz" > "$OUT/watcher.log"
          exit 0
        fi
        rm -f "$OUT/devcd.bin"
      fi
    done
  done
  echo "watcher timeout no capture" > "$OUT/watcher.log"
) &
WPID=$!

# 2) Demo attempt with allocator memstats sampling enabled.
# Launch via the container: the venv interpreter only resolves in-container
# (post-reinstall home=/opt/miniforge3); repo is mounted at /work.
COUT="/work/${OUT#"$PWD"/}"
setsid ./cli-ai-podman.sh env \
  FRAMEPACK_MEMSTATS_LOG=1 CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 \
  HSA_OVERRIDE_GFX_VERSION=11.0.3 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0 \
  $EXTRA_ENV \
  ROCM_PATH=/opt/rocm LD_LIBRARY_PATH=/work/build-gfx1103/install/lib:/work/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib \
  /work/build-gfx1103/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py \
  /work/beach.png "big waves crashing before a storm" --gpu-memory-preservation $PRESERVATION --quantization int4 --seed 31337 \
  --output "$COUT/wedge-test.mp4" > "$LOG" 2>&1 &
PID=$!

# 3) Recorder sidecar (GTT churn / MemAvailable at 5s cadence).
bash platform/benchmark/record-amd-perf.sh 5 0 "$OUT/amd-perf.csv" $PID > "$OUT/recorder.out" 2>&1 &
RPID=$!

for i in $(seq 1 700); do
  if grep -q "Sampling 6/25" "$LOG" 2>/dev/null; then break; fi
  if grep -q "AcceleratorError" "$LOG" 2>/dev/null; then echo "wedge detected"; sleep 5; break; fi
  if ! kill -0 $PID 2>/dev/null; then break; fi
  sleep 2
done
# Kill the trial for real: process GROUP (setsid makes pgid == $PID, so the
# wrapper + podman exec die together) and the in-container python itself, then
# WAIT until it is gone. Killing only the wrapper orphans `podman exec`, whose
# python keeps the GPU busy and contaminates the next trial (both seen
# 2026-12-20: orphan ran to 25/25 and OOM-killed the host).
kill -TERM -- "-$PID" 2>/dev/null || kill -TERM $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -TERM -f 'framepack-cli[.]py .*wedge-trial-$LABEL'" 2>/dev/null || true
sleep 5
kill -9 -- "-$PID" 2>/dev/null || kill -9 $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -9 -f 'framepack-cli[.]py .*wedge-trial-$LABEL'" 2>/dev/null || true
for i in $(seq 1 15); do
  podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py .*wedge-trial-$LABEL'" >/dev/null 2>&1 && sleep 2 || break
done
if podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py .*wedge-trial-$LABEL'" >/dev/null 2>&1; then
  echo "WARNING: trial process would not die - aborting before next trial"
fi
sleep 10
kill $WPID $RPID 2>/dev/null || true

# 4) Collect kernel-side evidence.
journalctl -b -k --no-pager 2>/dev/null | tail -n 80 > "$OUT/journal-tail80.log" || true
sudo -n dmesg > "$OUT/dmesg.log" 2>/dev/null || true
grep -E "MES failed|REMOVE_QUEUE|doorbell|GPU reset|device wedged|coredump" "$OUT/journal-tail80.log" > "$OUT/wedge-context.txt" 2>/dev/null || true
RESETS_AFTER=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
echo "resets_delta=$((RESETS_AFTER-RESETS_BEFORE)) (before=$RESETS_BEFORE after=$RESETS_AFTER)"
echo "last memstats before stop/end:"
grep "\[memstats\]" "$LOG" | tail -n 3
echo "done $(date -Is) -> $OUT"
ls -lh "$OUT"
