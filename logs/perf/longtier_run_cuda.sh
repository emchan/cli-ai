#!/usr/bin/env bash
# Generic long-tier runner for the RTX 3060 (CUDA) box, executed inside the
# cli-ai podman container. Mirrors logs/perf/longtier_run.sh (gfx1103/ROCm)
# but uses record-nvidia-perf.sh for CPU + GPU + power telemetry.
#
# Usage:
#   EXTRA_ENV="K=V ..." PRESERVATION=20 STOP_AT=complete \
#     ARGS="--seconds 5.0 --steps 25" \
#     bash logs/perf/longtier_run_cuda.sh <label>
#   STOP_AT=complete  -> run until the process exits (produce the mp4)
#   STOP_AT (default) -> "Sampling 6/25" early-stop methodology
#
# Into logs/perf/trials/longtier-<label>/: wedge-test.log, wedge-test.mp4,
# nvidia-perf.csv, recorder.out, journal-tail80.log, dmesg.log, nvidiasmi.log,
# step2-trace-secN.json, profile-meta.txt, profile-<HW>-summary.txt, ...
set -u
LABEL="${1:?usage: longtier_run_cuda.sh <label>}"
PRESERVATION="${PRESERVATION:-20}"
STOP_AT="${STOP_AT:-Sampling 6/25}"
ARGS="${ARGS:-}"
IMAGE="${IMAGE:-/work/beach.png}"
EXTRA_ENV="${EXTRA_ENV:-}"
REPO="$PWD"
OUT="$REPO/logs/perf/trials/longtier-$LABEL"
mkdir -p "$OUT"
LOG=$OUT/wedge-test.log

# GPU exclusivity pre-flight (see the 2026-12-20 orphan lesson in GFX1103.md).
if podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py'" >/dev/null 2>&1; then
  echo "ABORT: another framepack-cli is already running - refusing to start"
  exit 1
fi

NVSMI_BEFORE="$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true)"
echo "=== longtier-cuda $LABEL start $(date -Is) pres=$PRESERVATION stop=[$STOP_AT] args=[$ARGS] extra=[$EXTRA_ENV] nvidia-smi=[$NVSMI_BEFORE] out=$OUT"

# 1) the run, in-container. The podman container bind-mounts this repo at /work.
COUT="/work/${OUT#"$REPO"/}"
# shellcheck disable=SC2086
setsid ./cli-ai-podman.sh env \
  FRAMEPACK_MEMSTATS_LOG=1 CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 \
  $EXTRA_ENV \
  /work/build-cuda/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py \
  $IMAGE "big waves crashing before a storm" \
  --gpu-memory-preservation "$PRESERVATION" --quantization int4 --seed 31337 \
  $ARGS \
  --output "$COUT/wedge-test.mp4" > "$LOG" 2>&1 &
PID=$!

# 2) perf recorder sidecar: prefer the real in-container python PID (visible in
# the host PID namespace) for per-process CPU/IO; fall back to the podman
# wrapper PID if it cannot be resolved.
REC_PID=0
for _i in $(seq 1 10); do
  # Match the actual in-container python process, not the bash/podman wrapper
  # whose command line also contains the CLI args.
  _p="$(pgrep -f '^/work/build-cuda/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py ' | head -1 || true)"
  if [ -n "${_p:-}" ]; then REC_PID="$_p"; break; fi
  sleep 1
done
echo "=== recorder pid=$REC_PID (wrapper pid=$PID)"
bash platform/benchmark/record-nvidia-perf.sh 5 0 "$OUT/nvidia-perf.csv" "$REC_PID" > "$OUT/recorder.out" 2>&1 &
RPID=$!

# 3) stop condition
if [ "$STOP_AT" = "complete" ]; then
  wait "$PID"
  RC=$?
  echo "=== process exited rc=$RC (complete mode)"
else
  for i in $(seq 1 2160); do   # up to 720 min for long runs
    grep -q "$STOP_AT" "$LOG" 2>/dev/null && { echo "=== reached [$STOP_AT]"; break; }
    grep -q "AcceleratorError\|CUDA out of memory\|OutOfMemoryError" "$LOG" 2>/dev/null && { echo "=== error detected"; sleep 5; break; }
    kill -0 $PID 2>/dev/null || { echo "=== process died"; break; }
    sleep 2
  done
fi

# 4) kill the trial for real: process group + in-container, then wait.
kill -TERM -- "-$PID" 2>/dev/null || kill -TERM $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -TERM -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
sleep 5
kill -9 -- "-$PID" 2>/dev/null || kill -9 $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -9 -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
for i in $(seq 1 15); do
  podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py .*wedge-test.mp4'" >/dev/null 2>&1 && sleep 2 || break
done
sleep 5
kill $RPID 2>/dev/null || true

# 5) evidence
journalctl -b -k --no-pager 2>/dev/null | tail -n 80 > "$OUT/journal-tail80.log" || true
dmesg 2>/dev/null | tail -n 80 > "$OUT/dmesg.log" || true
nvidia-smi --query-gpu=name,driver_version,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks.current.sm,clocks.current.memory,pstate --format=csv > "$OUT/nvidiasmi.log" 2>&1 || true
NVSMI_AFTER="$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true)"
echo "nvidia-smi before=[$NVSMI_BEFORE] after=[$NVSMI_AFTER]"
echo "last memstats:"; grep "\[memstats\]" "$LOG" | tail -n 3
if [ -f "$OUT/wedge-test.mp4" ]; then ls -lh "$OUT/wedge-test.mp4" | awk '{print "mp4:", $5}'; else echo "mp4: none"; fi
echo "done $(date -Is) -> $OUT"
