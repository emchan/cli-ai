#!/usr/bin/env bash
# Full actual-weights FramePack profile run (5 s demo, 4 sections, 25 steps)
# on the gfx1103 (780M) box, saving PyTorch-profiler per-section traces,
# stdout profile tables, runtime-log telemetry and the 5 s AMD perf CSV.
#
# Usage: bash platform/profile_demo.sh [label]
#   FRAMEPACK_PROFILE_OPTIMIZED=0  disables compile-hot + host weight cache
#   PROFILE_EXTRA_ENV="K=V ..."    appends extra env vars
#
# Artifacts: logs/perf/trials/longtier-<label>/
#   wedge-test.log, wedge-test.mp4, amd-perf.csv, dmesg.log,
#   journal-tail80.log, step2-trace-sec1..4.json, profile-meta.txt,
#   profile-summary.txt, profile-kernels-sec*.csv, runtime-log.log.gz
# Driver log: logs/perf/<label>-run.log
set -u
cd "$(dirname "$0")/.."
LABEL="${1:-fullprof-amd}"
OPT="${FRAMEPACK_PROFILE_OPTIMIZED:-1}"
OUT="logs/perf/trials/longtier-$LABEL"
EXTRA="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 FRAMEPACK_LOAD_ORDER=transformer_first FRAMEPACK_PROFILE=1"
if [ "$OPT" = "1" ]; then
  EXTRA="$EXTRA FRAMEPACK_COMPILE_HOT=1 FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB=8192"
fi
if [ -n "${PROFILE_EXTRA_ENV:-}" ]; then
  EXTRA="$EXTRA $PROFILE_EXTRA_ENV"
fi

START=$(date -Is)
EXTRA_ENV="$EXTRA" PRESERVATION=20 STOP_AT=complete \
  ARGS="--seconds 5.0 --steps 25" \
  bash logs/perf/longtier_run.sh "$LABEL" \
  > "logs/perf/$LABEL-run.log" 2>&1 < /dev/null
RC=$?
END=$(date -Is)

RUNTIME=$(ls -t logs/framepack-*.log.gz 2>/dev/null | head -1 || true)
{
  echo "label=$LABEL start=$START end=$END rc=$RC"
  echo "git=$(git rev-parse HEAD 2>/dev/null || true)"
  echo "kernel=$(uname -r)"
  echo "amdgpu_srcversion=$(cat /sys/module/amdgpu/srcversion 2>/dev/null || true)"
  echo "firmware:"
  for f in me mec mes_2 pfp; do
    echo "  gc_11_0_1_$f=$(zstd -dc /lib/firmware/amdgpu/gc_11_0_1_$f.bin.zst 2>/dev/null | sha256sum | cut -c1-8)"
  done
  echo "extra_env=$EXTRA"
  echo "preservation=20 args=--seconds 5.0 --steps 25 quantization=int4 seed=31337 teacache=default(0.15)"
  echo "runtime_log=$RUNTIME"
  echo "output=$OUT"
} > "$OUT/profile-meta.txt"

if [ -n "$RUNTIME" ] && [ -f "$RUNTIME" ]; then
  cp -f "$RUNTIME" "$OUT/runtime-log.log.gz"
fi
python3 platform/analyze_profile_run.py "$OUT" --runtime "$RUNTIME" > "$OUT/profile-summary.txt" 2>&1 || true
echo "PROFILE_DONE rc=$RC out=$OUT $(date -Is)"
