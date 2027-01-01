#!/usr/bin/env bash
# Full actual-weights FramePack profile run (5 s demo, 4 sections, 25 steps)
# on the gfx1103 (780M) or RTX 3060 box, saving PyTorch-profiler per-section
# traces, stdout profile tables, runtime-log telemetry and the 5 s GPU perf CSV
# (AMD: amd-perf.csv via record-amd-perf.sh; NVIDIA: nvidia-perf.csv via
# record-nvidia-perf.sh, inside the cli-ai podman container).
#
# Usage: bash platform/profile_demo.sh [label]
#   FRAMEPACK_PROFILE_OPTIMIZED=0  disables compile-hot + host weight cache
#   PROFILE_EXTRA_ENV="K=V ..."    appends extra env vars
#
# Artifacts: logs/perf/trials/longtier-<label>/
#   wedge-test.log, wedge-test.mp4, amd-perf.csv (AMD) or nvidia-perf.csv
#   (NVIDIA), dmesg.log, journal-tail80.log, step2-trace-sec1..4.json,
#   profile-meta.txt, profile-<HW>-summary.txt, profile-kernels-sec*.csv,
#   runtime-log.log.gz (<HW> = e.g. AMD780M / RTX3060; override with HW_TAG=...)
# Driver log: logs/perf/<label>-run.log
set -u
cd "$(dirname "$0")/.."
LABEL="${1:-fullprof-amd}"
OPT="${FRAMEPACK_PROFILE_OPTIMIZED:-1}"
OUT="logs/perf/trials/longtier-$LABEL"
# Hardware tag for the summary filename (profile-<HW>-summary.txt).
# Override with HW_TAG=... if detection is ambiguous.
if [ -z "${HW_TAG:-}" ]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -q "RTX 3060"; then
    HW_TAG=RTX3060
  elif lspci 2>/dev/null | grep -qiE "Phoenix3|Radeon 780M"; then
    HW_TAG=AMD780M
  elif lspci 2>/dev/null | grep -qi "RTX 3060"; then
    HW_TAG=RTX3060
  elif lspci 2>/dev/null | grep -qiE "VGA.*AMD|Display.*AMD"; then
    HW_TAG=AMDGPU
  else
    HW_TAG=GPU
  fi
fi
EXTRA="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 FRAMEPACK_LOAD_ORDER=transformer_first FRAMEPACK_PROFILE=1"
if [ "$OPT" = "1" ]; then
  EXTRA="$EXTRA FRAMEPACK_COMPILE_HOT=1 FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB=8192"
fi
if [ -n "${PROFILE_EXTRA_ENV:-}" ]; then
  EXTRA="$EXTRA $PROFILE_EXTRA_ENV"
fi

USE_CUDA=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L 2>/dev/null | grep -qi "NVIDIA"; then
  USE_CUDA=1
  # Low-RAM CUDA host (31 GiB RTX 3060 box): load the int4 cache via a
  # meta-device skeleton instead of materializing the full bf16 transformer.
  EXTRA="$EXTRA FRAMEPACK_QUANT_CACHE_ONLY=1"
fi

START=$(date -Is)
if [ "$USE_CUDA" = "1" ]; then
  EXTRA_ENV="$EXTRA" PRESERVATION="${PRESERVATION:-20}" STOP_AT=complete \
    ARGS="--seconds 5.0 --steps 25" \
    bash logs/perf/longtier_run_cuda.sh "$LABEL" \
    > "logs/perf/$LABEL-run.log" 2>&1 < /dev/null
else
  EXTRA_ENV="$EXTRA" PRESERVATION="${PRESERVATION:-20}" STOP_AT=complete \
    ARGS="--seconds 5.0 --steps 25" \
    bash logs/perf/longtier_run.sh "$LABEL" \
    > "logs/perf/$LABEL-run.log" 2>&1 < /dev/null
fi
RC=$?
END=$(date -Is)

RUNTIME=$(ls -t logs/framepack-*.log.gz 2>/dev/null | head -1 || true)
{
  echo "label=$LABEL start=$START end=$END rc=$RC"
  echo "hw=$HW_TAG"
  echo "git=$(git rev-parse HEAD 2>/dev/null || true)"
  echo "kernel=$(uname -r)"
  if [ "$USE_CUDA" = "1" ]; then
    echo "gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1)"
    echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1)"
    echo "nvidia_smi_version=$(nvidia-smi --version 2>/dev/null | tr '\n' '; ' || true)"
    echo "podman_container=cli-ai (image $(podman inspect cli-ai --format '{{.ImageName}}' 2>/dev/null || echo unknown))"
    echo "torch=$(podman exec cli-ai /work/build-cuda/torch-venv/bin/python -c 'import torch; print(torch.__version__ + " cuda=" + str(torch.version.cuda))' 2>/dev/null | tail -1 || true)"
    echo "python=$(podman exec cli-ai /work/build-cuda/torch-venv/bin/python --version 2>&1 | tail -1 || true)"
  else
    echo "amdgpu_srcversion=$(cat /sys/module/amdgpu/srcversion 2>/dev/null || true)"
    echo "firmware:"
    for f in me mec mes_2 pfp; do
      echo "  gc_11_0_1_$f=$(zstd -dc /lib/firmware/amdgpu/gc_11_0_1_$f.bin.zst 2>/dev/null | sha256sum | cut -c1-8)"
    done
  fi
  echo "extra_env=$EXTRA"
  if [ "$USE_CUDA" = "1" ]; then
    echo "note=ROCm-only env vars in extra_env are no-ops on CUDA; attention uses upstream CUDA SDPA path"
  fi
  echo "preservation=20 args=--seconds 5.0 --steps 25 quantization=int4 seed=31337 teacache=default(0.15)"
  if [ -f "$OUT/wedge-test.mp4" ]; then
    echo "mp4_saved=$(date -Iseconds -d @"$(stat -c %Y "$OUT/wedge-test.mp4")") ($(stat -c %s "$OUT/wedge-test.mp4") B)"
  fi
  echo "runtime_log=$RUNTIME"
  echo "output=$OUT"
} > "$OUT/profile-meta.txt"

if [ -n "$RUNTIME" ] && [ -f "$RUNTIME" ]; then
  cp -f "$RUNTIME" "$OUT/runtime-log.log.gz"
fi
python3 platform/analyze_profile_run.py "$OUT" --runtime "$RUNTIME" > "$OUT/profile-${HW_TAG}-summary.txt" 2>&1 || true
echo "PROFILE_DONE rc=$RC out=$OUT summary=$OUT/profile-${HW_TAG}-summary.txt $(date -Is)"
