#!/usr/bin/env bash
set -euo pipefail

# Default: run tests on GPU.
# CPU is only used when explicitly requested by the user via CLI_AI_BACKEND=cpu.
#
# Tracing (for diffing CUDA vs ROCm runs):
#   TRACE=1 ./test.sh
# Optional:
#   TRACE_DIR=./trace-runs TRACE_INTERVAL=1 TRACE=1 ./test.sh
# Outputs JSONL logs (one record per line) with env/torch info, periodic CPU/RAM/
# swap/GPU samples, and tensor allocation/op events.

TRACE="${TRACE:-1}"
TRACE_DIR="${TRACE_DIR:-$PWD/trace-runs}"
TRACE_INTERVAL="${TRACE_INTERVAL:-2}"
TS="$(date +%Y%m%d-%H%M%S)"

detect_gpu_name() {
  if [[ "${CLI_AI_BACKEND:-}" == "cpu" ]]; then
    echo "cpu"
    return
  fi

  local name=""

  if command -v nvidia-smi >/dev/null 2>&1; then
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | tr -d '\r' || true)"
  fi

  case "$name" in
    *"RTX 3060"*) name="NVRTX3060" ;;
  esac

  if [[ -z "$name" ]] && command -v rocm-smi >/dev/null 2>&1; then
    # rocm-smi output varies by version; try to extract a readable product name.
    name="$(rocm-smi --showproductname 2>/dev/null | awk -F: 'tolower($0) ~ /card series|marketing name|product name|card model/ {val=$NF; gsub(/^[ \t]+|[ \t]+$/, "", val); if (val != "" && val !~ /^0x/) {print val; exit}}' | tr -d '\r' || true)"
  fi

  if [[ -z "$name" ]] && command -v rocminfo >/dev/null 2>&1; then
    name="$(rocminfo 2>/dev/null | awk -F: '/Marketing Name/{gsub(/^[ \t]+|[ \t]+$/, "", $2); if ($2 != "" && $2 !~ /CPU|RyzenAI|NPU/i) {print $2; exit}}' | tr -d '\r' || true)"
  fi

  if [[ -z "$name" ]] && [[ -r /sys/class/drm/card1/device/product_name ]]; then
    name="$(tr -d '\r\n' < /sys/class/drm/card1/device/product_name || true)"
  fi

  if [[ -z "$name" ]] && command -v lspci >/dev/null 2>&1; then
    name="$(lspci 2>/dev/null | grep -Ei 'vga|3d|display' | head -n1 | sed -E 's/^[^:]+: //; s/ \(rev.*\)//' | tr -d '\r' || true)"
  fi

  if [[ -z "$name" ]]; then
    name="unknown-gpu"
  fi

  case "$name" in
    *"Radeon 780M"*|*"780M"*) name="AMD780M" ;;
    *"RTX 3060"*) name="NVRTX3060" ;;
  esac

  # Sanitize for directory name.
  name="$(printf '%s' "$name" | sed -E 's/[^A-Za-z0-9._-]+/_/g; s/^_+|_+$//g; s/_+/_/g')"
  printf '%s' "${name:-unknown-gpu}"
}

GPU_TAG="$(detect_gpu_name)"
RUN_DIR="${TRACE_DIR}/${TS}-${GPU_TAG}"

trace_env() {
  local name="$1"
  if [[ "$TRACE" == "1" ]]; then
    mkdir -p "$RUN_DIR"
    export CLI_AI_TRACE=1
    export CLI_AI_TRACE_INTERVAL="$TRACE_INTERVAL"
    export CLI_AI_TRACE_LOG="$RUN_DIR/${name}.jsonl"
    echo "[trace] ${name} -> ${CLI_AI_TRACE_LOG}"
  else
    unset CLI_AI_TRACE CLI_AI_TRACE_LOG CLI_AI_TRACE_INTERVAL || true
  fi
}

echo "[test] backend=${CLI_AI_BACKEND:-auto} gpu=${GPU_TAG} trace=${TRACE} ts=${TS}"

trace_env "fooocus"
python packages/fooocus/fooocus-cli.py "test image" --test --output test.png

trace_env "framepack"
# Prefer the locally built gfx1103 stack for FramePack when present
# (see platform/GFX1103.md); fall back to the bootstrap venv otherwise.
if [[ -x "$PWD/build-gfx1103/torch-venv/bin/python" && "${CLI_AI_BACKEND:-}" != "cpu" ]]; then
  env FRAMEPACK_CLI_SKIP_VENV=1 \
      HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.3}" \
      TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}" \
      ROCM_PATH="${ROCM_PATH:-/opt/rocm}" \
      LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:${LD_LIBRARY_PATH:-/opt/rocm/lib}" \
      "$PWD/build-gfx1103/torch-venv/bin/python" \
      packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4 --gpu-memory-preservation 20
else
  python packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4
fi

if [[ "$TRACE" == "1" ]]; then
  echo "[trace] logs in: $RUN_DIR"
fi
