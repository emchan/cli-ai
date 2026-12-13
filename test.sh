#!/usr/bin/env bash
set -euo pipefail

# Run inside the Podman container by default (opt out with CLI_AI_NO_CONTAINER=1).
if [[ "${CLI_AI_NO_CONTAINER:-}" != "1" && "${CLI_AI_IN_CONTAINER:-}" != "1" && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  container_env=(env CLI_AI_IN_CONTAINER=1)
  [[ -n "${CLI_AI_BACKEND:-}" ]] && container_env+=("CLI_AI_BACKEND=$CLI_AI_BACKEND")
  [[ -n "${TRACE:-}" ]] && container_env+=("TRACE=$TRACE")
  [[ -n "${TRACE_INTERVAL:-}" ]] && container_env+=("TRACE_INTERVAL=$TRACE_INTERVAL")
  [[ -n "${TRACE_DIR:-}" ]] && container_env+=("TRACE_DIR=$TRACE_DIR")
  exec ./cli-ai-podman.sh "${container_env[@]}" bash ./test.sh "$@"
fi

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
  if [[ "${CLI_AI_BACKEND:-}" == "xpu" || "${CLI_AI_BACKEND:-}" == "intel" ]]; then
    echo "INTELUHD630"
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

# On Intel XPU, watch for GPU-idle hangs (common on Gen9). Warn after 10 min idle.
INTEL_GPU_WATCH_PID=""
if [[ "${CLI_AI_BACKEND:-}" == "xpu" || "${CLI_AI_BACKEND:-}" == "intel" ]]; then
  _watch_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/platform/watch_intel_gpu.sh"
  if command -v intel_gpu_top >/dev/null 2>&1 && [[ -x "$_watch_script" ]]; then
    echo "[test] starting Intel GPU monitor (warn after 600s idle)..."
    "$_watch_script" --interval 2000 --warn-seconds 600 &
    INTEL_GPU_WATCH_PID=$!
    cleanup_intel_watch() { [[ -n "${INTEL_GPU_WATCH_PID}" ]] && kill "${INTEL_GPU_WATCH_PID}" 2>/dev/null || true; }
    trap cleanup_intel_watch EXIT
  else
    echo "[test] Intel GPU monitor skipped (intel_gpu_top or platform/watch_intel_gpu.sh not available)"
  fi
fi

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

# XPU: use the prebuilt envs in the cli-ai-intel container when present
# (Fooocus py3.10 / FramePack py3.11, both torch 2.9.1+xpu). Override with
# PYTHON_FOOOCUS / PYTHON_FRAMEPACK. Without them, the CLIs bootstrap their
# own envs as usual.
FOOOCUS_PY="${PYTHON_FOOOCUS:-python}"
FRAMEPACK_PY="${PYTHON_FRAMEPACK:-python}"
if [[ "${CLI_AI_BACKEND:-}" == "xpu" || "${CLI_AI_BACKEND:-}" == "intel" ]]; then
  if [[ -x /root/xpu310/bin/python ]]; then
    FOOOCUS_PY=/root/xpu310/bin/python
    export FOOOCUS_NO_VENV=1 FOOOCUS_SKIP_PIP_INSTALL=1
  fi
  if [[ -x /root/xpu311/bin/python ]]; then
    FRAMEPACK_PY=/root/xpu311/bin/python
    export FRAMEPACK_CLI_SKIP_VENV=1
  fi
fi

trace_env "fooocus"
"$FOOOCUS_PY" packages/fooocus/fooocus-cli.py "test image" --test --output test.png

trace_env "framepack"
"$FRAMEPACK_PY" packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4

if [[ "$TRACE" == "1" ]]; then
  echo "[trace] logs in: $RUN_DIR"
fi
