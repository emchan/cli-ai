#!/usr/bin/env bash
set -euo pipefail

# Default to Intel XPU on this branch (override with CLI_AI_BACKEND=cpu/cuda/rocm).
CLI_AI_BACKEND="${CLI_AI_BACKEND:-xpu}"
export CLI_AI_BACKEND

# Run inside the Podman container by default (opt out with CLI_AI_NO_CONTAINER=1).
if [[ "${CLI_AI_NO_CONTAINER:-}" != "1" && "${CLI_AI_IN_CONTAINER:-}" != "1" && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  container_env=(env CLI_AI_IN_CONTAINER=1 "CLI_AI_BACKEND=$CLI_AI_BACKEND")
  exec ./cli-ai-podman.sh "${container_env[@]}" bash ./demo.sh "$@"
fi

# Default: Intel XPU GPU. CPU is only when explicitly requested (CLI_AI_BACKEND=cpu ./demo.sh).
#
# The video output name includes a short GPU tag (e.g. ...-31337-RTX3060.mp4),
# matching the naming style used by test.sh trace dirs and runtime logs.
detect_gpu_tag() {
  case "${CLI_AI_BACKEND:-}" in
    cpu) echo "CPU"; return ;;
    xpu|intel) echo "INTELUHD630"; return ;;
  esac

  local name=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | tr -d '\r' || true)"
  fi
  case "$name" in
    *"RTX 3060"*) echo "RTX3060"; return ;;
    *RTX\ *[0-9]*)
      printf '%s' "$name" | grep -oE 'RTX [0-9]+' | tr -d ' ' | head -n1
      return
      ;;
  esac

  if [[ -z "$name" ]] && command -v rocminfo >/dev/null 2>&1; then
    name="$(rocminfo 2>/dev/null | awk -F: '/Marketing Name/{gsub(/^[ \t]+|[ \t]+$/, "", $2); if ($2 != "" && $2 !~ /CPU|RyzenAI|NPU/i) {print $2; exit}}' | tr -d '\r' || true)"
  fi
  case "$name" in
    *"780M"*) echo "AMD780M"; return ;;
  esac

  if [[ -z "$name" && -r /sys/class/drm/card1/device/product_name ]]; then
    name="$(tr -d '\r\n' < /sys/class/drm/card1/device/product_name || true)"
  fi
  case "$name" in
    *UHD*) echo "INTELUHD630"; return ;;
  esac

  if [[ -z "$name" ]]; then
    echo "CPU"
  else
    printf '%s' "$name" | sed -E 's/[^A-Za-z0-9]+//g' | cut -c1-16
  fi
}

GPU_TAG="$(detect_gpu_tag)"

# On Intel XPU, watch for GPU-idle hangs (common on Gen9). Warn after 10 min idle.
INTEL_GPU_WATCH_PID=""
if [[ "${CLI_AI_BACKEND:-}" == "xpu" || "${CLI_AI_BACKEND:-}" == "intel" ]]; then
  _watch_script="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/platform/watch_intel_gpu.sh"
  if command -v intel_gpu_top >/dev/null 2>&1 && [[ -x "$_watch_script" ]]; then
    echo "[demo] starting Intel GPU monitor (warn after 600s idle)..."
    "$_watch_script" --interval 2000 --warn-seconds 600 &
    INTEL_GPU_WATCH_PID=$!
    cleanup_intel_watch() { [[ -n "${INTEL_GPU_WATCH_PID}" ]] && kill "${INTEL_GPU_WATCH_PID}" 2>/dev/null || true; }
    trap cleanup_intel_watch EXIT
  else
    echo "[demo] Intel GPU monitor skipped (intel_gpu_top or platform/watch_intel_gpu.sh not available)"
  fi
fi

[ -f beach.png ] || python packages/fooocus/fooocus-cli.py "idyllic beach scape with roaring waves and a lighthouse" --output beach.png
python packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm" \
  --seed 31337 --output "big_waves_crashing_before_a_storm-31337-${GPU_TAG}.mp4"
