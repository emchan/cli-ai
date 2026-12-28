#!/usr/bin/env bash
set -euo pipefail

# Run inside the Podman container by default (opt out with CLI_AI_NO_CONTAINER=1).
if [[ "${CLI_AI_NO_CONTAINER:-}" != "1" && "${CLI_AI_IN_CONTAINER:-}" != "1" && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  container_env=(env CLI_AI_IN_CONTAINER=1)
  [[ -n "${CLI_AI_BACKEND:-}" ]] && container_env+=("CLI_AI_BACKEND=$CLI_AI_BACKEND")
  [[ -n "${CLI_AI_ATTENTION:-}" ]] && container_env+=("CLI_AI_ATTENTION=$CLI_AI_ATTENTION")
  [[ -n "${FRAMEPACK_PRESERVATION:-}" ]] && container_env+=("FRAMEPACK_PRESERVATION=$FRAMEPACK_PRESERVATION")
  [[ -n "${FRAMEPACK_FLASH_LONGSEQ:-}" ]] && container_env+=("FRAMEPACK_FLASH_LONGSEQ=$FRAMEPACK_FLASH_LONGSEQ")
  [[ -n "${FRAMEPACK_ATTENTION_CHUNKED:-}" ]] && container_env+=("FRAMEPACK_ATTENTION_CHUNKED=$FRAMEPACK_ATTENTION_CHUNKED")
  [[ -n "${FRAMEPACK_DYNAMIC_SWAP_CACHE:-}" ]] && container_env+=("FRAMEPACK_DYNAMIC_SWAP_CACHE=$FRAMEPACK_DYNAMIC_SWAP_CACHE")
  [[ -n "${FRAMEPACK_TUNABLEOP:-}" ]] && container_env+=("FRAMEPACK_TUNABLEOP=$FRAMEPACK_TUNABLEOP")
  [[ -n "${HIP_LAUNCH_BLOCKING:-}" ]] && container_env+=("HIP_LAUNCH_BLOCKING=$HIP_LAUNCH_BLOCKING")
  [[ -n "${HSA_USERPTR_FOR_PAGED_MEM:-}" ]] && container_env+=("HSA_USERPTR_FOR_PAGED_MEM=$HSA_USERPTR_FOR_PAGED_MEM")
  [[ -n "${AMD_SERIALIZE_KERNEL:-}" ]] && container_env+=("AMD_SERIALIZE_KERNEL=$AMD_SERIALIZE_KERNEL")
  exec ./cli-ai-podman.sh "${container_env[@]}" bash ./demo.sh "$@"
fi

# Default: GPU. CPU is only when explicitly requested (CLI_AI_BACKEND=cpu ./demo.sh).
# Prefer the locally built gfx1103 stack (platform/build_gfx1103_stack.sh)
# when present; fall back to the CLIs' self-bootstrapped venvs otherwise.
PY=python
EXTRA_ARGS=()
if [[ -x "$PWD/build-gfx1103/torch-venv/bin/python" && "${CLI_AI_BACKEND:-}" != "cpu" ]]; then
  PY="$PWD/build-gfx1103/torch-venv/bin/python"
  # Container runs flip the venv editable finders to /work; restore host paths.
  sed -i "s|/work/build-gfx1103|$PWD/build-gfx1103|g" \
    "$PWD/build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.py" \
    "$PWD/build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.pth" \
    "$PWD"/build-gfx1103/torch-venv/lib/python3.12/site-packages/__editable__*torchvision*.py \
    2>/dev/null || true
  export FRAMEPACK_CLI_SKIP_VENV=1 FOOOCUS_NO_VENV=1
  export HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.3}"
  export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
  # Long unmasked attention via fused flash kernels (~6-8x vs manual
  # chunked at production shapes; masked/D>256 routes unchanged).
  export FRAMEPACK_FLASH_LONGSEQ="${FRAMEPACK_FLASH_LONGSEQ:-1}"
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
  export LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:${LD_LIBRARY_PATH:-/opt/rocm/lib}"
  # Load transformer (largest) before cond tensors: A/B resume trials
  # 3/3 step-1 passes vs 1/4 conds-first (see learnings/GFX1103.md).
  export FRAMEPACK_LOAD_ORDER="${FRAMEPACK_LOAD_ORDER:-transformer_first}"
  # Triton JIT-builds hip_utils.c at runtime and needs Python.h; hosts
  # without python3-dev use the vendored headers extracted from the
  # distro debs under build-gfx1103/host-python-dev.
  if [[ ! -f /usr/include/python3.12/Python.h && -d "$PWD/build-gfx1103/host-python-dev/usr/include/python3.12" ]]; then
    export C_INCLUDE_PATH="$PWD/build-gfx1103/host-python-dev/usr/include/python3.12:$PWD/build-gfx1103/host-python-dev/usr/include${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
  fi
  # Higher preservation keeps fewer DynamicSwap weights resident, avoiding
  # allocator/VA exhaustion failures during sampling on this APU.
  # FRAMEPACK_PRESERVATION overrides for A/B (0 = weights resident, far
  # less SVM/GTT churn; 20 = original wedge-era baseline).
  EXTRA_ARGS+=(--gpu-memory-preservation "${FRAMEPACK_PRESERVATION:-20}")
  # torchao 0.14.1 is the newest version compatible with diffusers 0.33.1
  # (0.15+ lacks prototype._nf4tensor_api, 0.17+ breaks diffusers imports),
  # and it has no NF4 config; int4 weight-only is the available 4-bit mode.
  # Without quantization the bf16 transformer (~26GB) makes sampling
  # step-0 allocation failures nearly certain on this APU.
  EXTRA_ARGS+=(--quantization int4)
fi

# The video output name includes a short GPU tag (e.g. ...-31337-AMD780M-int4bf16.mp4
# or ...-31337-RTX3060.mp4), matching the naming style used by test.sh trace
# dirs and runtime logs.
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
    # APU marketing names combine CPU+GPU ("AMD Ryzen 7 ... w/ Radeon
    # 780M Graphics") - the Ryzen filter below would discard them and
    # mislabel GPU runs as CPU. Check for the iGPU first.
    # Capture rocminfo once: `rocminfo | grep -q` under `set -o pipefail`
    # always fell through (grep -q's early exit SIGPIPEs rocminfo -> rc=141),
    # and the awk fallback matched the CPU line (also contains "780M"),
    # producing bogus "CPU" output tags during the2026-12-19 verification runs.
    local out
    out="$(rocminfo 2>/dev/null || true)"
    if grep -q "gfx1103" <<<"$out"; then
      echo "AMD780M"; return
    fi
    name="$(printf '%s\n' "$out" | awk -F: '/Marketing Name/{gsub(/^[ \t]+|[ \t]+$/, "", $2); if ($2 != "" && $2 !~ /CPU|Ryzen|NPU/i) {print $2; exit}}' | tr -d '\r' || true)"
  fi
  case "$name" in
    *"780M"*) echo "AMD780M"; return ;;
  esac

  if [[ -z "$name" ]]; then
    local _prod=""
    for _prod in /sys/class/drm/card*/device/product_name; do
      [[ -r "$_prod" ]] || continue
      name="$(tr -d '\r\n' < "$_prod" || true)"
      case "$name" in
        *"780M"*) echo "AMD780M"; return ;;
        *UHD*) echo "INTELUHD630"; return ;;
      esac
    done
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

# Precision tag: transformer is int4-quantized (bf16 compute) when the
# built-stack path added --quantization int4 to EXTRA_ARGS; encoders/VAE
# run fp16 either way.
PRECISION_TAG="bf16"
for _arg in "${EXTRA_ARGS[@]:-}"; do
  case "$_arg" in
    int4) PRECISION_TAG="int4bf16" ;;
  esac
done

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

ATTENTION_ARG=()
if [[ -n "${CLI_AI_ATTENTION:-}" ]]; then ATTENTION_ARG=(--attention "$CLI_AI_ATTENTION"); echo "[demo] attention=${CLI_AI_ATTENTION}"; fi
[ -f beach.png ] || "$PY" packages/fooocus/fooocus-cli.py "idyllic beach scape with roaring waves and a lighthouse" --output beach.png "${ATTENTION_ARG[@]}"
mkdir -p artifacts
"$PY" packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm" "${ATTENTION_ARG[@]}" "${EXTRA_ARGS[@]}" \
  --seed 31337 --output "artifacts/big_waves_crashing_before_a_storm-31337-${GPU_TAG}-${PRECISION_TAG}.mp4"
