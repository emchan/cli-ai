#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
set -euo pipefail

# Run inside the Podman container by default (opt out with CLI_AI_NO_CONTAINER=1).
if [[ "${CLI_AI_NO_CONTAINER:-}" != "1" && "${CLI_AI_IN_CONTAINER:-}" != "1" && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  container_env=(env CLI_AI_IN_CONTAINER=1)
  [[ -n "${CLI_AI_BACKEND:-}" ]] && container_env+=("CLI_AI_BACKEND=$CLI_AI_BACKEND")
  [[ -n "${TRACE:-}" ]] && container_env+=("TRACE=$TRACE")
  [[ -n "${TRACE_INTERVAL:-}" ]] && container_env+=("TRACE_INTERVAL=$TRACE_INTERVAL")
  [[ -n "${TRACE_DIR:-}" ]] && container_env+=("TRACE_DIR=$TRACE_DIR")
  [[ -n "${FRAMEPACK_ATTENTION_CHUNKED:-}" ]] && container_env+=("FRAMEPACK_ATTENTION_CHUNKED=$FRAMEPACK_ATTENTION_CHUNKED")
  [[ -n "${FRAMEPACK_ATTENTION_CHUNK_SIZE:-}" ]] && container_env+=("FRAMEPACK_ATTENTION_CHUNK_SIZE=$FRAMEPACK_ATTENTION_CHUNK_SIZE")
  [[ -n "${CLI_AI_ATTENTION:-}" ]] && container_env+=("CLI_AI_ATTENTION=$CLI_AI_ATTENTION")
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

  if [[ -z "$name" ]] && [[ -r /sys/class/drm/${GPU_CARD}/device/product_name ]]; then
    name="$(tr -d '\r\n' < /sys/class/drm/${GPU_CARD}/device/product_name || true)"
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

ATTENTION_ARG=()
if [[ -n "${CLI_AI_ATTENTION:-}" ]]; then
  ATTENTION_ARG=(--attention "$CLI_AI_ATTENTION")
  echo "[test] attention=${CLI_AI_ATTENTION}"
fi

echo "[test] backend=${CLI_AI_BACKEND:-auto} gpu=${GPU_TAG} trace=${TRACE} ts=${TS}"

# XPU: use the prebuilt envs in the cli-ai-intel container when present
# (Fooocus py3.10 / FramePack py3.11, both torch 2.9.1+xpu). Override with
# PYTHON_FOOOCUS / PYTHON_FRAMEPACK. Without them, the CLIs bootstrap their
# own envs as usual (or the gfx1103 built-stack paths below apply).
FOOOCUS_PY="${PYTHON_FOOOCUS:-python}"
FRAMEPACK_PY="${PYTHON_FRAMEPACK:-python}"
XPU_FOOOCUS_PY=""
XPU_FRAMEPACK_PY=""
if [[ "${CLI_AI_BACKEND:-}" == "xpu" || "${CLI_AI_BACKEND:-}" == "intel" ]]; then
  if [[ -x /root/xpu310/bin/python ]]; then
    FOOOCUS_PY=/root/xpu310/bin/python
    XPU_FOOOCUS_PY="$FOOOCUS_PY"
    export FOOOCUS_NO_VENV=1 FOOOCUS_SKIP_PIP_INSTALL=1
  fi
  if [[ -x /root/xpu311/bin/python ]]; then
    FRAMEPACK_PY=/root/xpu311/bin/python
    XPU_FRAMEPACK_PY="$FRAMEPACK_PY"
    export FRAMEPACK_CLI_SKIP_VENV=1
  fi
fi

# Container runs flip the torch-venv editable finders from host paths to
# /work; flip them back on exit so host-side venv use (demo.sh) keeps working.
_flip_back_editable() {
  if [[ -x "$PWD/build-gfx1103/torch-venv/bin/python" ]]; then
    sed -i "s|/work/build-gfx1103|$PWD/build-gfx1103|g" \
      "$PWD/build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.py" \
      "$PWD/build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.pth" \
      "$PWD"/build-gfx1103/torch-venv/lib/python3.12/site-packages/__editable__*torchvision*.py \
      2>/dev/null || true
  fi
}
trap _flip_back_editable EXIT

# Shape/operator smoke tests (no model downloads). First tests.
echo "[test] running shape/operator tests..."
"$FOOOCUS_PY" test_operators.py

# Experimental vattention (borrowed ggml/llama.cpp Vulkan flash-attention) tests.
# Runs in the Fooocus python env (has torch); skips gracefully if pytest missing.
if "$FOOOCUS_PY" -m pytest --version >/dev/null 2>&1; then
  echo "[test] running vattention tests..."
  "$FOOOCUS_PY" -m pytest -q packages/vattention/tests/test_vattention.py
else
  echo "[test] skipping vattention tests (pytest not installed in $FOOOCUS_PY)"
fi

trace_env "fooocus"
# Stale wheel-bundle runtime/solver symlinks in install/lib shadow system
# libraries in-container (dual HIP runtimes, rocSOLVER fatbin segfault in
# linalg.solve). Drop them so both host and container load /opt/rocm libs;
# tiny solves use the CPU fallback in framepack-cli.py regardless.
if [[ -x "$PWD/build-gfx1103/torch-venv/bin/python" ]]; then
  rm -f "$PWD/build-gfx1103/install/lib/libamdhip64.so" \
        "$PWD/build-gfx1103/install/lib/libhsa-runtime64.so" \
        "$PWD/build-gfx1103/install/lib/libhsa-amd-aqlprofile64.so" \
        "$PWD/build-gfx1103/install/lib/libamd_comgr.so" \
        "$PWD/build-gfx1103/install/lib/libhipsolver.so" \
        "$PWD/build-gfx1103/install/lib/libhipsolver.so.1" \
        "$PWD/build-gfx1103/install/lib/librocsolver.so" \
        "$PWD/build-gfx1103/install/lib/librocsolver.so.0"
fi
# Fooocus also runs on the built gfx1103 stack in-container when present
# (legacy bootstrap venvs abort on missing gfx1103 Tensile libraries).
if [[ -n "$XPU_FOOOCUS_PY" ]]; then
  "$FOOOCUS_PY" packages/fooocus/fooocus-cli.py "test image" --test --output test.png "${ATTENTION_ARG[@]}"
elif [[ -x "$PWD/build-gfx1103/torch-venv/bin/python" && "${CLI_AI_BACKEND:-}" != "cpu" && "${CLI_AI_CONTAINER:-1}" == "1" && -x "$PWD/cli-ai-podman.sh" && "${CLI_AI_IN_CONTAINER:-}" != "1" && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  ./cli-ai-podman.sh bash -lc "cd /work && sed -i 's|$PWD/build-gfx1103|/work/build-gfx1103|g' build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.py build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.pth build-gfx1103/torch-venv/lib/python3.12/site-packages/__editable__*torchvision*.py 2>/dev/null; test -e /opt/rocm/lib/libhipsolver.so.1 -a -e /opt/rocm/lib/libhipfft.so.0 -a -e /opt/rocm/lib/libhiprand.so.1 || apt-get install -y -qq hipfft rocfft hiprand hipsparse rccl rocrand hipsolver rocsolver libdw1 libglib2.0-0t64 >/dev/null 2>&1 || true; env FOOOCUS_NO_VENV=1 FOOOCUS_SKIP_PIP_INSTALL=1 CLI_AI_DEBUG_CONV=sync CLI_AI_TRACE=${CLI_AI_TRACE:-0} CLI_AI_TRACE_LOG=/work${RUN_DIR#$PWD}/fooocus.jsonl CLI_AI_TRACE_INTERVAL=${CLI_AI_TRACE_INTERVAL:-2} HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-11.0.3} TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-0} ROCM_PATH=${ROCM_PATH:-/opt/rocm} LD_LIBRARY_PATH=/work/build-gfx1103/install-aotriton15/lib:/work/build-gfx1103/install/lib:/opt/rocm/lib ./build-gfx1103/torch-venv/bin/python packages/fooocus/fooocus-cli.py 'test image' --test --output test.png"
elif [[ -x "$PWD/build-gfx1103/torch-venv/bin/python" && "${CLI_AI_BACKEND:-}" != "cpu" ]]; then
  # Already in container (or CLI_AI_CONTAINER=0): run directly with the
  # built stack. (Previously this fell through to bare `python`, whose
  # bootstrap then pip-installed a stock torch wheel over torch-venv.)
  env FOOOCUS_NO_VENV=1 FOOOCUS_SKIP_PIP_INSTALL=1 CLI_AI_DEBUG_CONV=sync CLI_AI_TRACE=${CLI_AI_TRACE:-0} CLI_AI_TRACE_LOG=${RUN_DIR}/fooocus.jsonl CLI_AI_TRACE_INTERVAL=${CLI_AI_TRACE_INTERVAL:-2} HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-11.0.3} TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-0} ROCM_PATH=${ROCM_PATH:-/opt/rocm} LD_LIBRARY_PATH=$PWD/build-gfx1103/install-aotriton15/lib:$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib "$PWD/build-gfx1103/torch-venv/bin/python" packages/fooocus/fooocus-cli.py "test image" --test --output test.png
else
  python packages/fooocus/fooocus-cli.py "test image" --test --output test.png "${ATTENTION_ARG[@]}"
fi

trace_env "framepack"
# Prefer the locally built gfx1103 stack for FramePack when present
# (see learnings/GFX1103.md); fall back to the bootstrap venv otherwise.
# Default: run the FramePack stage inside the cli-ai container
# (./cli-ai-podman.sh) so it uses the in-container ROCm/AOTriton libraries
# (including a newer AOTriton built for gfx1103 when available under
# build-gfx1103/install-aotriton15/). Opt out with CLI_AI_CONTAINER=0.
if [[ -n "$XPU_FRAMEPACK_PY" ]]; then
  "$FRAMEPACK_PY" packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4 "${ATTENTION_ARG[@]}" 
elif [[ -x "$PWD/build-gfx1103/torch-venv/bin/python" && "${CLI_AI_BACKEND:-}" != "cpu" ]]; then
  # Rebuild AOTriton libraries if none are present yet.
  if ! compgen -G "$PWD/build-gfx1103/install-aotriton15/lib/libaotriton_v2.so*" >/dev/null \
     && ! compgen -G "$PWD/build-gfx1103/install/lib/libaotriton_v2.so*" >/dev/null; then
    echo "[test] no AOTriton library found - building via cli-ai-podman.sh --build-stack aotriton"
    ./cli-ai-podman.sh --build-stack aotriton
  fi
  # SONAME shim: libtorch_hip.so needs libaotriton_v2.so.0.13.0; if only a
  # newer AOTriton is present, link its SONAME under the expected name.
  AOTRITON_LIB_DIR=""
  if compgen -G "$PWD/build-gfx1103/install-aotriton15/lib/libaotriton_v2.so*" >/dev/null; then
    AOTRITON_LIB_DIR="$PWD/build-gfx1103/install-aotriton15/lib"
    if [[ ! -e "$AOTRITON_LIB_DIR/libaotriton_v2.so.0.13.0" ]]; then
      _new_lib="$(ls "$AOTRITON_LIB_DIR"/libaotriton_v2.so.* 2>/dev/null | head -n1)"
      [[ -n "$_new_lib" ]] && ln -sf "$(basename "$_new_lib")" "$AOTRITON_LIB_DIR/libaotriton_v2.so.0.13.0"
    fi
  else
    AOTRITON_LIB_DIR="$PWD/build-gfx1103/install/lib"
  fi
  # FP_ENV is expanded inside the container, where the repo is /work --
  # host $PWD paths do not exist there, so translate the AOTriton lib dir.
  AOTRITON_LIB_DIR_CTR="/work${AOTRITON_LIB_DIR#$PWD}"
  FP_ENV="env FRAMEPACK_CLI_SKIP_VENV=1 FRAMEPACK_ATTENTION_CHUNKED=${FRAMEPACK_ATTENTION_CHUNKED:-} CLI_AI_TRACE=${CLI_AI_TRACE:-0} CLI_AI_TRACE_LOG=/work${RUN_DIR#$PWD}/framepack.jsonl CLI_AI_TRACE_INTERVAL=${CLI_AI_TRACE_INTERVAL:-2} HSA_OVERRIDE_GFX_VERSION=${HSA_OVERRIDE_GFX_VERSION:-11.0.3} TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-0} ROCM_PATH=${ROCM_PATH:-/opt/rocm} LD_LIBRARY_PATH=$AOTRITON_LIB_DIR_CTR:/work/build-gfx1103/install/lib:/opt/rocm/lib"
  if [[ "${CLI_AI_CONTAINER:-1}" == "1" && -x "$PWD/cli-ai-podman.sh" && "${CLI_AI_IN_CONTAINER:-}" != "1" && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
    # Inside the container the repo is /work and the torch-venv editable
    # finders must point there; flip them if they still carry the host path.
    ./cli-ai-podman.sh bash -lc "cd /work && sed -i 's|$PWD/build-gfx1103|/work/build-gfx1103|g' build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.py build-gfx1103/torch-venv/lib/python3.12/site-packages/_editable_skbc_torch.pth build-gfx1103/torch-venv/lib/python3.12/site-packages/__editable__*torchvision*.py 2>/dev/null; test -e /opt/rocm/lib/libhipsolver.so.1 -a -e /opt/rocm/lib/libhipfft.so.0 -a -e /opt/rocm/lib/libhiprand.so.1 || apt-get install -y -qq hipfft rocfft hiprand hipsparse rccl rocrand hipsolver rocsolver libdw1 libglib2.0-0t64 >/dev/null 2>&1 || true; $FP_ENV ./build-gfx1103/torch-venv/bin/python packages/framepack/framepack-cli.py test.png 'test video' --test --output test.mp4 --gpu-memory-preservation 20 ${CLI_AI_ATTENTION:+--attention $CLI_AI_ATTENTION}"
  else
    env FRAMEPACK_CLI_SKIP_VENV=1 \
        FRAMEPACK_ATTENTION_CHUNKED="${FRAMEPACK_ATTENTION_CHUNKED:-}" \
        HSA_OVERRIDE_GFX_VERSION="${HSA_OVERRIDE_GFX_VERSION:-11.0.3}" \
        TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-0}" \
        ROCM_PATH="${ROCM_PATH:-/opt/rocm}" \
        LD_LIBRARY_PATH="$AOTRITON_LIB_DIR:$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" \
        "$PWD/build-gfx1103/torch-venv/bin/python" \
        packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4 --gpu-memory-preservation 20 "${ATTENTION_ARG[@]}" 
  fi
else
  python packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4 "${ATTENTION_ARG[@]}" 
fi

if [[ "$TRACE" == "1" ]]; then
  echo "[trace] logs in: $RUN_DIR"
fi
