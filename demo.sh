#!/usr/bin/env bash
set -euo pipefail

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
  export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
  export LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:${LD_LIBRARY_PATH:-/opt/rocm/lib}"
  # Higher preservation keeps fewer DynamicSwap weights resident, avoiding
  # allocator/VA exhaustion failures during sampling on this APU.
  EXTRA_ARGS+=(--gpu-memory-preservation 20)
fi

[ -f beach.png ] || "$PY" packages/fooocus/fooocus-cli.py "idyllic beach scape with roaring waves and a lighthouse" --output beach.png
"$PY" packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm" "${EXTRA_ARGS[@]}"
