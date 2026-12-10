#!/usr/bin/env bash
set -euo pipefail

# Build a ROCm/PyTorch stack with native gfx1103 (AMD Radeon 780M / Phoenix APU)
# kernel support. This is a source-build TEMPLATE/SCRIPT for Linux ROCm systems.
#
# It targets the common missing pieces behind gfx1103 failures:
#   - rocBLAS/Tensile GEMM kernels (fixes missing TensileLibrary for gfx1103)
#   - MIOpen conv kernels
#   - AOTriton SDPA/attention kernels
#   - optional hipBLASLt / Composable Kernel when the selected backend needs them
#   - PyTorch built against the resulting ROCm stack
#
# This script does NOT install system ROCm packages or GPU drivers. It assumes a
# working ROCm toolchain (hipcc/clang, cmake, ninja, python, git) is already
# installed. Review versions before building: use component versions compatible
# with your ROCm release (the defaults use ROCm 7.2-era tags as a starting point).
#
# Usage:
#   ./platform/build_gfx1103_stack.sh --help
#   ./platform/build_gfx1103_stack.sh --deps
#   ./platform/build_gfx1103_stack.sh rocblas miopen aotriton pytorch
#   AMDGPU_TARGETS=gfx1103 ./platform/build_gfx1103_stack.sh all
#
# Environment overrides:
#   AMDGPU_TARGETS=gfx1103          GPU target (comma-separated allowed)
#   ROCM_PATH=/opt/rocm             ROCm install prefix
#   WORKDIR=$PWD/build-gfx1103      Source/build working directory
#   PREFIX=$WORKDIR/install         Where rebuilt libs are installed
#   JOBS=$(nproc)                   Parallel build jobs
#   ROCM_VERSION=rocm-7.2.0         Default git tag/branch for ROCm components
#   PYTORCH_REF=                   PyTorch git ref (tag/branch/commit); default=main
#   PYTHON_BIN=python3              Python used for PyTorch/AOTriton builds
#   SKIP_DEPS_CHECK=0               Set to 1 to skip command checks
#   DRY_RUN=0                       Set to 1 to print commands without executing

AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1103}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
WORKDIR="${WORKDIR:-$PWD/build-gfx1103}"
PREFIX="${PREFIX:-$WORKDIR/install}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
ROCM_VERSION="${ROCM_VERSION:-rocm-7.2.0}"
PYTORCH_REF="${PYTORCH_REF:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SKIP_DEPS_CHECK="${SKIP_DEPS_CHECK:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Component refs (override per component as needed for your ROCm version).
ROCBLAS_REF="${ROCBLAS_REF:-$ROCM_VERSION}"
HIPBLAS_COMMON_REF="${HIPBLAS_COMMON_REF:-$ROCM_VERSION}"
HIPBLASLT_REF="${HIPBLASLT_REF:-$ROCM_VERSION}"
MIOPEN_REF="${MIOPEN_REF:-$ROCM_VERSION}"
AOTRITON_REF="${AOTRITON_REF:-main}"          # AOTriton tags differ; pin for your torch/ROCm
COMPOSABLE_KERNEL_REF="${COMPOSABLE_KERNEL_REF:-$ROCM_VERSION}"

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

run() {
  printf '+ %s\n' "$*" >&2
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
}

usage() {
  cat <<'EOF'
Build ROCm/PyTorch components for native gfx1103 support.

Commands/components:
  deps            Print dependency/build prerequisites and exit
  rocblas         Build rocBLAS/Tensile for AMDGPU_TARGETS (required for GEMMs)
  hipblaslt       Build hipBLASLt (optional; only if your stack uses it)
  composable_kernel Build Composable Kernel (optional; backend-dependent)
  miopen          Build MIOpen (conv kernels)
  aotriton        Build AOTriton (ROCm SDPA/attention kernels)
  pytorch         Build PyTorch from source for PYTORCH_ROCM_ARCH=AMDGPU_TARGETS
  all             rocblas miopen aotriton pytorch (recommended baseline)

Options:
  -h, --help      Show this help
  -n, --dry-run   Print commands without executing

Examples:
  ./platform/build_gfx1103_stack.sh --deps
  AMDGPU_TARGETS=gfx1103 ROCM_PATH=/opt/rocm ./platform/build_gfx1103_stack.sh all
  DRY_RUN=1 ./platform/build_gfx1103_stack.sh rocblas
  ROCBLAS_REF=rocm-7.2.0 PYTORCH_REF=v2.7.0 ./platform/build_gfx1103_stack.sh rocblas pytorch

Notes:
  - gfx1103 is AMD Radeon 780M (Phoenix APU, RDNA3).
  - Prefer versions matching your installed ROCm. Mixing ROCm component versions
    can fail to build or fail at runtime.
  - rocBLAS is the library behind the reported missing-TensileLibrary-for-gfx1103
    GEMM crash. AOTriton/MIOpen matter for attention/conv paths.
EOF
}

check_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "missing required command: $1"
}

check_deps() {
  log "Build prerequisites (verify versions match your ROCm install)"
  cat <<EOF
Required commands: git cmake ninja python3 (or PYTHON_BIN) hipcc/amdclang++
ROCm toolchain:    ROCM_PATH=$ROCM_PATH
GPU target:        AMDGPU_TARGETS=$AMDGPU_TARGETS
Work dir:          $WORKDIR
Install prefix:    $PREFIX
ROCm ref default:  $ROCM_VERSION

Suggested packages (Ubuntu/Debian names vary by ROCm release):
  build-essential cmake ninja-build git python3 python3-venv python3-dev
  pkg-config libmsgpack-dev libnuma-dev libsqlite3-dev libbz2-dev
  libdrm-dev libelf-dev zlib1g-dev libomp-dev
  ROCm dev packages for the components you build (hipblas-common, rocm-cmake,
  hipcc/llvm-amdgpu, half/rocm-half, miopen-hip deps, etc.)

Disk/RAM: source builds are large (rocBLAS/Tensile and PyTorch can take tens of GB
and significant RAM/swap). On APUs like 780M, ensure swap/zswap is available.
EOF
  if [[ "$SKIP_DEPS_CHECK" == "1" ]]; then
    log "SKIP_DEPS_CHECK=1; skipping command checks"
    return 0
  fi
  check_cmd git
  check_cmd cmake
  check_cmd ninja
  check_cmd "$PYTHON_BIN"
  if [[ -x "$ROCM_PATH/bin/hipcc" ]]; then
    :
  elif command -v hipcc >/dev/null 2>&1; then
    :
  else
    die "hipcc not found at $ROCM_PATH/bin/hipcc or in PATH"
  fi
}

git_checkout() {
  local name="$1" url="$2" ref="$3" dir="$WORKDIR/src/$name"
  mkdir -p "$WORKDIR/src"
  if [[ -d "$dir/.git" ]]; then
    log "$name: updating existing checkout ($dir)"
    run git -C "$dir" fetch --tags --prune origin
  else
    log "$name: cloning $url"
    run git clone "$url" "$dir"
  fi
  run git -C "$dir" checkout "$ref"
  run git -C "$dir" submodule update --init --recursive
}

cmake_build() {
  local src="$1" build="$2"
  shift 2
  run cmake -S "$src" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DCMAKE_PREFIX_PATH="$ROCM_PATH;$PREFIX" \
    -DAMDGPU_TARGETS="$AMDGPU_TARGETS" \
    -DGPU_TARGETS="$AMDGPU_TARGETS" \
    "$@"
  run cmake --build "$build" -j "$JOBS"
  run cmake --install "$build"
}

build_rocblas() {
  # rocBLAS is the critical component for the gfx1103 missing-TensileLibrary crash.
  check_deps
  git_checkout rocBLAS https://github.com/ROCm/rocBLAS.git "$ROCBLAS_REF"
  log "Building rocBLAS for $AMDGPU_TARGETS (this can take a long time)"
  cmake_build "$WORKDIR/src/rocBLAS" "$WORKDIR/build/rocBLAS" \
    -DCMAKE_TOOLCHAIN_FILE=toolchain-linux.cmake \
    -DROCM_PATH="$ROCM_PATH" \
    -DBUILD_WITH_TENSILE=ON \
    -DTensile_CODE_OBJECT_VERSION=default \
    -DTensile_ARCHITECTURE="$AMDGPU_TARGETS" \
    -DTensile_LAZY_LIBRARY_LOADING=ON \
    -DBUILD_TESTING=OFF \
    -DBUILD_CLIENTS=OFF
  log "rocBLAS installed to $PREFIX (Tensile libs should include $AMDGPU_TARGETS)"
}

build_hipblaslt() {
  # Optional: only needed when PyTorch/BLAS path uses hipBLASLt.
  check_deps
  git_checkout hipBLASLt https://github.com/ROCm/hipBLASLt.git "$HIPBLASLT_REF"
  log "Building hipBLASLt for $AMDGPU_TARGETS"
  cmake_build "$WORKDIR/src/hipBLASLt" "$WORKDIR/build/hipBLASLt" \
    -DROCM_PATH="$ROCM_PATH" \
    -DBUILD_TESTING=OFF \
    -DBUILD_CLIENTS=OFF
}

build_composable_kernel() {
  # Optional: only needed by backends that require CK kernels.
  check_deps
  git_checkout composable_kernel https://github.com/ROCm/composable_kernel.git "$COMPOSABLE_KERNEL_REF"
  log "Building Composable Kernel for $AMDGPU_TARGETS"
  cmake_build "$WORKDIR/src/composable_kernel" "$WORKDIR/build/composable_kernel" \
    -DROCM_PATH="$ROCM_PATH" \
    -DBUILD_TESTING=OFF
}

build_miopen() {
  check_deps
  git_checkout MIOpen https://github.com/ROCm/MIOpen.git "$MIOPEN_REF"
  log "Building MIOpen for $AMDGPU_TARGETS"
  cmake_build "$WORKDIR/src/MIOpen" "$WORKDIR/build/MIOpen" \
    -DROCM_PATH="$ROCM_PATH" \
    -DMIOPEN_BACKEND=HIP \
    -DBUILD_TESTING=OFF \
    -DMIOPEN_USE_COMPOSABLEKERNEL=OFF
}

build_aotriton() {
  # AOTriton provides ROCm SDPA/flash attention kernels used by PyTorch.
  check_deps
  git_checkout aotriton https://github.com/ROCm/aotriton.git "$AOTRITON_REF"
  local src="$WORKDIR/src/aotriton"
  local build="$WORKDIR/build/aotriton"
  log "Building AOTriton for $AMDGPU_TARGETS"
  run cmake -S "$src" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DCMAKE_PREFIX_PATH="$ROCM_PATH;$PREFIX" \
    -DAOTRITON_GPU_BUILD_TIMEOUT=0 \
    -DAOTRITON_TARGET_ARCH="$AMDGPU_TARGETS" \
    -DHIP_PLATFORM=amd \
    -DROCM_PATH="$ROCM_PATH"
  run cmake --build "$build" -j "$JOBS"
  run cmake --install "$build"
}

build_pytorch() {
  # Build PyTorch so its ROCm extension/kernels target gfx1103.
  check_deps
  local ref="${PYTORCH_REF:-main}"
  git_checkout pytorch https://github.com/pytorch/pytorch.git "$ref"
  local src="$WORKDIR/src/pytorch"
  log "Building PyTorch for PYTORCH_ROCM_ARCH=$AMDGPU_TARGETS"
  if [[ "$DRY_RUN" != "1" ]]; then
    cd "$src"
  fi
  run env \
    PYTORCH_ROCM_ARCH="$AMDGPU_TARGETS" \
    ROCM_PATH="$ROCM_PATH" \
    USE_ROCM=1 \
    USE_CUDA=0 \
    USE_MIOPEN=1 \
    USE_NCCL=1 \
    MAX_JOBS="$JOBS" \
    CMAKE_PREFIX_PATH="$PREFIX:$ROCM_PATH" \
    "$PYTHON_BIN" -m pip install -r requirements.txt
  run env \
    PYTORCH_ROCM_ARCH="$AMDGPU_TARGETS" \
    ROCM_PATH="$ROCM_PATH" \
    USE_ROCM=1 \
    USE_CUDA=0 \
    USE_MIOPEN=1 \
    USE_NCCL=1 \
    MAX_JOBS="$JOBS" \
    CMAKE_PREFIX_PATH="$PREFIX:$ROCM_PATH" \
    "$PYTHON_BIN" setup.py develop
  cat <<EOF >&2

PyTorch build finished (develop install in current Python environment).
Make the rebuilt ROCm libs discoverable when running:
  export ROCM_PATH=$ROCM_PATH
  export LD_LIBRARY_PATH=$PREFIX/lib:$PREFIX/lib64:\${LD_LIBRARY_PATH:-}
  export HSA_OVERRIDE_GFX_VERSION=   # unset; native gfx1103 libs should be used

Then verify:
  python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'
  python -c "import torch; x=torch.randn(256,256,device='cuda'); print((x@x).shape)"
EOF
}

main() {
  if [[ $# -eq 0 ]]; then usage; exit 1; fi
  local components=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -h|--help) usage; exit 0 ;;
      -n|--dry-run) DRY_RUN=1; shift ;;
      deps) check_deps; exit 0 ;;
      all) components+=(rocblas miopen aotriton pytorch); shift ;;
      rocblas|hipblaslt|composable_kernel|miopen|aotriton|pytorch)
        components+=("$1"); shift ;;
      *) die "unknown argument: $1 (use --help)" ;;
    esac
  done

  [[ ${#components[@]} -gt 0 ]] || die "no components selected"
  log "gfx1103 stack build"
  log "AMDGPU_TARGETS=$AMDGPU_TARGETS ROCM_PATH=$ROCM_PATH WORKDIR=$WORKDIR PREFIX=$PREFIX JOBS=$JOBS DRY_RUN=$DRY_RUN"
  run mkdir -p "$WORKDIR" "$PREFIX"

  for c in "${components[@]}"; do
    case "$c" in
      rocblas) build_rocblas ;;
      hipblaslt) build_hipblaslt ;;
      composable_kernel) build_composable_kernel ;;
      miopen) build_miopen ;;
      aotriton) build_aotriton ;;
      pytorch) build_pytorch ;;
    esac
  done

  log "Done. Rebuilt components: ${components[*]}"
  log "If rocBLAS/MIOpen/AOTriton were installed to $PREFIX, ensure runtime uses them (LD_LIBRARY_PATH/PYTHONPATH as appropriate) before running torch."
}

main "$@"
