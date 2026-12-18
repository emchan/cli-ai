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
#   AOTRITON_REF=0.15b              AOTriton git ref (0.14b+ need a FlyDSL wheel, below)
#   AOTRITON_FLYDSL_WHEEL=          Prebuilt FlyDSL wheel (.whl, abs path) to reuse
#                                   instead of building one in build_aotriton();
#                                   its cp tag must match PYTHON_BIN
#   PYTORCH_REF=                   PyTorch git ref (tag/branch/commit); default=main
#   PYTHON_BIN=python3              Python used for PyTorch/AOTriton builds
#   SKIP_DEPS_CHECK=0               Set to 1 to skip command/version checks
#   DRY_RUN=0                       Set to 1 to print commands without executing
#   EXPECTED_ROCM_VERSION=          Optional: fail if detected ROCm version differs
#   REQUIRE_ROCM_VERSION=0          Set to 1 to fail when ROCm version can't be detected
#   MIN_CMAKE_VERSION/MIN_PYTHON_VERSION/MIN_GIT_VERSION/MIN_NINJA_VERSION/MIN_GCC_VERSION

AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1103}"
ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
WORKDIR="${WORKDIR:-$PWD/build-gfx1103}"
PREFIX="${PREFIX:-$WORKDIR/install}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 8)}"
# ROCM_VERSION is the default git ref/tag for ROCm component repos.
# If unset, it is auto-selected from the detected ROCm/HIP version.
ROCM_VERSION_EXPLICIT="${ROCM_VERSION+x}"
ROCM_VERSION="${ROCM_VERSION:-}"
PYTORCH_REF="${PYTORCH_REF:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SKIP_DEPS_CHECK="${SKIP_DEPS_CHECK:-0}"
DRY_RUN="${DRY_RUN:-0}"

# Toolchain version requirements (override as needed for your ROCm/PyTorch).
MIN_CMAKE_VERSION="${MIN_CMAKE_VERSION:-3.22.1}"
MIN_PYTHON_VERSION="${MIN_PYTHON_VERSION:-3.9}"
MIN_GIT_VERSION="${MIN_GIT_VERSION:-2.20}"
MIN_NINJA_VERSION="${MIN_NINJA_VERSION:-1.10}"
MIN_GCC_VERSION="${MIN_GCC_VERSION:-9.0}"
# Optional: require detected ROCm version to match this (e.g. 7.2.0). Empty = no strict match.
EXPECTED_ROCM_VERSION="${EXPECTED_ROCM_VERSION:-}"
# Set to 1 to fail when ROCm version cannot be detected.
REQUIRE_ROCM_VERSION="${REQUIRE_ROCM_VERSION:-0}"

# Build log (default: $WORKDIR/logs/build-gfx1103-<timestamp>.log). Set BUILD_LOG= to disable.
BUILD_LOG="${BUILD_LOG:-}"

log() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
warn() { printf 'warning: %s\n' "$*" >&2; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

run() {
  printf '+ %s\n' "$*" >&2
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  "$@"
}

setup_build_log() {
  if [[ -n "${BUILD_LOG_DISABLED:-}" ]]; then return 0; fi
  if [[ -z "$BUILD_LOG" ]]; then
    local ts
    ts="$(date +%Y%m%d-%H%M%S)"
    BUILD_LOG="$WORKDIR/logs/build-gfx1103-${ts}.log"
  fi
  mkdir -p "$(dirname "$BUILD_LOG")"
  # Append all stdout/stderr to log while keeping console output.
  exec > >(tee -a "$BUILD_LOG") 2>&1
  log "Build log: $BUILD_LOG"
}

resolve_component_refs() {
  # Component refs (override per component as needed for your ROCm version).
  ROCBLAS_REF="${ROCBLAS_REF:-$ROCM_VERSION}"
  HIPBLAS_COMMON_REF="${HIPBLAS_COMMON_REF:-$ROCM_VERSION}"
  HIPBLASLT_REF="${HIPBLASLT_REF:-$ROCM_VERSION}"
  MIOPEN_REF="${MIOPEN_REF:-$ROCM_VERSION}"
  AOTRITON_REF="${AOTRITON_REF:-0.15b}"          # AOTriton tags differ; pin for your torch/ROCm (0.14b+ need a locally built FlyDSL wheel — see build_aotriton)
  # Pin PyTorch to the release matching ROCm 7.2 (torch 2.14.1+rocm7.2) unless overridden.
  if [[ -z "${PYTORCH_REF:-}" ]]; then
    case "$ROCM_VERSION" in
      rocm-7.2*) PYTORCH_REF="v2.14.1" ;;
      *) PYTORCH_REF="main" ;;
    esac
  fi
  COMPOSABLE_KERNEL_REF="${COMPOSABLE_KERNEL_REF:-$ROCM_VERSION}"
}

detect_rocm_version() {
  local v=""
  if [[ -f "$ROCM_PATH/.info/version" ]]; then
    v="$(extract_version "$(cat "$ROCM_PATH/.info/version" 2>/dev/null || true)")"
  fi
  if [[ -z "$v" && -f "$ROCM_PATH/.info/version-dev" ]]; then
    v="$(extract_version "$(cat "$ROCM_PATH/.info/version-dev" 2>/dev/null || true)")"
  fi
  if [[ -z "$v" && -x "$ROCM_PATH/bin/hipcc" ]]; then
    v="$(extract_version "$("$ROCM_PATH/bin/hipcc" --version 2>/dev/null || true)")"
  elif [[ -z "$v" ]] && command -v hipcc >/dev/null 2>&1; then
    v="$(extract_version "$(hipcc --version 2>/dev/null || true)")"
  fi
  printf '%s' "$v"
}

select_default_rocm_version() {
  # Pick a default ROCm component git tag when ROCM_VERSION was not set.
  # Users can always override ROCM_VERSION / per-component *_REF vars.
  local detected="$1"
  ROCM_VERSION_AUTO_MAPPED=""
  if [[ -n "$ROCM_VERSION_EXPLICIT" && -n "$ROCM_VERSION" ]]; then
    log "Using user-specified ROCM_VERSION=$ROCM_VERSION"
    return 0
  fi
  if [[ -n "$ROCM_VERSION_EXPLICIT" && -z "$ROCM_VERSION" ]]; then
    warn "ROCM_VERSION was set empty; auto-selecting from detected ROCm version."
  fi
  if [[ -z "$detected" ]]; then
    ROCM_VERSION="rocm-7.2.0"
    warn "ROCm version not detected; defaulting ROCM_VERSION=$ROCM_VERSION (set ROCM_VERSION/EXPECTED_ROCM_VERSION explicitly)."
    return 0
  fi

  local major minor patch
  major="$(printf '%s' "$detected" | awk -F. '{print $1}')"
  minor="$(printf '%s' "$detected" | awk -F. '{print $2}')"
  patch="$(printf '%s' "$detected" | awk -F. '{print $3}')"

  # Known mapping for this repo's target stack.
  # ROCm dev/nightly builds (e.g. HIP 7.17.x seen on some ROCm 7.2 systems)
  # do not have matching rocm-x.y.z component tags; map to the closest stable tag.
  if [[ "$major" == "7" && "$minor" == "17" ]]; then
    ROCM_VERSION="rocm-7.2.0"
    ROCM_VERSION_AUTO_MAPPED="dev-7.17->rocm-7.2.0"
    log "Detected ROCm/HIP $detected (ROCm 7.2 dev/nightly build); auto-selected component tag ROCM_VERSION=$ROCM_VERSION. Override ROCM_VERSION/ROCBLAS_REF/etc. if you need a different tag."
    return 0
  fi

  # Default: use detected major.minor.0 as the component tag.
  if [[ -n "$major" && -n "$minor" ]]; then
    ROCM_VERSION="rocm-${major}.${minor}.0"
    if [[ -n "$patch" && "$patch" != "0" ]]; then
      warn "Detected ROCm $detected; defaulting component tag to $ROCM_VERSION (set ROCM_VERSION to an exact tag like rocm-${major}.${minor}.${patch} if it exists)."
    else
      log "Auto-selected ROCM_VERSION=$ROCM_VERSION from detected ROCm $detected"
    fi
  else
    ROCM_VERSION="rocm-7.2.0"
    warn "Could not parse detected ROCm version '$detected'; defaulting ROCM_VERSION=$ROCM_VERSION."
  fi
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

version_ge() {
  # Returns 0 when $1 >= $2 (dotted numeric versions).
  local a="$1" b="$2"
  [[ -n "$a" ]] || return 1
  [[ "$(printf '%s\n%s\n' "$b" "$a" | sort -V | head -n1)" == "$b" ]]
}

extract_version() {
  # Extract first dotted numeric version token from text.
  printf '%s' "$1" | grep -Eo '[0-9]+(\.[0-9]+)+' | head -n1 || true
}

check_min_version() {
  local name="$1" have="$2" need="$3" detail="$4"
  if [[ -z "$have" ]]; then
    die "could not determine $name version ($detail); install/verify $name >= $need"
  fi
  if version_ge "$have" "$need"; then
    log "OK $name version $have (>= $need)"
  else
    die "$name version $have is too old (need >= $need). $detail"
  fi
}

check_rocm_version() {
  local rocm_ver="$1"
  if [[ -z "$rocm_ver" ]]; then
    local msg="could not detect ROCm version under $ROCM_PATH (set EXPECTED_ROCM_VERSION/ROCM_VERSION appropriately)"
    if [[ "$REQUIRE_ROCM_VERSION" == "1" || -n "$EXPECTED_ROCM_VERSION" ]]; then
      die "$msg"
    fi
    warn "$msg"
    return 0
  fi
  log "Detected ROCm/HIP version: $rocm_ver"
  if [[ -n "$EXPECTED_ROCM_VERSION" ]]; then
    if [[ "$rocm_ver" == "$EXPECTED_ROCM_VERSION" || "$rocm_ver" == "$EXPECTED_ROCM_VERSION".* ]]; then
      log "OK ROCm version matches EXPECTED_ROCM_VERSION=$EXPECTED_ROCM_VERSION"
    else
      die "ROCm version $rocm_ver does not match EXPECTED_ROCM_VERSION=$EXPECTED_ROCM_VERSION (set EXPECTED_ROCM_VERSION= or fix ROCM_PATH)"
    fi
  else
    # Soft check: warn when ROCM_VERSION tag and detected ROCm diverge, unless we intentionally auto-mapped.
    local want_ver
    want_ver="$(extract_version "$ROCM_VERSION")"
    if [[ -n "${ROCM_VERSION_AUTO_MAPPED:-}" ]]; then
      log "Using auto-mapped component tag $ROCM_VERSION for detected $rocm_ver ($ROCM_VERSION_AUTO_MAPPED)"
    elif [[ -n "$want_ver" && "$rocm_ver" != "$want_ver" && "$rocm_ver" != "$want_ver".* ]]; then
      warn "Detected ROCm $rocm_ver differs from ROCM_VERSION=$ROCM_VERSION; component refs may be incompatible. Set ROCM_VERSION/ROCBLAS_REF/etc. to matching tags."
    fi
  fi
}

check_tool_versions() {
  local cmake_ver git_ver ninja_ver py_ver gcc_ver hipcc_ver clang_ver rocm_ver

  cmake_ver="$(extract_version "$(cmake --version 2>/dev/null | head -n1 || true)")"
  check_min_version "cmake" "$cmake_ver" "$MIN_CMAKE_VERSION" "cmake --version"

  git_ver="$(extract_version "$(git --version 2>/dev/null || true)")"
  check_min_version "git" "$git_ver" "$MIN_GIT_VERSION" "git --version"

  ninja_ver="$(extract_version "$(ninja --version 2>/dev/null || true)")"
  check_min_version "ninja" "$ninja_ver" "$MIN_NINJA_VERSION" "ninja --version"

  py_ver="$($PYTHON_BIN -c 'import sys; print(".".join(map(str, sys.version_info[:3])))' 2>/dev/null || true)"
  check_min_version "python ($PYTHON_BIN)" "$py_ver" "$MIN_PYTHON_VERSION" "$PYTHON_BIN --version"

  if command -v gcc >/dev/null 2>&1; then
    gcc_ver="$(extract_version "$(gcc -dumpfullversion -dumpversion 2>/dev/null || gcc --version 2>/dev/null | head -n1 || true)")"
    check_min_version "gcc" "$gcc_ver" "$MIN_GCC_VERSION" "gcc --version"
  else
    warn "gcc not found; a host C/C++ compiler is required by ROCm/CMake builds"
  fi

  local hipcc_cmd=""
  if [[ -x "$ROCM_PATH/bin/hipcc" ]]; then
    hipcc_cmd="$ROCM_PATH/bin/hipcc"
  elif command -v hipcc >/dev/null 2>&1; then
    hipcc_cmd="$(command -v hipcc)"
  else
    die "hipcc not found at $ROCM_PATH/bin/hipcc or in PATH"
  fi
  hipcc_ver="$(extract_version "$("$hipcc_cmd" --version 2>/dev/null | head -n5 || true)")"
  if [[ -n "$hipcc_ver" ]]; then
    log "OK hipcc version $hipcc_ver ($hipcc_cmd)"
  else
    warn "could not parse hipcc version from: $hipcc_cmd --version"
  fi

  local clang_cmd=""
  if [[ -x "$ROCM_PATH/llvm/bin/clang++" ]]; then
    clang_cmd="$ROCM_PATH/llvm/bin/clang++"
  elif command -v amdclang++ >/dev/null 2>&1; then
    clang_cmd="$(command -v amdclang++)"
  elif command -v clang++ >/dev/null 2>&1; then
    clang_cmd="$(command -v clang++)"
  fi
  if [[ -n "$clang_cmd" ]]; then
    clang_ver="$(extract_version "$("$clang_cmd" --version 2>/dev/null | head -n1 || true)")"
    if [[ -n "$clang_ver" ]]; then
      log "OK clang++ version $clang_ver ($clang_cmd)"
    else
      warn "could not parse clang++ version from: $clang_cmd --version"
    fi
  else
    warn "amdclang++/clang++ not found; ROCm HIP builds usually require ROCm LLVM clang"
  fi

  rocm_ver="$(detect_rocm_version)"
  select_default_rocm_version "$rocm_ver"
  resolve_component_refs
  check_rocm_version "$rocm_ver"

  log "Component refs: rocBLAS=$ROCBLAS_REF hipBLASLt=$HIPBLASLT_REF MIOpen=$MIOPEN_REF AOTriton=$AOTRITON_REF CK=$COMPOSABLE_KERNEL_REF PyTorch=${PYTORCH_REF:-main}"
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

Minimum tool versions (override via env):
  cmake >= $MIN_CMAKE_VERSION
  python >= $MIN_PYTHON_VERSION
  git >= $MIN_GIT_VERSION
  ninja >= $MIN_NINJA_VERSION
  gcc >= $MIN_GCC_VERSION
  ROCm version == EXPECTED_ROCM_VERSION (if set; current: ${EXPECTED_ROCM_VERSION:-<unset>})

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
    log "SKIP_DEPS_CHECK=1; skipping command/version checks"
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
  check_tool_versions
}

git_checkout() {
  local name="$1" url="$2" ref="$3"
  local dir="$WORKDIR/src/$name"
  mkdir -p "$WORKDIR/src"
  if [[ -d "$dir/.git" ]]; then
    log "$name: updating existing checkout ($dir)"
    run git -C "$dir" fetch --tags --prune origin || true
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
  local hipblaslt_flag="${ROCBLAS_WITH_HIPBLASLT:-OFF}"
  local tensile_version="${TENSILE_VERSION:-4.51.0}"
  local extra_args=()
  if [[ -n "$tensile_version" ]]; then
    extra_args+=("-DTENSILE_VERSION=$tensile_version")
  fi
  cmake_build "$WORKDIR/src/rocBLAS" "$WORKDIR/build/rocBLAS" \
    -DCMAKE_TOOLCHAIN_FILE=toolchain-linux.cmake \
    -DROCM_PATH="$ROCM_PATH" \
    -DBUILD_WITH_HIPBLASLT="$hipblaslt_flag" \
    -DBUILD_WITH_TENSILE=ON \
    -DTensile_CODE_OBJECT_VERSION=default \
    -DTensile_ARCHITECTURE="$AMDGPU_TARGETS" \
    -DTensile_LAZY_LIBRARY_LOADING=ON \
    -DBUILD_TESTING=OFF \
    -DBUILD_CLIENTS=OFF \
    "${extra_args[@]}"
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
    -DCMAKE_C_COMPILER="$ROCM_PATH/bin/amdclang" \
    -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" \
    -DROCM_PATH="$ROCM_PATH" \
    -DMIOPEN_BACKEND=HIP \
    -DBUILD_TESTING=OFF \
    -DMIOPEN_USE_HIPBLASLT=OFF \
    -DMIOPEN_ENABLE_AI_KERNEL_TUNING=OFF \
    -DMIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK=OFF \
    -DMIOPEN_USE_MLIR=OFF \
    -DMIOPEN_USE_ROCBLAS=ON \
    -DMIOPEN_USE_COMPOSABLEKERNEL=OFF
}

build_flydsl_wheel() {
  # Build (or reuse from cache) the FlyDSL wheel AOTriton 0.14b+ requires.
  # $1 = AOTriton source checkout. Echoes ONLY the absolute wheel path.
  #
  # Pins are read from the checkout itself:
  #   third_party/flydsl-llvm.txt     git+<llvm origin>@<ref>#<llvm sha>
  #                                   (the fragment SHA is the commit to build)
  #   third_party/flydsl-compiler.txt flydsl @ git+<origin>@<flydsl sha>
  # The LLVM tarball (llvm-<sha12>-<distro>-x64.tar.gz) is built first via
  # .ci/runc-build-llvm-tarball.sh, then the wheel via
  # .ci/runc-build-flydsl-wheel.sh — the in-container halves of the Docker
  # wrappers .ci/build_llvm_tarball.sh / .ci/build_flydsl_wheel.sh. Run this
  # script inside the ROCm dev container (cli-ai-podman.sh); there is no
  # Docker step. Caches: $WORKDIR/llvm-cache, $WORKDIR/flydsl-cache,
  # scratch $WORKDIR/build-flydsl/. The wheel's cp tag comes from a dedicated
  # venv ($WORKDIR/flydsl-venv, built from $PYTHON_BIN), which build_aotriton
  # also passes to CMake as Python3_EXECUTABLE so the tags match.
  local src="$1"
  local llvm_cache="$WORKDIR/llvm-cache"
  local flydsl_cache="$WORKDIR/flydsl-cache"
  local scratch="$WORKDIR/build-flydsl"
  local venv="$WORKDIR/flydsl-venv"
  local llvm_line flydsl_line llvm_sha llvm_origin flydsl_commit
  llvm_line="$(grep -vE '^[[:space:]]*(#|$)' "$src/third_party/flydsl-llvm.txt" | head -n1)"
  llvm_sha="${llvm_line##*#}"
  llvm_origin="${llvm_line#git+}"
  llvm_origin="${llvm_origin%@*}"
  flydsl_line="$(grep -vE '^[[:space:]]*(#|$)' "$src/third_party/flydsl-compiler.txt" | head -n1)"
  flydsl_commit="${flydsl_line##*@}"
  [[ "$llvm_sha" =~ ^[0-9a-fA-F]{40}$ ]] || die "could not parse LLVM sha from flydsl-llvm.txt pin: $llvm_line"
  [[ "$flydsl_commit" =~ ^[0-9a-fA-F]{40}$ ]] || die "could not parse FlyDSL commit from flydsl-compiler.txt pin: $flydsl_line"
  mkdir -p "$llvm_cache" "$flydsl_cache" "$scratch/llvm-scratch" "$scratch/flydsl-scratch" >&2
  # NOTE: this function's stdout is captured by build_aotriton
  # (flydsl_wheel="$(build_flydsl_wheel ...)"), so child processes must NOT
  # write to stdout — otherwise their output becomes part of the wheel-path
  # string and a huge capture breaks the later exec (E2BIG: argv >128 KB).
  if [[ ! -x "$venv/bin/python" ]]; then
    run env "$PYTHON_BIN" -m venv "$venv" >&2
  fi
  local abi_tag cached tarball
  abi_tag="$("$PYTHON_BIN" -c 'import sysconfig; print("cp" + sysconfig.get_config_var("py_version_nodot"))')"
  cached="$(ls "$flydsl_cache"/flydsl-*+git"${flydsl_commit:0:8}"*"-${abi_tag}-"*.whl 2>/dev/null | head -n1 || true)"
  if [[ -n "$cached" ]]; then
    log "FlyDSL wheel already cached: $cached"
    printf '%s\n' "$cached"
    return 0
  fi
  tarball="$(ls "$llvm_cache"/llvm-"${llvm_sha:0:12}"-*-x64.tar.gz 2>/dev/null | head -n1 || true)"
  if [[ -z "$tarball" ]]; then
    log "Building pinned LLVM tarball ($llvm_sha) — takes ~1h at JOBS=$JOBS; see $WORKDIR/logs via build log"
    run env PATH="$venv/bin:$PATH" LLVM_TARBALL_DISTRO=ubuntu \
      bash "$src/.ci/runc-build-llvm-tarball.sh" "$llvm_origin" "$llvm_sha" \
        "$llvm_cache" "$scratch/llvm-scratch" "$JOBS" >&2
    tarball="$(ls "$llvm_cache"/llvm-"${llvm_sha:0:12}"-*-x64.tar.gz 2>/dev/null | head -n1 || true)"
  fi
  [[ -n "$tarball" && -f "$tarball" ]] || die "FlyDSL LLVM tarball missing after build (expected llvm-${llvm_sha:0:12}-*-x64.tar.gz in $llvm_cache)"
  local patch_count suffix
  patch_count="$(ls "$src"/.ci/flydsl-patch/*.patch 2>/dev/null | wc -l)"
  suffix=".llvm${llvm_sha:0:12}.p${patch_count}"
  # FlyDSL's scripts/build.sh passes an explicit -j$(nproc) (overriding
  # CMAKE_BUILD_PARALLEL_LEVEL), so cap visible cores to JOBS via taskset.
  local -a taskset_cmd=()
  if command -v taskset >/dev/null 2>&1 && [[ "$JOBS" -lt "$(nproc 2>/dev/null || echo 999)" ]]; then
    taskset_cmd=(taskset -c "0-$((JOBS - 1))")
  fi
  log "Building FlyDSL wheel (commit $flydsl_commit) against $tarball"
  run env PATH="$venv/bin:$PATH" ROCM_PATH="$ROCM_PATH" \
    AOTRITON_FLYDSL_PATCH_DIR="$src/.ci/flydsl-patch" \
    "${taskset_cmd[@]}" bash "$src/.ci/runc-build-flydsl-wheel.sh" \
      https://github.com/ROCm/FlyDSL "$flydsl_commit" "$tarball" "$flydsl_cache" \
      "$suffix" "$scratch/flydsl-scratch" "$JOBS" >&2
  cached="$(ls "$flydsl_cache"/flydsl-*+git"${flydsl_commit:0:8}"*"-${abi_tag}-"*.whl 2>/dev/null | head -n1 || true)"
  [[ -n "$cached" ]] || die "FlyDSL wheel build produced no wheel in $flydsl_cache"
  printf '%s\n' "$cached"
}

build_aotriton() {
  # AOTriton provides ROCm SDPA/flash attention kernels used by PyTorch.
  # 0.14b+ (incl. the default 0.15b): CMake refuses to configure while
  # third_party/flydsl-llvm.txt pins an LLVM commit (upstream miscompiles
  # register spills without it) unless a FlyDSL wheel built against that
  # LLVM is passed as -DAOTRITON_USE_LOCAL_FLYDSL_WHEEL=<abs .whl>. Build
  # one here via build_flydsl_wheel (cached), or set the env override
  # AOTRITON_FLYDSL_WHEEL=<abs .whl> to reuse a prebuilt wheel (cp tag must
  # match PYTHON_BIN, which becomes CMake's Python3_EXECUTABLE). Refs with
  # no LLVM pin (e.g. 0.13b) need no wheel and get no -D flag.
  check_deps
  git_checkout aotriton https://github.com/ROCm/aotriton.git "$AOTRITON_REF"
  local src="$WORKDIR/src/aotriton"
  local build="$WORKDIR/build/aotriton"
  log "Building AOTriton for $AMDGPU_TARGETS"
  local flydsl_wheel="${AOTRITON_FLYDSL_WHEEL:-}"
  local pybin="$PYTHON_BIN"
  if [[ -n "$flydsl_wheel" ]]; then
    [[ "$flydsl_wheel" == /* ]] || die "AOTRITON_FLYDSL_WHEEL must be an absolute path: $flydsl_wheel"
    [[ -f "$flydsl_wheel" ]] || die "AOTRITON_FLYDSL_WHEEL does not exist: $flydsl_wheel"
    log "Using prebuilt FlyDSL wheel (AOTRITON_FLYDSL_WHEEL): $flydsl_wheel"
  elif [[ -f "$src/third_party/flydsl-llvm.txt" ]] && grep -qvE '^[[:space:]]*(#|$)' "$src/third_party/flydsl-llvm.txt"; then
    # tail -n1: only the final line is the wheel path (defense in depth
    # against stray stdout from the helper; see build_flydsl_wheel note).
    flydsl_wheel="$(build_flydsl_wheel "$src" | tail -n1)"
    pybin="$WORKDIR/flydsl-venv/bin/python"
  fi
  local pybin_abs
  pybin_abs="$(command -v "$pybin" || echo "$pybin")"
  local -a flydsl_args=()
  if [[ -n "$flydsl_wheel" ]]; then
    flydsl_args+=("-DAOTRITON_USE_LOCAL_FLYDSL_WHEEL=$flydsl_wheel")
  fi
  run env MAX_JOBS="$JOBS" cmake -S "$src" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PREFIX" \
    -DCMAKE_PREFIX_PATH="$ROCM_PATH;$PREFIX" \
    -DPython3_EXECUTABLE="$pybin_abs" \
    -DAOTRITON_GPU_BUILD_TIMEOUT=0 \
    -DAOTRITON_NO_PYTHON=ON \
    -DAOTRITON_TARGET_ARCH="$AMDGPU_TARGETS" \
    -DHIP_PLATFORM=amd \
    -DROCM_PATH="$ROCM_PATH" \
    "${flydsl_args[@]}"
  run env MAX_JOBS="$JOBS" cmake --build "$build" -j "$JOBS"
  run cmake --install "$build"
  # Compatibility shim: PyTorch binaries built against AOTriton 0.13b record
  # DT_NEEDED libaotriton_v2.so.0.13.0, while 0.15b's SONAME is
  # libaotriton_v2.so.0.15.0. Provide the old name as a symlink so those
  # binaries load the new lib (exported symbols and the dense-path params
  # layout are compatible; verified on gfx1103 — see learnings/GFX1103.md).
  # Remove this symlink once PyTorch is rebuilt against 0.15b headers.
  if [[ -f "$PREFIX/lib/libaotriton_v2.so.0.15.0" && ! -e "$PREFIX/lib/libaotriton_v2.so.0.13.0" ]]; then
    log "Adding SONAME shim: libaotriton_v2.so.0.13.0 -> libaotriton_v2.so.0.15.0 (for torch built against 0.13b)"
    run ln -sf libaotriton_v2.so.0.15.0 "$PREFIX/lib/libaotriton_v2.so.0.13.0"
  fi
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
  # Use a persistent venv under WORKDIR: Ubuntu system python is externally
  # managed (PEP 668), and a venv survives container rebuilds on the mount.
  local venv="$WORKDIR/torch-venv"
  local pybin="$PYTHON_BIN"
  if [[ "$DRY_RUN" != "1" ]]; then
    if [[ ! -x "$venv/bin/python" ]]; then
      run "$PYTHON_BIN" -m venv --system-site-packages "$venv"
    fi
    pybin="$venv/bin/python"
  fi
  run env \
    PYTORCH_ROCM_ARCH="$AMDGPU_TARGETS" \
    ROCM_PATH="$ROCM_PATH" \
    USE_ROCM=1 \
    USE_CUDA=0 \
    USE_MIOPEN=1 \
    USE_NCCL=1 \
    MAX_JOBS="$JOBS" \
    CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    CMAKE_PREFIX_PATH="$PREFIX:$ROCM_PATH" \
    "$pybin" -m pip install -r requirements.txt
  # ROCm builds must hipify CUDA sources first (generates c10/hip, aten hip impls).
  if [[ "$DRY_RUN" != "1" && -f "$src/tools/amd_build/build_amd.py" ]]; then
    run env \
      ROCM_PATH="$ROCM_PATH" \
      HIP_PLATFORM=amd \
      "$pybin" tools/amd_build/build_amd.py
  fi
  if [[ -f "$src/setup.py" ]]; then
    run env \
      PYTORCH_ROCM_ARCH="$AMDGPU_TARGETS" \
      ROCM_PATH="$ROCM_PATH" \
      USE_ROCM=1 \
      USE_CUDA=0 \
      USE_MIOPEN=1 \
      USE_NCCL=1 \
      MAX_JOBS="$JOBS" \
      CMAKE_POLICY_VERSION_MINIMUM=3.5 \
      CMAKE_PREFIX_PATH="$PREFIX:$ROCM_PATH" \
      "$pybin" setup.py develop
  else
    run env \
      PYTORCH_ROCM_ARCH="$AMDGPU_TARGETS" \
      ROCM_PATH="$ROCM_PATH" \
      USE_ROCM=1 \
      USE_CUDA=0 \
      USE_MIOPEN=1 \
      USE_NCCL=1 \
      MAX_JOBS="$JOBS" \
      CMAKE_POLICY_VERSION_MINIMUM=3.5 \
      CMAKE_PREFIX_PATH="$PREFIX:$ROCM_PATH" \
      "$pybin" -m pip install -e . --no-build-isolation
  fi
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
  local do_deps_only=0
  while [[ $# -gt 0 ]]; do
    case "$1" in
      -h|--help) usage; exit 0 ;;
      -n|--dry-run) DRY_RUN=1; shift ;;
      deps) do_deps_only=1; shift ;;
      all) components+=(rocblas miopen aotriton pytorch); shift ;;
      rocblas|hipblaslt|composable_kernel|miopen|aotriton|pytorch)
        components+=("$1"); shift ;;
      *) die "unknown argument: $1 (use --help)" ;;
    esac
  done

  if [[ "$do_deps_only" == "1" && ${#components[@]} -eq 0 ]]; then
    setup_build_log
    check_deps
    exit 0
  fi

  [[ ${#components[@]} -gt 0 ]] || die "no components selected"
  setup_build_log
  log "gfx1103 stack build"
  log "AMDGPU_TARGETS=$AMDGPU_TARGETS ROCM_PATH=$ROCM_PATH WORKDIR=$WORKDIR PREFIX=$PREFIX JOBS=$JOBS DRY_RUN=$DRY_RUN ROCM_VERSION=${ROCM_VERSION:-<auto>}"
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
