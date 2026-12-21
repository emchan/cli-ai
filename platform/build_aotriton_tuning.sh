#!/usr/bin/env bash
# Reproduce the gfx1103 AOTriton BUILD_FOR_TUNING build (2026-12-15).
#
# Produces tuned libaotriton_v2 + kernel images under
# build-gfx1103/install-tuning/. Measured result on this GPU: tuned
# flash kernels tie stock (25.5 vs 25.8ms at S4096) - see
# learnings/GFX1103.md. The full build takes ~5-6 h and uses the GPU.
#
# Prerequisites: the source-built stack tree from
# platform/build_gfx1103_stack.sh (src/aotriton clone - the stack script
# checks out 0.15b there; the legacy src/aotriton-0.15b layout is still
# accepted - and the cached FlyDSL wheel under build-gfx1103/flydsl-cache/),
# run inside the ROCm container:
#   ./cli-ai-podman.sh bash -lc 'bash platform/build_aotriton_tuning.sh'
set -euo pipefail

# WORKDIR handling: the podman helper bakes WORKDIR=/work/build-gfx1103 (the
# build ROOT itself), while an unset WORKDIR means the parent (/work) and
# build-gfx1103 is appended. Discover which was given instead of assuming the
# parent (2026-12-21: the postdemo service aborted looking for
# /work/build-gfx1103/build-gfx1103/src/...).
WORKDIR="${WORKDIR:-/work}"
ROOT="$WORKDIR"
if [ ! -d "$ROOT/src" ] && [ -d "$WORKDIR/build-gfx1103/src" ]; then
  ROOT="$WORKDIR/build-gfx1103"
fi
[[ -d "$ROOT/src" ]] || { echo "error: no $ROOT/src (run platform/build_gfx1103_stack.sh first)" >&2; exit 1; }
# The stack build clones to src/aotriton (ref 0.15b); older trees used
# src/aotriton-0.15b. Accept either so the script works after a rebuild.
SRC="$ROOT/src/aotriton"
[[ -d "$SRC" ]] || SRC="$ROOT/src/aotriton-0.15b"
[[ -d "$SRC" ]] || { echo "error: no aotriton source under $ROOT/src/ (run platform/build_gfx1103_stack.sh first)" >&2; exit 1; }
BUILD="$ROOT/build/aotriton-tuning"
PREFIX="$ROOT/install-tuning"

if [ "${1:-}" = "--check" ]; then
  echo "ROOT=$ROOT"
  echo "SRC=$SRC"
  echo "BUILD=$BUILD"
  echo "PREFIX=$PREFIX"
  W="$(ls "$ROOT"/flydsl-cache/flydsl-*.whl 2>/dev/null | head -n1)"
  echo "WHEEL=$W"
  if [ -n "$W" ] && [ -d "$SRC" ]; then echo "CHECK OK"; exit 0; fi
  echo "CHECK FAILED"; exit 1
fi
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

command -v cmake >/dev/null 2>&1 || apt-get install -y -qq cmake ninja-build
command -v ninja >/dev/null 2>&1 || apt-get install -y -qq ninja-build

FLYDSL_WHEEL="$(ls "$ROOT"/flydsl-cache/flydsl-*.whl 2>/dev/null | head -n 1)"
[[ -n "$FLYDSL_WHEEL" ]] || { echo "error: no FlyDSL wheel in $ROOT/flydsl-cache/ (build the stack first)" >&2; exit 1; }

cmake -S "$SRC" -B "$BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DAOTRITON_BUILD_FOR_TUNING=ON \
  -DAOTRITON_TARGET_ARCH=gfx1103 \
  -DAOTRITON_NO_PYTHON=ON \
  -DAOTRITON_GPU_BUILD_TIMEOUT=8.0 \
  -DAOTRITON_USE_LOCAL_FLYDSL_WHEEL="$FLYDSL_WHEEL"

cmake --build "$BUILD" -j6
cmake --install "$BUILD"

echo "tuned AOTriton installed to $PREFIX/lib"
ls -lh "$PREFIX/lib/libaotriton_v2.so.0.15.0" "$PREFIX/lib/aotriton.images" 2>/dev/null || true
