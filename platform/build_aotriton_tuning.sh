#!/usr/bin/env bash
# Reproduce the gfx1103 AOTriton BUILD_FOR_TUNING build (2026-12-15).
#
# Produces tuned libaotriton_v2 + kernel images under
# build-gfx1103/install-tuning/. Measured result on this GPU: tuned
# flash kernels tie stock (25.5 vs 25.8ms at S4096) - see
# learnings/GFX1103.md. The full build takes ~5-6 h and uses the GPU.
#
# Prerequisites: the source-built stack tree from
# platform/build_gfx1103_stack.sh (src/aotriton-0.15b clone and the
# cached FlyDSL wheel under build-gfx1103/flydsl-cache/), run inside
# the ROCm container:
#   ./cli-ai-podman.sh bash -lc 'bash platform/build_aotriton_tuning.sh'
set -euo pipefail

WORKDIR="${WORKDIR:-/work}"
SRC="$WORKDIR/build-gfx1103/src/aotriton-0.15b"
BUILD="$WORKDIR/build-gfx1103/build/aotriton-tuning"
PREFIX="$WORKDIR/build-gfx1103/install-tuning"
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

command -v cmake >/dev/null 2>&1 || apt-get install -y -qq cmake ninja-build
command -v ninja >/dev/null 2>&1 || apt-get install -y -qq ninja-build

FLYDSL_WHEEL="$(ls "$WORKDIR"/build-gfx1103/flydsl-cache/flydsl-*.whl 2>/dev/null | head -n 1)"
[[ -n "$FLYDSL_WHEEL" ]] || { echo "error: no FlyDSL wheel in build-gfx1103/flydsl-cache/ (build the stack first)" >&2; exit 1; }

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
