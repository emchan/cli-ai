#!/usr/bin/env bash
# md5-gated tuned-vs-stock AOTriton bench protocol for
# platform/benchmark/bench_tuned_prod_shapes.py (whose docstring spells out
# the swap discipline: torch resolves libaotriton via RPATH from install/lib,
# so the tuned lib must be physically swapped in; ALWAYS restore + md5-verify).
#
# Usage (AFTER the postdemo chain finished the tuning build; GPU must be idle):
#   bash platform/bench_tuning_swap.sh           # stock leg -> swap -> tuned leg -> restore+md5
#   bash platform/bench_tuning_swap.sh --restore # safety: put the stock lib back if a run died mid-swap
#
# Production baseline md5 for the 2026-12-20 rebuild:
#   3eb993e17be61af0a765e67d755d3d78
set -euo pipefail
cd /home/opencode/cli-ai

STOCK_MD5="3eb993e17be61af0a765e67d755d3d78"
LIBDIR="build-gfx1103/install/lib"
TUNED="build-gfx1103/install-tuning/lib"
STOCK_LIB="$LIBDIR/libaotriton_v2.so.0.15.0"
STOCK_BAK="$LIBDIR/.stock-libaotriton_v2.so.0.15.0"
STOCK_IMG="$LIBDIR/aotriton.images"
STOCK_IMG_BAK="$LIBDIR/.stock-aotriton.images"
OUTDIR="logs/perf"

md5_of() { md5sum "$1" | cut -d' ' -f1; }

restore_stock() {
  [ -f "$STOCK_BAK" ] || { echo "restore: no backup at $STOCK_BAK"; return 1; }
  mv -f "$STOCK_BAK" "$STOCK_LIB"
  if [ -d "$STOCK_IMG_BAK" ] || [ -L "$STOCK_IMG_BAK" ]; then
    rm -rf "$STOCK_IMG"
    mv "$STOCK_IMG_BAK" "$STOCK_IMG"
  fi
  # keep the 0.13 SONAME shim consistent with the (restored) production lib
  [ -e "$LIBDIR/libaotriton_v2.so.0.15.0" ] && ln -sf libaotriton_v2.so.0.15.0 "$LIBDIR/libaotriton_v2.so.0.13.0"
  local now; now="$(md5_of "$STOCK_LIB")"
  if [ "$now" = "$STOCK_MD5" ]; then echo "RESTORE OK: md5=$now"; return 0; fi
  echo "RESTORE FAIL: md5=$now expected=$STOCK_MD5 - MANUAL FIX REQUIRED"; return 1
}

if [ "${1:-}" = "--restore" ]; then
  restore_stock; exit $?
fi

SWAPPED=0
on_exit() {
  rc=$?
  if [ "$SWAPPED" = "1" ]; then
    echo "=== cleanup: interrupted/failed run detected - restoring stock lib ==="
    restore_stock || true
  fi
  echo "bench_tuning_swap EXIT rc=$rc"
}
trap on_exit EXIT

[ -f "$STOCK_LIB" ] || { echo "stock lib missing: $STOCK_LIB"; exit 1; }
now="$(md5_of "$STOCK_LIB")"
[ "$now" = "$STOCK_MD5" ] || { echo "stock md5=$now expected=$STOCK_MD5 - refusing to start (restore first: --restore)"; exit 1; }
[ -f "$TUNED/libaotriton_v2.so.0.15.0" ] || { echo "tuned lib missing: $TUNED/libaotriton_v2.so.0.15.0 (run build_aotriton_tuning.sh first)"; exit 1; }

run_bench() {  # $1 = tag
  echo "=== bench leg: $1 @ $(date -Is) ==="
  ./cli-ai-podman.sh bash -lc "cd /work && /work/build-gfx1103/torch-venv/bin/python /work/platform/benchmark/bench_tuned_prod_shapes.py" \
    | tee "$OUTDIR/tuned-bench-$1.jsonl"
}

echo "=== leg 1/2: STOCK (production lib, md5 $STOCK_MD5) ==="
run_bench stock

echo "=== swap in tuned lib + images ==="
mv "$STOCK_LIB" "$STOCK_BAK"
cp -a "$TUNED/libaotriton_v2.so.0.15.0" "$STOCK_LIB"
ln -sf libaotriton_v2.so.0.15.0 "$LIBDIR/libaotriton_v2.so.0.13.0"   # SONAME shim (torch wants .0.13.0)
if [ -e "$TUNED/aotriton.images" ]; then
  mv "$STOCK_IMG" "$STOCK_IMG_BAK"
  if [ -L "$TUNED/aotriton.images" ]; then
    cp -P "$TUNED/aotriton.images" "$STOCK_IMG"
    target="$(readlink "$STOCK_IMG")"
    case "$target" in /*) ;; *) ln -sfn "$target" "$STOCK_IMG";; esac
  else
    cp -a "$TUNED/aotriton.images" "$STOCK_IMG"
  fi
else
  echo "WARN: no tuned aotriton.images in $TUNED - tuned leg may lack kernels"
fi
SWAPPED=1
echo "swapped: $(md5_of "$STOCK_LIB") (tuned expected != stock)"

echo "=== leg 2/2: TUNED ==="
run_bench tuned

echo "=== restore + md5 gate ==="
SWAPPED=0
restore_stock
echo "BENCH_PROTOCOL_DONE"
