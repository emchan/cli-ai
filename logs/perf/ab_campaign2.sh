#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# Optimization retest battery, phase 2 (original 2026-12-19, reconstructed
# 2026-12-20 from logs/perf/ab-campaign2.log after the ext4/git corruption
# event that destroyed the original script).
#
# Sequential, GPU-exclusive, era step-6 methodology (stop at Sampling 6/25).
# Flash config throughout (demo defaults: exp=1 + FLASH_LONGSEQ=1).
#
# Usage:
#   bash logs/perf/ab_campaign2.sh [rerun|all]
#
#   rerun (default) - the ordered re-run of the trials the corrupted run
#                     left invalid/missing, footprint-descending, one boot:
#                       1. dynswap           (clean KFD state, biggest)
#                       2. release           (FRAMEPACK_EMPTY_CACHE_MODE=release)
#                       3. auto              (chunked-attention auto route)
#                       4. emptycoff-confirm (per-block empty_cache hooks off)
#   all             - the full 7-trial battery of the original campaign:
#                       pres20, pres0, dynswap, condsfirst, emptycoff,
#                       release, auto
#
# GTT hygiene (56 GiB budget rules, GFX1103.md): inherited TERM leaks
# compound between trials; abort/skip a trial if inherited GTT > 40 GiB and
# reboot first (KFD phantom counters are invisible to sysfs, so one big
# footprint trial per boot, big trials first).
set -u
cd "$(dirname "$0")/../.."
MODE="${1:-rerun}"
BASE_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1"
GTT_LIMIT_GIB=40

gtt_gib() {
  local p b
  for p in /sys/class/drm/${GPU_CARD}/device/mem_info_gtt_used \
           /sys/class/drm/card0/device/mem_info_gtt_used; do
    if [ -r "$p" ]; then
      b="$(cat "$p")"
      echo $(( b / 1024 / 1024 / 1024 ))
      return 0
    fi
  done
  echo 0
}

run() {
  local label="$1" pres="$2" extra="$3"
  local gtt
  gtt="$(gtt_gib)"
  echo "=== $(date -Is) START $label pres=$pres extra=[$extra] gtt_inherited=${gtt}GiB"
  if [ "$gtt" -gt "$GTT_LIMIT_GIB" ]; then
    echo "=== $(date -Is) SKIP $label gtt_inherited=${gtt}GiB > ${GTT_LIMIT_GIB}GiB - reboot before this trial"
    return 1
  fi
  EXTRA_ENV="$BASE_ENV $extra" PRESERVATION="$pres" \
    bash logs/crashdumps/trial_wedge_capture.sh "$label"
  echo "=== $(date -Is) END $label rc=$?"
}

case "$MODE" in
  rerun)
    run dynswap           20 "FRAMEPACK_DYNAMIC_SWAP_CACHE=1"
    run release           20 "FRAMEPACK_EMPTY_CACHE_MODE=release"
    run auto              20 "FRAMEPACK_ATTENTION_CHUNKED=auto"
    run emptycoff-confirm 20 "FRAMEPACK_EMPTY_CACHE=0"
    ;;
  all)
    run pres20            20 ""
    run pres0              0 ""
    run dynswap           20 "FRAMEPACK_DYNAMIC_SWAP_CACHE=1"
    run condsfirst        20 "FRAMEPACK_LOAD_ORDER=conds_first"
    run emptycoff         20 "FRAMEPACK_EMPTY_CACHE=0"
    run release           20 "FRAMEPACK_EMPTY_CACHE_MODE=release"
    run auto              20 "FRAMEPACK_ATTENTION_CHUNKED=auto"
    ;;
  *)
    echo "usage: $0 [rerun|all]" >&2
    exit 2
    ;;
esac
echo "=== ALL CAMPAIGN2 TRIALS DONE $(date -Is)"
