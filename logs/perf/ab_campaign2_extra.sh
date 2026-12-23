#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# Follow-up tests (2026-12-20, after campaign ② rerun attempt 3) - the items
# attempt 3 left open:
#   1. pres20        same-boot baseline attempt 3 never ran
#   2. release-retest  attempt 3 showed the zero-work burst artifact (04:24)
#   3. dynswap-pres10  does dynswap fit with less --gpu-memory-preservation?
#   4. dynswap-pres0   same, floor case (attempt 3 OOM'd at pres=20: 37.19
#                      GiB torch + 20 preservation > 56 GiB budget)
# Fresh boot required (GTT baseline ~38 MiB); GTT hygiene: skip >40 GiB.
# Runs detached so an OpenCode restart cannot kill it.
set -u
cd "$(dirname "$0")/../.."
BASE_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1"
GTT_LIMIT_GIB=40

gtt_gib() {
  local p b
  for p in /sys/class/drm/${GPU_CARD}/device/mem_info_gtt_used \
           /sys/class/drm/card0/device/mem_info_gtt_used; do
    [ -r "$p" ] && { b="$(cat "$p")"; echo $(( b / 1024 / 1024 / 1024 )); return 0; }
  done
  echo 0
}

run() {
  local label="$1" pres="$2" extra="$3" gtt
  gtt="$(gtt_gib)"
  echo "=== $(date -Is) START $label pres=$pres extra=[$extra] gtt_inherited=${gtt}GiB"
  if [ "$gtt" -gt "$GTT_LIMIT_GIB" ]; then
    echo "=== $(date -Is) SKIP $label gtt_inherited=${gtt}GiB > ${GTT_LIMIT_GIB}GiB"
    return 1
  fi
  EXTRA_ENV="$BASE_ENV $extra" PRESERVATION="$pres" \
    bash logs/crashdumps/trial_wedge_capture.sh "$label"
  echo "=== $(date -Is) END $label rc=$?"
}

run pres20          20 ""
run release-retest  20 "FRAMEPACK_EMPTY_CACHE_MODE=release"
run dynswap-pres10  10 "FRAMEPACK_DYNAMIC_SWAP_CACHE=1"
run dynswap-pres0    0 "FRAMEPACK_DYNAMIC_SWAP_CACHE=1"
echo "=== ALL EXTRA TRIALS DONE $(date -Is)"
