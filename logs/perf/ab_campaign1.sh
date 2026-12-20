#!/usr/bin/env bash
# Post-MEC-fix optimization A/B campaign, phase 1 (2026-12-19).
# Sequential, GPU-exclusive, era step-6 methodology (stop at Sampling 6/25).
#   1. pres20  - same-boot baseline (demo default)
#   2. pres10  - preservation sweep
#   3. pres0   - preservation sweep (wedge-era "rejected" candidate)
#   4. chunkgpu - FRAMEPACK_ATTENTION_CHUNKED=gpu retry (was 0/5 pre-fix)
#   5. dynswap - FRAMEPACK_DYNAMIC_SWAP_CACHE=1 production trial (attempt 9
#                wedged during the bulk copy pre-fix)
# All in flash config (demo defaults: exp=1 + FLASH_LONGSEQ=1).
set -u
cd "$(dirname "$0")/../.."
BASE_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1"

run() {
  local label="$1" pres="$2" extra="$3"
  echo "=== $(date -Is) START $label pres=$pres extra=[$extra]"
  EXTRA_ENV="$BASE_ENV $extra" PRESERVATION="$pres" \
    bash logs/crashdumps/trial_wedge_capture.sh "$label"
  echo "=== $(date -Is) END $label rc=$?"
}

run pres20   20 ""
run pres10   10 ""
run pres0     0 ""
run chunkgpu 20 "FRAMEPACK_ATTENTION_CHUNKED=gpu"
run dynswap  20 "FRAMEPACK_DYNAMIC_SWAP_CACHE=1"
echo "=== ALL TRIALS DONE $(date -Is)"
