#!/usr/bin/env bash
# VAE-resident (#8/11) A/B: 2-section run, stop at section-2 start marker so
# the wall time includes the section-1 transition (offload + VAE load + decode
# + save) which is what FRAMEPACK_VAE_RESIDENT=1 changes.
# Leg 1 = baseline (flag off), leg 2 = resident (flag on).
set -u
cd "$(dirname "$0")/../.."
STEP_N="${STEP_N:-4}"
for leg in off on; do
  ENV_EXTRA="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1"
  [ "$leg" = on ] && ENV_EXTRA="$ENV_EXTRA FRAMEPACK_VAE_RESIDENT=1"
  START=$(date +%s)
  EXTRA_ENV="$ENV_EXTRA" PRESERVATION=20 STOP_AT="is_last_section = True" \
    ARGS="--seconds 2.4 --steps $STEP_N --no-teacache" \
    bash logs/perf/longtier_run.sh "vaeres-$leg" > "logs/perf/vaeres-$leg-run.log" 2>&1 < /dev/null
  echo "leg=$leg wall=$(( $(date +%s) - START ))s rc=$?"
done
echo "VAERES_DONE $(date -Is)"
