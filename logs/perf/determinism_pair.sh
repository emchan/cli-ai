#!/usr/bin/env bash
# Two identical fixed-code runs (1 section, 8 steps, 384 px) to measure run-to-run variance.
cd "$(dirname "$0")/../.."
for L in detA detB; do
  IMAGE=/work/beach_384.png EXTRA_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1" \
    PRESERVATION=20 STOP_AT=complete ARGS="--seconds 1.2 --steps 8 --no-teacache" \
    bash logs/perf/longtier_run.sh $L > logs/perf/$L-run.log 2>&1 < /dev/null
done
echo "PAIR_DONE $(date -Is)"
