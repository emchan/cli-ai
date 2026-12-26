#!/usr/bin/env bash
# Does the confirmed ~10.6% TunableOp gain STACK on the adopted optimized
# stack (FRAMEPACK_COMPILE_HOT=1 + FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB=8192)?
#
# The earlier TunableOp prod A/B used the DEFAULT stack (no compile-hot /
# host-cache): base 103.6/105.1 vs tuned 93.0/93.7/92.8 s/it. The canonical
# optimized demo (fullprof-amd, 99.6 min) used the optimized stack (~95 s/it).
# This campaign A/Bs TunableOp ON TOP of the optimized stack to get the true
# combined headline. Same short recipe as run_tunableop_prod_ab.sh.
#
# Legs (interleaved to rule out drift):
#   opt-base    : COMPILE_HOT=1 HOST_CACHE_MB=8192            (no TunableOp)
#   opt-tunable : COMPILE_HOT=1 HOST_CACHE_MB=8192 + TunableOp (TUNING=0+CSV)
# Usage: run_tunableop_combined_ab.sh
set -u
cd "$(dirname "$0")/../.."
OUT="logs/perf/tunableop-combined-ab"
mkdir -p "$OUT"
CSV="/work/logs/perf/tunableop-prod12-%d.csv"
BASE_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 FRAMEPACK_COMPILE_HOT=1 FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB=8192"
TUN_ENV="PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=$CSV"
run_one() {
  local name="$1"; local extra="$2"
  local t0 dt logf s_it mp4 rc
  t0=$(date +%s)
  IMAGE=/work/beach_384.png \
    EXTRA_ENV="$BASE_ENV $extra" \
    PRESERVATION=20 STOP_AT=complete ARGS="--seconds 1.2 --steps 8 --no-teacache" \
    bash logs/perf/longtier_run.sh "$name" > "$OUT/$name-runner.log" 2>&1 < /dev/null
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  logf=$(ls -t "logs/perf/trials/longtier-$name/wedge-test.log" 2>/dev/null | head -1)
  mp4=$(ls -la "logs/perf/trials/longtier-$name/wedge-test.mp4" 2>/dev/null | awk '{print $5}')
  s_it=$(grep -oE "[0-9]+\.[0-9]+ ?s/it" "$logf" 2>/dev/null | awk '{s+=$1;n++} END {if(n)printf "%.2f (n=%d)", s/n, n; else printf "n/a"}')
  echo "$name rc=$rc wall=${dt}s s_it=${s_it} mp4_bytes=${mp4:-0}" | tee -a "$OUT/summary.txt"
}
: > "$OUT/summary.txt"
echo "tunableop combined A/B start $(date -Is)" | tee -a "$OUT/summary.txt"
run_one "opt-base"    ""
run_one "opt-tunable" "$TUN_ENV"
run_one "opt-base2"   ""
run_one "opt-tunable2" "$TUN_ENV"
echo "tunableop combined A/B done $(date -Is)" | tee -a "$OUT/summary.txt"
