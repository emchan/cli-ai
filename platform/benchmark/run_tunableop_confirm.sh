#!/usr/bin/env bash
# Confirmatory runs for the TunableOp production gain found by
# run_tunableop_prod_ab.sh (base 103.59 vs clean 92.99 s/it, ~10%).
# Re-runs the CLEAN config (TUNING=0 + the already-tuned CSV, read-only)
# twice to confirm the ~10% step-time reduction is reproducible, plus one
# fresh BASE run to rule out GPU-state drift. CSV is not modified (TUNING=0).
# Usage: run_tunableop_confirm.sh
set -u
cd "$(dirname "$0")/../.."
OUT="logs/perf/tunableop-prod-ab"
mkdir -p "$OUT"
CSV="/work/logs/perf/tunableop-prod12-%d.csv"
run_one() {
  local name="$1"; local tunable_env="$2"
  local t0 dt logf s_it mp4 rc
  t0=$(date +%s)
  IMAGE=/work/beach_384.png \
    EXTRA_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 $tunable_env" \
    PRESERVATION=20 STOP_AT=complete ARGS="--seconds 1.2 --steps 8 --no-teacache" \
    bash logs/perf/longtier_run.sh "$name" > "$OUT/$name-runner.log" 2>&1 < /dev/null
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  logf=$(ls -t "logs/perf/trials/longtier-$name/wedge-test.log" 2>/dev/null | head -1)
  mp4=$(ls -la "logs/perf/trials/longtier-$name/wedge-test.mp4" 2>/dev/null | awk '{print $5}')
  s_it=$(grep -oE "[0-9]+\.[0-9]+ ?s/it" "$logf" 2>/dev/null | awk '{s+=$1;n++} END {if(n)printf "%.2f (n=%d)", s/n, n; else printf "n/a"}')
  echo "$name rc=$rc wall=${dt}s s_it=${s_it} mp4_bytes=${mp4:-0}" | tee -a "$OUT/confirm.txt"
}
echo "tunableop confirm start $(date -Is)" | tee "$OUT/confirm.txt"
run_one "tab-clean2" "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=$CSV"
run_one "tab-base2"  "PYTORCH_TUNABLEOP_ENABLED=0"
run_one "tab-clean3" "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=$CSV"
echo "tunableop confirm done $(date -Is)" | tee -a "$OUT/confirm.txt"
