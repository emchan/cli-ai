#!/usr/bin/env bash
# Verify the TunableOp results CSV is a persistent tuning cache:
# re-run the TUNE config (TUNING=1 + the already-tuned prod CSV). If the
# source behavior holds (ReadFile at init -> Lookup hit -> skip re-tune),
# this run should be fast (~93 s/it, like the clean leg) and the CSV should
# NOT grow (append-only writes happen only for newly-tuned shapes).
# Usage: run_tunableop_cache_verify.sh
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
  echo "$name rc=$rc wall=${dt}s s_it=${s_it} mp4_bytes=${mp4:-0}" | tee -a "$OUT/cache-verify.txt"
}
echo "tunableop cache-verify start $(date -Is)" | tee "$OUT/cache-verify.txt"
echo "csv_before: $(podman exec cli-ai bash -c 'grep -c GemmTunableOp /work/logs/perf/tunableop-prod12-0.csv' 2>/dev/null) GemmTunableOp entries" | tee -a "$OUT/cache-verify.txt"
run_one "tab-cachetune" "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 PYTORCH_TUNABLEOP_FILENAME=$CSV PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS=3000 PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS=100"
echo "csv_after: $(podman exec cli-ai bash -c 'grep -c GemmTunableOp /work/logs/perf/tunableop-prod12-0.csv' 2>/dev/null) GemmTunableOp entries" | tee -a "$OUT/cache-verify.txt"
echo "tunableop cache-verify done $(date -Is)" | tee -a "$OUT/cache-verify.txt"
