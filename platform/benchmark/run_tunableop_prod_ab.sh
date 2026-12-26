#!/usr/bin/env bash
# Production A/B for PyTorch TunableOp on the short FramePack recipe.
# Three configs, same recipe (beach_384.png, 1.2 s, 8 steps, no-teacache,
# pres 20), run sequentially on the idle GPU:
#   base  : PYTORCH_TUNABLEOP_ENABLED=0            (fresh same-session baseline)
#   tune  : TUNING=1 + FILENAME                    (tunes every prod shape, writes CSV)
#   clean : TUNING=0 + FILENAME                     (loads the tuned CSV, no tuning overhead)
# Compares wall time + per-step s/it. The clean leg vs base is the end-to-end
# TunableOp effect; the tune leg shows the one-time tuning cost.
# Usage: run_tunableop_prod_ab.sh
set -u
cd "$(dirname "$0")/../.."
OUT="logs/perf/tunableop-prod-ab"
mkdir -p "$OUT"
CSV="/work/logs/perf/tunableop-prod12-%d.csv"   # %d -> device ordinal (TunableOp)
gtt_used() {
  podman exec cli-ai bash -c 'cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | awk "{s+=\$1} END {printf \"%.2f\", s/2^30}"' 2>/dev/null || echo "?"
}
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
  # per-step s/it: the CLI logs "X.XX s/it" style lines; grab mean if present.
  s_it=$(grep -oE "[0-9]+\.[0-9]+ ?s/it" "$logf" 2>/dev/null | awk '{s+=$1;n++} END {if(n)printf "%.2f (n=%d)", s/n, n; else printf "n/a"}')
  echo "$name rc=$rc wall=${dt}s s_it=${s_it} mp4_bytes=${mp4:-0} gtt=$(gtt_used)GiB" | tee -a "$OUT/summary.txt"
}
: > "$OUT/summary.txt"
echo "tunableop prod A/B start $(date -Is) gtt=$(gtt_used)GiB" | tee -a "$OUT/summary.txt"
rm -f /tmp/tunableop-prod12-0.csv
podman exec cli-ai bash -c 'rm -f /work/logs/perf/tunableop-prod12-0.csv' 2>/dev/null
run_one "tab-base"  "PYTORCH_TUNABLEOP_ENABLED=0"
run_one "tab-tune"  "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 PYTORCH_TUNABLEOP_FILENAME=$CSV PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS=3000 PYTORCH_TUNABLEOP_MAX_TUNING_ITERATIONS=100"
run_one "tab-clean" "PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME=$CSV"
echo "tunableop prod A/B done $(date -Is)" | tee -a "$OUT/summary.txt"
podman exec cli-ai bash -c 'wc -l /work/logs/perf/tunableop-prod12-0.csv 2>/dev/null; grep -c GemmTunableOp /work/logs/perf/tunableop-prod12-0.csv 2>/dev/null' 2>/dev/null | tee -a "$OUT/summary.txt"
