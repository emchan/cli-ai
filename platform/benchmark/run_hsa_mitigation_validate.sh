#!/usr/bin/env bash
# Validate the end-of-run HSA hang mitigation (FRAMEPACK_EOR_SKIP_UNLOAD=1,
# default): repeated short production runs must exit cleanly, skip the
# exit-time unload, reclaim GTT, and produce valid mp4s.
# Usage: run_hsa_mitigation_validate.sh [N]
set -u
cd "$(dirname "$0")/../.."
N="${1:-3}"
OUT="logs/perf/hsa-hang-repro"
mkdir -p "$OUT"
gtt_used() {
  podman exec cli-ai bash -c 'cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | awk "{s+=\$1} END {printf \"%.2f\", s/2^30}"' 2>/dev/null || echo "?"
}
echo "mitigation validation start $(date -Is) N=$N gtt_before=$(gtt_used)GiB" | tee "$OUT/mitigation-validate.txt"
for i in $(seq 1 "$N"); do
  t0=$(date +%s)
  IMAGE=/work/beach_384.png EXTRA_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1" \
    PRESERVATION=20 STOP_AT=complete ARGS="--seconds 1.2 --steps 8 --no-teacache" \
    bash logs/perf/longtier_run.sh "hsa-mit-$i" > "$OUT/mit-$i-runner.log" 2>&1 < /dev/null
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  gtt_after="$(gtt_used)"
  logf=$(ls -t logs/perf/trials/longtier-hsa-mit-$i/wedge-test.log 2>/dev/null | head -1)
  mp4=$(ls -la logs/perf/trials/longtier-hsa-mit-$i/wedge-test.mp4 2>/dev/null | awk '{print $5}')
  unloaded=$(grep -c "Unloaded" "$logf" 2>/dev/null || echo 0)
  saved=$(grep -c "^Saved" "$logf" 2>/dev/null || echo 0)
  echo "mit-$i rc=$rc ${dt}s gtt_after=${gtt_after}GiB mp4_bytes=${mp4:-0} saved_lines=${saved} unload_lines=${unloaded} (expect 0 unload with mitigation)" | tee -a "$OUT/mitigation-validate.txt"
done
echo "mitigation validation done $(date -Is) gtt_end=$(gtt_used)GiB" | tee -a "$OUT/mitigation-validate.txt"
