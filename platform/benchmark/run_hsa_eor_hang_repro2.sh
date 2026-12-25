#!/usr/bin/env bash
# Extended-matrix variant of run_hsa_eor_hang_repro.sh: adds the
# HSA_TOOLS_DISABLE_REGISTER=1 config (workaround for the ROCr 7.2.x
# AsyncEventsLoop busy-spin class, rocm-systems#7860 / TheRock#9283 -
# librocprofiler-sdk appeared in the native stack of the production hang).
# Usage: run_hsa_eor_hang_repro2.sh [MODE] [TRIALS] [ITERS] [GB]
set -u
cd "$(dirname "$0")/../.."
MODE="${1:-all}"
TRIALS="${2:-8}"
ITERS="${3:-60}"
GB="${4:-4}"
OUT="logs/perf/hsa-hang-repro"
STAMP="$(date +%Y%m%d-%H%M%S)"
SUMMARY="$OUT/summary2-$STAMP.txt"
mkdir -p "$OUT/evidence"

gtt_used() {
  podman exec cli-ai bash -c 'cat /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | awk "{s+=\$1} END {printf \"%.2f\", s/2^30}"' 2>/dev/null || echo "?"
}

run_trial() {
  local cfg="$1" mode="$2" trial="$3" extra_env="$4" iters="$5" gb="$6"
  local label="${cfg}-${mode}-t${trial}"
  local logf="$OUT/${label}.log"
  local t0 gtt_before gtt_after rc
  gtt_before="$(gtt_used)"
  t0=$(date +%s)
  # shellcheck disable=SC2086
  podman exec -e REPRO_LABEL="$label" cli-ai \
    bash -lc "env $extra_env /work/build-gfx1103/torch-venv/bin/python3 \
      /work/platform/benchmark/repro_hsa_eor_hang.py \
      --mode $mode --iters $iters --gb $gb --timeout 120 \
      --evidence-dir /work/$OUT/evidence --label $label --verbose" \
    > "$logf" 2>&1
  rc=$?
  local dt=$(( $(date +%s) - t0 ))
  gtt_after="$(gtt_used)"
  local verdict="OK"
  [ "$rc" -eq 42 ] && verdict="HANG(watchdog)"
  [ "$rc" -ne 0 ] && [ "$rc" -ne 42 ] && verdict="FAIL(rc=$rc)"
  echo "$STAMP $label mode=$mode iters=$iters gb=$gb rc=$rc verdict=$verdict ${dt}s gtt_before=${gtt_before}GiB gtt_after=${gtt_after}GiB" | tee -a "$SUMMARY"
}

configs=("base:" "sdma0:HSA_ENABLE_SDMA=0" "queues1:GPU_MAX_HW_QUEUES=1" "tools0:HSA_TOOLS_DISABLE_REGISTER=1" "sdma0_tools0:HSA_ENABLE_SDMA=0 HSA_TOOLS_DISABLE_REGISTER=1")

modes_to_run=()
case "$MODE" in
  all) modes_to_run=(storm gtt eor) ;;
  *)   modes_to_run=("$MODE") ;;
esac

echo "repro campaign2 $STAMP: modes=${modes_to_run[*]} trials=$TRIALS iters=$ITERS gb=$GB" | tee "$SUMMARY"
for mode in "${modes_to_run[@]}"; do
  local_gb="$GB"
  [ "$mode" = "gtt" ] && [ "$GB" -lt 16 ] && local_gb=24
  iters="$ITERS"
  [ "$mode" = "eor" ] && iters=$(( TRIALS * 2 ))
  for cfg in "${configs[@]}"; do
    name="${cfg%%:*}"; env="${cfg#*:}"
    for t in $(seq 1 "$TRIALS"); do
      run_trial "$name" "$mode" "$t" "$env" "$iters" "$local_gb"
    done
  done
done
echo "CAMPAIGN2_DONE $STAMP $(date -Is)" | tee -a "$SUMMARY"
