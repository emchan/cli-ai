#!/usr/bin/env bash
# record-amd-perf.sh - sample AMD GPU performance counters to a CSV file.
#
# Usage:
#   ./record-amd-perf.sh [INTERVAL_S] [DURATION_S] [OUT_CSV] [PID]
#
# Defaults: 5 s interval, run until Ctrl-C, ./amd-perf-<timestamp>.csv,
# no per-process I/O columns unless PID is given.
# Example (sidecar during a demo trial, incl. process disk I/O):
#   ./platform/benchmark/record-amd-perf.sh 5 0 amd-perf-<cell>-trial<N>.csv <demo-pid> &
#
# Columns: timestamp,elapsed_s,gpu_util_pct,power_w,temp_edge_c,
#   sclk_mhz,mclk_mhz,fclk_mhz,socclk_mhz,gtt_used_b,gtt_delta_b,
#   gtt_total_b,vram_used_b,vram_total_b,mem_available_b,swap_free_b,
#   proc_read_b,proc_write_b
#
# Backend: one `rocm-smi --showuse --showpower --showtemp --showclocks`
# call per tick for aggregate GPU busy/power/temp/clocks, plus sysfs
# mem_info_* for GTT/VRAM bytes (the counters that matter on an APU:
# vis VRAM stays ~constant framebuffer usage while GTT carries the
# workload).
#
# Copy vs compute activity: this ROCm stack exposes no split SDMA/GFX
# utilisation counters (amd-smi metric usage is N/A on gfx1103,
# rocm-smi --showmetrics is unsupported for this device, and there is
# no debugfs in the container). Proxies recorded here:
#   gpu_util_pct  - aggregate busy (compute + DMA engines)
#   gtt_delta_b   - net GTT allocation change vs previous tick
#                   (swap-in/out churn proxy; gross copy volume is
#                   larger than the net delta within a tick)
#   proc_*_b      - cumulative process disk read/write bytes when PID
#                   is given (distinguishes disk I/O from DMA copies;
#                   SDMA copies themselves do not appear here)
# For copy-op share of runtime, post-process the CLI trace instead:
# sum dispatch_ms for aten.copy_*/aten._to_copy/aten.to.device ops
# over total op dispatch_ms in the run's trace jsonl
# (CLI_AI_TRACE=1), and compare against recorder gpu_util_pct.
set -euo pipefail

INTERVAL="${1:-5}"
DURATION="${2:-0}"
OUT="${3:-./amd-perf-$(date +%Y%m%d-%H%M%S).csv}"
PID="${4:-0}"

if ! command -v rocm-smi >/dev/null 2>&1; then
    echo "record-amd-perf: rocm-smi not found" >&2
    exit 1
fi

CARD_DEV=""
for d in /sys/class/drm/card[0-9]*; do
    if [[ -f "$d/device/mem_info_gtt_total" ]]; then
        CARD_DEV="$d/device"
        break
    fi
done
[[ -n "$CARD_DEV" ]] || { echo "record-amd-perf: no DRM card with mem_info_gtt_total found" >&2; exit 1; }

START=$(date +%s)
ROWS=0
PREV_GTT=""

cleanup() {
    echo "record-amd-perf: stopped after ${ROWS} samples -> $OUT"
    exit 0
}
trap cleanup INT TERM

printf 'timestamp,elapsed_s,gpu_util_pct,power_w,temp_edge_c,sclk_mhz,mclk_mhz,fclk_mhz,socclk_mhz,gtt_used_b,gtt_delta_b,gtt_total_b,vram_used_b,vram_total_b,mem_available_b,swap_free_b,proc_read_b,proc_write_b\n' > "$OUT"
echo "record-amd-perf: interval=${INTERVAL}s duration=${DURATION}s pid=${PID} card=${CARD_DEV} out=$OUT"

field() { # field <grep-pattern> <rocm-smi-output>
    printf '%s\n' "$2" | grep -m1 "$1" | sed 's/.*: //' | tr -d ' ' || true
}

clock_field() { # clock_field <sclk|mclk|fclk|socclk> <rocm-smi-output>
    printf '%s\n' "$2" | grep -m1 -E "^GPU\[[0-9]+\].*: $1 clock" | sed -n 's/.*(\([0-9][0-9]*\)Mhz.*/\1/p' || true
}

proc_io() { # proc_io <field-name>
    if [[ "$PID" != "0" && -r "/proc/$PID/io" ]]; then
        awk -v k="$1" '$1 == k":" {print $2}' "/proc/$PID/io" 2>/dev/null || true
    fi
}

while :; do
    ts="$(date -Iseconds)"
    elapsed=$(( $(date +%s) - START ))
    smi="$(rocm-smi --showuse --showpower --showtemp --showclocks 2>/dev/null || true)"
    util="$(field 'GPU use (%):' "$smi")"
    power="$(field 'Socket Graphics Package Power' "$smi")"
    temp="$(field 'Temperature (Sensor edge)' "$smi")"
    sclk="$(clock_field sclk "$smi")"
    mclk="$(clock_field mclk "$smi")"
    fclk="$(clock_field fclk "$smi")"
    socclk="$(clock_field socclk "$smi")"
    gtt_used="$(cat "$CARD_DEV/mem_info_gtt_used" 2>/dev/null || echo)"
    if [[ -n "$PREV_GTT" && -n "$gtt_used" ]]; then
        gtt_delta=$(( gtt_used - PREV_GTT ))
    else
        gtt_delta=""
    fi
    [[ -n "$gtt_used" ]] && PREV_GTT="$gtt_used"
    gtt_total="$(cat "$CARD_DEV/mem_info_gtt_total" 2>/dev/null || echo)"
    vram_used="$(cat "$CARD_DEV/mem_info_vis_vram_used" 2>/dev/null || echo)"
    vram_total="$(cat "$CARD_DEV/mem_info_vis_vram_total" 2>/dev/null || echo)"
    mem_avail="$(awk '/^MemAvailable:/ {print $2 * 1024}' /proc/meminfo)"
    swap_free="$(awk '/^SwapFree:/ {print $2 * 1024}' /proc/meminfo)"
    proc_read="$(proc_io read_bytes)"
    proc_write="$(proc_io write_bytes)"
    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$ts" "$elapsed" "$util" "$power" "$temp" "$sclk" "$mclk" "$fclk" "$socclk" \
        "$gtt_used" "$gtt_delta" "$gtt_total" "$vram_used" "$vram_total" \
        "$mem_avail" "$swap_free" "$proc_read" "$proc_write" >> "$OUT"
    ROWS=$((ROWS + 1))
    if [[ "$DURATION" -gt 0 && "$elapsed" -ge "$DURATION" ]]; then
        break
    fi
    sleep "$INTERVAL" &
    wait $! 2>/dev/null || true
done

echo "record-amd-perf: finished after ${ROWS} samples -> $OUT"
