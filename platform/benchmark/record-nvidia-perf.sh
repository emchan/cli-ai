#!/usr/bin/env bash
# record-nvidia-perf.sh - sample NVIDIA GPU + CPU + power counters to a CSV file.
#
# Usage:
#   ./record-nvidia-perf.sh [INTERVAL_S] [DURATION_S] [OUT_CSV] [PID]
#
# Defaults: 5 s interval, run until Ctrl-C, ./nvidia-perf-<timestamp>.csv,
# no per-process columns unless PID is given.
# Example (sidecar during a demo trial, incl. process CPU + disk I/O):
#   ./platform/benchmark/record-nvidia-perf.sh 5 0 nvidia-perf.csv <python-pid> &
#
# Columns (the first 18 match platform/benchmark/record-amd-perf.sh so
# platform/analyze_profile_run.py reads either CSV; the remaining columns are
# NVIDIA/CPU extras):
#   timestamp,elapsed_s,gpu_util_pct,power_w,temp_edge_c,
#   sclk_mhz,mclk_mhz,fclk_mhz,socclk_mhz,gtt_used_b,gtt_delta_b,
#   gtt_total_b,vram_used_b,vram_total_b,mem_available_b,swap_free_b,
#   proc_read_b,proc_write_b,
#   cpu_util_pct,cpu_freq_mhz,proc_cpu_pct,gpu_mem_util_pct,pstate
#
# Backend: one `nvidia-smi` query per tick for GPU utilisation, power,
# temperature, SM/memory/graphics clocks, VRAM used/total, memory-controller
# utilisation and performance state, plus /proc/stat for aggregate CPU
# utilisation, /proc/cpuinfo for CPU frequency, /proc/meminfo for host
# MemAvailable/SwapFree, and /proc/<PID>/{io,stat} for the sampled process.
# There is no GTT on a discrete NVIDIA GPU: gtt_* stay empty and VRAM is
# reported in vram_used_b/vram_total_b.
set -euo pipefail

INTERVAL="${1:-5}"
DURATION="${2:-0}"
OUT="${3:-./nvidia-perf-$(date +%Y%m%d-%H%M%S).csv}"
PID="${4:-0}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "record-nvidia-perf: nvidia-smi not found" >&2
    exit 1
fi
if ! nvidia-smi -L >/dev/null 2>&1; then
    echo "record-nvidia-perf: nvidia-smi unable to talk to the GPU" >&2
    exit 1
fi

CLK_TCK="$(getconf CLK_TCK)"
START="$(date +%s)"
ROWS=0
PREV_CPU_TOTAL=""
PREV_CPU_IDLE=""
PREV_PROC_TICKS=""
PREV_PROC_TS=""

printf 'timestamp,elapsed_s,gpu_util_pct,power_w,temp_edge_c,sclk_mhz,mclk_mhz,fclk_mhz,socclk_mhz,gtt_used_b,gtt_delta_b,gtt_total_b,vram_used_b,vram_total_b,mem_available_b,swap_free_b,proc_read_b,proc_write_b,cpu_util_pct,cpu_freq_mhz,proc_cpu_pct,gpu_mem_util_pct,pstate,power_instant_w,power_limit_w,temp_mem_c,throttle_reasons_active,fan_pct,pcie_link_gen,pcie_link_width,sclk_video_mhz,cpu_freq_sysfs_mhz,proc_rss_kb,loadavg1,loadavg5,loadavg15\n' > "$OUT"
echo "record-nvidia-perf: interval=${INTERVAL}s duration=${DURATION}s pid=${PID} out=$OUT"

clean_port() { # strip units/spaces; N/A -> empty
    printf '%s' "$1" | tr -d ' ' | sed -E 's/^\[?N\/A\]?$//; s/^\[Not Supported\]$//'
}

cpu_stat() {
    awk '/^cpu / {t=0; for(i=2;i<=9;i++) t+=$i; printf "%s %s\n", t, $5+$6}' /proc/stat
}

cpu_freq() {
    # average current CPU MHz across logical CPUs (from /proc/cpuinfo)
    awk -F: '/^cpu MHz/ {s+=$2; n++} END {if (n) printf "%.0f", s/n; else printf ""}' /proc/cpuinfo
}

proc_io() { # proc_io <field-name>
    if [[ "$PID" != "0" && -r "/proc/$PID/io" ]]; then
        awk -v k="$1" '$1 == k":" {print $2}' "/proc/$PID/io" 2>/dev/null || true
    fi
}

proc_ticks() {
    if [[ "$PID" != "0" && -r "/proc/$PID/stat" ]]; then
        awk '{print $14+$15}' "/proc/$PID/stat" 2>/dev/null || true
    fi
}

while :; do
    TS="$(date -Iseconds)"
    NOW="$(date +%s)"
    ELAPSED=$(( NOW - START ))

    smi="$(nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu,clocks.current.sm,clocks.current.memory,clocks.current.graphics,memory.used,memory.total,utilization.memory,pstate,power.draw.instant,power.limit,temperature.memory,clocks_throttle_reasons.active,fan.speed,pcie.link.gen.current,pcie.link.width.current,clocks.current.video --format=csv,noheader,nounits 2>/dev/null | head -n1 || true)"
    IFS=',' read -r g_util g_power g_temp g_sm g_memclk g_gfx g_mem g_memtot g_memutil g_pstate g_powinst g_powlim g_tempmem g_throttle g_fan g_pciegen g_pciewid g_vidclk <<< "$smi"
    g_util="$(clean_port "${g_util:-}")"
    g_power="$(clean_port "${g_power:-}")"
    g_temp="$(clean_port "${g_temp:-}")"
    g_sm="$(clean_port "${g_sm:-}")"
    g_memclk="$(clean_port "${g_memclk:-}")"
    g_gfx="$(clean_port "${g_gfx:-}")"
    g_mem="$(clean_port "${g_mem:-}")"
    g_memtot="$(clean_port "${g_memtot:-}")"
    g_memutil="$(clean_port "${g_memutil:-}")"
    g_pstate="$(clean_port "${g_pstate:-}")"
    g_powinst="$(clean_port "${g_powinst:-}")"; g_powlim="$(clean_port "${g_powlim:-}")"
    g_tempmem="$(clean_port "${g_tempmem:-}")"; g_throttle="$(clean_port "${g_throttle:-}")"
    g_fan="$(clean_port "${g_fan:-}")"; g_pciegen="$(clean_port "${g_pciegen:-}")"
    g_pciewid="$(clean_port "${g_pciewid:-}")"; g_vidclk="$(clean_port "${g_vidclk:-}")"
    cpu_mhz_sysfs="$(for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq; do cat "$c" 2>/dev/null; done | awk '{s+=$1;n++} END {if(n) printf "%.0f", s/n/1000}')"
    proc_rss=""; [[ "$PID" != "0" && -r "/proc/$PID/status" ]] && proc_rss="$(awk '/^VmRSS:/ {print $2}' "/proc/$PID/status")"
    la1="$(awk '{print $1}' /proc/loadavg 2>/dev/null)"; la5="$(awk '{print $2}' /proc/loadavg 2>/dev/null)"; la15="$(awk '{print $3}' /proc/loadavg 2>/dev/null)"
    vram_used=""
    vram_total=""
    [[ -n "$g_mem" ]] && vram_used=$(( g_mem * 1048576 ))
    [[ -n "$g_memtot" ]] && vram_total=$(( g_memtot * 1048576 ))

    read -r cpu_total cpu_idle <<< "$(cpu_stat)"
    cpu_util=""
    if [[ -n "$PREV_CPU_TOTAL" && "$cpu_total" -gt "$PREV_CPU_TOTAL" ]]; then
        dt=$(( cpu_total - PREV_CPU_TOTAL ))
        di=$(( cpu_idle - PREV_CPU_IDLE ))
        cpu_util=$(( 100 * (dt - di) / dt ))
    fi
    PREV_CPU_TOTAL="$cpu_total"
    PREV_CPU_IDLE="$cpu_idle"
    cpu_mhz="$(cpu_freq)"

    proc_ticks_now="$(proc_ticks)"
    proc_cpu=""
    if [[ -n "$proc_ticks_now" && -n "$PREV_PROC_TICKS" && "$NOW" -gt "${PREV_PROC_TS:-0}" ]]; then
        dticks=$(( proc_ticks_now - PREV_PROC_TICKS ))
        dt=$(( NOW - PREV_PROC_TS ))
        proc_cpu=$(awk -v dt="$dticks" -v sec="$dt" -v hz="$CLK_TCK" 'BEGIN {printf "%.1f", 100.0*dt/(sec*hz)}')
    fi
    PREV_PROC_TICKS="$proc_ticks_now"
    PREV_PROC_TS="$NOW"

    mem_avail="$(awk '/^MemAvailable:/ {print $2 * 1024}' /proc/meminfo)"
    swap_free="$(awk '/^SwapFree:/ {print $2 * 1024}' /proc/meminfo)"
    proc_read="$(proc_io read_bytes)"
    proc_write="$(proc_io write_bytes)"

    printf '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$TS" "$ELAPSED" "$g_util" "$g_power" "$g_temp" "$g_sm" "$g_memclk" "$g_gfx" "" \
        "" "" "" "$vram_used" "$vram_total" \
        "$mem_avail" "$swap_free" "$proc_read" "$proc_write" \
        "$cpu_util" "$cpu_mhz" "$proc_cpu" "$g_memutil" "$g_pstate" \
        "$g_powinst" "$g_powlim" "$g_tempmem" "$g_throttle" "$g_fan" "$g_pciegen" "$g_pciewid" "$g_vidclk" "$cpu_mhz_sysfs" "$proc_rss" "${la1:-}" "${la5:-}" "${la15:-}" >> "$OUT"
    ROWS=$(( ROWS + 1 ))
    if [[ "$DURATION" -gt 0 && "$ELAPSED" -ge "$DURATION" ]]; then
        break
    fi
    sleep "$INTERVAL" &
    wait $! 2>/dev/null || true
done

echo "record-nvidia-perf: finished after ${ROWS} samples -> $OUT"
