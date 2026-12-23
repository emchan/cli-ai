#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# GPU/host metric sampler for demo timing runs (gfx1103).
# Usage: sampler.sh <outfile.csv> [interval_s] [max_samples]
# Columns: epoch,elapsed_s,gpu_busy_pct,sclk_mhz,mclk_mhz,vram_used_mib,
#          gtt_used_mib,ram_used_mib,ram_avail_mib
set -u
OUT="${1:?usage: sampler.sh outfile.csv [interval_s] [max_samples]}"
IV="${2:-2}"
MAX="${3:-0}"   # 0 = until killed
D=/sys/class/drm/${GPU_CARD}/device

cur() { # current dpm level frequency in MHz (line ending with *)
  local f="$1" v
  v="$(awk '/\*/{print $2; exit}' "$f" 2>/dev/null)"
  echo "${v:-0}" | tr -d 'Mh z' | sed 's/Mhz//'
}

if [[ ! -s "$OUT" ]]; then
  echo "epoch,elapsed_s,gpu_busy_pct,sclk_mhz,mclk_mhz,vram_used_mib,gtt_used_mib,ram_used_mib,ram_avail_mib" > "$OUT"
fi
START="${START_EPOCH:-$(date +%s)}"
n=0
while :; do
  ep="$(date +%s)"
  el=$(( ep - START ))
  busy="$(cat "$D/gpu_busy_percent" 2>/dev/null || echo -1)"
  sclk="$(cur "$D/pp_dpm_sclk")"
  mclk="$(cur "$D/pp_dpm_mclk")"
  vram=$(( $(cat "$D/mem_info_vram_used" 2>/dev/null || echo 0) / 1048576 ))
  gtt=$(( $(cat "$D/mem_info_gtt_used" 2>/dev/null || echo 0) / 1048576 ))
  read -r ram_used ram_avail <<< "$(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{printf "%d %d", (t-a)/1024, a/1024}' /proc/meminfo)"
  echo "$ep,$el,$busy,$sclk,$mclk,$vram,$gtt,$ram_used,$ram_avail" >> "$OUT"
  n=$((n+1))
  [[ "$MAX" -gt 0 && "$n" -ge "$MAX" ]] && break
  sleep "$IV"
done
