#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# Long-tier battery (2026-12-21) - the recorded follow-ups from the campaign ②
# long tier (learnings/GFX1103.md: queued after quick tier):
#   ① FRAMEPACK_VAE_RESIDENT=1 2-section run  (gate implemented, never run)
#   ② TeaCache 0.20 FULL run + PSNR vs the final demo mp4 (needs the mp4;
#      ~4 h on its own - MODE=all)
#   ③ structural section A/B: latent-window-size 13 vs 7 vs default 9
#      (step-6 timing; default-9 reference = pres20 17:34 from the battery)
#   ④ stable-audio warm-run timing - SKIPPED unless its weights/entry point
#      are provisioned (packages/stable-audio-3, weights NOT re-downloaded
#      after the reinstall)
#
# Usage:
#   bash logs/perf/longtier_battery.sh          # short tier: ① + ③ (GPU, ~1.5 h)
#   MODE=all bash logs/perf/longtier_battery.sh # + ② full TeaCache run (~4 h)
#
# Requires: fresh-ish boot, GPU idle, GTT baseline (~40 MiB), 32G swap.
set -u
cd "$(dirname "$0")/../.."
MODE="${MODE:-short}"
BASE_ENV="TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1"
GTT_LIMIT_GIB=40

gtt_gib() {
  local p b
  for p in /sys/class/drm/${GPU_CARD}/device/mem_info_gtt_used; do
    [ -r "$p" ] && { b="$(cat "$p")"; echo $(( b / 1024 / 1024 / 1024 )); return 0; }
  done
  echo 0
}

run() {  # label stop args extra pres
  local label="$1" stop="$2" args="$3" extra="$4" pres="$5" gtt
  gtt="$(gtt_gib)"
  echo "=== $(date -Is) START $label stop=[$stop] args=[$args] extra=[$extra] gtt=${gtt}GiB"
  if [ "$gtt" -gt "$GTT_LIMIT_GIB" ]; then
    echo "=== $(date -Is) SKIP $label gtt=${gtt}GiB > ${GTT_LIMIT_GIB}GiB - reboot first"
    return 1
  fi
  EXTRA_ENV="$BASE_ENV $extra" PRESERVATION="$pres" STOP_AT="$stop" ARGS="$args" \
    bash logs/perf/longtier_run.sh "$label"
  echo "=== $(date -Is) END $label rc=$?"
}

# ③ structural window A/B (step-6)
run window13 "Sampling 6/25" "--latent-window-size 13" "" 20
run window7  "Sampling 6/25" "--latent-window-size 7"  "" 20

# ① 2-section VAE-resident LAST of the short tier: "complete" mode really runs
#   2 sections x 25-step sampling loops (~1h40-2h; each section ends after its
#   own loop - see the demo's "Generation checkpoint saved: N/4 sections"),
#   while the window legs stop at Sampling 6/25 (~20 min each). Ordering the
#   window A/B first yields results ~40 min in instead of ~2 h.
run vae-resident complete "--seconds 2.0" "FRAMEPACK_VAE_RESIDENT=1" 20

# ② TeaCache 0.20 full run (marathon)
if [ "$MODE" = "all" ]; then
  run teacache020 complete "--teacache" "FRAMEPACK_TEACACHE_THRESH=0.20" 20
else
  echo "=== SKIP teacache020 (full ~4 h run) - re-run with MODE=all"
fi

# ④ stable-audio: needs re-downloaded weights + its entry point
if ls hf_downloads/hub/models--*stable*audio* >/dev/null 2>&1; then
  echo "=== stable-audio weights found - hook the warm-run here (entry point TBD)"
else
  echo "=== SKIP stable-audio: weights not re-downloaded after reinstall (see notes)"
fi

echo "=== LONGTIER BATTERY DONE $(date -Is)"
