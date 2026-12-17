#!/usr/bin/env bash
# TeaCache quality A/B pair (2026-12-15): 1-section runs at
# thresh 0.15 (ref) vs 0.20, identical config otherwise
# (--seconds 1.2 -> total_latent_sections=1), then ffmpeg PSNR.
# Each leg: flash env, preservation=20, memstats sampler on.
# Legs run sequentially regardless of rc; PSNR only if both
# mp4s exist. Outputs in /tmp/opencode/gtt/tea-pair/.
#
# Supervision (added after the 22:22 run wedged both legs and
# each python spun at ~100% CPU in poisoned-context unload):
# poll the leg log; on AcceleratorError wait a 20s grace for
# natural exit, then TERM the process group, KILL after 6s.
# One retry per leg if it wedged fast (<20 min, no mp4) -
# boot-lottery wedges are cheap to retry on the same boot.
set -u
OUT=/tmp/opencode/gtt/tea-pair
mkdir -p "$OUT"
cd /home/emchan/cli-ai

run_leg_once() {
  local label="$1"; local thresh_env="$2"; local allow_retry="${3:-1}"
  local logf="$OUT/$label.log"
  echo "=== leg $label start $(date -Is) thresh_env=[$thresh_env]"
  resets_before=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
  local t0=$SECONDS
  setsid env FRAMEPACK_MEMSTATS_LOG=1 CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 \
    HSA_OVERRIDE_GFX_VERSION=11.0.3 \
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 \
    $thresh_env \
    ROCM_PATH=/opt/rocm LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" \
    timeout 5400 build-gfx1103/torch-venv/bin/python -u packages/framepack/framepack-cli.py \
      beach.png "big waves crashing before a storm" \
      --gpu-memory-preservation 20 --quantization int4 --seed 31337 \
      --seconds 1.2 --output "$OUT/$label.mp4" > "$logf" 2>&1 &
  local gpid=$!
  local wedged=0
  local last_cum=-1 last_cum_change=$SECONDS
  while kill -0 "$gpid" 2>/dev/null; do
    local trigger=""
    if grep -q "AcceleratorError" "$logf" 2>/dev/null; then
      trigger="AcceleratorError"
    elif grep -q "Start sampling" "$logf" 2>/dev/null; then
      # Hang-without-error detection (ticket #6: ref and tea20-retry
      # froze with cum_alloc_bytes byte-identical for 26+ min at
      # ~101% CPU after a device reset, no error ever surfacing).
      # Active sampling allocates continuously, so a frozen
      # cum_alloc_bytes for >180s while alive = hung leg.
      local cum
      cum=$(grep -o "cum_alloc_bytes=[0-9]*" "$logf" 2>/dev/null | tail -n 1 | cut -d= -f2)
      if [ -n "$cum" ] && [ "$cum" != "$last_cum" ]; then
        last_cum=$cum; last_cum_change=$SECONDS
      elif [ -n "$cum" ] && [ $((SECONDS-last_cum_change)) -gt 180 ]; then
        trigger="memstats-freeze(cum=$cum)"
      fi
    fi
    if [ -n "$trigger" ]; then
      wedged=1
      echo "leg $label: $trigger detected, 20s grace..."
      sleep 20
      if kill -0 "$gpid" 2>/dev/null; then
        echo "leg $label: still alive, TERM process group -$gpid"
        kill -TERM -"$gpid" 2>/dev/null
        sleep 6
        if kill -0 "$gpid" 2>/dev/null; then
          echo "leg $label: still alive, KILL process group -$gpid"
          kill -9 -"$gpid" 2>/dev/null
        fi
      fi
      break
    fi
    sleep 5
  done
  wait "$gpid" 2>/dev/null; local rc=$?
  resets_after=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
  local dur=$((SECONDS-t0))
  echo "=== leg $label rc=$rc wedged=$wedged dur_s=$dur resets_delta=$((resets_after-resets_before)) end $(date -Is)"
  ls -lh "$OUT/$label.mp4" 2>/dev/null || echo "leg $label: NO MP4"
  tr '\r' '\n' < "$logf" | grep -E "Sampling (25/25|1/25)|Saved|Error" | tail -n 4
  # retry-once on fast wedge (boot lottery), only if no mp4
  if [ "$allow_retry" = 1 ] && [ "$wedged" = 1 ] && [ ! -f "$OUT/$label.mp4" ] && [ "$dur" -lt 1200 ]; then
    echo "leg $label: fast wedge, one retry after 10s pause"
    sleep 10
    run_leg_once "$label" "$thresh_env" 0
  fi
}

run_leg_once tea-ref15 ""
run_leg_once tea-tea20 "FRAMEPACK_TEACACHE_THRESH=0.20"

if [ -f "$OUT/tea-ref15.mp4" ] && [ -f "$OUT/tea-tea20.mp4" ]; then
  echo "=== PSNR tea20 vs ref15"
  ffmpeg -hide_banner -i "$OUT/tea-tea20.mp4" -i "$OUT/tea-ref15.mp4" \
    -lavfi "[0:v][1:v]psnr=stats_file=$OUT/psnr-stats.txt" -f null - 2>&1 \
    | grep -E "PSNR|frames=" | tail -n 3
  python3 - "$OUT/psnr-stats.txt" << 'PYEOF'
import sys
vals = []
for line in open(sys.argv[1]):
    for tok in line.split():
        if tok.startswith("psnr_avg:"):
            v = tok.split(":", 1)[1]
            vals.append(float(v) if v != "inf" else 99.0)
if vals:
    print(f"psnr_avg per-frame: n={len(vals)} mean={sum(vals)/len(vals):.2f} min={min(vals):.2f}")
    for i in (0, 8, 16, 24, 32):
        if i < len(vals):
            print(f"  frame {i}: {vals[i]:.2f} dB")
PYEOF
else
  echo "=== PSNR SKIPPED: missing mp4 (ref15=$([ -f "$OUT/tea-ref15.mp4" ] && echo yes || echo no) tea20=$([ -f "$OUT/tea-tea20.mp4" ] && echo yes || echo no))"
fi
echo "=== tea pair done $(date -Is)"
ls -lh "$OUT"
