#!/usr/bin/env bash
# TeaCache quality A/B pair (2026-12-15): 1-section runs at
# thresh 0.15 (ref) vs 0.20, identical config otherwise
# (--seconds 1.2 -> total_latent_sections=1), then ffmpeg PSNR.
# Each leg: flash env, preservation=20, memstats sampler on.
# Legs run sequentially regardless of rc; PSNR only if both
# mp4s exist. Outputs in /tmp/opencode/gtt/tea-pair/.
set -u
OUT=/tmp/opencode/gtt/tea-pair
mkdir -p "$OUT"
cd /home/emchan/cli-ai

run_leg() {
  local label="$1"; local thresh_env="$2"
  echo "=== leg $label start $(date -Is) thresh_env=[$thresh_env]"
  resets_before=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
  env FRAMEPACK_MEMSTATS_LOG=1 CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 \
    HSA_OVERRIDE_GFX_VERSION=11.0.3 \
    TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 \
    $thresh_env \
    ROCM_PATH=/opt/rocm LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" \
    timeout 5400 build-gfx1103/torch-venv/bin/python -u packages/framepack/framepack-cli.py \
      beach.png "big waves crashing before a storm" \
      --gpu-memory-preservation 20 --quantization int4 --seed 31337 \
      --seconds 1.2 --output "$OUT/$label.mp4" > "$OUT/$label.log" 2>&1
  local rc=$?
  resets_after=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
  echo "=== leg $label rc=$rc resets_delta=$((resets_after-resets_before)) end $(date -Is)"
  ls -lh "$OUT/$label.mp4" 2>/dev/null || echo "leg $label: NO MP4"
  tr '\r' '\n' < "$OUT/$label.log" | grep -E "Sampling (25/25|1/25)|Saved|Error" | tail -n 4
}

run_leg tea-ref15 ""
run_leg tea-tea20 "FRAMEPACK_TEACACHE_THRESH=0.20"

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
