#!/usr/bin/env bash
set -u
OUT=/tmp/opencode/gtt/wedge-capture
TS=$(date +%Y%m%d-%H%M%S)
OUT=/tmp/opencode/gtt/wedge-capture
mkdir -p "$OUT"
echo "capture start $TS"
# Launch demo attempt in background
env CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 HSA_OVERRIDE_GFX_VERSION=11.0.3 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0 ROCM_PATH=/opt/rocm LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" timeout 900 build-gfx1103/torch-venv/bin/python -u packages/framepack/framepack-cli.py big_waves_crashing_before_a_storm --gpu-memory-preservation 20 --quantization int4 --seed 31337 --output /tmp/opencode/gtt/wedge-test.mp4 > /tmp/opencode/gtt/wedge-test.log 2>&1 &
DEMO_PID=$!
# Poll journal for GPU reset / MES wedge signature
for i in $(seq 1 300); do
  if journalctl -b -k --no-pager 2>/dev/null | grep -qE "GPU reset\("; then
    echo "wedge signature found at $(date -Is)" >> "$OUT/status.txt"
    break
  fi
  sleep 2
done
# Dump journal slice and dmesg
journalctl -b -k --no-pager > "$OUT/journal-boot0.log" 2>/dev/null || true
journalctl -b -k --no-pager 2>/dev/null | tail -n 60 > "$OUT/journal-tail60.log" 2>/dev/null || true
dmesg > "$OUT/dmesg.log" 2>/dev/null || true
echo "journal tail and dmesg captured -> $OUT"
grep -E "MES failed|REMOVE_QUEUE|doorbell|GPU reset|device wedged" "$OUT/journal-tail60.log" | tail -n 20 > "$OUT/wedge-context.txt" || true
echo done
