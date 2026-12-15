#!/usr/bin/env bash
set -u
mkdir -p /tmp/opencode/gtt
LOG=/tmp/opencode/gtt/trial-tea30q.log
rm -f "$LOG"
echo "start $(date -Is)"
setsid env \
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 FRAMEPACK_TEACACHE_THRESH=0.30 \
  CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 HSA_OVERRIDE_GFX_VERSION=11.0.3 \
  ROCM_PATH=/opt/rocm LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" \
  build-gfx1103/torch-venv/bin/python -u packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm" --gpu-memory-preservation 20 --quantization int4 --seed 31337 --output /tmp/opencode/gtt/trial-tea30q.mp4 > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 1700); do
  if grep -q "Generation checkpoint saved: 1/4" "$LOG" 2>/dev/null; then echo "section1 checkpoint saved"; break; fi
  if grep -q "AcceleratorError" "$LOG" 2>/dev/null; then echo "wedge detected"; sleep 5; break; fi
  if ! kill -0 $PID 2>/dev/null; then echo "process exited"; break; fi
  sleep 2
done
sleep 3
kill -TERM $PID 2>/dev/null; sleep 5; kill -9 $PID 2>/dev/null
echo "done $(date -Is)"
tr '\r' '\n' < "$LOG" | grep -E "Saved .*mp4|Generation checkpoint saved|Sampling 25/25" | tail -n 5
ls -lh /tmp/opencode/gtt/trial-tea30q.mp4 2>/dev/null
