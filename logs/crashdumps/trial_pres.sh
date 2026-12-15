#!/usr/bin/env bash
set -u
LABEL="$1"; PRES="$2"
mkdir -p /tmp/opencode/gtt
LOG=/tmp/opencode/gtt/trial-$LABEL.log
rm -f "$LOG"
echo "=== trial $LABEL preservation=$PRES start $(date -Is)"
resets_before=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(")
setsid env \
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1 \
  CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 HSA_OVERRIDE_GFX_VERSION=11.0.3 \
  ROCM_PATH=/opt/rocm LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" \
  build-gfx1103/torch-venv/bin/python -u packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm" --gpu-memory-preservation $PRES --quantization int4 --seed 31337 --output /tmp/opencode/gtt/trial-$LABEL.mp4 > "$LOG" 2>&1 &
PID=$!
for i in $(seq 1 700); do
  if grep -q "Sampling 6/25" "$LOG" 2>/dev/null; then break; fi
  if grep -q "AcceleratorError" "$LOG" 2>/dev/null; then echo "wedge detected"; sleep 5; break; fi
  if ! kill -0 $PID 2>/dev/null; then break; fi
  sleep 2
done
kill -TERM $PID 2>/dev/null; sleep 5; kill -9 $PID 2>/dev/null
resets_after=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(")
echo "=== trial $LABEL done $(date -Is) resets_delta=$((resets_after-resets_before))"
tr '\r' '\n' < "$LOG" | grep -Eo "[0-9]+/25 \[[0-9]+:[0-9]+<[^]]*\]" | tail -n 3
