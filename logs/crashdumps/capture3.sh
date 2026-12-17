#!/usr/bin/env bash
# Capture 5 separate GPU-wedge devcoredumps, one per attempt.
# Each round: tight devcd watcher (sudo cat, proved to work) +
# one full demo attempt (expected to wedge at step 0 within a
# few minutes). Successful captures go to logs/crashdumps/capture-0N/.
set -u
ROOT="$PWD"
BASE="$ROOT/logs/crashdumps"
TARGET=5
ROUNDS=6
got=2
for round in $(seq 1 $ROUNDS); do
  [ "$got" -ge "$TARGET" ] && break
  echo "=== round $round (captured $got/$TARGET) $(date -Is)"
  RD=/tmp/opencode/gtt/capture3-round-$round
  mkdir -p "$RD"
  # Arm watcher: tight poll, sudo cat on hit, then exit.
  (
    END=$(( $(date +%s) + 540 ))
    while [ "$(date +%s)" -lt "$END" ]; do
      for d in /sys/class/drm/card*/device/devcoredump/data; do
        if [ -e "$d" ]; then
          sudo -n cat "$d" > "$RD/devcd.bin" 2>/dev/null
          sz=$(stat -c%s "$RD/devcd.bin" 2>/dev/null || echo 0)
          if [ "$sz" -gt 100000 ]; then
            echo "$(date -Is) captured size=$sz" > "$RD/watcher.log"
            exit 0
          fi
          rm -f "$RD/devcd.bin"
        fi
      done
    done
    echo "watcher timeout no capture" > "$RD/watcher.log"
    exit 1
  ) &
  WPID=$!
  # One demo attempt, foreground, capped at 8 min.
  env CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 HSA_OVERRIDE_GFX_VERSION=11.0.3 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0 ROCM_PATH=/opt/rocm FRAMEPACK_ATTENTION_CHUNKED=gpu LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" timeout 480 build-gfx1103/torch-venv/bin/python -u packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm" --gpu-memory-preservation 20 --quantization int4 --seed 31337 --output "$RD/wedge-test.mp4" > "$RD/wedge-test.log" 2>&1
  echo "attempt rc=$? $(date -Is)"
  # Grace period for a late dump, then stop watcher.
  sleep 15
  kill $WPID 2>/dev/null; wait $WPID 2>/dev/null
  cat "$RD/watcher.log" 2>/dev/null
  if [ -s "$RD/devcd.bin" ]; then
    sz=$(stat -c%s "$RD/devcd.bin")
    magic=$(head -c 14 "$RD/devcd.bin" 2>/dev/null)
    echo "round $round capture: size=$sz magic=$magic"
    if [ "$sz" -gt 100000 ]; then
      got=$((got+1))
      OUT="$BASE/capture-0$got"
      mkdir -p "$OUT"
      gzip -k -c "$RD/devcd.bin" > "$OUT/devcd.bin.gz"
      cp "$RD/wedge-test.log" "$OUT/wedge-test.log"
      journalctl -b -k --no-pager 2>/dev/null | tail -n 80 > "$OUT/journal-tail80.log" || true
      sudo -n dmesg > "$OUT/dmesg.log" 2>/dev/null || true
      grep -E "MES failed|REMOVE_QUEUE|doorbell|GPU reset|device wedged|coredump" "$OUT/journal-tail80.log" > "$OUT/wedge-context.txt" 2>/dev/null || true
      echo "round $round -> $OUT" >> "$BASE/capture5-index.txt"
      echo "ARCHIVED $OUT"
    fi
  else
    echo "round $round: no capture"
  fi
done
echo "DONE captured=$got target=$TARGET"
ls -lh "$BASE"/capture-0*/ 2>/dev/null
cat "$BASE/capture5-index.txt" 2>/dev/null
