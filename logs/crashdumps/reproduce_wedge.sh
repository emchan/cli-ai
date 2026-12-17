#!/usr/bin/env bash
# Self-contained GTT wedge reproduction + capture.
# Usage: bash logs/crashdumps/reproduce_wedge.sh [OUTDIR]
# Launches a full FramePack demo attempt, watches for a GPU reset
# (wedge), captures the devcoredump (tight-poll), journal tail,
# dmesg, and the affected attempt log into OUTDIR.
set -u
OUT="${1:-/tmp/opencode/gtt/wedge-repro-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$OUT"
echo "capture dir: $OUT"
# 1) Tight devcoredump watcher (Python, 1ms poll)
DEVCD_OUT="$OUT" python3 - << 'PYEOF' > "$OUT/devcd_watch.out" 2>&1 &
import os, time, glob, shutil
outdir = os.environ.get("DEVCD_OUT", "/tmp/opencode/gtt/devcd-repro")
os.makedirs(outdir, exist_ok=True)
end = time.time() + 900
n = 0
while time.time() < end:
    for d in glob.glob("/sys/class/drm/card*/device/devcoredump/data"):
        ts = time.strftime("%Y%m%d-%H%M%S")
        f = os.path.join(outdir, f"devcd-capture-{ts}.bin")
        try:
            with open(d, "rb") as src, open(f, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
            with open(os.path.join(outdir, "captures.log"), "a") as fh:
                fh.write(f"{time.ctime()} captured {f}\n")
        except Exception:
            pass
        break
PYEOF
PY_PID=$!
# 2) Launch the demo attempt
env CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 HSA_OVERRIDE_GFX_VERSION=11.0.3 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0 ROCM_PATH=/opt/rocm LD_LIBRARY_PATH="$PWD/build-gfx1103/install/lib:$PWD/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib" timeout 900 build-gfx1103/torch-venv/bin/python -u packages/framepack/framepack-cli.py big_waves_crashing_before_a_storm --gpu-memory-preservation 20 --quantization int4 --seed 31337 --output "$OUT/wedge-test.mp4" > "$OUT/wedge-test.log" 2>&1 &
DEMO_PID=$!
# 3) Poll journal for the wedge signature (GPU reset)
for i in $(seq 1 450); do
  if journalctl -b -k --no-pager 2>/dev/null | grep -qE "GPU reset\("; then
    echo "wedge signature found at $(date -Is)" >> "$OUT/status.txt"
    break
  fi
  sleep 2
done
# 4) Dump journal tail + dmesg
journalctl -b -k --no-pager > "$OUT/journal-boot0.log" 2>/dev/null || true
journalctl -b -k --no-pager 2>/dev/null | tail -n 60 > "$OUT/journal-tail60.log" 2>/dev/null || true
sudo -n dmesg > "$OUT/dmesg.log" 2>/dev/null || dmesg > "$OUT/dmesg.log" 2>/dev/null || true
grep -E "MES failed|REMOVE_QUEUE|doorbell|GPU reset|device wedged" "$OUT/journal-tail60.log" > "$OUT/wedge-context.txt" 2>/dev/null || true
kill $PY_PID 2>/dev/null
echo "capture complete: $OUT"
ls -la "$OUT"
