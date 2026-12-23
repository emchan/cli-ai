#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# Multi-round wedge-repro loop (HOST side).
# Runs platform/benchmark/tester/amd_gpu_tester.py generation-pattern rounds inside the cli-ai
# container and checks the HOST kernel journal for wedge signatures after each
# round (the in-container tester cannot see the host journal).
set -u
cd "$(dirname "$0")/.."

SIG='REMOVE_QUEUE|GPU reset|wedged|amdgpu.*recover|ring .* timeout'
ROUNDS="${1:-5}"
wedge_count() { journalctl -b -k --no-pager 2>/dev/null | grep -cE "$SIG"; }

echo "loop start $(date -u +%H:%M:%S)Z baseline_wedge_count=$(wedge_count) rounds=$ROUNDS"

# After the 2026-12-17 reboot the login session has render/video natively
# (usermod took effect); `sg render` breaks rootless podman's newuidmap
# (st_gid mismatch). Also the container does not autostart after reboot.
podman start cli-ai >/dev/null 2>&1 || true

for i in $(seq 1 "$ROUNDS"); do
  echo "=== round $i $(date -u +%H:%M:%S)Z ==="
  podman exec -e ROCM_PATH=/opt/rocm \
    -e LD_LIBRARY_PATH=/work/build-gfx1103/install/lib:/work/build-gfx1103/install/lib64 \
    cli-ai bash /work/logs/wedge_round.sh "$i" 2>&1 | tail -12
  echo "round $i host_journal_wedge_count=$(wedge_count)"
  devcd=$(ls /sys/class/drm/${GPU_CARD}/device/devcoredump/data 2>/dev/null || true)
  echo "round $i devcoredump=${devcd:-none}"
  journalctl -b -k --no-pager 2>/dev/null | grep -E "$SIG" | tail -3
done

echo "loop done $(date -u +%H:%M:%S)Z final_wedge_count=$(wedge_count)"
