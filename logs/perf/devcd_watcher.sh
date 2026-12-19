#!/usr/bin/env bash
# Tight devcoredump watcher: copy /sys/class/drm/card1/device/devcoredump/data
# the moment it appears (dumps are consumed/disappear quickly).
# Usage: devcd_watcher.sh <outfile.bin> <timeout_s>
set -u
OUT="${1:?outfile}"; T="${2:-600}"
SRC=/sys/class/drm/card1/device/devcoredump/data
end=$(( $(date +%s) + T ))
while [ "$(date +%s)" -lt "$end" ]; do
  if [ -r "$SRC" ]; then
    if cp "$SRC" "$OUT" 2>/dev/null; then
      echo "CAPTURED $(date +%H:%M:%S) -> $OUT ($(stat -c%s "$OUT") bytes)"
      exit 0
    fi
  fi
  sleep 0.05
done
echo "TIMEOUT no devcoredump within ${T}s"
exit 1
