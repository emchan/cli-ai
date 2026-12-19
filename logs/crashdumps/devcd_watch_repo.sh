#!/usr/bin/env bash
# Tight devcoredump watcher (repo copy; polls every 1s, saves first sight of
# each dump into logs/crashdumps/live/ — reading consumes the dump, so we
# copy immediately and stop watching that device until it disappears).
set -u
OUT="$(cd "$(dirname "$0")" && pwd)/live"
mkdir -p "$OUT"
END=$(( $(date +%s) + ${WATCH_SECONDS:-3600} ))
n=0
while [ "$(date +%s)" -lt "$END" ]; do
  for d in /sys/class/drm/card*/device/devcoredump/data; do
    [ -e "$d" ] || continue
    ts=$(date +%Y%m%d-%H%M%S)
    f="$OUT/devcd-$ts.bin"
    if sudo -n cp "$d" "$f" 2>/dev/null; then
      n=$((n+1))
      echo "$(date -Is) captured $f size=$(stat -c%s "$f" 2>/dev/null)" >> "$OUT/captures.log"
      # wait for this dump to be consumed/gone before watching for the next
      while [ -e "$d" ]; do sleep 1; done
      echo "$(date -Is) dump gone, resuming watch" >> "$OUT/captures.log"
    fi
  done
  sleep 1
done
echo "$(date -Is) watcher done after $n captures" >> "$OUT/captures.log"
