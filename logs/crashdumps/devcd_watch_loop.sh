#!/usr/bin/env bash
OUT=/tmp/opencode/gtt/devcd-captures
mkdir -p "$OUT"
END=$(( $(date +%s) + 1800 ))
n=0
while [ "$(date +%s)" -lt "$END" ]; do
  for d in /sys/class/drm/card*/device/devcoredump/data; do
    if [ -e "$d" ]; then
      n=$((n+1))
      ts=$(date +%Y%m%d-%H%M%S)
      f="$OUT/devcd-capture-$ts.bin"
      sudo -n cat "$d" > "$f" 2>/dev/null
      echo "$(date -Is) captured $f size=$(stat -c%s "$f" 2>/dev/null)" >> "$OUT/captures.log"
      break
    fi
  done
done
echo "watcher done after $n captures" >> "$OUT/captures.log"
