#!/usr/bin/env bash
END=$(( $(date +%s) + 600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  for d in /sys/class/drm/card*/device/devcoredump/data; do
    if [ -e "$d" ]; then
      ts=$(date +%Y%m%d-%H%M%S)
      f="/tmp/opencode/gtt/devcd-capture2-$ts.bin"
      sudo -n cat "$d" > "$f" 2>/dev/null
      echo "$(date -Is) captured $f size=$(stat -c%s "$f" 2>/dev/null)" >> /tmp/opencode/gtt/devcd-watch2.log
      exit 0
    fi
  done
done
echo "no devcd captured" >> /tmp/opencode/gtt/devcd-watch2.log
