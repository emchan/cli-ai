#!/usr/bin/env bash
# Print the DRM card name (e.g. card0) bound to the amdgpu driver.
# Card numbers change across reboots, so never hardcode card1.
for d in /sys/class/drm/card[0-9]*/device; do
  if [[ "$(basename "$(readlink -f "$d/driver" 2>/dev/null)")" == "amdgpu" ]]; then
    basename "$(dirname "$d")"; exit 0
  fi
done
echo "card0"
