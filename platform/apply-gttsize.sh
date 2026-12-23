#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# Raise AMDGPU GTT aperture (back-pocket lever for the gfx1103 VA lottery).
# Requires root + reboot. Current: default (~RAM/2 = 23.4 GiB on this host).
# Usage: sudo bash platform/apply-gttsize.sh [SIZE_MIB]   (default 32768)
set -euo pipefail
SIZE="${1:-32768}"
GRUB_FILE=/etc/default/grub
cp -a "$GRUB_FILE" "$GRUB_FILE.bak.$(date +%Y%m%d-%H%M%S)"
if grep -q 'amdgpu.gttsize=' "$GRUB_FILE"; then
  sed -i -E "s/amdgpu\.gttsize=[0-9]+/amdgpu.gttsize=${SIZE}/" "$GRUB_FILE"
else
  sed -i -E "s/^GRUB_CMDLINE_LINUX=\"(.*)\"/GRUB_CMDLINE_LINUX=\"\1 amdgpu.gttsize=${SIZE}\"/" "$GRUB_FILE"
fi
grep -E '^GRUB_CMDLINE_LINUX=' "$GRUB_FILE"
update-grub
echo "Now reboot, then verify:"
echo "  cat /proc/cmdline"
echo "  cat /sys/class/drm/${GPU_CARD}/device/mem_info_gtt_total   # expect ~${SIZE} MiB in bytes"
echo "  sudo cat /sys/module/amdgpu/parameters/gttsize"
