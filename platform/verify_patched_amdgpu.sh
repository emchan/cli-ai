#!/usr/bin/env bash
# Post-reboot verification for the patched amdgpu.ko re-stage
# (installed by platform/install_patched_amdgpu.sh while the demo was
# running; activation requires the reboot). Run AFTER rebooting.
#
# Expect: running srcversion == 44AF80E1E63E03A32B5F8DC (the era fix
# module) and NOT 4B803D5D5A2CA02E40497CD (era stock control).
set -euo pipefail
KREL="$(uname -r)"
MODDIR="/lib/modules/$KREL/kernel/drivers/gpu/drm/amd/amdgpu"
PATCHED_EXPECT="44AF80E1E63E03A32B5F8DC"
STOCK_EXPECT="4B803D5D5A2CA02E40497CD"

echo "=== loaded module (this is what the kernel actually runs) ==="
LOADED_SRC="$(cat /sys/module/amdgpu/srcversion)"
LOADED_VM="$(modinfo -F vermagic amdgpu | head -1 | sed "s/[[:space:]]*$//")"
echo "running srcversion: $LOADED_SRC"
echo "running vermagic  : $LOADED_VM"
grep -E 'vermagic|srcversion' <(modinfo amdgpu)

echo "=== on-disk vs backup ==="
on_disk="$(modinfo -F srcversion "$MODDIR/amdgpu.ko.zst")"
echo "on-disk amdgpu.ko.zst srcversion: $on_disk"
[ -f "$MODDIR/amdgpu.ko.zst.stock" ] && echo "stock backup present: amdgpu.ko.zst.stock" || echo "WARN: stock backup missing"

echo "=== GATES ==="
fail=0
if [ "$LOADED_SRC" = "$PATCHED_EXPECT" ]; then
  echo "GATE 1 OK: running module IS the patched one ($PATCHED_EXPECT)"
else
  echo "GATE 1 FAIL: running=$LOADED_SRC expected=$PATCHED_EXPECT (reboot not applied?)"
  fail=1
fi
if [ "$on_disk" = "$PATCHED_EXPECT" ]; then
  echo "GATE 2 OK: on-disk == patched expected ($PATCHED_EXPECT)"
else
  echo "GATE 2 FAIL: on-disk=$on_disk"
  fail=1
fi
[ "$LOADED_SRC" != "$STOCK_EXPECT" ] || { echo "GATE 3 FAIL: still stock ($STOCK_EXPECT)"; fail=1; }
[ "$LOADED_VM" = "7.0.0-31-generic SMP preempt mod_unload modversions" ] || { echo "GATE 4 WARN: vermagic=$LOADED_VM"; }

if [ "$fail" = 0 ]; then
  echo "VERIFY PASS - patched amdgpu.ko active; next: bash logs/wedge_loop.sh 10"
else
  echo "VERIFY FAIL - revert with: bash platform/install_patched_amdgpu.sh --revert"
fi
exit "$fail"
