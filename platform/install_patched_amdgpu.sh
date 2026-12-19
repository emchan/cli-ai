#!/usr/bin/env bash
# Install (or revert) a locally built amdgpu.ko for the RUNNING kernel.
#
# The module must have been built from the Ubuntu 7.0.0-31 source with
# SUBLEVEL=0 LOCALVERSION=-31-generic and the running kernel's config +
# Module.symvers (see learnings/GFX1103.md 2026-12-17 backport notes).
#
# Usage:
#   bash platform/install_patched_amdgpu.sh <path/to/amdgpu.ko>
#   bash platform/install_patched_amdgpu.sh --revert
set -euo pipefail

KREL="$(uname -r)"
MODDIR="/lib/modules/$KREL/kernel/drivers/gpu/drm/amd/amdgpu"
STOCK="$MODDIR/amdgpu.ko.zst.stock"
TARGET="$MODDIR/amdgpu.ko.zst"

if [[ "${1:-}" == "--revert" ]]; then
  [[ -f "$STOCK" ]] || { echo "no stock backup at $STOCK"; exit 1; }
  sudo cp -a "$STOCK" "$TARGET"
  sudo depmod -a "$KREL"
  echo "reverted to stock amdgpu ($KREL); reboot to take effect"
  exit 0
fi

KO="${1:?usage: install_patched_amdgpu.sh <amdgpu.ko> | --revert}"
[[ -f "$KO" ]] || { echo "not found: $KO"; exit 1; }

echo "== sanity checks =="
VM_NEW="$(modinfo -F vermagic "$KO")"
VM_STOCK="$(modinfo -F vermagic "$TARGET" 2>/dev/null || echo '?')"
echo "new:    $VM_NEW"
echo "stock:  $VM_STOCK"
[[ "$VM_NEW" == "$VM_STOCK" ]] || { echo "VERMAGIC MISMATCH - aborting"; exit 1; }

# import-CRC sanity: the __versions the module expects must match stock's
# (both come from the same Module.symvers of the running kernel).
# Compare SORTED: section order differs between builds but content is what
# matters (verified identical-content on 2026-12-17 backport).
if command -v modprobe >/dev/null && modprobe --dump-modversions "$KO" 2>/dev/null | sort > /tmp/opencode/new.ver &&
   modprobe --dump-modversions "$TARGET" 2>/dev/null | sort > /tmp/opencode/stock.ver; then
  n_new=$(wc -l < /tmp/opencode/new.ver); n_stock=$(wc -l < /tmp/opencode/stock.ver)
  echo "versions: new=$n_new stock=$n_stock"
  if ! cmp -s /tmp/opencode/new.ver /tmp/opencode/stock.ver; then
    echo "NOTE: __versions differ (expected if upstream fixes changed exported signatures):"
    diff /tmp/opencode/stock.ver /tmp/opencode/new.ver | head -10 || true
    read -r -p "proceed anyway? [y/N] " ans
    [[ "$ans" == y ]] || exit 1
  else
    echo "__versions identical to stock ✓"
  fi
fi

if [[ ! -f "$STOCK" ]]; then
  sudo cp -a "$TARGET" "$STOCK"
  echo "stock backup saved: $STOCK"
fi

sudo zstd -q -f -19 -o "$TARGET.tmp" "$KO"
sudo mv "$TARGET.tmp" "$TARGET"
sudo depmod -a "$KREL"
echo "installed patched amdgpu -> $TARGET (depmod done)"
echo "reboot to load it. Revert with: bash platform/install_patched_amdgpu.sh --revert"
echo "After boot: verify 'modinfo amdgpu | grep -E vermagic|srcversion' then run logs/wedge_loop.sh 10"
