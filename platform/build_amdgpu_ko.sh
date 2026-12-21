#!/usr/bin/env bash
# Rebuild the patched amdgpu.ko (scheduler fixes 733389c + 5b40c07-port)
# for the RUNNING kernel - the era recipe from learnings/GFX1103.md
# (2026-12-17 backport notes), run on the HOST (needs /usr/src headers).
#
# Usage:
#   JOBS=6 bash platform/build_amdgpu_ko.sh [out.ko]
#   bash platform/install_patched_amdgpu.sh <out.ko>   # then sudo reboot
#
# Patches must already be applied to the tree (platform/patches/
# amdgpu-fix1-733389c-upstream.patch + amdgpu-fix2-5b40c07-port.patch).
set -euo pipefail

KREL="$(uname -r)"
K="$HOME/kernelsrc/ubuntu31/linux-hwe-7.0-7.0.0"
JOBS="${JOBS:-6}"
OUT="${1:-$HOME/kernelsrc/amdgpu-$KREL-fixed.ko}"
MODDIR="/lib/modules/$KREL/kernel/drivers/gpu/drm/amd/amdgpu"
MODSRC="$K/drivers/gpu/drm/amd/amdgpu/amdgpu_device.c"

[ -d "$K" ] || { echo "kernel tree missing: $K (run dpkg-source -x first)" >&2; exit 1; }
[ -d "/usr/src/linux-headers-$KREL" ] || { echo "headers missing: linux-headers-$KREL" >&2; exit 1; }

echo "=== source sanity: hand-port markers ==="
grep -q 'Stop job submission first' "$MODSRC" || { echo "GATE FAIL: fix2 early-stop loop not applied"; exit 1; }
grep -q 'drm_sched_wqueue_stop(&ring->sched);' "$MODSRC" || { echo "GATE FAIL: wqueue_stop missing"; exit 1; }
echo "fix2 markers OK (early loop present)"

echo "=== config + prepare ==="
cd "$K"
cp "/boot/config-$KREL" .config
make SUBLEVEL=0 LOCALVERSION=-31-generic olddefconfig >/dev/null
cp "/usr/src/linux-headers-$KREL/Module.symvers" ./
make SUBLEVEL=0 LOCALVERSION=-31-generic modules_prepare -j"$JOBS" 2>&1 | tail -2
echo -n "utsrelease.h: "; cat include/generated/utsrelease.h
grep -q 'UTS_RELEASE "7.0.0-31-generic"' include/generated/utsrelease.h || { echo "GATE FAIL: UTS_RELEASE"; exit 1; }

echo "=== build M=drivers/gpu/drm/amd/amdgpu (JOBS=$JOBS) ==="
make SUBLEVEL=0 LOCALVERSION=-31-generic M=drivers/gpu/drm/amd/amdgpu -j"$JOBS" modules 2>&1 | tail -6

KO="$K/drivers/gpu/drm/amd/amdgpu/amdgpu.ko"
[ -f "$KO" ] || { echo "GATE FAIL: $KO missing"; exit 1; }
strip --strip-debug "$KO"
cp "$KO" "$OUT"; chmod u+w "$OUT"
ls -lh "$OUT" | awk '{print "ko:", $5}'

echo "=== GATES ==="
VM_NEW="$(modinfo -F vermagic "$OUT")"
VM_STOCK="$(modinfo -F vermagic "$MODDIR/amdgpu.ko.zst")"
echo "vermagic new   : $VM_NEW"
echo "vermagic stock : $VM_STOCK"
[ "$VM_NEW" = "$VM_STOCK" ] || { echo "GATE FAIL: vermagic mismatch"; exit 1; }
echo "vermagic OK"

modprobe --dump-modversions "$OUT" 2>/dev/null | sort > /tmp/amdgpu_new.ver
modprobe --dump-modversions "$MODDIR/amdgpu.ko.zst" 2>/dev/null | sort > /tmp/amdgpu_stock.ver
echo "__versions: new=$(wc -l < /tmp/amdgpu_new.ver) stock=$(wc -l < /tmp/amdgpu_stock.ver)"
if cmp -s /tmp/amdgpu_new.ver /tmp/amdgpu_stock.ver; then
  echo "__versions IDENTICAL OK (era gate: 1132/1132)"
else
  echo "WARN: __versions differ - inspect (diff below) BEFORE installing:"
  diff /tmp/amdgpu_new.ver /tmp/amdgpu_stock.ver | head -20
fi
echo "defined symbols: $(nm "$OUT" | grep -c ' [TDBRW] ')"
echo "export CRC entries: $(wc -l < /tmp/amdgpu_new.ver)"

echo
echo "NEXT (explicit, run yourself):"
echo "  bash platform/install_patched_amdgpu.sh $OUT"
echo "  sudo reboot   # module only loads at boot"
