#!/usr/bin/env bash
# Build + install an ABLATION variant of the patched amdgpu.ko, to identify
# which fix actually eliminated the gfx1103 wedge (leave-one-out testing).
#
# Usage:
#   bash platform/build_ablation_amdgpu.sh <fixlist>
#     fixlist: comma-separated subset of 1,2,3  (e.g. "1,2"  or  "1,2,3"  or  "0")
#
# Fixes (all applied to Ubuntu 7.0.0-31 source; see learnings/GFX1103.md):
#   1 = upstream 733389c  finish GPU recovery callbacks before restarting
#                          schedulers            (amdgpu_device.c)
#   2 = upstream 5b40c07  stop schedulers before preparing the GPU reset
#                          [hand-ported]         (amdgpu_device.c)
#   3 = upstream 623507b  userq: wait for GPU reset before mapping/unmapping
#                          queues [hand-ported]  (amdgpu_userq.c)
#   0 = no fixes (stock-equivalent control)
#
# The work tree is reset to pristine and only the selected fixes applied,
# so every variant is reproducible. Gates: vermagic + sorted __versions
# identical to stock. Installs via platform/install_patched_amdgpu.sh
# (stock backup is preserved; --revert restores it).
set -euo pipefail

FIXES="${1:?usage: build_ablation_amdgpu.sh <0|1|2|3|1,2|1,3|2,3|1,2,3>}"

KDIR_PRISTINE="$HOME/kernelsrc/ubuntu31/linux-hwe-7.0-7.0.0-pristine"
KDIR_WORK="$HOME/kernelsrc/ubuntu31/linux-hwe-7.0-7.0.0"
PATCHDIR="$HOME/kernelsrc/patches-ablation"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
AMD="drivers/gpu/drm/amd/amdgpu"

[[ -d "$KDIR_PRISTINE/$AMD" ]] || { echo "pristine tree missing: $KDIR_PRISTINE"; exit 1; }
for f in fix1-733389c.patch fix2-5b40c07-port.patch fix3-623507b-port.patch; do
  [[ -f "$PATCHDIR/$f" ]] || { echo "missing patch: $PATCHDIR/$f"; exit 1; }
done

has_fix() { [[ ",$FIXES," == *",$1,"* ]]; }

echo "== resetting work tree to pristine =="
cp -a "$KDIR_PRISTINE/$AMD/amdgpu_device.c" "$KDIR_WORK/$AMD/amdgpu_device.c"
cp -a "$KDIR_PRISTINE/$AMD/amdgpu_userq.c"  "$KDIR_WORK/$AMD/amdgpu_userq.c"

cd "$KDIR_WORK"
if has_fix 1; then
  echo "== applying fix1 (733389c) =="
  patch -p1 --quiet < "$PATCHDIR/fix1-733389c.patch"
fi
if has_fix 2; then
  echo "== applying fix2 (5b40c07 hand-port) =="
  patch -p1 --quiet < "$PATCHDIR/fix2-5b40c07-port.patch"
fi
if has_fix 3; then
  echo "== applying fix3 (623507b hand-port) =="
  patch -p1 --quiet < "$PATCHDIR/fix3-623507b-port.patch"
fi
echo "== selected fixes: [$FIXES] =="

echo "== building (incremental) =="
make SUBLEVEL=0 LOCALVERSION=-31-generic M="$AMD" -j12 modules >/tmp/opencode/ablation-build.log 2>&1 || {
  echo "BUILD FAILED - tail:"; tail -30 /tmp/opencode/ablation-build.log; exit 1; }
strip --strip-debug "$AMD/amdgpu.ko"
echo "built: $(ls -lh "$AMD/amdgpu.ko" | awk '{print $5}')"

echo "== gates =="
VM="$(modinfo -F vermagic "$AMD/amdgpu.ko" | sed 's/[[:space:]]*$//')"
[[ "$VM" == "7.0.0-31-generic SMP preempt mod_unload modversions" ]] || { echo "VERMAGIC MISMATCH: [$VM]"; exit 1; }
modprobe --dump-modversions "$AMD/amdgpu.ko" 2>/dev/null | sort > /tmp/opencode/abl.ver
zstd -q -d -f -o /tmp/opencode/abl-stock.ko \
  "/lib/modules/$(uname -r)/kernel/drivers/gpu/drm/amd/amdgpu/amdgpu.ko.zst.stock"
modprobe --dump-modversions /tmp/opencode/abl-stock.ko 2>/dev/null | sort > /tmp/opencode/abl-stock.ver
cmp -s /tmp/opencode/abl.ver /tmp/opencode/abl-stock.ver || { echo "__versions differ from stock"; exit 1; }
echo "vermagic + __versions OK"
echo "srcversion: $(modinfo -F srcversion "$AMD/amdgpu.ko")"

echo "== installing =="
bash "$REPO/platform/install_patched_amdgpu.sh" "$KDIR_WORK/$AMD/amdgpu.ko"
echo "ABLATION VARIANT [$FIXES] INSTALLED - reboot to load it."
