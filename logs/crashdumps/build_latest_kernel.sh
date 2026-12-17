#!/usr/bin/env bash
# Build torvalds/linux HEAD with the running 7.0.0-31 distro
# config as base. Job-capped at -j8 so a concurrent GPU trial
# keeps CPU headroom. Does NOT install; installing the built
# kernel to /boot (non-default GRUB entry) is a separate
# reviewed step after a successful build.
# Recorded 2026-12-15 after successful clone of ~/linux
# (v7.4-rc7-21-gd74658b96e25).
set -u
cd /home/emchan/linux || exit 1
LOG=/tmp/opencode/gtt/kernel-build.log
CFGLOG=/tmp/opencode/gtt/kernel-build-config.log
mkdir -p /tmp/opencode/gtt
echo "=== deps $(date -Is)"
sudo -n apt-get install -y -qq dwarves flex bison bc libssl-dev libelf-dev libdw-dev zlib1g-dev gawk zstd kmod cpio > /tmp/opencode/gtt/kernel-build-deps.log 2>&1
echo "deps_rc=$?"
cp /boot/config-7.0.0-31-generic .config
./scripts/config --set-str LOCALVERSION "-gfx1103exp" || true
./scripts/config --set-str SYSTEM_TRUSTED_KEYS "" --set-str MODULE_SIG_KEY "" --set-str SYSTEM_REVOCATION_KEYS "" || true
echo "=== olddefconfig $(date -Is)"
make olddefconfig > "$CFGLOG" 2>&1
echo "olddefconfig_rc=$?"
make kernelrelease
echo "=== build bzImage+modules -j8 $(date -Is)"
make -j8 bzImage modules > "$LOG" 2>&1
echo "build_rc=$? $(date -Is)"
make kernelrelease
ls -lh arch/x86/boot/bzImage vmlinux 2>/dev/null
tail -n 5 "$LOG"
