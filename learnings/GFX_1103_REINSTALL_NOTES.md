# Reinstall / Recovery Notes (gfx1103 / cli-ai)

Recorded after a system crash/corruption (initramfs unbootable, OS reinstalled).
Date recorded: 2026-12-16 (workspace context).

## Current state (post-reinstall, observed)

- Kernel: `7.0.0-31-generic` (only this kernel present in `/boot` at check time)
- Boot cmdline: `... ro quiet splash vt.handoff=7` (no `amdgpu.gttsize`, no `amdgpu.mes_log_enable`)
- GPU GTT total: `31465189376` bytes (~29.3 GiB) (`/sys/class/drm/card*/device/mem_info_gtt_total`)
- `sudo` requires a password (no passwordless sudo in this session)
- Workspace: `/home/opencode/Documents/Default Project`

## 1) Clone the repo

```bash
cd "/home/opencode/Documents/Default Project"
git clone https://github.com/emchan/cli-ai
cd cli-ai
git switch gfx1103   # or: git checkout -b gfx1103 origin/gfx1103
git status -sb
```

Expected: on `gfx1103`, tracking `origin/gfx1103`.

## 2) Install Homebrew (user-local, no sudo)

System had no `brew`; `/home/linuxbrew` did not exist; sudo was password-protected.
Installed to a per-user prefix:

```bash
mkdir -p "$HOME/.linuxbrew"
# preferred (current method used):
git clone --depth=1 https://github.com/Homebrew/brew "$HOME/.linuxbrew/Homebrew"
mkdir -p "$HOME/.linuxbrew/bin"
ln -s ../Homebrew/bin/brew "$HOME/.linuxbrew/bin/brew"

# (older attempt that failed on this system: tarball from master branch gave
#  "Homebrew's master branch is no longer supported" -> use git clone instead)

eval "$($HOME/.linuxbrew/bin/brew shellenv)"
brew --version
```

Add to shell startup (done for bash):

```bash
echo '' >> ~/.bashrc
echo '# Homebrew' >> ~/.bashrc
echo 'eval "$($HOME/.linuxbrew/bin/brew shellenv)"' >> ~/.bashrc

echo '' >> ~/.profile
echo '# Homebrew' >> ~/.profile
echo 'eval "$($HOME/.linuxbrew/bin/brew shellenv)"' >> ~/.profile
```

Verify:

```bash
eval "$($HOME/.linuxbrew/bin/brew shellenv)"
brew --version
brew --prefix   # /home/opencode/.linuxbrew
```

## 3) Make OpenCode start automatically (user login)

On this machine OpenCode was installed as the desktop app (no `opencode` CLI in PATH):

- App: `/opt/OpenCode/ai.opencode`
- Desktop entry: `/usr/share/applications/ai.opencode.desktop.desktop`

Enable user-login autostart (XDG autostart):

```bash
mkdir -p ~/.config/autostart
cp /usr/share/applications/ai.opencode.desktop.desktop ~/.config/autostart/ai.opencode.desktop
chmod 644 ~/.config/autostart/ai.opencode.desktop
desktop-file-validate ~/.config/autostart/ai.opencode.desktop  # optional
```

Disable:

```bash
rm ~/.config/autostart/ai.opencode.desktop
```

Note: after a fresh OS reinstall, `/opt/OpenCode/` may be missing; reinstall the OpenCode desktop app first, then re-apply this autostart file.

## 4) Kernel / GPU bisect context (READ THIS before rebooting/tuning)

There is **no `PROGRESS.md`** in `cli-ai` (gfx1103). The kernel-bug/bisect progress is in:

- `cli-ai/learnings/GFX1103.md` (main log; very detailed)

Key points from that log (summary; confirm details in the file before acting):

- Symptom: GPU wedge / MES fails `REMOVE_QUEUE` (doorbell 0x1000/0x1002) -> GPU reset -> device wedged-but-recovered; affected process sees `unspecified launch failure`. Triggered by GTT allocation/page-table churn (DynamicSwap/FramePack sampling, large tile allocs, SIGKILL of GPU-busy process, etc.).
- Kernel A/B: `7.0.0-31` was materially better than `7.0.0-44` for the FramePack workload (not wedge-proof). `-31` was the intended GRUB default during investigation.
- Boot params used during investigation (examples, not all applied post-reinstall):
  - `amdgpu.gttsize=32768` (later `49152` was also tested; larger GTT gave headroom but did not cure wedges)
  - `amdgpu.mes_log_enable=1` (MES debug logging; harvest carefully)
- **Do not run debugfs sweeps** blindly on this platform: debugfs reads have hung the system in prior tests. Use safe-mode collector; debugfs is opt-in only.
- Before every reboot, use the checkpoint gate (commits+pushes state first):
  ```bash
  cd "/home/opencode/Documents/Default Project/cli-ai"
  bash platform/pre_reboot_checkpoint.sh --reboot
  ```
- Crash/wedge capture (safe mode): `platform/collect_gpu_crash_dump.sh` (collects devcoredump/journal/sysfs; debugfs opt-in). Devcoredump is brief/consumed on read; use tight watcher as documented.
- Reproducer/tester: `platform/benchmark/tester/amd_gpu_tester.py` (generation-pattern / stress sections). Run in the project container when ROCm userspace is needed.

## 5) Rebuild/runtime artifacts NOT in git (must be recreated)

Per `learnings/GFX1103.md`: build trees/venvs/patched `.so` binaries/kernel sources/logs/checkpoints/caches are not committed. Recreate using:
- `platform/build_gfx1103_stack.sh` / `cli-ai-podman.sh` (gfx1103 ROCm/PyTorch stack)
- `platform/patches/` (source deltas/patches)
- FramePack caches/checkpoints: `framepack-quant-cache/`, `framepack-gen-checkpoints/` (regeneratable but expensive)

## 6) GRUB fallback (known-good kernel + initramfs) — do this after reinstall

This system became unbootable after initramfs corruption during kernel experiments. Keep a **manual, known-good fallback boot entry** that points at a pinned kernel/initramfs (and does not rely on the broken one). Do this only with root/sudo and a recovery path available.

Recommended approach (Ubuntu/GRUB, safest manual method):

1. Pick the known-good pair (post-reinstall this was `-31`):
   ```bash
   ls -lh /boot/vmlinuz-* /boot/initrd.img-*
   # good pair example:
   #   /boot/vmlinuz-7.0.0-31-generic
   #   /boot/initrd.img-7.0.0-31-generic
   ```
2. Copy them to stable fallback names (so future kernel updates/removals don't break the entry):
   ```bash
   sudo cp -a /boot/vmlinuz-7.0.0-31-generic /boot/vmlinuz-gfx1103-fallback
   sudo cp -a /boot/initrd.img-7.0.0-31-generic /boot/initrd.img-gfx1103-fallback
   ```
3. Add a custom GRUB menu entry that boots those files (uses the same root/options as a known-good entry). Edit `/etc/grub.d/40_custom` (or a dedicated file under `/etc/grub.d/`) and add:
   ```sh
   menuentry 'Ubuntu (gfx1103 fallback kernel/initramfs)' {
       recordfail
       load_video
       gfxmode $linux_gfx_mode
       insmod gzio
       if [ x$grub_platform = xxen ]; then insmod xzio; insmod lzopio; fi
       insmod part_gpt
       insmod ext2
       # Adjust disk/UUID to this machine (copy from an existing working entry in /boot/grub/grub.cfg)
       search --no-floppy --fs-uuid --set=root 8f576d2a-0d4c-4f7f-9ff8-f06b6244eabe
       linux   /boot/vmlinuz-gfx1103-fallback root=UUID=8f576d2a-0d4c-4f7f-9ff8-f06b6244eabe ro quiet splash vt.handoff=7
       initrd  /boot/initrd.img-gfx1103-fallback
   }
   ```
   - Copy the exact `search`/`root=UUID=...`/module lines from the current known-good entry in `/boot/grub/grub.cfg` (the UUID above is this machine's value as observed; confirm before use).
   - Keep this fallback entry **plain** (no experimental `amdgpu.*` debug/bisect params) unless you explicitly need them.
4. Make the menu visible and regenerate GRUB:
   ```bash
   # ensure /etc/default/grub has a visible menu, e.g.:
   #   GRUB_TIMEOUT_STYLE=menu
   #   GRUB_TIMEOUT=10
   sudo update-grub
   ```
5. Verify the fallback entry exists and points to the fallback files:
   ```bash
   sudo grep -n "gfx1103 fallback" /boot/grub/grub.cfg
   sudo grep -n "vmlinuz-gfx1103-fallback\|initrd.img-gfx1103-fallback" /boot/grub/grub.cfg
   ls -lh /boot/vmlinuz-gfx1103-fallback /boot/initrd.img-gfx1103-fallback
   ```
6. **Do not make the fallback the default automatically.** Keep GRUB default on the normal known-good kernel (`-31` currently). Use the fallback entry manually from the GRUB menu only if the normal/default entry fails to boot (e.g. initramfs corruption).

Maintenance / cautions:
- When you intentionally promote a new known-good kernel, refresh the fallback copies to that version (and keep the old one until the new one is proven).
- Before any risky kernel/initramfs/GRUB experiment, confirm the fallback entry still boots.
- This is a recovery aid, not a substitute for backups; it protects against a bad default kernel/initramfs, but not full disk corruption.

## 7) Quick sanity checks after reinstall

```bash
uname -r
cat /proc/cmdline
ls /boot/vmlinuz-*
cat /sys/class/drm/card*/device/mem_info_gtt_total
for p in gttsize mes_log_enable sched_hw_submission vm_update_mode debug_evictions; do
  v=$(cat /sys/module/amdgpu/parameters/$p 2>/dev/null || echo "?"); echo "$p=$v";
done

# repo
cd "/home/opencode/Documents/Default Project/cli-ai" && git status -sb

# brew
eval "$($HOME/.linuxbrew/bin/brew shellenv)" && brew --version

# opencode autostart
ls -l ~/.config/autostart/ai.opencode.desktop
```

## Notes / cautions

- This machine previously became unbootable after initramfs corruption during kernel experiments; keep GRUB default on a known-good kernel (`-31`) and avoid risky boot changes without a recovery path.
- `platform/apply-gttsize.sh` and GRUB edits require root/sudo; this session did not have passwordless sudo.
- The GFX1103 log contains many experiment-specific commands (some destructive/risky: GRUB changes, kernel builds/installs, module swaps). Read the relevant section before re-running.

## 8) Kernel/initrd fallback state (applied 2026-12-17)

A kernel update landed 2026-12-17 06:49 (`7.0.0-44` became the GRUB
default with `GRUB_DEFAULT=0` + hidden menu). Reset + hardened:

- **Default boot pinned to known-good `-31`**:
  `GRUB_DEFAULT="Advanced options for Ubuntu>Ubuntu, with Linux 7.0.0-31-generic"`
- **Menu visible**: `GRUB_TIMEOUT_STYLE=menu`, `GRUB_TIMEOUT=10`
  (30s on recordfail branch).
- **Fallback files** (stable names, `chmod a-w`/`r-x`, immune to
  `update-initramfs` which only rewrites versioned names):
  - `/boot/vmlinuz-gfx1103-fallback` + `/boot/initrd.img-gfx1103-fallback`
  - `/boot/vmlinuz-gfx1103-fallback2` + `/boot/initrd.img-gfx1103-fallback2`
- **Third copy outside /boot**: `/root/boot-backup-gfx1103/`
  (`vmlinuz-7.0.0-31-generic` + `initrd.img-7.0.0-31-generic`).
- **GRUB entries** (in `/etc/grub.d/40_custom`, regenerated by update-grub):
  - `Ubuntu (gfx1103 fallback kernel/initramfs)`
  - `Ubuntu (gfx1103 fallback2 kernel/initramfs)`
  - plus auto-generated `Advanced options` entries for
    `gfx1103-fallback` / `gfx1103-fallback2` (+ recovery modes).
- **Config backups**: `/root/grub.default.bak-20261217-111508`,
  `/root/grub.cfg.bak-20261217-111508`.
- **initrd validation** (`lsinitramfs`): fallback == primary (byte-identical),
  2652 entries, `init` script present, AMD microcode present,
  `7.0.0-31-generic` modules incl. nvme (root is NVMe, `BLK_DEV_NVME=m`),
  ext4 built-in (`CONFIG_EXT4_FS=y`).
- **CAVEAT**: the `-31` initrd was regenerated 2026-12-17 06:49 and the
  running boot predates it — both primary and fallback copies are therefore
  structurally validated but NOT boot-tested. Validate with a one-shot
  `sudo grub-reboot '<fallback entry>'` + reboot, then reboot back to
  default. If the machine fails to boot: pick the other fallback entry from
  the (now visible) GRUB menu. See §9 for why this caveat mattered.

To refresh the fallback after promoting a new known-good kernel:
```bash
sudo cp -a /boot/vmlinuz-<ver> /boot/vmlinuz-gfx1103-fallback
sudo cp -a /boot/initrd.img-<ver> /boot/initrd.img-gfx1103-fallback
sudo chmod a-w /boot/*gfx1103-fallback*
sudo cp -a /boot/vmlinuz-<ver> /boot/initrd.img-<ver> /root/boot-backup-gfx1103/
sudo update-grub
```

**Windows-partition fallback (added 2026-12-20):** the known-good pair is
also stored at `C:\gfx1103-fallback\vmlinuz` and
`C:\gfx1103-fallback\initrd.img` on `/dev/nvme0n1p4` (NTFS UUID
`004E24FD4E24ED5A`), with a manual GRUB entry `Ubuntu (gfx1103 fallback from
Windows)` that reads them via `insmod ntfs`. Default stays pinned to `-31`;
this entry is manual-only and not boot-tested. GRUB's NTFS access is read-only
and fails if Windows is hibernated — disable Fast Startup if relying on it.

## 9) Why the fallback failed twice (post-mortem, recorded 2026-12-20)

Two different fallback mechanisms failed before this reinstall; neither was
the manual menuentry as configured in §8.

1. **GRUB's automatic `recordfail` fallback chose the wrong entry.** During
   the 7.4 kernel experiments (2026-12-16) the custom kernel hung before
   journald. GRUB did not fall back to the pinned known-good `-31`:
   - `learnings/GFX1103.md:4290-4292`: `recordfail` skipped the failed 7.4
     and booted the distro top entry `-44` (the known-worse kernel).
   - `learnings/GFX1103.md:4521-4523`: another attempt booted
     `-31 recovery` (`recovery nomodeset dis_ucode_ldr`), which lacks the
     ramoops/memmap params needed for harvest.

   The custom fallback entries in `40_custom` are **manual-only**: they do not
   participate in `recordfail`. If the default fails, GRUB again picks the top
   or recovery entry unless you select the fallback by hand or use
   `sudo grub-reboot '<entry title>'` before the reboot.

2. **The pinned initrd copies were made from an unboot-tested, freshly
   regenerated initrd.** The §8 caveat already said the `-31` initrd was
   regenerated 2026-12-17 06:49 and that both primary and fallback copies were
   only structurally validated, NOT boot-tested. Copying that initrd to
   `initrd.img-gfx1103-fallback` duplicates the artifact that may itself be
   corrupt — a fallback made from the broken initramfs cannot recover you.

Both failures required a reinstall because the boot artifacts and GRUB config
live in `/boot` and `/etc/grub.d/`, which a reinstall wipes.
`/root/boot-backup-gfx1103/` survives a boot-config failure but not a full OS
reinstall; keep a copy off-host (or on another filesystem/partition that the
reinstall does not format) if it must survive reinstall.

Rules derived from this:
- Never treat `recordfail` as the fallback. Use the menu entry manually or a
  one-shot `grub-reboot`, then verify `/proc/cmdline` shows the fallback image.
- Boot-test a new fallback once immediately after creating it; "byte-identical
  to the current initrd" is not proof (see §8 caveat).
- Re-test after every `update-grub`, kernel update, or GRUB cmdline edit:
  `update-grub` regenerates entries and drops hand-patched tweaks.
- Store recovery copies somewhere the reinstall will not erase.
