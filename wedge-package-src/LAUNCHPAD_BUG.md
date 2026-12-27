Title: linux-firmware-amd-graphics GC 11.0.1 MEC/MES blobs cause MES REMOVE_QUEUE wedge on Radeon 780M (gfx1103)

Package: linux-firmware-amd-graphics 20240318.git3b128b60-0ubuntu3.5 (Ubuntu 24.04)
Kernel: 7.0.0-31-generic
Hardware: AMD Radeon 780M (gfx1103, PCI 1002:1900), AMD Ryzen 7 260 host

Description

On gfx1103 the stock GC 11.0.1 firmware blobs in this package wedge the GPU under compute load. The kernel log shows:

    amdgpu 0000:64:00.0: MES failed to respond to msg=REMOVE_QUEUE
    amdgpu 0000:64:00.0: MES might be in unrecoverable state, issue a GPU reset
    amdgpu 0000:64:00.0: GPU reset begin!. Source:  3

The HIP workload then fails with "CUDA error: unspecified launch failure".

Replacing only the four GC 11.0.1 blobs with upstream linux-firmware blobs stops the wedge in our tests. The blob that matters most in our analysis is mec.

Reproducer

We used FramePack's --test mode (dummy random weights, no model downloads):

    HSA_OVERRIDE_GFX_VERSION=11.0.3 python framepack-cli.py --test --output out.mp4 input_384.png "prompt"

Crash rate is low per run: 1 of 3 runs on the stock blobs, 0 of 3 on the upstream blobs. Use repeated attempts. The reproducer script is in reproducer/reproduce.sh.

Firmware (decompressed sha256, first 8 hex)

| blob | Ubuntu 3.5 (stock) | upstream (good) |
|---|---|---|
| gc_11_0_1_me.bin | 476db2ec | 62c5e749 |
| gc_11_0_1_mec.bin | 505ae64e | b0a4006b |
| gc_11_0_1_mes_2.bin | c0d012d7 | 962f56c7 |
| gc_11_0_1_pfp.bin | fb1ee527 | 449c72ca |

The good blobs are from upstream linux-firmware commits 9ec083c3 (me, mec, pfp) and 94daa4fe (mes_2). Both are in evidence/firmware/good-upstream/.

Timeline

- 2026-12-19 to 12-20: 21/21 FramePack sampling attempts died at step 0 with the MES signature, with the stock blobs installed. A patched amdgpu module was loaded (see caveat).
- 2026-12-20: the good upstream blobs were installed by hand. Boot 2026-12-21 04:23 loaded them: zero MES or reset lines until 2026-12-23 09:11.
- 2026-12-21 07:01: unattended-upgrades updated linux-firmware-amd-graphics 3.2 to 3.5 (apt history excerpt in evidence/apt-history-firmware.txt). The upgrade overwrote the manually installed blobs with the stock set.
- 2026-12-23 09:29 boot, stock blobs loaded: ring gfx timeouts at 09:38 (device wedged, recovered), MES REMOVE_QUEUE and GPU reset at 11:55.
- 2026-12-23 12:12: blobs restored by hand. Smoke run passed.

Caveats

- Whether the 3.2 package also shipped the stock blobs is not verified. The 2026-12-19 wedges occurred before the upgrade, which suggests it did. Please check the 3.2 package contents.
- Our 2026-12-19 to 12-20 series used a patched amdgpu module (srcversion 44AF80E1E63E03A32B5F8DC; patches in evidence/patches/). The module patches did not stop the first wedge. We have not yet confirmed the wedge with a fully stock amdgpu module, although a synthetic churn test with the stock module wedged at about 1 in 150 rounds.
- Upstream commit responsible for the fix is not identified.

Attachments (GFX1103-wedge.zip)

- evidence/kernel-log-wedged-boot-20261223.log.gz (full kernel log of the wedged boot)
- evidence/kernel-log-wedged-boot-20261223-amdgpu-filtered.txt
- evidence/framepack-wedge-run-20261223.log.gz (FramePack --test run that crashed at 11:55:04)
- evidence/devcoredump-20261219.bin.gz (devcoredump from a 12-19 wedge)
- evidence/apt-history-firmware.txt
- evidence/firmware/ (stock and good blobs, decompressed hashes)
- evidence/notes-excerpts.md
- evidence/patches/ (amdgpu patches in the environment)
- reproducer/

Requested action: please confirm the stock GC 11.0.1 blobs in linux-firmware-amd-graphics 3.2 and 3.5, and consider updating to the upstream blobs listed above.
