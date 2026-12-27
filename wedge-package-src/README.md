# GFX1103 (Radeon 780M) MES wedge with Ubuntu GC 11.0.1 firmware

Contents:
- `LAUNCHPAD_BUG.md`: draft bug report for Ubuntu `linux-firmware` (Launchpad), also usable for the upstream linux-firmware and amd-gfx lists.
- `reproducer/reproduce.sh`: prints the four GC 11.0.1 blob hashes, runs FramePack `--test` (dummy random weights, no downloads) N times, counts crashes, and shows MES/reset lines from the kernel log.
- `reproducer/reproduce_minimal.py`: **self-contained, minimal** reproducer — a single torch-only file (no FramePack, no model weights, no input image) that hammers the production GEMM shapes with dummy bf16 tensors to trigger the wedge. Run on a box with the STOCK (affected) blobs; on known-good blobs it reports `crashes=0/N`. Needs only a gfx1103 torch build + `HSA_OVERRIDE_GFX_VERSION=11.0.3`.
- `evidence/`: kernel logs, the FramePack run log, apt history, firmware blobs (stock and good), hashes, a devcoredump, the notes excerpts, and the amdgpu patches used in the environment.

## Summary

On a Radeon 780M (gfx1103, PCI 1002:1900) running Ubuntu 24.04, kernel 7.0.0-31-generic, the GC 11.0.1 blobs shipped in `linux-firmware-amd-graphics` (`20240318.git3b128b60-0ubuntu3.5`) wedge the GPU under compute load:

    amdgpu: MES failed to respond to msg=REMOVE_QUEUE
    amdgpu: GPU reset begin!. Source: 3

The workload then fails with `CUDA error: unspecified launch failure` (HIP). Replacing only the four GC 11.0.1 blobs (`me`, `mec`, `mes_2`, `pfp`) with upstream linux-firmware blobs stopped the wedge in our tests. The `mec` blob is the one that matters most according to our notes.

## Status of the evidence

Established:
- The stock blobs wedge on this machine. Boot `-1` (2026-12-23 09:29 PST) loaded the stock set and showed ring timeouts at 09:38 and MES/reset lines at 11:55 (`evidence/kernel-log-wedged-boot-20261223-amdgpu-filtered.txt`).
- The previous boot (`-2`, 2026-12-21 04:23 to 12-23 09:11) loaded the known-good blobs, which were installed by hand on 12-20. It logged zero MES or reset lines.
- The FramePack `--test` run started 2026-12-23 at 11:54 PST crashed at 11:55:04 with `unspecified launch failure`, on the stock set (`evidence/framepack-wedge-run-20261223.log.gz`).
- Stock blobs, `--test` runs: 1 crash in 3 runs. Good blobs: 0 in 3. The rate is low, so use several attempts.
- A 21/21 step-0 wedge run series (2026-12-19 to 12-20, full FramePack sampling) happened with the stock set on disk and a patched amdgpu module loaded (`44AF80E1`). Notes: `evidence/notes-excerpts.md`.

Not established:
- Whether the `3.2` package had the same stock blobs. The 2026-12-19 wedges happened before the 12-21 upgrade, which suggests it did, but the `3.2` package was not available to verify (archive fetch failed). The upgrade is documented, but may not be the origin of the bad blobs.
- Behavior with the stock amdgpu module (no patches). A 1-in-150 wedge rate on synthetic churn was measured with the stock module (`4B803D5D`) and stock blobs, so the trigger may need the FramePack-like allocation pattern.
- Which upstream commit fixes it. The good blobs are from upstream linux-firmware `9ec083c3` (me, mec, pfp) and `94daa4fe` (mes_2).

## Environment caveat

The amdgpu module on the machine during the 21/21 series was patched (`platform/patches/`, reset-path changes). The patches did not stop the first wedge, but they are part of the environment. Reproducing on a fully stock kernel module is still to be done.

## Hashes (decompressed, sha256)

See `evidence/firmware/decompressed-sha256.txt`. Short form:

| blob | stock Ubuntu 3.5 | upstream good |
|---|---|---|
| me | 476db2ec | 62c5e749 |
| mec | 505ae64e | b0a4006b |
| mes_2 | c0d012d7 | 962f56c7 |
| pfp | fb1ee527 | 449c72ca |
