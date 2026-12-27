# Excerpts from learnings/GFX1103.md (repo commit ba111b0)

this stack died at step 0 with the exact signature (**21/21 attempts,
21 GPU resets**, configs: preservation 0/20, GTT 29/48, flash on/off,
era chunked-cpu route, DynamicSwap GPU-copy cache, fresh boot, retries;
see "Update 2026-12-19" below). Re-reading the ported diffs: both
patches touch **only reset-path functions** (`amdgpu_device_gpu_recover`,
`amdgpu_device_halt_activities`) → **inert until a reset begins**, so
they cannot prevent the first wedge; the first `REMOVE_QUEUE` timeout
now occurs during queue eviction (MES already unresponsive before reset
prep). **Revised verdict: `{733389c, 5b40c07}` fixes teardown ordering
(upstream's scenario) and may improve recovery, but the demo-blocking
onset root cause — MES unresponsive under GTT/SVM churn at sampling
step 0 — remains OPEN.** Era logs (Dec 11) show the same step-0 lottery
[...]


### Post-reinstall prerequisites rediscovered (each cost a run)

1. **Stock GC 11.0.1 firmware → wedge at step 0.** First battery: all 4 trials died
   in ~40 s with the original `MES failed to respond to msg=REMOVE_QUEUE` signature
   (1 reset + devcoredump each). Installed hashes were the OLD/broken set
   (`mec 505ae64e me 476db2ec mes_2 c0d012d7 pfp fb1ee527`). Reinstalled upstream
   `linux-firmware` @ `9ec083c3` (2026-10-09: me/mec/pfp) + `94daa4fe`
   (2026-10-16: mes_2) — byte-identical to the recorded good hashes
   (`mec b0a4006b me 62c5e749 mes_2 962f56c7 pfp 449c72ca`) → **0 resets since**.
[...]

- Remaining shot at teeth: fresh-boot ticket (era1's wedge landed on the
  first 50-step loop of its boot; current boot has 100+ rounds of age).
  Rebooting for one more sharper soak on a fresh boot; if clean, close
  with the code-level identification (fix2 primary, fix1 unconfirmed,
  fix3 provably inert) labeled as inference.
## Pre-reboot checkpoint 2026-12-18 16:35 PST
- kernel: `7.0.0-31-generic`  cmdline: `BOOT_IMAGE=/boot/vmlinuz-7.0.0-31-generic root=UUID=<redacted> ro quiet splash vt.handoff=7`
- uptime: up 4 hours, 51 minutes
- GPU resets this boot: 0
- recent commits:
  - df126d9 GFX1103: pre-reboot checkpoint 2026-12-18 11:42
  - 4713926 GFX1103: pre-reboot checkpoint 2026-12-18 10:34
  - 68c7c59 GFX1103: pre-reboot checkpoint 2026-12-17 23:57
- devcoredump captures: none yet
- untracked-but-important (not committed): build-gfx1103/ trees, venvs,
  patched .so binaries, kernel sources, logs/, framepack-gen-checkpoints/,
  framepack-quant-cache/ — see platform/patches/ + learnings/GFX1103.md to rebuild.
## Update 2026-12-18 17:40 PST: debug effort accounting (tokens/time/cost)
Measured from OpenCode session DB (`session_v2`, session ses_d7f2
"Debug beelink", 12-16 13:47 -> 12-18 17:38; DB state as of 17:38):
| metric | value |
|---|---|
| Wall clock | ~51.9 h (~2.2 days) |
| Blocked/waiting (invalid gh token x2) | ~12 h |
| Active working time | ~35-40 h |
| GPU soak time | ~13-15 h (275 repro rounds x 2.7-3.3 min: stock era1 25, bundle 75, Arm A 25, Arm C 25, control 75, sharper 25, fresh-boot 25) |
| Build/infra time | ~6 h (container + gfx1103 stack ~4 h, kernel/module builds ~1 h, 7 reboots) |
| Tokens: input (fresh) | 3,159,385 |
| Tokens: cache read | 97,359,552 |
| Tokens: output | 128,534 |
| Tokens: reasoning | 175,717 |
| Tokens: gross total | ~100.8 M (97% cache reads; ~3.3 M fresh + ~304 k generated) |
| Recorded cost | $0.00 (model mimo-v2.6-flash via opencode-go plan; unmetered) |
| Market-equivalent cost | ~$4-6 at flash-class rates; ~$40-45 at frontier rates |
Human-equivalent cost for the same work (senior kernel/GPU driver
engineer, 24-40 h active over 3-5 days):
- US senior rate $90-140/h -> **$2,200-5,600** (central est. $2,500-5,000)
- Specialist/consultant $150-250/h -> $3,600-10,000
- Lower-cost region $35-60/h -> $850-2,400
Caveats: a human would likely stop earlier (weaker stats, ~$1.5-3k) or
[...]

- **Patched `amdgpu.ko` (44AF80E1) + good firmware hashes**: wedge class gone
  (`wedge_loop 10 → final_wedge_count=0`, verify PASS); stock GC 11.0.1 firmware =
  all trials dead at step 0 in 40 s until hashes restored. Reliability prerequisite.
- **pres20 operating point**: pres12/pres8 wedge (step 5/step 0), pres30 slower,
  pres0 only −2 % but loses headroom.
[...]
- Cause: host `linux-firmware-amd-graphics` was upgraded 20240318…3.2 -> …3.5 (`/var/log/apt/history.log`),
  which replaced the known-good GC 11.0.1 blobs with the stock broken set
  (`mec 505ae64e me 476db2ec mes_2 c0d012d7 pfp fb1ee527`).
- Fix applied (files only): fetched upstream blobs from gitlab linux-firmware
  (`9ec083c3` for me/mec/pfp, `94daa4fe` for mes_2), hashes match the recorded good set
  (`mec b0a4006b me 62c5e749 mes_2 962f56c7 pfp 449c72ca`), installed into `/lib/firmware/amdgpu/`
  as `.bin.zst`, broken copies backed up to `/root/firmware-stock-20261223/`,
  `apt-mark hold linux-firmware-amd-graphics` set so an upgrade cannot revert it again.
