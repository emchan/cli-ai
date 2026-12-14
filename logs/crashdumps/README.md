# GTT wedge crashdumps

Artifacts from the GTT wedge investigation (2026-12-14).

## Contents

- `devcd-capture-20261214-12-58.bin.gz` — amdgpu devcoredump
  (~5.8 MB) captured at a GPU wedge (device wedged, recovered
  through reset). Devcoredump appears at
  `/sys/class/drm/card1/device/devcoredump/data` for a brief
  window; a tight (1 ms) Python poll is required to catch it.
- `journal-boot0.log`, `journal-tail60.log`, `dmesg2.log`,
  `wedge-context.txt` — kernel journal + dmesg around the
  wedge.
- `wedge-test.log`, `wedge-test2.log`, `wedge-test-.log` —
  three of the five reproduction attempt logs (each ends with
  "unspecified launch failure", i.e. the wedge symptom).

## Wedge signature (every capture)

```
MES failed to respond to msg=REMOVE_QUEUE
failed to remove hardware queue from MES, doorbell=0x1000/0x1002
MES might be in unrecoverable state, issue a GPU reset
GPU reset(N) succeeded!
[drm] device wedged, but recovered through reset
```

## Reproduction scripts

- `wedge_capture.sh` — launches a full FramePack demo attempt
  (big_waves_crashing_before_a_storm, production config) and,
  once a GPU reset appears in the journal, dumps the journal
  tail and dmesg to the capture dir.
- `devcd_watch2.sh`, `devcd_watch_loop.sh`, `devcd_watch_py.py`
  — tight-poll watchers for the devcoredump at
  /sys/class/drm/card*/device/devcoredump/data.
- `churn_phasea.py`, `churn_phaseb.py` — standalone GTT
  churn repro attempt (hold ~26 GiB, clean OOM on next
  attempt; did not reproduce the wedge).

## How to trigger the problem (known triggers)

1. Allocation churn at ~25-28 GiB live GTT (clean OOM, then
   the next launch wedges).
2. SIGKILL of a GPU-busy process.
3. Peak memory-movement moments (DynamicSwap paging, first
   sampling step, section/decode transitions).
4. First-launch large tile allocations (chunked-attn GPU
   mode).

## Debugging pointers

- Journal: `journalctl -b -k --no-pager`, grep for
  "MES failed|REMOVE_QUEUE|doorbell|GPU reset|device wedged".
- dmesg: `sudo -n dmesg` (passwordless read access installed).
- devcoredump: poll
  /sys/class/drm/card*/device/devcoredump/data with a tight
  loop; read via `sudo -n cat`.
- MES log: `mes_log_enable=1` is on the cmdline (mes_log_enable
  is currently 1); debugfs is not mounted on -31 (reading
  debugfs files hangs on -44; opt-in only).
- collect_gpu_crash_dump.sh is the canonical collector (needs
  root).
- Workarounds in effect: -31 kernel default, fresh reboots,
  per-section checkpoints, retries with 60s pauses.

- `reproduce_wedge.sh` — self-contained reproduction: launches a
  full demo attempt, watches for a GPU reset, captures the
  devcd (via a tight Python poll), journal tail, and dmesg.
