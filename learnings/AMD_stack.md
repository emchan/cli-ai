# AMD software stack — FramePack down to MEC firmware (gfx1103 / Radeon 780M)

Single-map reference for everything we recompiled, changed, debugged, or
tweaked while getting FramePack to run natively on this GPU. Full evidence
trail (logs, scoreboards, dumps, A/B results) lives in
`learnings/GFX1103.md`; this file is the layered summary.

**Machine:** AMD Radeon 780M iGPU (Phoenix APU, RDNA3, `gfx1103`, GC 11.0.1,
PSP v13.0.4), ~61.4 GB RAM (MemTotal 61,455,448 kB), kernel
`7.0.0-31-generic`, Ubuntu 24.04, 32 G + 512 M swapfiles.

---

## Stack diagram (top → bottom)

```
demo.sh / test.sh / stable-audio / fooocus            ← workloads + launchers
│   demo.sh: env forwarding, GPU-tag detection (detect_gpu_tag FIXED)
│   harness: logs/crashdumps/trial_wedge_capture.sh, retry_loop.sh,
│            logs/perf/ab_campaign{1,2}.sh, sampler.sh, amd-perf recorder
│
├─ [container] podman, docker.io/rocm/dev-ubuntu-24.04:7.2  (cli-ai-podman.sh)
│       /dev/kfd + /dev/dri passthrough, groups video,render,nogroup,
│       cgroupfs fallback, repo mounted at /work, persistent build tree
│
├─ packages/framepack/framepack-cli.py                ← FramePack CLI layer
│       env gates (FRAMEPACK_*), load order, encoder freeing,
│       per-block empty_cache hooks, TeaCache, SDPA routing, OOM handling
│
├─ diffusers + lllyasviel FramePackI2V_HY model code
│       HunyuanVideoTransformer3DModel, AutoencoderKLHunyuanVideo,
│       TeaCache wrapper (thresh 0.15), chunked/manual SDPA wrapper
│
├─ PyTorch 2.14.1 (git 5c48869) + torchvision          ← SOURCE-BUILT gfx1103
│       build-gfx1103/torch-venv, hipified (build_amd.py),
│       get_arch_list() == ['gfx1103'], allocator/VA behavior findings,
│       budget = hipMemGetInfo vs KFD limit (56.00 GiB, see kernel layer)
│
├─ ROCm math libs (all SOURCE-BUILT → build-gfx1103/install/)
│   ├─ AOTriton 0.15b  libaotriton_v2.so  (mem-efficient SDPA / flash-longseq;
│   │      FlyDSL wheel + pinned LLVM; SONAME-shimmed onto 0.13.0 for libtorch_hip)
│   ├─ hipBLAS  rocm-7.2.0  libhipblas.so.3   (interface; built vs OUR rocBLAS)
│   │      └─ rocBLAS rocm-7.2.0  librocblas.so.5.2 + Tensile gfx1103
│   │             (151 files, Kernels.so-000-gfx1103.hsaco, …)
│   ├─ MIOpen rocm-7.2.0  libMIOpen.so.1.0   (conv/VAE; gfx1103 kernels JIT'd
│   │      at runtime via hiprtc/comgr — no precompiled gfx1103 DB)
│   └─ hipBLASLt  ← SYSTEM package only (/opt/rocm, ships gfx1103 libs)
│          DEAD END: HIPBLAS_STATUS_INVALID_VALUE on our shapes; torch build
│          reports it unavailable (preferred BLAS = rocBLAS via hipBLAS)
│
├─ HIP runtime → /dev/kfd (KFD) + /dev/dri (amdgpu DRM)
│
├─ kernel: amdgpu.ko + amdkfd + TTM   ← Ubuntu linux-hwe-7.0 source
│   │      7.0.0-31-generic (chosen over -44: 62 resets/1 section on -44)
│   │      PATCHED: upstream {733389c, 5b40c07} reset-path bundle
│   │      (srcversion 44AF80E1E63E03A32B5F8DC loaded; backup + --revert kept)
│   ├─ TTM / GTT budget: GRUB cmdline ttm.pages_limit=14680064
│   │      + amdgpu.gttsize=57344 → torch budget 29.30 → 56.00 GiB (+89%)
│   ├─ amdkfd: SVM evict → quiesce → remove_hw_queue_mes() → REMOVE_QUEUE
│   │      (the wedge onset chain; kfd_mem_limit phantom + TERM-leak findings)
│   ├─ MES firmware  gc_11_0_1_mes.bin / _mes_2.bin / _mes1.bin (KIQ)
│   │      (sched pipe; mes unchanged — already current)
│   └─ MEC firmware  gc_11_0_1_mec.bin   ★ WEDGE ROOT CAUSE — REPLACED ★
│          compute-queue preemption/removal handshake defect on the
│          XNACK-off SVM evict→quiesce path; fixed by upstream
│          linux-firmware 2026-10-09 build (mec sha256 b0a4006b…)
│
└─ hardware: gfx1103 GC 11.0.1, XNACK off, GTT = unified RAM carve-out
```

---

## Layer details

### 1. Workloads & launchers

| item | what we did |
|---|---|
| `demo.sh` | forwards perf env into the container; **`detect_gpu_tag` FIXED** — it ran `rocminfo \| grep -q` under pipefail → SIGPIPE (rc=141) made the GPU branch *always* fail, so runs got bogus `-CPU-` tags; now matches `gfx1103`/`780M` (`AMD780M` tag) |
| `test.sh` | end-to-end Fooocus + FramePack gate; EXIT:0 achieved (Dec 11) |
| `logs/crashdumps/trial_wedge_capture.sh` | step-6 A/B harness: launches one trial, captures `wedge-test.log`, `amd-perf.csv` (5 s cadence incl. `gtt_used_b`), journal/dmesg tails, wedge context |
| `logs/perf/ab_campaign{1,2}.sh` | sequential A/B campaign runners (flash config `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 FRAMEPACK_FLASH_LONGSEQ=1`, era step-6 methodology); campaign ② adds a GTT-hygiene abort (skip/abort if inherited `gtt_used > 40 GiB`) |
| `logs/perf/retry_loop.sh`, `sampler.sh`, `devcd_watcher.sh` | retry-until-complete loop, CSV sampler, devcoredump collector (root-only files via `sudo cp /sys/class/devcoredump/`) |

### 2. Container runtime

- `cli-ai-podman.sh` runs everything in `rocm/dev-ubuntu-24.04:7.2` with
  `/dev/kfd` + `/dev/dri` and supplementary groups `video,render,nogroup`
  (nogroup is required — rootless podman maps devices to `nobody:nogroup`
  mode 660, else `rocminfo` gets "Permission denied").
- Falls back to `--cgroup-manager=cgroupfs` when the user systemd bus is
  unavailable; `podman system migrate` clears stale "invalid internal
  status" state.
- **Never build in container `/tmp`** (lost with `--rm`); build tree is on
  the repo mount under `build-gfx1103/`.

### 3. `framepack-cli.py` (FramePack CLI layer)

**Recompiled/modified code:** our fork of the FramePack CLI. Notable
changes and the env gates it exposes:

| gate / change | purpose | status |
|---|---|---|
| `FRAMEPACK_EMPTY_CACHE` **(new, default unchanged)** | master switch for the per-block `empty_cache()` hooks (battery ② "emptycoff" trial) | added, uncommitted at time of writing → committed with campaign ② |
| `FRAMEPACK_EMPTY_CACHE_MODE` | cache-clearing mode | existing |
| `FRAMEPACK_PRESERVATION` (0/10/20/30) | `--gpu-memory-preservation` sweep; 20 adopted (step-0 survival) | adopted |
| `FRAMEPACK_LOAD_ORDER` | transformer-first vs conds-first load; transformer-first adopted (step-1 pass 3/3 vs 1/4) | adopted |
| freeing text/image encoders before sampling | process RAM ~33 → ~20 GiB | adopted |
| `FRAMEPACK_ATTENTION_CHUNKED` (`cpu`/`gpu`) | 512-token chunked SDPA to bound the 28.85 GiB math-score allocation; **cpu adopted** (carried the full timed run), **gpu still WEDGES post-fix (Source:1 ring timeout — second live trigger)** | cpu ✅ / gpu ❌ |
| `FRAMEPACK_CHUNKED_SDPA`, `FRAMEPACK_SDPA_MASKED_MATH` | chunked wrapper + masked/causal → MATH forcing (fixes AOTriton D512 silent garbage → black tiles; NaN 96.7% → 0) | adopted |
| `FRAMEPACK_LINEAR_TRANSPOSE` (+`_CACHE_MB`) | transposed contiguous Linear weights → faster rocBLAS NN-layout GEMM (int4 68.1→61.7 ms ≈ −9%, bit-identidentical; cached form 21%) | adopted |
| `FRAMEPACK_CONV` | conv3d temporal-tap decomposition around pathological MIOpen conv3d heuristics (one 256ch conv: 139 s → 0.7 s ≈ 200×) | adopted |
| `FRAMEPACK_DYNAMIC_SWAP_CACHE` | DynamicSwap GPU-copy cache (~2% at 2× peak GPU mem) | opt-in, default off |
| `FRAMEPACK_VAE_RESIDENT` / `FRAMEPACK_VAE_CPU` / `FRAMEPACK_VAE_TILING` | VAE residency/tiling strategies (long-tier pending test for `VAE_RESIDENT=1`) | VAE_CPU used for completion |
| `FRAMEPACK_TEACACHE_THRESH` | TeaCache threshold (default 0.15 on) | on, untuned |
| `FRAMEPACK_MEMSTATS_LOG/_INTERVAL` | per-interval `allocated/peak/reserved/cum_alloc` telemetry used by every A/B | debugging |
| `FRAMEPACK_FLASH_LONGSEQ` | flash long-sequence config (with `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` = "flash config") | default for trials |
| OOM-resume bug | handler at `framepack-cli.py:2595` nulls the encoders, then `:2375` derefs them → `AttributeError` masks the real `torch.OutOfMemoryError` | **open bug**, documented |

### 4. diffusers / model code

- Pipeline: `lllyasviel/FramePackI2V_HY` on diffusers'
  `HunyuanVideoTransformer3DModel` + `AutoencoderKLHunyuanVideo`
  (loaded/unloaded around sampling: "Unloaded AutoencoderKLHunyuanVideo
  as complete." appears in logs).
- TeaCache wrapper skips redundant transformer evaluations (upstream claim
  ~2.1×; **not isolated locally** — correctness exonerated, left on at
  0.15).
- Correctness fix at this layer: masked/causal attention forced to MATH
  backend + dispatcher fallback (AOTriton D512 kernels returned silent
  garbage → black tiles).

### 5. PyTorch (source-built)

- **Why source:** stock ROCm wheels ship **no gfx1103 kernels** for rocBLAS
  (Tensile), MIOpen DBs, or AOTriton images. `HSA_OVERRIDE_GFX_VERSION=11.0.2`
  only remaps loading — real workloads still hit `hipErrorLaunchFailure`.
- Build: `platform/build_gfx1103_stack.sh` → `JOBS=6 ./cli-ai-podman.sh
  --build-stack pytorch` into `build-gfx1103/torch-venv`
  (`--system-site-packages`; Ubuntu python is PEP 668). Hipify first
  (`python tools/amd_build/build_amd.py`). Torch **v2.14.1 (git 5c48869)**
  matches the prebuilt wheel commit; torchvision built from source too
  (wheel lacks `torchvision::nms` operator for our build).
- Verified: imports, sees `AMD Radeon 780M Graphics`,
  `get_arch_list() == ['gfx1103']`, GPU matmul vs CPU fp64 max err ~2e-5.
- **Allocation budget:** torch's total comes from `hipMemGetInfo` → KFD
  `get_available_memory = min(system, ttm, xcp)`; at defaults that is
  `MemTotal/2` = **29.30 GiB** (byte-exact vs TTM's `totalram/2` default).
  Raised to **56.00 GiB** — see kernel layer.
- Allocator findings (tried → rejected): `expandable_segments` (neutral),
  `max_split_size_mb` (no effect), `backend:cudaMallocAsync` (abort),
  `ROCBLAS_DEVICE_MEMORY_SIZE` (no effect), pinned staging weights
  (worse — duplicates ~26 GiB unevictable RAM), mapped zero-copy weights
  (GEMM 1.59× slower).
- Telemetry: `[memstats]` lines (allocated/peak/reserved/cum_alloc) from
  the FRAMEPACK_MEMSTATS gate; `torch.OutOfMemoryError` text used
  throughout A/B analysis (note: "free" in OOM text is measured against
  the **KFD limit**, not sysfs — see §8 phantom finding).

### 6. ROCm math libraries (all source-built, `build-gfx1103/install/`)

Component refs: rocBLAS/MIOpen/CK `rocm-7.2.0`, AOTriton `0.15b`
(default since Dec 11; `0.13b` is the script's no-FlyDSL fallback),
PyTorch `v2.14.1`.

| lib | key build flags / gotchas | result |
|---|---|---|
| **rocBLAS** (the critical piece) | `ROCBLAS_WITH_HIPBLASLT=OFF` (7.2 hard-requires hipblaslt pkg at configure otherwise); `TENSILE_VERSION=4.51.0` (build fetches Tensile `develop` but `find_package` pins EXACT — versions must match) | `lib/rocblas/library/gfx1103/` **151 files**, `librocblas.so.5.2` — fixes `Illegal seek for GPU arch : gfx1103` |
| **MIOpen** | `CMAKE_CXX_COMPILER=$ROCM_PATH/bin/amdclang++` (else GNU c++ rejects `--offload-arch`); `MIOPEN_USE_HIPBLASLT=OFF`, `USE_MLIR=OFF`, AI-tuning OFF (pulls frugally-deep/Eigen3); needs `clang-tidy` installed | `libMIOpen.so.1.0`; no precompiled gfx1103 DB → runtime JIT (works) |
| **AOTriton** | 0.14b+ refuse to configure without a locally built FlyDSL wheel (tripwire `third_party/flydsl-llvm.txt`); built FlyDSL wheel (`421935cc…`) from pinned LLVM tarball (`78302f03…`) → **0.15b**; `-DAOTRITON_NO_PYTHON=ON`; Triton pip-build needs `MAX_JOBS=$JOBS`, keep `JOBS<=6` (kernel build OOMs at `-j8` on this APU) | `libaotriton_v2.so.0.13.0` SONAME shim onto 0.15b for `libtorch_hip` (verified via `/proc/self/maps`); numerics match 0.13b |
| **hipBLAS** (easy to miss) | our rocBLAS does NOT produce `libhipblas.so`; host hipblas 3.8 needs rocBLAS symbols our 5.2 lacks → built `ROCm/hipBLAS@rocm-7.2.0` against our rocBLAS; **`LD_LIBRARY_PATH=$PREFIX/lib:/opt/rocm/lib` ordering matters** — `/opt/rocm`-first makes MIOpen's internal GEMMs hit host rocBLAS (no gfx1103 Tensile) and fail in VAE conv | consistent PREFIX quartet = the stack torch linked against |
| **hipBLASLt** | system apt ROCm 7.2 ships gfx1103 kernels in `/opt/rocm/lib/hipblaslt/library/gfx1103`, but `TORCH_BLAS_PREFER_HIPBLASLT=1` path **crashes (`HIPBLAS_STATUS_INVALID_VALUE`)** on our shapes; this torch build reports it unavailable (`USE_HIPSPARSELT=OFF`, preferred BLAS = rocBLAS) | ❌ dead end |
| AOTriton D512 spike kernels | opt-in mem-efficient D512 attention; correct but speed tied with MATH (untuned) | ⏸ not production |

### 7. KFD (amdkfd) — findings

- **Wedge onset chain** (traced through kernel source
  `~/kernelsrc/ubuntu31/linux-hwe-7.0-7.0.0`): page-table invalidation of
  GPU-registered host memory (userptr BO / SVM range, churned by DynamicSwap
  step-0) → MMU notifier (`amdgpu_mn_invalidate_range_start_hsa` /
  `svm_range_cpu_invalidate_pagetables`) → `kgd2kfd_quiesce_mm(mm,
  TRIGGER_SVM|TRIGGER_USERPTR)` → `kfd_process_evict_queues` →
  `remove_hw_queue_mes()` → **`MES failed to respond to msg=REMOVE_QUEUE`**
  → `amdgpu_amdkfd_reset_work` with `Source: 3` (`AMDGPU_RESET_SRC_MES`) →
  MODE2 reset → userspace sees `HIPBLAS_STATUS_INTERNAL_ERROR` /
  `unspecified launch failure`. Root cause of the timeout = **MEC firmware**
  (§9), not the driver.
- **`kfd_mem_limit` phantom (probe poisoning):** a big allocation probe
  (52 GiB) left residue in the KFD counter — HIP then reported
  **used = 38.19 GiB while sysfs GTT = 12.0 GiB** (+26 GiB phantom), so
  trials OOM'd at seemingly-low torch usage (pres20: "24.69 of 56 GiB,
  free 228 MiB" was really phantom + leak). **Rule: reboot after big
  allocation probes before any A/B; sysfs `gtt_used` alone does not reveal
  the phantom.**
- **TERM-leak:** SIGTERM/kill of a GPU-busy process leaks its GTT
  cumulatively (measured 12.8 → 23 GiB across kills; trial-start GTT
  0 → 27.5 → 27.7 GiB sequentially) until a GPU reset or reboot.
  **Rule: one big-footprint trial per boot, big-first ordering.**
- Observability: `/sys/class/drm/card1/device/mem_info_gtt_used` (sysfs,
  authoritative), `amd-perf.csv` recorder, dyndbg probes used:
  `kfd_process.c`, `kfd_device_queue_manager.c`,
  `amdgpu_amdkfd_gpuvm.c`, `kfd_svm.c +p`. Experiment levers that worked:
  `HSA_USERPTR_FOR_PAGED_MEM=0` (0 userptr BOs created → isolated the
  wedge to the SVM path), THP off (didn't help → not the only source).

### 8. Kernel: amdgpu / amdkfd / TTM

- **Kernel choice:** `7.0.0-31-generic` (GRUB default). `-44` has the
  doorbell-unpin reorder and an amdgpu regression (62 resets in 1 section).
- **Patched `amdgpu.ko` (recompiled):** upstream bundle
  **`{733389c, 5b40c07}`** hand-ported onto the exact Ubuntu
  `linux-hwe-7.0` 7.0.0-31 source (dpkg-source, `~/kernelsrc/patches-ablation`,
  round-trip byte-verified). Build matched the running kernel exactly:
  config synced (pahole 1.25 for `SCHED_CLASS_EXT` task_struct layout),
  `SUBLEVEL=0 LOCALVERSION=-31-generic`, stock `Module.symvers` → passes
  vermagic, **1132/1132 import CRCs**, export-CRC gates. Installed with
  stock backup; revert = `platform/install_patched_amdgpu.sh --revert`.
  Current loaded **srcversion `44AF80E1E63E03A32B5F8DC`**.
  - **Verdict:** both patches touch only reset-path functions
    (`amdgpu_device_gpu_recover`, `amdgpu_device_halt_activities`) →
    teardown-ordering hardening, **inert until a reset begins**; they are
    *not* the wedge fix (fix = MEC firmware, §9). Kept loaded as
    hardening; upstream `1ccd377` ("wait for the queue quiesce in
    concurrent SVM evictions", XNACK-off) is the matching kernel-side
    hardening to consider porting next. An `amdgpu.ko` one-liner fallback
    for the GTT budget (§ next) was documented but **unused**.
- **GTT / torch budget (GRUB cmdline, no recompile):**
  `ttm.pages_limit=14680064` (4 KiB pages = 56 GiB) **+**
  `amdgpu.gttsize=57344` (keep the GTT manager ≥ budget; the deprecated
  `amdgpu.gttsize` overrides `gtt_size` in `amdgpu_ttm.c`). Math:
  TTM default = `totalram/2` (7,681,931 pages = 29.30 GiB) →
  KFD `max_ttm_mem_limit = ttm_tt_pages_limit()<<12`, budget =
  `min(system 56.19, ttm 56, xcp)` = **56.00 GiB (+89%)**, torch total
  verified byte-exact. Verified in practice: 50 GiB touched, 56.0 GiB with
  32 GiB swap, full demo completed at the new budget.
- **Debug params on cmdline:** `amdgpu.mes_log_enable=1` (MES load-time
  log; debugfs read was blocked in one era), plus the budget params above.
  `amdgpu.cwsr_enable=1` already default (ruled out as the trigger, cf.
  TheRock#9861).
- **Residual live trigger:** `FRAMEPACK_ATTENTION_CHUNKED=gpu` (chunkgpu)
  **still wedges** post-firmware-fix (`Source: 1` ring timeout) — a second,
  distinct trigger under investigation.

### 9. Firmware (PSP / MES / MEC) — the actual root cause

Firmware files in `/lib/firmware/amdgpu/` for GC 11.0.1:

| file | role | status |
|---|---|---|
| `gc_11_0_1_mes.bin`, `gc_11_0_1_mes_2.bin` | MES sched pipe | unchanged (already current) |
| `gc_11_0_1_mes1.bin` | MES KIQ pipe (ring `mes_kiq_3.1.0`) | unchanged |
| `gc_11_0_1_me.bin`, `gc_11_0_1_pfp.bin` | ME/PFP front-end | **replaced** (part of the fix set) |
| **`gc_11_0_1_mec.bin`** | **MEC = compute-queue preemption/removal handshake** | **★ replaced — decisive file** |

- **The bug:** MEC firmware queue-removal/preemption defect, surfaced by
  the XNACK-off SVM evict→quiesce→`REMOVE_QUEUE` cycle. MES firmware ends
  up stuck at a fixed PC (`instr=0x74d4`, `dbg=0xfc000000`,
  `cntl=0x0c000000`), MES rings never drain (`rptr=0x0`) — byte-identical
  signature in **10/10 devcoredumps** (9 era + 1 fresh, analyzed by
  `logs/analyze_devcdumps.py`). First synchronous userspace failure:
  `hipblasGemmEx` bf16 → `HIPBLAS_STATUS_INTERNAL_ERROR`.
- **What we replaced:** Ubuntu `linux-firmware-amd-graphics
  20240318.git-0ubuntu3.5` shipped old `gc_11_0_1_{me,mec,mes_2,pfp}.bin`;
  replaced with the upstream **linux-firmware 2026-10-09 build
  (commit `9ec083c3`)**. sha256 of decompressed bins:

  | file | old | new |
  |---|---|---|
  | **mec** | `505ae64e…` | **`b0a4006b…`** |
  | me | `476db2ec…` | `62c5e749…` |
  | mes_2 | `c0d012d7…` | `962f56c7…` |
  | pfp | `fb1ee527…` | `449c72ca…` |

  Old set archived at `logs/perf/firmware-old/*.bin.zst` (committed).
  MEC version string stays `0x46` across the fix (contents differ).
- **External corroboration:** `ROCm/legacy-rocm-build#6386` — A/B on this
  exact GPU (780M / GC 11.0.1): old `gc_11_0_1_*` fails first run,
  **new `gc_11_0_1_mec.bin` alone → 20/20**, all four new blobs → 80/80 +
  full workload; amd-gfx LKML (Felix Kuehling, AMD: "MES queue eviction
  failures … most likely a MES firmware problem"); `ROCm/ROCm#6017`
  ("MES FW changes addressing the REMOVE_QUEUE hang");
  `torvalds/linux@1ccd377` (Nov 2026, XNACK-off concurrent-SVM-eviction
  quiesce — our kernel predates it).
- **Verified:** fresh boot → first attempt passed step 0 (was 21/21
  wedge at step 0 before), **2/2 full completions (228 / 232 min)**,
  SIGKILL-of-GPU-busy-process test clean (0 journal events, no reset),
  **wedge = 0 across every boot/run since** (both historical triggers
  handled).

### 10. Debug instrumentation (built during the campaign)

| tool | purpose |
|---|---|
| `logs/analyze_devcdumps.py` | devcoredump consensus analyzer (MES ring state, stuck PC, HQD/VMID teardown state) — 10/10 byte-identical signature |
| `logs/perf/devcd_watcher.sh` | safe (debugfs-free) devcoredump collector |
| `logs/wedge_loop.sh` | synthetic 50-step GTT-churn reproducer (1 wedge/25 rounds on stock; later stopped reproducing — attribution honestly recalibrated) |
| `logs/perf/trial_wedge_capture.sh` + `amd-perf.csv` | per-trial evidence bundle + 5 s resource recorder (`gtt_used_b`, …) |
| dyndbg / `HIP_LAUNCH_BLOCKING=1` / `HSA_USERPTR_FOR_PAGED_MEM=0` | kernel-path tracing, synchronous first-failure isolation, userptr-vs-SVM isolation (experiment 13) |
| `framepack-cli.py` `[memstats]` + `FRAMEPACK_SDPA_DEBUG(_REF)` | in-process allocator/attention telemetry |

---

## Master inventory — recompiled / changed / debugged / tweaked

**Recompiled from source (7 components):**
rocBLAS (rocm-7.2.0, Tensile 4.51.0 gfx1103) → MIOpen (rocm-7.2.0) →
AOTriton (0.15b + FlyDSL wheel + pinned LLVM; 0.13b fallback) → hipBLAS
(rocm-7.2.0, vs our rocBLAS) → PyTorch 2.14.1 (hipified, gfx1103) →
torchvision → **`amdgpu.ko`** (Ubuntu 7.0.0-31 source + `{733389c,
5b40c07}` reset-path bundle, CRC/vermagic-verified).

**Changed on the system (not recompiled):**
- **Firmware:** `gc_11_0_1_{me,mec,mes_2,pfp}.bin` ← upstream linux-firmware
  2026-10-09 (`9ec083c3`; mec `b0a4006b…`) — **the wedge fix**; old set
  archived in `logs/perf/firmware-old/`.
- **GRUB cmdline:** `ttm.pages_limit=14680064 amdgpu.gttsize=57344`
  (torch budget 29.30 → 56.00 GiB, no recompile) + `amdgpu.mes_log_enable=1`.
- **Kernel pin:** GRUB default `7.0.0-31-generic` (avoid `-44` regression).
- **Repo code:** `demo.sh` (`detect_gpu_tag` SIGPIPE fix, env forwarding),
  `framepack-cli.py` (gates/behaviors in §3 incl. the new
  `FRAMEPACK_EMPTY_CACHE` switch, and the open OOM-resume bug at
  `:2595`→`:2375`), `platform/build_gfx1103_stack.sh`,
  `platform/install_patched_amdgpu.sh` (backup/--revert),
  `cli-ai-podman.sh` (device/group/cgroup handling), trial/campaign
  harnesses under `logs/`.

**Tweaked at runtime (env/flags, no code change):**
flash config (`TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
FRAMEPACK_FLASH_LONGSEQ=1`), preservation sweep (0/10/20/30 → 20),
`FRAMEPACK_LOAD_ORDER` (transformer-first), TeaCache 0.15,
`FRAMEPACK_ATTENTION_CHUNKED=cpu` (gpu rejected — wedges),
`--latent-window-size 3`, `CLI_AI_DEBUG_CONV=sync` (fooocus first-conv
fault workaround), allocator knobs tried & rejected
(`expandable_segments`, `max_split_size_mb`, `cudaMallocAsync`,
`ROCBLAS_DEVICE_MEMORY_SIZE`, pinned/mapped weights, `HSA_OVERRIDE_GFX_VERSION`,
`TORCH_BLAS_PREFER_HIPBLASLT=1`).

**Debugged to closure:** wedge root cause (MEC firmware, experiments 1–13
+ 10 devcoredumps + external A/B); AOTriton D512 garbage (→ MATH forcing);
MIOpen conv3d pathology (→ temporal-tap decomposition, ~200×);
stock-wheel gfx1103 gaps (→ full source build); budget provenance
(`MemTotal/2` chain → `ttm.pages_limit`); `detect_gpu_tag` SIGPIPE;
KFD phantom-counter + TERM-leak rules (§7). **Open:** OOM-resume
`AttributeError`, chunkgpu `Source:1` wedge, campaign-② re-runs
(emptycoff confirm, dynswap/release/auto).

**Evidence:** `learnings/GFX1103.md` (full trail), `logs/perf/trials/`,
`logs/perf/firmware-old/`, `logs/perf/mec_versions_table.txt`,
`logs/perf/mec_analysis_report.txt`, `logs/perf/commits.txt`,
`platform/patches/`, `~/kernelsrc/`.
