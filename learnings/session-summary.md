# Session summary: changes and bug fixes

Date: 2026-12-10/12. Branches: `rocm` (main line of work), `inteligpu` (Intel GPU).

## Committed changes

### Podman runtime (`cli-ai-podman.sh`)
- Created the container runner: workspace bind-mounted at `/work`, named volumes
  for apt archives/lists, pip cache and Miniforge, OpenCode V2 installed, host
  OpenCode config bind-mounted at `/root/.config/opencode`.
- Host GPU detection picks the base image (NVIDIA CUDA / AMD ROCm / plain
  Ubuntu) and passthrough (NVIDIA CDI with a direct device/library fallback;
  AMD `/dev/kfd` + `/dev/dri` with `keep-groups` only under `crun`).
- `--build-stack` restricted to ROCm; `--directive`/`--directive-file` modes.
- Progress reporting to `PROGRESS.md` (milestones + mirrored output).
- Cache fixes: removed the image `docker-clean` apt hook (it deleted `.deb`s
  and defeated the apt-cache volume); pinned `PIP_CACHE_DIR`/`CONDA_PKGS_DIRS`
  to volumes; added `libgl1`/`libglib2.0-0` for OpenCV.
- `platform/gpu-limit.sh`: caps NVIDIA power at 80% of default.

### Structured runtime logging (`packages/runtime_log.py`, both CLIs)
- Gzipped `logs/APP-YYYYMMDDHHMM-HOST-HW.log.gz` with hardware/OS/environment/
  `lspci`/GPU header.
- 10 s samples: stage, CPU (system/process/per-core), RAM/swap/RSS, GPU
  util/power/temp, dedicated vs shared memory, running kernels with caller
  stacks, concurrency/overlap, and per-interval kernel aggregates (count,
  time, shapes, dtypes, modules, parameter names, argument names).

### Fooocus / FramePack (host, CUDA/CPU)
- Fooocus requirements selected by detected backend (NVIDIA/ROCm/CPU) instead
  of always the ROCm set.
- FramePack smoke test runnable on low-memory hosts (compact dummy configs
  when <64 GB RAM); PyAV MP4 fallback when the `ffmpeg` CLI is missing.
- Torch installs no longer use `--no-deps` (mixed CUDA stacks broke imports).

### Intel GPU (`inteligpu` branch; details in `learnings/intel-gpu.md`)
- `cli-ai-podman.sh` passes `/dev/dri` + host groups in every mode.
- `CLI_AI_BACKEND=xpu` in both CLIs (wheel index, health probes, requirements).
- Fooocus: IPEX marker module, filled `torch.xpu.memory_stats` keys, split
  attention, `--disable-ipex-hijack`, math SDPA, pass-through anisotropic
  filter, 128x128 Lightning test size. Verified on UHD 630 (~29 s).
- FramePack: `torch.xpu` memory helpers, math SDPA, causal Conv3d via Conv2d
  decomposition chunked to <=4 frames, smaller dummy VAE, `ONEDNN_VERBOSE=1`
  default, reduced test steps/seconds. Verified rc=0, valid 704x544 h264.

## Bugs fixed (root causes)
1. Mixed CUDA stacks from `--no-deps` torch installs (`libcudart.so.12` missing).
2. FramePack test OOM on a 31 GB host with full-size dummy models.
3. MP4 export failing without the `ffmpeg` CLI.
4. Runtime-logger dispatch mode crashing torch 2.1 inside `inference_mode`
   ("Cannot set version_counter"); gzip members truncated across `os.execv`.
5. Podman script: `OPENCODE_VERSION` unbound crash, `keep-groups` under
   `runc`, nonexistent `half` apt package, `docker-clean` defeating the apt
   cache, missing OpenCV libraries.
6. Intel XPU: unmatched Level Zero/OpenCL driver generations, fused SDPA
   group-size failure, oneDNN Conv3d and large-batch Conv2d hangs, IPEX
   version pinning, empty XPU memory stats, slow anisotropic filter.

## History rewrite (2026-12-12)
All commit author/committer emails were rewritten to `emchan@gmail.com`
(single affected commit was the PR #1 merge `f8e434b`: author
`emchan@cs.stanford.edu`, committer `noreply@github.com`). Branches `main`,
`rocm`, `inteligpu`, `gfx1103` were rewritten with `git filter-branch` and
force-pushed; hashes changed for all descendants of that merge. No mentions of
`ellick.chan@intel.com` or `you@example.com` existed in files or history.

## Still open
- Timed Intel rerun (clean artifacts) was still in progress at time of writing.
- Literal `./test.sh` on XPU needs per-CLI interpreters (Fooocus py3.10,
  FramePack py3.11); CLIs were verified individually with reduced parameters.
- Intel performance is smoke-test-only; RTX 3060/CPU remain practical choices.
- NVIDIA CDI spec still absent (manual device/library passthrough used).

## 2026-12-13: test.sh on the WSL2 GPU in podman

- `podman run` fails on WSL2 with `statfs /dev/mqueue: no such file or directory`
  unless the host mounts it: `sudo mkdir -p /dev/mqueue && sudo mount -t mqueue none /dev/mqueue`.
- WSL2 exposes the GPU as `/dev/dxg` with the driver in `/usr/lib/wsl` (no
  `/dev/nvidia*` nodes, no CDI spec). `cli-ai-podman.sh` now passes
  `--device=/dev/dxg`, mounts the whole `/usr/lib/wsl` (mounting only `lib`
  fails - it is a drvfs mount that does not propagate), sets
  `LD_LIBRARY_PATH=/usr/lib/wsl/lib` and links `nvidia-smi` into `/usr/local/bin`.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by default in
  `fooocus-cli.py`) makes CUDA fail on WSL2 with
  `CUDA driver error: unknown error` during host->device model moves; running
  with `max_split_size_mb:128` fixes it.
- FramePack's cu128 torch has no Pascal kernels (sm_61 unsupported) and
  `cudnn_sdp_enabled` needs torch >= 2.3; torch 2.5.1+cu121 is the version
  window that satisfies both.
- With those fixes `test.sh` completes in the `cli-ai` container on the
  GTX 1080: fooocus ~7.4 s/it, framepack ~4.5 s/it.
