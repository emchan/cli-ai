# Intel GPU (UHD Graphics 630) notes

## Executive summary

**Intel-specific fixes** (only needed for the UHD 630 / XPU path):

- Matched Intel driver set (`intel-level-zero-gpu 1.3.30049.10` +
  `intel-opencl-icd 24.26.30049.10`, both `libigc1`-generation) so PyTorch XPU
  sees 1 device and oneDNN finds the OpenCL device.
- `CLI_AI_BACKEND=xpu` in both CLIs (XPU wheel index + health probes).
- Fused SDPA replaced with matmul+softmax (Gen9 fused kernel fails/hangs).
- Fooocus: IPEX marker module, filled XPU memory-stats keys,
  `--attention-split`/`--disable-ipex-hijack`, pass-through anisotropic filter,
  128x128 Lightning test size.
- FramePack: `torch.xpu` memory helpers, causal Conv3d via Conv2d decomposition
  chunked to <=4 frames, smaller dummy VAE, `ONEDNN_VERBOSE=1` default,
  reduced test steps/seconds.
- Result: both test pipelines complete on the iGPU (slow smoke test only).

**Generic fixes** (apply to CUDA/ROCm/CPU as well, found while working here):

- Torch installs dropped `--no-deps` so CUDA runtime libraries match torch
  (mixed-stack `libcudart.so.12` failures).
- FramePack smoke test fits low-memory hosts (compact dummy configs) and writes
  MP4 via PyAV when the `ffmpeg` CLI is absent.
- Fooocus requirements are selected by detected backend.
- Runtime logging: dispatch mode no longer crashes torch inside
  `inference_mode`; gzip members are finalized across `os.execv` relaunches.
- Podman script: host-GPU image/passthrough selection, `keep-groups` only
  under `crun`, CDI fallback, effective apt/pip/conda caching (removed
  `docker-clean`), OpenCV libs, `PROGRESS.md` reporting.
- Repo history rewritten so all author/committer emails are `emchan@gmail.com`.

Hardware on this host:

- Intel Corporation CoffeeLake-S GT2 [UHD Graphics 630] (Gen9.5), shared system
  memory, no dedicated VRAM.
- `i915` driver is loaded (`/dev/dri/card1`, `/dev/dri/renderD128`).
- The machine also has an NVIDIA RTX 3060 (12 GB), which is the accelerator the
  CLIs actually use.

## Can Fooocus/FramePack use it?

Only as a slow pipeline smoke test through PyTorch XPU (with the workarounds
below), or for small OpenVINO models. Not for real generation:

- **PyTorch XPU works, with the right driver set.** Ubuntu noble does not
  ship the Level Zero GPU driver, so torch reports zero devices. Install the
  matched set from Intel's GPU repository (all `libigc1`-generation):
  `intel-level-zero-gpu 1.3.30049.10`, `intel-opencl-icd 24.26.30049.10`
  (same build number), `libigc1`, `libigdfcl1`, `libigdgmm12`. Newer
  `intel-opencl-icd` (25.x) needs `libigc2` and conflicts with Level Zero
  1.3.x. With the matched set, `torch 2.9.1+xpu` reports the UHD 630 and
  matmul/conv/groupnorm/softmax run on it. CUDA/ROCm do not apply to Intel
  hardware. XPU wheels exist for Python 3.10/3.11 (2.9.1) and 3.14 (2.15).
- **Fused SDPA does not work on Gen9.** fp16 fails with
  `ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION`, fp32 hangs. Both CLIs route
  `F.scaled_dot_product_attention` through a plain matmul + softmax on XPU
  (verified against fp32 reference, max error ~1e-3 in fp16). Chunking does
  not help; the 17958x17958 score matmul is ~14 s in oneDNN's ref kernel.
- **oneDNN Conv3d hangs** at the VAE's large causal convolutions
  (128->128, 544x704). FramePack implements `HunyuanVideoCausalConv3d` via
  Conv2d temporal decomposition on XPU (with a single-frame weight-sum
  optimization for the encoder). Fooocus needs no Conv3d workaround.
- **Fooocus test mode on XPU** uses a 128x128 image and the 4-step Lightning
  preset, split attention, `--disable-ipex-hijack`, a marker IPEX module
  (IPEX 2.8 is pinned to torch 2.8; torch 2.9 XPU is built in), filled
  `torch.xpu.memory_stats`, and a pass-through anisotropic filter (it took
  ~10 s fp32 / ~67 s fp16 per 128x128 call). At 512x512 it did not finish
  step 2 in 900 s; at 128x128 it completes in ~29 s.
- **Performance is not viable for real generation.** The iGPU has no
  dedicated VRAM (shared RAM) and the math-attention implementation is slow:
  FramePack test-mode sampling runs at roughly 20-30 s/step. This is a
  pipeline smoke test only.
- **OpenVINO works on the Gen9 iGPU** (verified in the `cli-ai-intel` Podman
  container): pass `/dev/dri` plus the host groups (`--group-add keep-groups`
  with crun), install `intel-opencl-icd`, and OpenVINO reports
  `['CPU', 'GPU']` with `GPU name: Intel(R) UHD Graphics 630 (iGPU)`. A tiny
  1024x1024 matmul ran on both: CPU 0.071 ms/call, GPU 0.246 ms/call (launch
  overhead dominates at that size). It is still an inference runtime for
  converted models: porting Fooocus (SDXL) or FramePack (13B HunyuanVideo
  transformer, video sampling, dynamic attention, custom ops) to it would be a
  large project with poor odds, and only realistic for small OpenVINO-ready
  models.
- **OpenCL/Vulkan** compute is present on the hardware, but PyTorch has no
  production backend for either.
- Even if a backend existed, the iGPU has no dedicated VRAM and a small
  fraction of the RTX 3060's compute, so a 13B diffusion pipeline would be
  unusably slow.

## How test.sh behaves

Both CLIs accept `CLI_AI_BACKEND=xpu` (or `intel`) explicitly. Auto-detection
still prefers CUDA when an NVIDIA driver is present and otherwise falls back
to CPU; it never selects Intel automatically. Trace directory names can contain
the Intel GPU name because `test.sh`'s `detect_gpu_name()` reads the first
`lspci` VGA entry when `nvidia-smi` is absent - that is only a label, not the
compute device.

## Problems encountered and resolutions

| # | Problem | Evidence / summary | Resolution / status |
|---|---|---|---|
| 1 | Neither CLI could select Intel | `detect_backend()` only knew `cuda`/`rocm`/`tpu`/`cpu`; default fell back to CUDA and crashed without an NVIDIA driver | Added `CLI_AI_BACKEND=xpu`/`intel`, XPU wheel index, and XPU health probes to both CLIs |
| 2 | `torch.xpu.is_available()` was `False` | CUDA-built torch reported 0 XPU devices; Ubuntu noble ships no Level Zero GPU driver | Installed Intel's GPU repo in `cli-ai-intel`; matched driver set (#3) makes `torch 2.9.1+xpu` report 1 device |
| 3 | Intel driver packages conflicted | `intel-opencl-icd` 25.18 needs `libigc2`; `intel-level-zero-gpu` 1.3.30049 needs `libigc1`; Ubuntu's 23.43 ICD needs an older `libigc1` than the repo's | Matched pair `intel-level-zero-gpu 1.3.30049.10` + `intel-opencl-icd 24.26.30049.10` (same build, both `libigc1`) |
| 4 | oneDNN: "OpenCL device not found" | XPU enumeration worked but matmul failed: no Intel OpenCL ICD registered | Install/register `intel-opencl-icd` (matched set, #3); matmul then passes |
| 5 | Fused SDPA unusable on Gen9 | fp16: `ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION`; fp32: hang. Op sweep: conv/groupnorm/linear/softmax/SiLU pass in fp32 and fp16 | Plain matmul + softmax replacement for `F.scaled_dot_product_attention` on XPU in both CLIs; verified vs fp32 reference (~1e-3 max error). Chunking/contiguous variants gave no speedup |
| 6 | Fooocus XPU gate requires IPEX | Upstream enables XPU only if `intel_extension_for_pytorch` imports; real IPEX 2.8 is pinned to torch 2.8, torch 2.9 XPU is built in | Marker module (with `__spec__`) registered on XPU only; transformers' `find_spec` crash fixed by the spec |
| 7 | `torch.xpu.optimize` missing | IPEX-only API called during Fooocus model load | `--disable-ipex-hijack` on XPU |
| 8 | `torch.xpu.memory_stats()` empty | Fooocus read `reserved_bytes.all.current` and raised `KeyError` | Wrapper fills CUDA-style keys from `memory_reserved`/`memory_allocated` |
| 9 | Fooocus anisotropic filter pathologically slow | ~9.7 s (fp32) / ~67 s (fp16) per 128x128 call, every sampling step | Pass-through (identity) on XPU; sharpening becomes a no-op (documented deviation) |
| 10 | Full-size Fooocus doesn't finish on XPU | 1152x896: no completed step in 25 min. 512x512: step 1 in ~38 s, no step 2 in 900 s | XPU test mode uses 128x128 + 4-step Lightning; completes in ~29 s and writes a PNG. Real-size performance remains unresolved |
| 11 | FramePack memory helpers are CUDA-only | `diffusers_helper.memory` calls `torch.cuda.current_device()` at import and `torch.cuda.memory_stats()` at runtime | XPU branch imports it under the CPU stub, sets `gpu=xpu:0`, replaces helpers with `torch.xpu` versions |
| 12 | oneDNN Conv3d hangs in FramePack's VAE | Exact 128->128 causal Conv3d at 544x704 never returns (contiguous and channels-last); simple Conv3d/Conv2d pass | `HunyuanVideoCausalConv3d` via Conv2d temporal decomposition (single-frame weight-sum shortcut for the encoder); VAE encoding then passes |
| 13 | oneDNN direct Conv2d hangs at large batch | Isolated: batch 1 and 5 (512ch, 130x130) pass; batch 9 aborts/hangs — the decoder's frame-stacked shape | Chunk decomposition frames to <=4 per Conv2d call, and shrink the dummy VAE (64/128/256/256 ch, 1 layer/block; latent channels stay 16) in XPU test mode. Verified: reduced test (`--steps 2 --seconds 1`) completes with rc=0 and writes a valid 704x544 h264 video (37 frames) |
| 14 | Apparent hangs were queue waits | Faulthandler showed the sampler spinning in scalar sync (`aten.is_nonzero`, `torch.tensor(list)`) at ~98% CPU while queued GPU work drained; runtime log named the op (age 215 s). Non-verbose runs consistently stalled after sampling step 1; `ONEDNN_VERBOSE=1` runs progressed | Diagnosis method plus workaround: the XPU branch sets `ONEDNN_VERBOSE=1` by default (override with `ONEDNN_VERBOSE=0`), which serializes primitive completion. Still slow in absolute terms |
| 15 | Environment split (Python 3.10 vs 3.11) | Fooocus pinned to 3.10; FramePack env built on 3.11; container default `python` is Miniforge 3.14 | Separate conda envs in `cli-ai-intel`: `/root/xpu310` and `/root/xpu311` (both torch 2.9.1+xpu); run FramePack with `FRAMEPACK_CLI_SKIP_VENV=1` |
| 16 | Silent empty dependency install | `podman exec` without `-i` copied nothing; requirements file was empty and `gradio` missing despite exit 0 | Copy with `podman cp`; reinstall verified (`gradio 3.41.2`) |
| 17 | Runtime-logger dispatch hook crashed Fooocus on torch 2.1 | Entering a `TorchDispatchMode` inside `inference_mode` raised "Cannot set version_counter for inference tensor" | Enter the mode at thread start and skip when already in inference mode; `CLI_AI_RUNTIME_LOG=0` used for XPU probes |

## Intel-specific code changes

- `cli-ai-podman.sh`: pass `/dev/dri` plus host groups (`keep-groups`) in every
  accelerator mode, so OpenVINO/XPU can reach the Intel render node.
- Both CLIs (`packages/fooocus/fooocus-cli.py`,
  `packages/framepack/framepack-cli.py`): accept `CLI_AI_BACKEND=xpu`/`intel`,
  use the `https://download.pytorch.org/whl/xpu` index, and probe
  `torch.xpu.is_available()` in environment checks.
- Fooocus XPU path: marker `intel_extension_for_pytorch` module (with
  `__spec__`), filled `torch.xpu.memory_stats` keys, `--attention-split` and
  `--disable-ipex-hijack`, global math-SDPA replacement, pass-through
  anisotropic filter, and 128x128 + Lightning-4 test size.
- FramePack XPU path: `torch.xpu` memory helpers with `gpu=xpu:0` (import stub
  for the CUDA-only `diffusers_helper.memory`), math SDPA, causal Conv3d via
  Conv2d decomposition chunked to <=4 frames, smaller dummy VAE (64/128/256/256
  channels, 1 layer/block; latent channels stay 16), `ONEDNN_VERBOSE=1` by
  default, and reduced test defaults (`steps<=2`, `seconds<=1`).
- Container environments (not in git): matched Intel driver set in
  `cli-ai-intel`; `/root/xpu310` (Fooocus, Python 3.10, torch 2.9.1+xpu) and
  `/root/xpu311` (FramePack, Python 3.11, torch 2.9.1+xpu).

Verified results: Fooocus XPU test completes (~29 s, writes PNG); FramePack
XPU test completes rc=0 and writes a valid 704x544 h264 video (37 frames).
Timed clean rerun (prior video/checkpoints/quant cache erased, new defaults
only, no `--steps`/`--seconds` args): rc=0, elapsed 2690 s (44m50s), valid
704x544 h264, 37 frames, 1.23 s.

## Backend isolation (no conflicts with CUDA/ROCm/TPU/CPU)

All XPU changes in `fooocus-cli.py`/`framepack-cli.py` are gated on
`BACKEND == "xpu"` (12 gates in the `rocm..inteligpu` diff: 235 insertions,
3 deletions — the deletions are only the dummy-VAE config lines, replaced by
variables that default to the full-size config for non-XPU backends). Since
`BACKEND` is a single value, the paths are mutually exclusive:

- CUDA: Fooocus flags take the first `cuda` branch; FramePack takes the
  original `else` memory import. Import-time patches (IPEX marker, memory
  stats wrapper, SDPA replacement, anisotropic pass-through) never execute.
- TPU: Fooocus checks TPU before XPU; `_requirements_file()` still returns
  `()` for TPU. FramePack TPU falls through to the original import, unchanged.
- ROCm/CPU: XPU index/probe/override entries are additive; existing entries
  and fallbacks are unchanged.

Caveats (XPU only): forcing `CLI_AI_BACKEND=xpu` on a CUDA/TPU machine makes
the bootstrap reinstall torch from the XPU index (by design); the IPEX marker
module is registered only on XPU; `ONEDNN_VERBOSE=1` is set by default only in
FramePack's XPU branch (override with `ONEDNN_VERBOSE=0`); Fooocus has no
explicit `xpu` requirements entry, so it falls back to
`requirements_rocm.txt` (unpinned torch) with the XPU index, after which
`_ensure_torch_build()` installs the XPU build. The SDPA/Conv3d monkeypatches
are process-global but installed only in XPU processes, and the Conv3d patch
falls back to the original forward for non-XPU tensors.

## Gen9/Gen11 legacy runtime note (Iris Plus 655 / UHD 6xx etc.)

On Ubuntu 22.04 (jammy) with an Intel Iris Plus Graphics 655 (Gen9.5), installing
the latest Intel compute runtime from `repositories.intel.com/gpu` (e.g.
`intel-opencl-icd 24.39.31294.20`) left `clinfo` with **0 platforms** because
newer NEO releases dropped Gen8-Gen11 support.

Fix: downgrade to a matched Gen9-compatible build pair (same build number):

```bash
sudo apt-get install -y --allow-downgrades \
  intel-opencl-icd=24.22.29735.27-914~22.04 \
  intel-level-zero-gpu=1.3.29735.27-914~22.04 \
  libigc1=1.0.16900.24-914~22.04 \
  libigdfcl1=1.0.16900.24-914~22.04 \
  libigdgmm12=22.3.19-903~22.04
```

`platform/install_intel_gpu.sh` now auto-detects legacy Gen9/Gen11-class iGPUs
and installs this pinned set by default (`INTEL_GPU_LEGACY_GEN9=auto|1|0`).

## Gen9 XPU torch pin (Iris Plus 655) + hang monitor

On this host (Iris Plus 655 / Gen9.5, `intel-level-zero-gpu 1.3.29735.27-914`),
`torch 2.14.1+xpu` (and 2.15.x) hung during Fooocus UNet sampling: GPU idle/RC6
100% while the worker was blocked inside a oneDNN SYCL `linear` op
(`ldm_patched/modules/ops.py` linear forward). `torch 2.9.1+xpu` (py3.10,
`torchvision 0.24.1+xpu`) completed the smoke test (4/4, image produced).

- Fooocus: `packages/fooocus/requirements_xpu.txt` pins `torch==2.9.1+xpu` and
  is selected for `CLI_AI_BACKEND=xpu|intel` (`packages/fooocus/fooocus-cli.py`).
- FramePack: `_ensure_torch_build()` pins the same for XPU
  (`packages/framepack/framepack-cli.py`). `packages/framepack/requirements.txt`
  relaxes `numpy`/`scipy` (`numpy>=1.26.2`, `scipy>=1.13.0`) to avoid the
  numpy2/scipy ABI mismatch seen with torch 2.9.1+xpu.
- Monitor: `platform/watch_intel_gpu.sh` (`intel_gpu_top -J`) warns on sustained
  GPU idle; `demo.sh`/`test.sh` start it for `xpu|intel` (warn after 600s).

Container note: a fresh container with mounted host L0/IGC libs saw XPU
(`torch.xpu.is_available()==True`) but hit `RuntimeError: could not create a
primitive` on Gen9 — prefer installing the matching Gen9 userspace packages
inside the container (same 24.22/1.3.29735 legacy pair) rather than bind-mounting
host libs.

## Recommendation

Use the RTX 3060 (CUDA) or the CPU for real generation. The iGPU can run the
Fooocus/FramePack smoke-test pipelines through PyTorch XPU with the workarounds
above (pinned torch), but only as a slow smoke test. OpenVINO also works for
small converted models.

## GEMM shape benchmark on UHD 630 (2026-12-27): int8/int4 rows at 1024³; ≥2048³ impractical

Same `test_operators.py` GEMM section as the RTX 3060 run (now extended with
int8_wo/int4_wo torchao weight-only rows; shapes prod 17226x3072x3072 +
4096³, plus `TEST_OPERATORS_GEMM_SHAPES` override). Results CSV:
`logs/perf/intel/test_operators_results_xpu29.csv`.

Setup rediscovered (both losses from the earlier notes repeated):
- Intel GPU apt repo (`repositories.intel.com/gpu/ubuntu noble client`) is
  required for `intel-level-zero-gpu`. The repo's current NEO
  **24.39.31294 dropped Gen9 enumeration entirely** (clinfo: 1 platform,
  NVIDIA only, even as root). Downgrading to the matched pair
  `intel-opencl-icd 24.22.29735.27-914~24.04` +
  `intel-level-zero-gpu 1.3.29735.27-914~24.04` restores enumeration
  (the notes' exact 24.26.30049.10 pair is no longer in the repo).
- torch **2.16.0+xpu hangs on the first matmul** on Gen9 (second
  confirmation the pairing matters); torch **2.9.1+xpu works**. Venv:
  `~/venv-xpu29` (python3.12) + torchao 0.14.1 `--no-deps`.
  Pitfall: don't put venvs under `/tmp/opencode` — it's a 16 GB tmpfs and
  two torch venvs filled it (`No space left on device` mid-install).

Measured (1024³, 5 iters; 2.147 GFLOP/iter):

| precision | ms/iter | TFLOPS |
|---|---|---|
| bf16 | 364.1 | 0.01 |
| fp16 | 366.2 | 0.01 |
| int8 (`torch._int_mm`) | 1158.8 | 0.00 |
| int8_wo (torchao) | 354.1 | 0.01 |
| int4_wo (torchao) | 355.4 | 0.01 |
| fp32 | SKIP (by design, below) | — |

Quant correctness on XPU: int8_wo err 0.0053, int4_wo 0.0688, NF4 manual
0.1161 (PASS); `int8_dynamic` SKIP (CPU-only path device mismatch,
pre-existing). Profiler classification is uninformative on XPU (CPU-only
profiler activities; top kernel = `aten::mm` / `torchao::dequantize_affine`).

Shape ceiling (each: killed after >15–19 min with no row; py-spy native
stack = busy-spin in `urQueueFinish` (L0) via `torch.xpu.synchronize`,
neo_compiler_cache not growing):
- fp32 at 1024³ skipped by an explicit guard in `test_gemm_throughput`
  (did not complete warmup in earlier >10 min attempts at prod shape).
- bf16 at 2048³, 4096³ and prod 17226x3072x3072: no completed row.
  bf16 1024³ works only after a ~42 s first-kernel JIT.
Interpretation: oneDNN-on-Gen9 GEMM JIT/execution does not scale to
benchmark shapes in this stack; the 1024³ rows (~6 GFLOPS effective,
ref-kernel class) are the usable Intel numbers. Gen9 has no bf16/int8
matrix hardware in the SYCL path used here regardless — int8/int4 rows
are dequantize/ref kernels, ~3× slower than bf16 at 1024³ for `_int_mm`.

