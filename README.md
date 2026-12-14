# cli-ai

This repository ports popular AI projects to a **command-line only interface**, removing the need for Gradio/web UIs. Each project retains its original license; these are wrappers around the upstream cores.

The initial versions target the original CUDA setup. Ports for ROCm and Google TPU are also included; see [learnings/tpu.md](learnings/tpu.md) and [learnings/fooocus-rocm.md](learnings/fooocus-rocm.md) for details. Ports are based on findings from [portpilot](https://github.com/emchan/portpilot); as projects are ported, updates will be propagated here in CLI form.

TPU runs are auto-detected (`torch.accelerator` reporting a `tpu` device) and can be forced with `CLI_AI_BACKEND=tpu`. They keep the pre-installed `torch_tpu` stack instead of creating a CUDA/ROCm environment.

## Optional CUDA attention backends

The CUDA paths can use optional SageAttention, FlashAttention and xFormers
kernels when they are installed, and fall back to PyTorch SDPA when they are
not. The default `auto` selection never changes your environment. FramePack
installs a kernel only when you explicitly request a missing one (and not in
`--test` mode); set `FRAMEPACK_SKIP_ATTENTION_INSTALL=1` to disable that.
Install versions that match your torch/CUDA build (`requirements_cuda_attention.txt`
is provided for Fooocus and FramePack; Stable Audio 3 exposes a `flash-attn`
extra).

| Package | Supported optional backends | Selector |
| --- | --- | --- |
| Fooocus | xFormers (native), FlashAttention/SageAttention (UNet/CLIP adapter) | `--attention-backend auto\|xformers\|flash\|sage\|sdpa` |
| FramePack | SageAttention, FlashAttention, xFormers (native) | `--attention-backend auto\|sage\|flash\|xformers\|sdpa` |
| Stable Audio 3 | FlashAttention (native) | `--attention-backend auto\|flash\|sdpa` |

The selectors only affect CUDA. ROCm, TPU and CPU runs retain their existing
attention behavior.

## Packages

- `packages/fooocus/` — Fooocus CLI (`fooocus-cli.py`), with ROCm and TPU ports
- `packages/framepack/` — FramePack CLI (`framepack-cli.py`), with CUDA and TPU ports

## Examples

### Fooocus

Generate an idyllic beachscape with roaring waves and a lighthouse, saving to `beach.png`:

```bash
python packages/fooocus/fooocus-cli.py "idyllic beach scape with roaring waves and a lighthouse" --output beach.png
```

### FramePack + demo

Generate a video from an input image:

```bash
python packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm"
```

On a TPU VM both commands are auto-detected and `demo.sh` runs unchanged:

```bash
bash demo.sh
```

TPU note: the first FramePack run is slow — it must download and read roughly
12 GB of checkpoints. The TPU has only ~16 GiB HBM, which is not enough to hold
FramePack's transformer, text encoders, VAE and image encoder at once, so the
CLI keeps the large models on CPU and dynamically loads/swaps weights onto the
TPU one stage at a time. Later runs are faster once the weights are cached.

## ROCm gfx1103 (AMD Radeon 780M / Phoenix APU) notes

This repo's ROCm CLIs default `HSA_OVERRIDE_GFX_VERSION=11.0.2` for `gfx1103`
systems so rocBLAS can load `gfx1102` Tensile kernels when `gfx1103` kernels are
not shipped. That is a compatibility workaround, not native support; mismatched
kernels can still produce `hipErrorLaunchFailure` on real workloads.

To support `gfx1103` natively (no override), rebuild the ROCm/PyTorch stack with
`AMDGPU_TARGETS` / `PYTORCH_ROCM_ARCH` including `gfx1103`. The key libraries are:

- **rocBLAS** (required): Tensile/hipBLAS GEMM kernels used by `F.linear` /
  `addmm` / matmul. Missing `gfx1103` Tensile libs cause errors like
  `Cannot read .../rocblas/library/TensileLibrary*.dat ... for GPU arch : gfx1103`.
- **MIOpen**: convolution and related kernels used by VAE/UNet paths.
- **AOTriton** (or the ROCm SDPA attention kernel package used by your PyTorch
  build): needed for `scaled_dot_product_attention` / flash-attention paths.
- **hipBLASLt**: only if your PyTorch build uses hipBLASLt for GEMMs
  (current ROCm 7.2 wheel here reports hipBLASLt unavailable / `USE_HIPSPARSELT=OFF`).
- **Composable Kernel (CK)**: only when the selected attention/GEMM backend
  depends on CK kernels for `gfx1103`.

See `platform/build_gfx1103_stack.sh` for a source-build script/template that
builds these components for `gfx1103` and then builds PyTorch against them.
See `learnings/GFX1103.md` for the full gfx1103 build, sampling-failure,
AOTriton, chunked-attention, and GTT-wedge investigation notes.

## Diffing CUDA vs ROCm runs

`test.sh` can emit JSONL runtime traces to compare the same workload on
different GPUs (for example, to pinpoint ROCm-only failures or memory issues).

```bash
TRACE=1 ./test.sh
```

Traces are written to `./trace-runs/<timestamp>-<gpu>/` (for example
`...-NVRTX3060/` or `...-AMD780M/`) as `fooocus.jsonl` and `framepack.jsonl`.
Each record includes startup env/torch/device info, periodic CPU/RAM/swap/GPU
samples, and per-op events with tensor shapes/dtypes/devices, allocation/memory
before/after, and dispatch timing.

Notes:
- GPU execution is asynchronous, so dispatch-time logs do not prove kernel
  completion order. `concurrency` fields mark ops as potentially overlapped.
- Full op tracing adds overhead; disable with `TRACE=0 ./test.sh`.
- Useful env vars: `TRACE_DIR`, `TRACE_INTERVAL`, `CLI_AI_TRACE_ALL_OPS`,
  `CLI_AI_TRACE_STACK`.
