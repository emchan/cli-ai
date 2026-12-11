# Intel GPU (UHD Graphics 630) notes

Hardware on this host:

- Intel Corporation CoffeeLake-S GT2 [UHD Graphics 630] (Gen9.5), shared system
  memory, no dedicated VRAM.
- `i915` driver is loaded (`/dev/dri/card1`, `/dev/dri/renderD128`).
- The machine also has an NVIDIA RTX 3060 (12 GB), which is the accelerator the
  CLIs actually use.

## Can Fooocus/FramePack use it?

No, not in any practical way:

- **PyTorch XPU: unsupported.** torch exposes the `torch.xpu` namespace
  (`has xpu: True`) but `torch.xpu.is_available()` is `False`. Intel's XPU
  backend targets Xe-architecture GPUs (Arc, Data Center GPU Max, newer
  iGPUs); Gen9.5 is not supported. CUDA/ROCm do not apply to Intel hardware.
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

`detect_backend()` in the CLIs never selects Intel hardware. With an NVIDIA
driver present it runs on CUDA; otherwise it falls back to CPU. Trace directory
names can contain the Intel GPU name because `test.sh`'s `detect_gpu_name()`
reads the first `lspci` VGA entry when `nvidia-smi` is absent - that is only a
label, not the compute device.

## Recommendation

Use the RTX 3060 (CUDA) or the CPU for this repository's workloads. The iGPU
is usable only through OpenVINO for small converted models, not for
Fooocus/FramePack.
