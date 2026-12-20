#!/usr/bin/env python3
"""Regression check for the tiled-VAE-decode NaN bug (see GFX1103.md).

Runs the real HunyuanVideo VAE decode with slicing+tiling enabled (the
production configuration) on a random latent, through framepack-cli's
configure_attention_backend(). Before the masked-math SDPA fix, the
first decode in a process produced ~97% NaN values (mem-efficient
AOTriton first-call garbage in the decoder mid-block attention), which
the mp4 writer casts to pure-black 64px tiles.

Usage (container):
  env FRAMEPACK_CLI_SKIP_VENV=1 HSA_OVERRIDE_GFX_VERSION=11.0.3 \
    LD_LIBRARY_PATH=/work/build-gfx1103/install-aotriton15/lib:/work/build-gfx1103/install/lib:/opt/rocm/lib \
    ./build-gfx1103/torch-venv/bin/python platform/benchmark/verify_vae_tiled_decode.py

Set FRAMEPACK_SDPA_MASKED_MATH=0 to reproduce the bug (control).
Exits non-zero if any NaN/Inf or full-black 64px tile is found.
Note: this ROCm stack intermittently dies with hipErrorLaunchFailure
in fresh processes (the documented allocation lottery); if that
happens before any trial output, just rerun.
"""
import importlib.util
import os
import sys

os.environ.setdefault("HF_HOME", os.path.join(os.getcwd(), "hf_downloads"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", os.path.join(os.getcwd(), "hf_downloads", "hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main():
    root = os.path.dirname(os.path.dirname(os.getcwd()))
    spec = importlib.util.spec_from_file_location(
        "fpcli", os.path.join(root, "packages/framepack/framepack-cli.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.configure_attention_backend("auto")

    import torch
    from diffusers import AutoencoderKLHunyuanVideo

    vae = AutoencoderKLHunyuanVideo.from_pretrained(
        "hunyuanvideo-community/HunyuanVideo",
        subfolder="vae",
        torch_dtype=torch.float16,
        local_files_only=True,
    ).cuda().eval()
    vae.enable_slicing()
    vae.enable_tiling()

    failures = 0
    for trial in range(2):
        torch.manual_seed(99)
        lat = torch.randn(1, 16, 9, 68, 88, device="cuda", dtype=torch.float16)
        with torch.inference_mode():
            out = vae.decode(lat / vae.config.scaling_factor).sample
            torch.cuda.synchronize()
        nan = int(torch.isnan(out).sum())
        inf = int(torch.isinf(out).sum())
        u8 = (torch.clamp(out.float(), -1, 1) * 127.5 + 127.5).to(torch.uint8)
        black = u8 <= 8
        full_black_tiles = 0
        for ti in range(out.shape[2]):
            for ty in range(0, out.shape[3], 64):
                for tx in range(0, out.shape[4], 64):
                    if float(black[0, 0, ti, ty : ty + 64, tx : tx + 64].float().mean()) > 0.99:
                        full_black_tiles += 1
        print(
            f"trial{trial}: nan={nan}/{out.numel()} inf={inf} "
            f"fullblack64_tiles={full_black_tiles}",
            flush=True,
        )
        if nan or inf or full_black_tiles:
            failures += 1
        del out, u8, black, lat
        torch.cuda.empty_cache()

    print("FAIL" if failures else "PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
