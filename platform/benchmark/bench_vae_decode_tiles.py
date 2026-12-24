#!/usr/bin/env python3
"""Benchmark VAE decode tile configurations on the real HunyuanVideo VAE.

Production uses AutoencoderKLHunyuanVideo with enable_slicing()+enable_tiling()
defaults (spatial 256/192 px, temporal 16/12 frames). For a 384-px section the
latent is (1,16,9,68,88) -> (1,3,33,544,704) pixels; defaults produce 3 temporal
x 12 spatial = 36 tile decodes (~2.4x the full-volume compute).

Measures default tiled vs no-spatial-tiling (temporal tiles only, full
spatial) vs single-pass untiled vs larger spatial tiles, with warm timing
(MIOpen kernel compile amortised by a first call), peak GPU memory, and
max-abs / PSNR agreement against the default-tiled output.

Run inside the container:
  HSA_OVERRIDE_GFX_VERSION=11.0.3 /work/build-gfx1103/torch-venv/bin/python \
      platform/benchmark/bench_vae_decode_tiles.py
"""
import gc
import math
import os
import sys
import time

os.environ.setdefault("HF_HOME", "/work/hf_downloads")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/work/hf_downloads/hub")

import torch
from diffusers import AutoencoderKLHunyuanVideo

# Mirror framepack-cli.py's ROCm conv3d temporal-tap decomposition (without it
# the VAE decoder's conv3d hits MIOpen's pathological conv3d solver: >25 min
# timeout / launch failure in the raw diffusers path).
import torch.nn.functional as _F3


def _triple(v):
    return (v, v, v) if isinstance(v, int) else tuple(v)


_orig_conv3d = _F3.conv3d
_conv3d_stats = {"decomp": 0, "raw": 0}
_T0 = time.perf_counter()


def _conv3d_decomp(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if (
        not isinstance(input, torch.Tensor)
        or not input.is_cuda
        or weight.dim() != 5
        or groups != 1
        or _triple(dilation) != (1, 1, 1)
        or _triple(stride)[0] != 1
        or weight.shape[1] < 64
    ):
        _conv3d_stats["raw"] += 1
        if _conv3d_stats["raw"] == 1:
            print(f"conv3d RAW fallback: in={tuple(input.shape)} w={tuple(weight.shape)} "
                  f"stride={stride} pad={padding} groups={groups} cuda={input.is_cuda}", flush=True)
        return _orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
    _conv3d_stats["decomp"] += 1
    if _conv3d_stats["decomp"] % 50 == 1:
        print(f"  [{time.perf_counter()-_T0:7.1f}s] conv3d decomp "
              f"#{_conv3d_stats['decomp']} (raw={_conv3d_stats['raw']})", flush=True)
    if _conv3d_stats["decomp"] == 1:
        print(f"conv3d DECOMP: in={tuple(input.shape)} w={tuple(weight.shape)} "
              f"stride={stride} pad={padding}", flush=True)
    pt, ph, pw = _triple(padding)
    st = _triple(stride)
    x = input
    if pt or ph or pw:
        x = _F3.pad(x, (pw, pw, ph, ph, pt, pt))
    kd = weight.shape[2]
    t_out = x.shape[2] - kd + 1
    n, cin, _, h, wdt = x.shape
    cout = weight.shape[0]
    acc = None
    for k in range(kd):
        xs = x[:, :, k:k + t_out].permute(0, 2, 1, 3, 4).reshape(n * t_out, cin, h, wdt)
        o2 = _F3.conv2d(xs, weight[:, :, k], bias=None, stride=st[1:], padding=0)
        o5 = o2.reshape(n, t_out, cout, o2.shape[2], o2.shape[3]).permute(0, 2, 1, 3, 4)
        acc = o5 if acc is None else acc + o5
    if bias is not None:
        acc = acc + bias.view(1, -1, 1, 1, 1)
    return acc.contiguous()


_F3.conv3d = _conv3d_decomp

_orig_conv2d = _F3.conv2d


def _conv2d_trace(input, weight, *a, **kw):
    if os.environ.get("BENCH_TRACE_CONV") == "1":
        print(f"  [{time.perf_counter()-_T0:7.1f}s] conv2d in={tuple(input.shape)} "
              f"w={tuple(weight.shape)} stride={a[0] if a else kw.get('stride')} "
              f"pad={a[1] if len(a) > 1 else kw.get('padding')}", flush=True)
    return _orig_conv2d(input, weight, *a, **kw)


_F3.conv2d = _conv2d_trace

_orig_sdpa = torch.nn.functional.scaled_dot_product_attention
_sdpa_shapes = {}


def _sdpa_track(q, k, v, *a, **kw):
    key = (tuple(q.shape), kw.get("attn_mask") is not None, kw.get("is_causal", False))
    if key not in _sdpa_shapes:
        _sdpa_shapes[key] = 0
        print(f"  [{time.perf_counter()-_T0:7.1f}s] sdpa shape={key}",
              flush=True)
    _sdpa_shapes[key] += 1
    return _orig_sdpa(q, k, v, *a, **kw)


torch.nn.functional.scaled_dot_product_attention = _sdpa_track

torch.manual_seed(0)
dev = "cuda"
dtype = torch.float16
latent = (torch.randn(1, 16, 10, 68, 88, device=dev, dtype=dtype) * 0.5).contiguous()


def configure(vae, mode):
    # reset to library defaults first
    vae.use_framewise_decoding = True
    vae.tile_sample_min_height = 256
    vae.tile_sample_min_width = 256
    vae.tile_sample_min_num_frames = 16
    vae.tile_sample_stride_height = 192
    vae.tile_sample_stride_width = 192
    vae.tile_sample_stride_num_frames = 12
    if mode == "default_tiled":
        vae.enable_tiling()
    elif mode == "temporal_only":
        # framewise tiling on, spatial tiling off -> 3 full-spatial decodes
        vae.disable_tiling()
    elif mode == "single_pass":
        vae.disable_tiling()
        vae.use_framewise_decoding = False
    elif mode == "spatial384_temp_on":
        vae.enable_tiling(tile_sample_min_height=384, tile_sample_min_width=384,
                          tile_sample_min_num_frames=16,
                          tile_sample_stride_height=320, tile_sample_stride_width=320,
                          tile_sample_stride_num_frames=12)
    elif mode == "spatial512_temp_on":
        vae.enable_tiling(tile_sample_min_height=512, tile_sample_min_width=512,
                          tile_sample_min_num_frames=16,
                          tile_sample_stride_height=448, tile_sample_stride_width=448,
                          tile_sample_stride_num_frames=12)
    elif mode == "spatial_only":
        # temporal tiling off (min frames > 9 latent -> no framewise), spatial tiled
        vae.enable_tiling(tile_sample_min_num_frames=64,
                          tile_sample_stride_num_frames=60)
    else:
        raise ValueError(mode)


def decode(vae):
    return vae.decode(latent, return_dict=False)[0]


def main():
    print("loading vae...", flush=True)
    vae = AutoencoderKLHunyuanVideo.from_pretrained(
        "hunyuanvideo-community/HunyuanVideo", subfolder="vae",
        torch_dtype=dtype, low_cpu_mem_usage=True, local_files_only=True,
    )
    print("loaded; moving to cuda...", flush=True)
    vae = vae.to(dev).eval()
    print("on cuda", flush=True)
    vae.enable_slicing()

    base = None
    modes = sys.argv[1:] or ["default_tiled", "temporal_only", "spatial_only",
                             "spatial384_temp_on", "spatial512_temp_on", "single_pass"]
    for mode in modes:
        configure(vae, mode)
        print(f"start {mode} ...", flush=True)
        gc.collect(); torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.perf_counter()
            out = None
            with torch.no_grad():
                out = decode(vae)  # cold: includes MIOpen kernel compile
            torch.cuda.synchronize()
            cold = time.perf_counter() - t0
            print(f"  {mode} cold done in {cold:.2f}s conv3d={dict(_conv3d_stats)}",
                  flush=True)
            del out; gc.collect(); torch.cuda.empty_cache()
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = decode(vae)  # warm
            torch.cuda.synchronize()
            warm = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated() / 2**30
            if base is None:
                base = out.clone()
                agree = "ref"
            else:
                d = (out.float() - base.float()).abs()
                mse = ((out.float() - base.float()) ** 2).mean().item()
                psnr = (10.0 * math.log10(1.0 / mse)) if mse > 0 else float("inf")
                agree = f"maxabs={d.max().item():.4g} mean={d.mean().item():.3g} psnr={psnr:.1f}dB"
            print(f"{mode:20s} cold={cold:6.2f}s warm={warm:6.2f}s "
                  f"peak={peak:5.2f}GiB  {agree}", flush=True)
            del out
        except Exception as e:
            print(f"{mode:20s} FAILED: {type(e).__name__}: {str(e)[:160]}", flush=True)
        gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
