#!/usr/bin/env python3
"""Decode real checkpoint latents (FramePack demo/test run) with direct
conv3d vs the CLI temporal-tap decomposition, and compare outputs.

Latents: history_latents from the ab-notea test checkpoint
(generation-18bb1dcc578be753), frames [0:3] (first generated section
slice in stored order), cast to fp16 (the demo VAE decode dtype).
Reports per-variant black-pixel fraction (decoded float <= -0.99,
i.e. black after the usual (x+1)/2 clamp to [0,1]), quadrant black
fractions, and err/PSNR vs direct. Saves frame-0 PNGs next to the
checkpoint for visual inspection: <out_prefix>-<variant>.png
"""
import sys

import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, "/work/platform/benchmark")
from test_conv3d_decomp import conv3d_current, conv3d_fp32acc, _orig_conv3d  # noqa: E402

CKPT = "/work/framepack-gen-checkpoints/generation-18bb1dcc578be753.ckpt.pt"


def black_frac_quadrants(out):
    # out: (1,3,T,H,W) float in ~[-1,1]; black after clamp((x+1)/2) == <=-0.99
    x = out[0].float()
    black = (x <= -0.99).float().mean(dim=(0, 1))  # (T,H,W)
    H, W = x.shape[3], x.shape[4]
    quads = {}
    for name, ys, xs in [
        ("TL", slice(0, H // 2), slice(0, W // 2)),
        ("TR", slice(0, H // 2), slice(W // 2, None)),
        ("BL", slice(H // 2, None), slice(0, W // 2)),
        ("BR", slice(H // 2, None), slice(W // 2, None)),
    ]:
        quads[name] = round(float(black[:, ys, xs].mean()), 4)
    return round(float(black.mean()), 4), quads


def save_frame0(out, path):
    img = out[0, :, 0].float().cpu().clamp(-1, 1)
    img = ((img + 1) / 2 * 255).byte().permute(1, 2, 0).numpy()
    Image.fromarray(img).save(path)


def main():
    from diffusers import AutoencoderKLHunyuanVideo

    d = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)
    hist = d["history_latents"]
    print("checkpoint completed=", d.get("completed"), "history shape", tuple(hist.shape), flush=True)
    latent = hist[:, :, 0:2].to("cuda", torch.float16)
    print("test latent", tuple(latent.shape), latent.dtype, flush=True)

    vae = AutoencoderKLHunyuanVideo.from_pretrained(
        "hunyuanvideo-community/HunyuanVideo",
        subfolder="vae",
        local_files_only=True,
        torch_dtype=torch.float16,
    ).cuda().eval()

    outs = {}
    for name, fn in (
        ("direct", _orig_conv3d),
        ("current", conv3d_current),
        ("fp32acc", conv3d_fp32acc),
    ):
        F.conv3d = fn
        with torch.no_grad():
            # Mirror diffusers_helper vae_decode(): scale before decode.
            out = vae.decode(latent / vae.config.scaling_factor).sample
        torch.cuda.synchronize()
        outs[name] = out.float().cpu()
        bf, quads = black_frac_quadrants(outs[name])
        save_frame0(outs[name], f"/work/ab-ckpt-{name}.png")
        print(f"vae {name}: shape={tuple(out.shape)} black_frac={bf} quadrants={quads}", flush=True)
    F.conv3d = _orig_conv3d

    ref = outs["direct"]
    for name in ("current", "fp32acc"):
        got = outs[name]
        err = (got - ref).abs()
        mse = ((got - ref) ** 2).mean().item()
        psnr = float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(1.0) / mse).item()
        print(f"vae {name} vs direct: max={err.max():.5f} mean={err.mean():.6f} psnr={psnr:.2f}dB", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
