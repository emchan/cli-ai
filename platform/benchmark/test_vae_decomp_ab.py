#!/usr/bin/env python3
"""Real HunyuanVideo VAE decode A/B at tiny latent size: direct conv3d
vs CLI decomposition (fp16/bf16 tap summation) vs fp32-accumulated
decomposition. Reports max/mean error, PSNR, temporal profile and a
spatial block-boundary ratio for the decoded output.
Run in-container (see test_conv3d_decomp.py header for env).
"""
import torch
import torch.nn.functional as F

from test_conv3d_decomp import conv3d_current, conv3d_fp32acc, _orig_conv3d


def main():
    from diffusers import AutoencoderKLHunyuanVideo

    torch.manual_seed(1)
    vae = AutoencoderKLHunyuanVideo.from_pretrained(
        "hunyuanvideo-community/HunyuanVideo",
        subfolder="vae",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).cuda().eval()
    latent = torch.randn(1, 16, 3, 16, 16, device="cuda", dtype=torch.bfloat16)

    outs = {}
    for name, fn in (
        ("direct", _orig_conv3d),
        ("current", conv3d_current),
        ("fp32acc", conv3d_fp32acc),
    ):
        F.conv3d = fn
        with torch.no_grad():
            out = vae.decode(latent).sample
        torch.cuda.synchronize()
        outs[name] = out.float().cpu()
        print(f"vae {name}: shape={tuple(out.shape)} mean={out.float().mean():.4f} std={out.float().std():.4f}", flush=True)
    F.conv3d = _orig_conv3d

    ref = outs["direct"]
    for name in ("current", "fp32acc"):
        got = outs[name]
        err = (got - ref).abs()
        mse = ((got - ref) ** 2).mean().item()
        psnr = float("inf") if mse == 0 else 10 * torch.log10(torch.tensor(1.0) / mse).item()
        bnd = err[..., :, 3::4].mean().item()
        interior = err[..., :, 1::4].mean().item()
        per_frame = err.mean(dim=(0, 1, 3, 4)).tolist()
        print(
            f"vae {name} vs direct: max={err.max():.5f} mean={err.mean():.6f} psnr={psnr:.2f}dB "
            f"frame0/mid/last={per_frame[0]:.2e}/{per_frame[len(per_frame)//2]:.2e}/{per_frame[-1]:.2e} "
            f"bnd_ratio={(bnd / interior if interior > 0 else float('inf')):.2f}",
            flush=True,
        )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
