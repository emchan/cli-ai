#!/usr/bin/env python3
"""Correctness tests for the conv3d temporal-tap decomposition used as a
ROCm workaround in packages/framepack/framepack-cli.py
(FRAMEPACK_CONV3D_DECOMPOSE).

Compares, against direct F.conv3d:
  current - replica of the CLI wrapper (taps summed in input dtype)
  fp32acc - same decomposition but taps accumulated in float32

Checks per shape: max/mean error vs output scale, per-frame temporal
profile (causal-boundary misalignment would spike frame 0/last), and a
spatial block-boundary metric (Winograd tile-edge errors would spike
at columns 3,7,11,... vs interiors).

Then a real HunyuanVideo VAE decode A/B on a small latent with each
variant monkeypatched into torch.nn.functional.conv3d, reporting
max/mean error and PSNR between outputs.

Run in-container:
  ./cli-ai-podman.sh bash -lc "cd /work && \
    LD_LIBRARY_PATH=/work/build-gfx1103/install-aotriton15/lib:/work/build-gfx1103/install/lib:/opt/rocm/lib \
    HSA_OVERRIDE_GFX_VERSION=11.0.3 HF_HOME=/work/hf_downloads \
    ./build-gfx1103/torch-venv/bin/python platform/benchmark/test_conv3d_decomp.py"
"""
import torch
import torch.nn.functional as F

_orig_conv3d = F.conv3d


def _triple(v):
    return (v, v, v) if isinstance(v, int) else tuple(v)


def conv3d_current(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    # Replica of framepack-cli.py _conv3d_decomp (CLI version).
    if (
        not isinstance(input, torch.Tensor)
        or not input.is_cuda
        or weight.dim() != 5
        or groups != 1
        or _triple(dilation) != (1, 1, 1)
        or _triple(stride)[0] != 1
        or weight.shape[1] < 64
    ):
        return _orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
    pt, ph, pw = _triple(padding)
    st = _triple(stride)
    x = input
    if pt or ph or pw:
        x = F.pad(x, (pw, pw, ph, ph, pt, pt))
    kd = weight.shape[2]
    t_out = x.shape[2] - kd + 1
    n, cin, _, h, wdt = x.shape
    cout = weight.shape[0]
    acc = None
    for k in range(kd):
        xs = x[:, :, k:k + t_out].permute(0, 2, 1, 3, 4).reshape(n * t_out, cin, h, wdt)
        o2 = F.conv2d(xs, weight[:, :, k], bias=None, stride=st[1:], padding=0)
        o5 = o2.reshape(n, t_out, cout, o2.shape[2], o2.shape[3]).permute(0, 2, 1, 3, 4)
        acc = o5 if acc is None else acc + o5
    if bias is not None:
        acc = acc + bias.view(1, -1, 1, 1, 1)
    return acc.contiguous()


def conv3d_fp32acc(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    if (
        not isinstance(input, torch.Tensor)
        or not input.is_cuda
        or weight.dim() != 5
        or groups != 1
        or _triple(dilation) != (1, 1, 1)
        or _triple(stride)[0] != 1
        or weight.shape[1] < 64
    ):
        return _orig_conv3d(input, weight, bias, stride, padding, dilation, groups)
    pt, ph, pw = _triple(padding)
    st = _triple(stride)
    x = input
    if pt or ph or pw:
        x = F.pad(x, (pw, pw, ph, ph, pt, pt))
    kd = weight.shape[2]
    t_out = x.shape[2] - kd + 1
    n, cin, _, h, wdt = x.shape
    cout = weight.shape[0]
    acc = None
    for k in range(kd):
        xs = x[:, :, k:k + t_out].permute(0, 2, 1, 3, 4).reshape(n * t_out, cin, h, wdt)
        o2 = F.conv2d(xs, weight[:, :, k], bias=None, stride=st[1:], padding=0)
        o5 = o2.reshape(n, t_out, cout, o2.shape[2], o2.shape[3]).permute(0, 2, 1, 3, 4).float()
        acc = o5 if acc is None else acc + o5
    if bias is not None:
        acc = acc + bias.view(1, -1, 1, 1, 1).float()
    return acc.to(input.dtype).contiguous()


def metrics(ref, got):
    err = (got.float() - ref.float()).abs()
    scale = ref.float().abs().max().item() or 1.0
    # temporal profile: mean err per frame
    per_frame = err.mean(dim=(0, 1, 3, 4)).tolist()
    # spatial boundary metric: cols 3,7,11.. vs 1,5,9..
    bnd = err[..., :, 3::4].mean().item()
    interior = err[..., :, 1::4].mean().item()
    return {
        "max": err.max().item(),
        "mean": err.mean().item(),
        "rel_to_scale": err.max().item() / scale,
        "frame0_mean": per_frame[0],
        "frame_mid_mean": per_frame[len(per_frame) // 2],
        "frame_last_mean": per_frame[-1],
        "boundary_ratio": (bnd / interior) if interior > 0 else float("inf"),
    }


def shape_tests():
    print("=== shape correctness (direct vs current vs fp32acc) ===", flush=True)
    torch.manual_seed(0)
    cases = [
        # (cin, cout, kd, T, H, W, padding, stride, causal_prepad)
        (256, 256, 3, 17, 64, 64, (2, 1, 1), (1, 1, 1), False),
        (128, 256, 3, 9, 64, 64, (2, 1, 1), (1, 1, 1), False),
        (512, 512, 3, 9, 16, 16, (2, 1, 1), (1, 1, 1), False),
        (256, 256, 1, 17, 64, 64, (0, 1, 1), (1, 1, 1), False),
        (128, 128, 3, 9, 64, 64, (2, 1, 1), (1, 2, 2), False),
        (256, 256, 3, 17, 64, 64, (0, 1, 1), (1, 1, 1), True),
    ]
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        for (cin, cout, kd, t, h, w, padding, stride, causal) in cases:
            x = torch.randn(1, cin, t, h, w, device="cuda", dtype=dt)
            wt = torch.randn(cout, cin, kd, 3, 3, device="cuda", dtype=dt) * (1.0 / (cin * kd * 9) ** 0.5)
            b = torch.randn(cout, device="cuda", dtype=dt) * 0.05
            if causal:
                x_in = F.pad(x, (0, 0, 0, 0, 2, 0), mode="replicate")
            else:
                x_in = x
            ref = _orig_conv3d(x_in, wt, b, stride=stride, padding=padding)
            torch.cuda.synchronize()
            for name, fn in (("current", conv3d_current), ("fp32acc", conv3d_fp32acc)):
                got = fn(x_in, wt, b, stride=stride, padding=padding)
                torch.cuda.synchronize()
                assert got.shape == ref.shape, (name, got.shape, ref.shape)
                m = metrics(ref, got)
                print(
                    f"{str(dt)[6:]} cin={cin} cout={cout} kd={kd} T={t} {h}x{w} "
                    f"pad={padding} stride={stride} causal={causal} {name}: "
                    f"max={m['max']:.5f} mean={m['mean']:.6f} rel={m['rel_to_scale']:.2e} "
                    f"frame0/mid/last={m['frame0_mean']:.2e}/{m['frame_mid_mean']:.2e}/{m['frame_last_mean']:.2e} "
                    f"bnd_ratio={m['boundary_ratio']:.2f}",
                    flush=True,
                )
            del x, x_in, wt, b, ref
            torch.cuda.empty_cache()


def vae_decode_ab():
    print("=== real VAE decode A/B (small latent) ===", flush=True)
    from diffusers import AutoencoderKLHunyuanVideo

    vae = AutoencoderKLHunyuanVideo.from_pretrained(
        "hunyuanvideo-community/HunyuanVideo",
        subfolder="vae",
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).cuda().eval()
    torch.manual_seed(1)
    latent = torch.randn(1, 16, 5, 32, 32, device="cuda", dtype=torch.bfloat16)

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
        print(f"vae {name}: out shape={tuple(out.shape)} mean={out.float().mean():.4f} std={out.float().std():.4f}", flush=True)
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
            f"vae {name} vs direct: max={err.max():.5f} mean={err.mean():.6f} "
            f"psnr={psnr:.2f}dB frame0/mid/last={per_frame[0]:.2e}/{per_frame[len(per_frame)//2]:.2e}/{per_frame[-1]:.2e} "
            f"bnd_ratio={(bnd/interior if interior > 0 else float('inf')):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    print("torch", torch.__version__, "device", torch.cuda.get_device_name(0), flush=True)
    shape_tests()
    vae_decode_ab()
    print("DONE", flush=True)
