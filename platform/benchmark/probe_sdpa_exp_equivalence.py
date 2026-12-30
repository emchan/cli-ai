#!/usr/bin/env python3
"""SDPA exp=0 vs exp=1 equivalence probe (gfx1103 / FramePack shapes).

Context: commit 9283362 defaulted TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL off
because the experimental FlyDSL-JIT AOTriton kernels miscompute on gfx1103 for
*masked seq=5120 / head_dim=512* shapes. FramePack's transformer uses
head_dim=128 (HunyuanVideoTransformer3DModelPacked, 24 heads), which is under
the D<=256 threshold the gfx11 guard treats as correct. This probe produces the
output-equivalence evidence needed before making the flash config
(exp=1 + FRAMEPACK_FLASH_LONGSEQ=1) the permanent default on ROCm.

For each shape it computes SDPA two ways -- torch's default backend selection
(what the CLI uses) and an explicitly forced EFFICIENT_ATTENTION backend (the
FlyDSL path when exp=1) -- and compares each against an exact fp32 softmax
reference (query-chunked to bound memory). Reports max/mean abs error + NaN count.

Run twice and diff:
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=0 python probe_sdpa_exp_equivalence.py
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 python probe_sdpa_exp_equivalence.py
"""
import os
import sys
import json
import math

# Expose triton-rocm BEFORE torch import (same trick as FRAMEPACK_COMPILE_HOT),
# plus the Python 3.14 ast compat shim triton-rocm 3.5.1 needs for range loops.
for _cand in ("/work/triton-rocm", os.path.join(os.getcwd(), "triton-rocm")):
    if os.path.isdir(os.path.join(_cand, "triton")):
        sys.path.insert(0, _cand)
        break
import ast as _ast  # noqa: E402
if not hasattr(_ast, "Num"):
    _ast.Num = lambda value: _ast.Constant(value=value)
if not hasattr(_ast, "Str"):
    _ast.Str = lambda value: _ast.Constant(value=value)
if not hasattr(_ast, "NameConstant"):
    _ast.NameConstant = lambda value: _ast.Constant(value=value)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

EXP = os.environ.get("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "0")
# Mirror the CLI's ROCm backend selection: flash off, mem-efficient on, math on.
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

DEV = "cuda"
DT = torch.bfloat16


def ref_attn(q, k, v, scale, causal=False, chunk=1024):
    """Exact fp32 softmax attention reference, query-chunked to bound memory."""
    L = q.shape[-2]
    outs = []
    for s in range(0, L, chunk):
        e = min(s + chunk, L)
        qc = q[..., s:e, :].float()
        sc = (qc @ k.float().transpose(-1, -2)) * scale
        if causal:
            qi = torch.arange(s, e, device=q.device).unsqueeze(-1)
            ki = torch.arange(L, device=q.device).unsqueeze(0)
            sc = sc.masked_fill(ki > qi, float("-inf"))
        sc = torch.softmax(sc, dim=-1).to(q.dtype)
        outs.append(sc @ v)
    return torch.cat(outs, dim=-2)


# (S, D, H, causal, label). D=128 is FramePack's head_dim; the D=512 case is the
# historical FlyDSL miscompute shape (should be guarded/raised by the gfx11 patch).
CASES = [
    (512, 128, 4, False, "framepack-S512-D128-unmasked"),
    (2048, 128, 4, False, "framepack-S2048-D128-unmasked"),
    (5120, 128, 2, False, "framepack-S5120-D128-unmasked"),
    (5120, 128, 2, True, "framepack-S5120-D128-causal"),
    (5120, 512, 1, True, "historical-garbage-S5120-D512-causal"),
]


def run_case(S, D, H, causal, force_efficient):
    torch.manual_seed(0)
    q = torch.randn(H, S, D, device=DEV, dtype=DT)
    k = torch.randn(H, S, D, device=DEV, dtype=DT)
    v = torch.randn(H, S, D, device=DEV, dtype=DT)
    scale = 1.0 / math.sqrt(D)
    ref = ref_attn(q, k, v, scale, causal=causal).float()
    try:
        if force_efficient:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        else:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        out = out.float()
        err = (out - ref).abs()
        return dict(maxabs=round(err.max().item(), 6),
                    meanabs=round(err.mean().item(), 8),
                    nan=int(torch.isnan(out).sum().item()), status="ok")
    except Exception as ex:  # noqa: BLE001
        return dict(status="raised", err=f"{type(ex).__name__}: {str(ex)[:100]}")


results = []
for (S, D, H, causal, label) in CASES:
    for force in (False, True):
        r = run_case(S, D, H, causal, force)
        r.update(case=label, S=S, D=D, causal=causal,
                 backend="forced-efficient" if force else "default")
        results.append(r)

print(json.dumps(dict(exp=EXP, arch=getattr(torch.cuda.get_device_properties(0), "gcnArchName", "?"),
                      results=results), indent=1))