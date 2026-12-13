#!/usr/bin/env python3
"""Independent-QKV SDPA sweep vs MATH reference (spike-kernel validation).

Covers what the q=k=v matrix missed: distinct Q/K/V, bf16/fp32 dtypes,
D384, GQA, dropout, causal, seqlen extremes. Run with:
  TORCH_ROCM_ALLOW_GFX11_HDIM256=1 TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
  LD_LIBRARY_PATH=<libaotriton-spike-or-prod>:<torch-build-lib>:/opt/rocm/lib
"""
import torch, torch.nn.functional as F, json
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

def run(S, D, Hq, Hkv, dtype, kind, dropout=0.0):
    torch.manual_seed(7)
    q = torch.randn(1, Hq, S, D, device='cuda', dtype=dtype)
    k = torch.randn(1, Hkv, S, D, device='cuda', dtype=dtype)
    v = torch.randn(1, Hkv, S, D, device='cuda', dtype=dtype)
    mask = None
    causal = False
    if kind == "masked":
        idx = (torch.arange(S, device='cuda') * 5) // S + 1
        mx, my = torch.meshgrid(idx, idx, indexing='xy')
        mask = torch.where(mx <= my, 0, -float('inf')).to(dtype).view(1, 1, S, S)
    elif kind == "causal":
        causal = True
    kw = dict(attn_mask=mask, dropout_p=dropout, is_causal=causal)
    if Hq != Hkv:
        kw["enable_gqa"] = True
    try:
        with sdpa_kernel([SDPBackend.MATH]):
            ref = F.scaled_dot_product_attention(q, k, v, **kw)
        torch.cuda.synchronize()
    except Exception as e:
        print(json.dumps({"S": S, "D": D, "Hq": Hq, "Hkv": Hkv, "dtype": str(dtype),
                          "kind": kind, "dropout": dropout, "ref_error": str(e)[:100]}), flush=True)
        return
    try:
        out = F.scaled_dot_product_attention(q, k, v, **kw)
        torch.cuda.synchronize()
        o, r = out.float(), ref.float()
        d = (o - r).abs()
        print(json.dumps({"S": S, "D": D, "Hq": Hq, "Hkv": Hkv, "dtype": str(dtype).replace("torch.", ""),
                          "kind": kind, "dropout": dropout, "nan": int(torch.isnan(o).sum()),
                          "maxerr": float(d.max()), "meanerr": float(d.mean())}), flush=True)
    except Exception as e:
        print(json.dumps({"S": S, "D": D, "Hq": Hq, "Hkv": Hkv, "dtype": str(dtype).replace("torch.", ""),
                          "kind": kind, "dropout": dropout, "error": str(e)[:140]}), flush=True)

for dt in [torch.float16, torch.bfloat16, torch.float32]:
    for kind in ["none", "masked"]:
        run(256, 512, 1, 1, dt, kind)
run(5120, 512, 1, 1, torch.float16, "masked")
run(5120, 512, 4, 4, torch.float16, "none")
run(256, 384, 4, 4, torch.float16, "masked")
run(256, 384, 4, 4, torch.bfloat16, "none")
run(1024, 512, 8, 2, torch.float16, "none")   # GQA 8:2
run(64, 512, 2, 2, torch.float16, "masked")   # short seqlen
run(2048, 512, 1, 1, torch.bfloat16, "masked")
run(256, 512, 1, 1, torch.float16, "none", dropout=0.1)
run(256, 128, 8, 8, torch.float16, "causal")  # causal control (small D)
run(256, 512, 1, 1, torch.float16, "causal")  # causal D512: expect clean error
print("DONE")
