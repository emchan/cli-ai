#!/usr/bin/env python3
"""SDPA backend matrix vs math reference (masked/unmasked x head_dim).

Usage: TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL={0,1} \
  LD_LIBRARY_PATH=<aotriton-lib>:<torch-build-lib>:/opt/rocm/lib \
  python platform/benchmark/test_aotriton_matrix.py
Distinguishes AOTriton dispatch (maxerr ~1e-3) from MATH fallback
(maxerr ~1e-6 vs the fp32 reference computed here).
"""
import torch, torch.nn.functional as F, json
torch.manual_seed(1)
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)
S = 256
for D in [64, 128, 256, 384, 512]:
    for masked in [True, False]:
        torch.manual_seed(1)
        q = torch.randn(1, 1, S, D, device='cuda', dtype=torch.float16)
        if masked:
            idx = (torch.arange(S, device='cuda') * 5) // S + 1
            mx, my = torch.meshgrid(idx, idx, indexing='xy')
            mask = torch.where(mx <= my, 0, -float('inf')).to(torch.float16).unsqueeze(0)
            scores = torch.matmul(q.float(), q.float().transpose(-1, -2)) / (D ** 0.5) + mask.float()
        else:
            mask = None
            scores = torch.matmul(q.float(), q.float().transpose(-1, -2)) / (D ** 0.5)
        ref = torch.softmax(scores, dim=-1) @ q.float()
        try:
            out = F.scaled_dot_product_attention(q, q, q, attn_mask=mask)
            torch.cuda.synchronize()
            o = out.float()
            print(json.dumps({"D": D, "masked": masked, "nan": int(torch.isnan(o).sum()),
                              "maxerr": float((o-ref).abs().max()), "meanerr": float((o-ref).abs().mean())}), flush=True)
        except Exception as e:
            print(json.dumps({"D": D, "masked": masked, "error": str(e)[:120]}), flush=True)
print("DONE")
