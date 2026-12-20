#!/usr/bin/env python3
"""Backward (autograd) test for AOTriton spike kernels vs MATH reference.

Run with TORCH_ROCM_ALLOW_GFX11_HDIM256=1 \
  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1 and the spike lib in
install/lib. Compares dQ/dK/dV from mem-efficient backward against
MATH-backend backward with identical inputs and grad_output.
"""
import torch, torch.nn.functional as F, json
from torch.nn.attention import SDPBackend, sdpa_kernel

torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(True)
torch.backends.cuda.enable_math_sdp(True)

def run(S, D, dtype, kind):
    torch.manual_seed(11)
    q0 = torch.randn(1, 1, S, D, device='cuda', dtype=dtype)
    k0 = torch.randn(1, 1, S, D, device='cuda', dtype=dtype)
    v0 = torch.randn(1, 1, S, D, device='cuda', dtype=dtype)
    gout = torch.randn(1, 1, S, D, device='cuda', dtype=dtype)
    mask = None
    causal = False
    if kind == "masked":
        idx = (torch.arange(S, device='cuda') * 5) // S + 1
        mx, my = torch.meshgrid(idx, idx, indexing='xy')
        mask = torch.where(mx <= my, 0, -float('inf')).to(dtype).view(1, 1, S, S)
    elif kind == "causal":
        causal = True
    res = {"S": S, "D": D, "dtype": str(dtype).replace("torch.", ""), "kind": kind}
    grads = {}
    for name, backend in [("math", SDPBackend.MATH), ("test", None)]:
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        try:
            if backend is not None:
                with sdpa_kernel([backend]):
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            else:
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
            torch.cuda.synchronize()
            out.backward(gout)
            torch.cuda.synchronize()
            grads[name] = (q.grad.clone(), k.grad.clone(), v.grad.clone())
        except Exception as e:
            grads[name] = f"ERROR: {str(e)[:140]}"
    mg, tg = grads.get("math"), grads.get("test")
    if not isinstance(mg, tuple) or not isinstance(tg, tuple):
        res["math"] = str(mg)[:140] if not isinstance(mg, tuple) else "ok"
        res["test"] = str(tg)[:140] if not isinstance(tg, tuple) else "ok"
    else:
        res["grads"] = {}
        for i, gn in enumerate(["dQ", "dK", "dV"]):
            d = (tg[i].float() - mg[i].float()).abs()
            res["grads"][gn] = {"nan": int(torch.isnan(tg[i]).sum()),
                                "maxerr": float(d.max()), "meanerr": float(d.mean())}
    print(json.dumps(res), flush=True)

for kind in ["none", "masked", "causal"]:
    run(256, 512, torch.float16, kind)
run(256, 512, torch.bfloat16, "none")
run(128, 512, torch.float16, "masked")
run(256, 128, torch.float16, "none")  # control: production kernels
print("DONE")
