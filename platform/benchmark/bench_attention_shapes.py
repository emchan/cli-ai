import os, time, json, sys
os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
import torch, torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
torch.manual_seed(0)
S, H, D = 4096, 24, 128
q = torch.randn(1, H, S, D, device="cuda", dtype=torch.bfloat16)
k = torch.randn_like(q); v = torch.randn_like(q)

def bench(fn, iters=3, warm=1):
    with torch.no_grad():
        for _ in range(warm): y = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters): y = fn()
        torch.cuda.synchronize()
    return round((time.perf_counter()-t0)/iters*1000, 1)

res = {}
order = sys.argv[1] if len(sys.argv) > 1 else "efficient"
def manual_chunked():
    outs = []
    for s in range(0, S, 1024):
        sc = torch.matmul(q[:, :, s:s+1024], k.transpose(-1, -2)).float() * (D ** -0.5)
        outs.append(torch.matmul(torch.softmax(sc, -1).to(q.dtype), v))
    return torch.cat(outs, -2)
if order == "efficient":
    with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
        res["efficient_ms"] = bench(lambda: F.scaled_dot_product_attention(q, k, v))
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
        try: res["flash_ms"] = bench(lambda: F.scaled_dot_product_attention(q, k, v))
        except Exception as e: res["flash_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    res["manual1024_ms"] = bench(manual_chunked)
    with sdpa_kernel([SDPBackend.MATH]):
        res["math_ms"] = bench(lambda: F.scaled_dot_product_attention(q, k, v))
print(json.dumps(res))
