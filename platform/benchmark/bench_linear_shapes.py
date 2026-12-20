import os, time, json
os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
import torch, torch.nn.functional as F
torch.manual_seed(0)

def bench(fn, iters=10, warm=2):
    with torch.no_grad():
        for _ in range(warm): y = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters): y = fn()
        torch.cuda.synchronize()
    return round((time.perf_counter()-t0)/iters*1000, 2)

res = {}
# MLP up/gate: 3072 -> 12288
x = torch.randn(17226, 3072, device="cuda", dtype=torch.bfloat16)
w_up = torch.randn(12288, 3072, device="cuda", dtype=torch.bfloat16)
res["up_linear_ms"] = bench(lambda: F.linear(x, w_up), iters=5)
res["up_mm_t_percall_ms"] = bench(lambda: torch.mm(x, w_up.t().contiguous()), iters=5)
wt_up = w_up.t().contiguous()
res["up_mm_t_cached_ms"] = bench(lambda: torch.mm(x, wt_up), iters=5)
del x, w_up, wt_up
torch.cuda.empty_cache()
# MLP down: 12288 -> 3072
x2 = torch.randn(17226, 12288, device="cuda", dtype=torch.bfloat16)
w_dn = torch.randn(3072, 12288, device="cuda", dtype=torch.bfloat16)
res["down_linear_ms"] = bench(lambda: F.linear(x2, w_dn), iters=5)
res["down_mm_t_percall_ms"] = bench(lambda: torch.mm(x2, w_dn.t().contiguous()), iters=5)
wt_dn = w_dn.t().contiguous()
res["down_mm_t_cached_ms"] = bench(lambda: torch.mm(x2, wt_dn), iters=5)
print(json.dumps(res))
