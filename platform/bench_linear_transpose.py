import importlib.util, json, os, time
os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
import torch, torch.nn as nn, torch.nn.functional as F
spec = importlib.util.spec_from_file_location("fpcli", "packages/framepack/framepack-cli.py")
cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
torch.manual_seed(0)
x = torch.randn(17226, 3072, device="cuda", dtype=torch.bfloat16)

def bench(fn, iters=20):
    with torch.no_grad():
        for _ in range(3): y = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters): y = fn()
        torch.cuda.synchronize()
    return round((time.perf_counter()-t0)/iters*1000, 2)

res = {"transpose_enabled": bool(cli._LINEAR_TRANSPOSE)}
# bf16 Linear with DynamicSwap (production order: swap install, then transpose)
lin = nn.Linear(3072, 3072, bias=True).to(torch.bfloat16)
class Cont(nn.Module):
    pass
cont = Cont(); cont.lin = lin
cli.DynamicSwapInstaller.install_model(cont, device=cli.gpu)
with torch.no_grad(): ref = cont.lin(x)
res["bf16_before_ms"] = bench(lambda: cont.lin(x))
cli._install_linear_transpose(cont)
with torch.no_grad(): out = cont.lin(x)
res["bf16_maxerr_after"] = float((out.float()-ref.float()).abs().max())
res["bf16_after_ms"] = bench(lambda: cont.lin(x))
# int4 torchao Linear
from torchao.quantization import quantize_, IntxWeightOnlyConfig
lin4 = nn.Linear(3072, 3072, bias=False).to(torch.bfloat16)
quantize_(lin4, IntxWeightOnlyConfig(weight_dtype=torch.int4))
cont4 = Cont(); cont4.lin = lin4
cli.DynamicSwapInstaller.install_model(cont4, device=cli.gpu)
with torch.no_grad(): ref4 = cont4.lin(x)
res["int4_before_ms"] = bench(lambda: cont4.lin(x))
cli._install_linear_transpose(cont4)
with torch.no_grad(): out4 = cont4.lin(x)
res["int4_maxerr_after"] = float((out4.float()-ref4.float()).abs().max())
res["int4_after_ms"] = bench(lambda: cont4.lin(x))
print(json.dumps(res))
