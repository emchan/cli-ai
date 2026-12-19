import re

import torch

print("torch:", torch.__version__)
print("hip runtime:", torch.version.hip)
print("cuda available:", torch.cuda.is_available())
print("device:", torch.cuda.get_device_name(0))

x = torch.randn(512, 512, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("matmul ok:", tuple(y.shape), "mean|y|=", round(float(y.float().abs().mean()), 4))

# fp16 GEMM exercises the rocBLAS/Tensile gfx1103 path
a = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
b = a @ a
torch.cuda.synchronize()
print("fp16 matmul ok:", tuple(b.shape))

maps = open("/proc/self/maps").read()
for pat in ("rocblas", "MIOpen", "aotriton", "libtorch_hip"):
    hits = sorted(set(re.findall(r"[\w./+-]*" + pat + r"[\w./+-]*", maps)))
    print(pat + ":", hits[:3] if hits else "NOT LOADED")
