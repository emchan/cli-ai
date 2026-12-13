import torch
import torch.nn.functional as F

torch.manual_seed(0)
B, H, T, C = 1, 4, 64, 64
q = torch.randn(B, H, T, C, device='cuda', dtype=torch.float16)
k = torch.randn(B, H, T, C, device='cuda', dtype=torch.float16)
v = torch.randn(B, H, T, C, device='cuda', dtype=torch.float16)

backends = []
for name in ["flash", "mem_efficient", "math"]:
    try:
        if name == "flash":
            torch.backends.cuda.enable_flash_sdp(True)
        elif name == "mem_efficient":
            torch.backends.cuda.enable_mem_efficient_sdp(True)
        elif name == "math":
            torch.backends.cuda.enable_math_sdp(True)
        out = F.scaled_dot_product_attention(q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)).transpose(1,2)
        enabled = None
        if torch.backends.cuda.is_flash_sdp_enabled():
            enabled = "flash"
        elif torch.backends.cuda.is_mem_efficient_sdp_enabled():
            enabled = "mem_efficient"
        elif torch.backends.cuda.is_math_sdp_enabled():
            enabled = "math"
        backends.append((name, enabled, out))
        print(name + ": enabled=" + str(enabled) + ", shape=" + str(out.shape))
    except Exception as e:
        print(name + ": error - " + str(e))

if len(backends) >= 2:
    for i in range(len(backends)):
        for j in range(i+1, len(backends)):
            n1, e1, o1 = backends[i]
            n2, e2, o2 = backends[j]
            diff = (o1.float() - o2.float()).abs()
            max_diff = diff.max().item()
            mean_diff = diff.mean().item()
            print("compare " + n1 + "+" + str(e1) + " vs " + n2 + "+" + str(e2) + ": max_diff=" + str(max_diff) + ", mean_diff=" + str(mean_diff))
            if max_diff > 0.01:
                print("  ** Significant difference! max pixel diff = " + str(max_diff))
            else:
                print("  OK: outputs nearly identical")

print("DONE")
