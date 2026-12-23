import torch, hashlib
torch.manual_seed(0)
x=torch.randn(1,128,48,37,device="cuda",dtype=torch.bfloat16)
w=torch.randn(128,128,3,3,device="cuda",dtype=torch.bfloat16)
y=torch.nn.functional.conv2d(x,w,padding=1)
print(hashlib.sha256(y.float().cpu().numpy().tobytes()).hexdigest()[:16], float(y.float().abs().sum()))
