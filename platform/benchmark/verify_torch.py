import torch
print("torch", torch.__version__)
print("cuda avail", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0))
print("arch list", torch.cuda.get_arch_list())
x = torch.randn(256, 256, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("matmul ok", tuple(y.shape), float(y[0, 0]))
print("OK")
