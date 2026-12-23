import torch
F=torch.nn.functional
torch.manual_seed(0)
B,H,S,D=1,32,300,128
q=torch.randn(B,H,S,D,device="cuda",dtype=torch.bfloat16)
k=torch.randn_like(q); v=torch.randn_like(q)
mask=torch.ones(B,1,S,S,device="cuda",dtype=torch.bool); mask[..., -40:]=False
for name,m in [("masked bool",mask),("no mask",None)]:
    outs=[F.scaled_dot_product_attention(q,k,v,attn_mask=m) for _ in range(4)]
    print(name, "max diff over repeats:", max((o.float()-outs[0].float()).abs().max().item() for o in outs[1:]))
