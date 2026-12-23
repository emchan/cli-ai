import torch
F=torch.nn.functional
torch.manual_seed(0)
S=17962
def rep(name, fn, n=4):
    outs=[fn() for _ in range(n)]
    diffs=[(o.float()-outs[0].float()).abs().max().item() for o in outs[1:]]
    print(f"{name:26s} max diff vs first over {n-1} repeats: {max(diffs)}")
x=torch.randn(S,15360,device="cuda",dtype=torch.bfloat16); w=torch.randn(3072,15360,device="cuda",dtype=torch.bfloat16)
rep("linear 15360->3072", lambda: F.linear(x,w))
x2=torch.randn(S,3072,device="cuda",dtype=torch.bfloat16); w2=torch.randn(12288,3072,device="cuda",dtype=torch.bfloat16)
rep("linear 3072->12288", lambda: F.linear(x2,w2))
q=torch.randn(1,24,S,128,device="cuda",dtype=torch.bfloat16).contiguous(); k=torch.randn_like(q); v=torch.randn_like(q)
rep("flash sdpa contiguous", lambda: F.scaled_dot_product_attention(q,k,v))
rep("gelu tanh", lambda: F.gelu(x2, approximate="tanh"))
