#!/usr/bin/env python3
"""torch.compile vs eager at FramePack production shapes (384 px, 17226 tokens).

Mirrors one double-transformer block's compute: fused qkv linear, SDPA
(flash-longseq route uses efficient attention), out proj, MLP up/down + GELU.
Run in-container:
  PYTHONPATH=/work/triton-rocm python platform/benchmark/bench_compile.py
"""
import os
import time

os.environ.setdefault("FRAMEPACK_CLI_SKIP_VENV", "1")
os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")

import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ, HID, MLP = 17226, 3072, 12288
DTYPE = torch.bfloat16
ITERS, WARMUP = 5, 3

torch.manual_seed(0)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(HID, 3 * HID, bias=False)
        self.out = nn.Linear(HID, HID, bias=False)
        self.up = nn.Linear(HID, MLP, bias=False)
        self.down = nn.Linear(MLP, HID, bias=False)

    def forward(self, x):
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        # efficient attention path (matches FRAMEPACK_FLASH_LONGSEQ=1)
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
            dropout_p=0.0, is_causal=False)
        x = x + self.out(o.transpose(1, 2).reshape_as(x))
        x = x + self.down(F.gelu(self.up(x)))
        return x


def bench(fn, x):
    for _ in range(WARMUP):
        fn(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / ITERS * 1e3  # ms


def main():
    dev = "cuda"
    blk = Block().to(dev, dtype=DTYPE).eval()
    x = torch.randn(1, SEQ, HID, device=dev, dtype=DTYPE)

    with torch.no_grad():
        ms_eager = bench(blk, x)
        print(f"eager:   {ms_eager:8.2f} ms/iter", flush=True)

        # fullgraph first; fall back to default if graph breaks
        for mode, kw in (("compile fullgraph", dict(fullgraph=True)),
                         ("compile default", dict())):
            try:
                cb = torch.compile(blk, backend="inductor", **kw)
                ms_c = bench(cb, x)
                # correctness vs eager
                ref = blk(x)
                got = cb(x)
                err = (ref.float() - got.float()).abs().max().item()
                print(f"{mode}: {ms_c:8.2f} ms/iter  "
                      f"speedup {ms_eager / ms_c:.2f}x  max_err {err:.3e}",
                      flush=True)
                if ms_c < ms_eager:
                    break
            except Exception as e:
                print(f"{mode}: FAILED {type(e).__name__}: "
                      f"{str(e)[:200]}", flush=True)

    print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)


if __name__ == "__main__":
    main()
