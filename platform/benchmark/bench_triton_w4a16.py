#!/usr/bin/env python3
"""Microbench: borrowed Triton W4A16 kernel (bassrehab/triton-kernels, MIT)
vs bf16-resident and torchao unpacked-int4 baselines, at FramePack prod
GEMM shapes. Kernel dequantizes packed int4 weights in-register (weights
cross memory at 4 bits); baselines are resident-weight paths.

Run with the cu128 venv (torch 2.11+cu128 + torchao):
  ~/venv-p128/bin/python platform/benchmark/bench_triton_w4a16.py
"""
import copy
import importlib.util
import os
import time

import torch

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("triton_w4a16", os.path.join(_here, "triton_w4a16.py"))
_w4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_w4)

from torchao.quantization import IntxWeightOnlyConfig, quantize_


def bench(fn, name, iters, m, k, n):
    with torch.no_grad():
        for _ in range(3):
            y = fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            y = fn()
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / iters * 1e3
    print(f"{name:36s} {ms:7.2f} ms  {2*m*k*n/ms/1e9:6.2f} TFLOPS", flush=True)
    return y


def main():
    torch.manual_seed(0)
    dev = "cuda"
    for (M, K, N) in [(17226, 3072, 3072), (17226, 3072, 12288)]:
        print(f"== {M}x{K}x{N} ==", flush=True)
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        lin = torch.nn.Linear(K, N, bias=True).to(dev).to(torch.bfloat16)
        wt = lin.weight.t().contiguous()
        yb = bench(lambda: torch.mm(x, wt) + lin.bias, "bf16 mm_t resident", 20, M, K, N)
        li = copy.deepcopy(lin)
        quantize_(li, IntxWeightOnlyConfig(weight_dtype=torch.int4))
        yi = bench(lambda: li(x), "intx unpacked int4 direct", 20, M, K, N)
        print("  unpacked-vs-bf16 maxrel", float((yi - yb).abs().max() / yb.abs().max()), flush=True)
        packed, scales, zeros = _w4.quantize_weight_int4_grouped(
            lin.weight.t().contiguous(), group_size=128, symmetric=True)
        yk = bench(lambda: _w4.w4a16_gemm(x, packed, scales, zeros, 128),
                   "triton w4a16 gs128 (borrowed)", 20, M, K, N)
        q = torch.stack([(packed >> (4 * j)) & 0xF for j in range(8)], dim=1).reshape(K, N).float()
        wdeq = ((q - 8.0).view(K // 128, 128, N) * scales.float().unsqueeze(1)).reshape(K, N).to(torch.bfloat16)
        yref = x @ wdeq
        print("  w4a16-vs-dequantref maxabs", float((yk.float() - yref.float()).abs().max()),
              "rel", float((yk.float() - yref.float()).abs().max() / yref.float().abs().max()),
              f"packed={packed.numel()*4/1e6:.1f}MB vs bf16={K*N*2/1e6:.1f}MB", flush=True)


if __name__ == "__main__":
    main()
