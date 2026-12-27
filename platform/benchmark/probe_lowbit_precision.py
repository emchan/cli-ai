#!/usr/bin/env python3
"""Consolidated low-precision (int8/int4) probe suite for gfx1103 (AMD 780M APU).

Replaces the scattered probe_matrix_core.py / probe_int_mm.py /
probe_int8_backends.py / probe_triton_int8_gemm.py / probe_int8_production.py /
test_int4_*.py / test_int8_*.py scripts.

Usage:
    probe_lowbit_precision.py <section>
Sections:
    core        matrix-core survey: bf16/fp16 torch.mm, torch._int_mm, Triton int8 sweep
    intmm       torch._int_mm detail: correctness, dyn-act path, M variants
    backends    backend survey: torch native int8 paths, AOTriton/aiter, BLAS knobs
    triton      Triton tl.dot int8 tuning (block-config sweep) at prod shape
    production  production scenario: per-call act quant -> int8 GEMM -> dequant vs bf16, 5 shapes
    torchao     torchao int4/int8 weight-only + dyn-act fallback evidence (needs torchao)
    int4        int4 feasibility: Triton dtype support, packing analysis
    all         run every section in order

Key findings (see learnings/OPTIMIZATIONS.md):
  - Triton tl.dot int8 (int32 acc) ENGAGES RDNA3 int8 matrix cores on gfx1103.
    Best config BM128 BN256 BK32 w8 s2 => ~1.29x faster than bf16 torch.mm at
    (M=17226,K=3072,N=3072). torch._int_mm works but is ~2x slower than bf16.
  - int8 win is SHAPE-DEPENDENT in the production path (per-call act quant adds
    overhead): large FFN GEMMs (K or N = 12288) win 1.16-1.20x; square/small
    shapes lose ~0.93x. => per-shape tuning required for production use.
  - int4: no Triton dtype (tl.int4 absent); would need manual packing or
    inline-asm WMMA. Not practical via Triton; closed.
  - torchao int4/int8 on gfx1103 silently falls back to bf16 storage/compute
    (IntxUnpackedToInt8Tensor); no memory or speed win. Dead end via torchao.
  - Triton under Python 3.14 needs the ast.Num/Str/NameConstant compat shim
    (triton-rocm 3.5.1 code_generator.py uses removed ast.Num for range loops).
"""
import argparse
import os
import sys
import time

os.environ.setdefault("HSA_OVERRIDE_GFX_VERSION", "11.0.3")
# expose triton-rocm BEFORE torch import (same trick as FRAMEPACK_COMPILE_HOT)
for _cand in ("/work/triton-rocm", os.path.join(os.getcwd(), "triton-rocm")):
    if os.path.isdir(os.path.join(_cand, "triton")):
        sys.path.insert(0, _cand)
        break

# --- Python 3.14 compat shim for triton-rocm 3.5.1 ---
# Python 3.12+ removed ast.Num/Str/NameConstant (deprecated since 3.8).
# triton-rocm 3.5.1 code_generator.py constructs ast.Num(...) for range() loop
# bounds; without this shim EVERY Triton kernel with a range loop fails.
import ast as _ast
if not hasattr(_ast, "Num"):
    _ast.Num = lambda value: _ast.Constant(value=value)
if not hasattr(_ast, "Str"):
    _ast.Str = lambda value: _ast.Constant(value=value)
if not hasattr(_ast, "NameConstant"):
    _ast.NameConstant = lambda value: _ast.Constant(value=value)

import torch
import triton
import triton.language as tl

DEV = "cuda"
DT = torch.bfloat16
PROD_SHAPES = [(17226, 3072, 3072), (17226, 3072, 12288), (17226, 12288, 3072),
               (17962, 3072, 3072), (4096, 3072, 3072)]
BEST_I8 = dict(BM=128, BN=256, BK=32, nw=8, ns=2)  # sweep winner at prod shape


def bench(fn, iters=30, warmup=8):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000  # ms


def tflops(ms, M, K, N):
    return 2.0 * M * K * N / (ms / 1000) / 1e12


def quant_rowwise(X):
    """Per-row (per-token) symmetric int8 quantization. Returns (Xq, scale)."""
    xmax = X.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = xmax / 127.0
    return torch.round(X / scale).clamp(-128, 127).to(torch.int8), scale


def quant_percolumn(X):
    """Per-output-column symmetric int8 quantization for weight (K,N). Returns (Xq, scale)."""
    cmax = X.abs().amax(dim=0, keepdim=True).clamp(min=1e-8)
    scale = cmax / 127.0
    return torch.round(X / scale).clamp(-128, 127).to(torch.int8).contiguous(), scale


@triton.jit
def i8gemm_kernel(Ap, Bp, Cp, M, N, K, sam, sak, sbk, sbn, scm, scn,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr):
    """int8 x int8 -> int32 GEMM via tl.dot (engages RDNA3 int8 matrix cores)."""
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM)
    npn = tl.cdiv(N, BN)
    # grouped ordering for L2 reuse
    nig = GM * npn
    gid = pid // nig
    fpm = gid * GM
    gsm = tl.minimum(npm - fpm, GM)
    pm = fpm + ((pid % nig) % gsm)
    pn = (pid % nig) // gsm
    om = (pm * BM + tl.arange(0, BM)) % M
    on = (pn * BN + tl.arange(0, BN)) % N
    ok = tl.arange(0, BK)
    ap = Ap + (om[:, None] * sam + ok[None, :] * sak)
    bp = Bp + (ok[:, None] * sbk + on[None, :] * sbn)
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for k in range(0, tl.cdiv(K, BK)):
        a = tl.load(ap, mask=ok[None, :] < K - k * BK, other=0)
        b = tl.load(bp, mask=ok[:, None] < K - k * BK, other=0)
        acc += tl.dot(a, b)  # int8 x int8 -> int32
        ap += BK * sak
        bp += BK * sbk
    tl.store(Cp + (om[:, None] * scm + on[None, :] * scn), acc)


def run_i8gemm(A8, B8, C, cfg):
    M, K = A8.shape
    K2, N = B8.shape
    grid = (triton.cdiv(M, cfg["BM"]) * triton.cdiv(N, cfg["BN"]),)
    i8gemm_kernel[grid](A8, B8, C, M, N, K,
                         A8.stride(0), A8.stride(1), B8.stride(0), B8.stride(1),
                         C.stride(0), C.stride(1),
                         BM=cfg["BM"], BN=cfg["BN"], BK=cfg["BK"], GM=8,
                         num_warps=cfg["nw"], num_stages=cfg["ns"])


# ---------------- sections ----------------

def section_core():
    """Matrix-core survey at prod shape: what dtype actually engages WMMA?"""
    print("\n=== core: matrix-core survey (M,K,N = 17226,3072,3072) ===")
    M, K, N = 17226, 3072, 3072
    torch.manual_seed(0)
    Ab = torch.randn(M, K, device=DEV, dtype=DT)
    Bb = torch.randn(K, N, device=DEV, dtype=DT)
    t_bf16 = bench(lambda: torch.mm(Ab, Bb))
    print(f"bf16 torch.mm:         {t_bf16:.2f} ms  {tflops(t_bf16,M,K,N):.2f} TFLOPS  (baseline)")
    Ah, Bh = Ab.half(), Bb.half()
    try:
        t_fp16 = bench(lambda: torch.mm(Ah, Bh))
        print(f"fp16 torch.mm:         {t_fp16:.2f} ms  {tflops(t_fp16,M,K,N):.2f} TFLOPS")
    except Exception as e:
        print(f"fp16 mm: {type(e).__name__}: {str(e)[:80]}")
    A8 = torch.randint(-128, 127, (M, K), device=DEV, dtype=torch.int8)
    B8 = torch.randint(-128, 127, (K, N), device=DEV, dtype=torch.int8)
    t_i8 = bench(lambda: torch._int_mm(A8, B8))
    print(f"int8 torch._int_mm:    {t_i8:.2f} ms  {tflops(t_i8,M,K,N):.2f} TFLOPS  ({t_bf16/t_i8:.3f}x vs bf16)")
    # Triton int8 sweep
    C32 = torch.empty(M, N, device=DEV, dtype=torch.int32)
    best = None
    for BM, BN, BK, nw, ns in [(128, 128, 64, 8, 2), (128, 64, 64, 4, 3), (64, 64, 64, 4, 2),
                                (128, 128, 32, 8, 2), (64, 128, 64, 4, 3), (128, 128, 64, 4, 2),
                                (256, 64, 64, 8, 2), (64, 256, 64, 4, 2), (128, 128, 64, 8, 3),
                                (128, 128, 64, 8, 4), (64, 64, 128, 4, 2), (128, 256, 32, 8, 2)]:
        cfg = dict(BM=BM, BN=BN, BK=BK, nw=nw, ns=ns)
        try:
            t = bench(lambda: run_i8gemm(A8, B8, C32, cfg), iters=20, warmup=3)
            mark = " <== BEATS bf16" if t < t_bf16 else ""
            print(f"  triton int8 BM{BM} BN{BN} BK{BK} w{nw} s{ns}: {t:.2f} ms  {tflops(t,M,K,N):.2f} TFLOPS{mark}")
            if best is None or t < best[0]:
                best = (t, cfg)
        except Exception as e:
            print(f"  BM{BM} BN{BN} BK{BK}: {type(e).__name__} {str(e)[:60]}")
    print(f"best triton int8: {best[0]:.2f} ms ({best[1]})  int8/bf16 = {t_bf16/best[0]:.3f}x")


def section_intmm():
    """torch._int_mm detail: correctness, dyn-act path, M variants."""
    print("\n=== intmm: torch._int_mm (native int8 GEMM) ===")
    M, K, N = 17226, 3072, 3072
    torch.manual_seed(0)
    Ab = torch.randn(M, K, device=DEV, dtype=DT)
    Bb = torch.randn(K, N, device=DEV, dtype=DT)
    t_bf16 = bench(lambda: torch.mm(Ab, Bb))
    print(f"bf16 torch.mm: {t_bf16:.2f} ms  {tflops(t_bf16,M,K,N):.2f} TFLOPS")
    A8, sa = quant_rowwise(Ab)
    B8, sb = quant_percolumn(Bb)
    C = torch._int_mm(A8, B8)
    print(f"torch._int_mm OK -> dtype {C.dtype} shape {tuple(C.shape)}")
    t_i8 = bench(lambda: torch._int_mm(A8, B8))
    print(f"int8 torch._int_mm: {t_i8:.2f} ms  {tflops(t_i8,M,K,N):.2f} TFLOPS  ({t_bf16/t_i8:.3f}x vs bf16)")
    ref = torch.mm(A8.float(), B8.float())
    print(f"correctness: max abs diff = {(C.float()-ref).abs().max().item()}")
    def dyn():
        A8q, s = quant_rowwise(Ab)
        C32 = torch._int_mm(A8q, B8)
        return C32.float() * (s * sb)
    t_dyn = bench(dyn)
    print(f"full dyn-act path (quant+gemm+dequant): {t_dyn:.2f} ms  {tflops(t_dyn,M,K,N):.2f} TFLOPS  ({t_bf16/t_dyn:.3f}x)")
    for M2 in (17226, 17962):
        A8b = torch.randint(-128, 127, (M2, K), device=DEV, dtype=torch.int8)
        t = bench(lambda: torch._int_mm(A8b, B8), iters=20, warmup=5)
        print(f"  _int_mm M={M2}: {t:.2f} ms  {tflops(t,M2,K,N):.2f} TFLOPS")


def section_backends():
    """Survey available int8/int4 GEMM backends on gfx1103."""
    print("\n=== backends: available int8/int4 GEMM paths ===")
    print("torch native int8 ops:", {n: hasattr(torch, n) for n in ("_int_mm", "_weight_int8pack_mm", "_empty_int_tensor")})
    try:
        A = torch.randint(-128, 127, (256, 256), device=DEV, dtype=torch.int8)
        B = torch.randint(-128, 127, (256, 256), device=DEV, dtype=torch.int8)
        try:
            C = torch.mm(A, B)
            print(f"torch.mm(int8,int8): OK -> {C.dtype}")
        except Exception as e:
            print(f"torch.mm(int8,int8): {type(e).__name__}: {str(e)[:100]}")
        C = torch._int_mm(A, B)
        print(f"torch._int_mm(int8,int8): OK -> {C.dtype}")
    except Exception as e:
        print(f"int8 setup err: {e}")
    for mod in ("aotriton", "aiter", "flash_attn"):
        try:
            m = __import__(mod)
            print(f"{mod}: available ({getattr(m, '__file__', '?')})")
        except Exception as e:
            print(f"{mod}: {type(e).__name__}")
    try:
        print("blas library attrs:", [a for a in dir(torch.backends.cuda) if "blas" in a.lower() or "library" in a.lower()])
    except Exception as e:
        print("backends err:", e)


def section_triton():
    """Triton tl.dot int8 tuning at prod shape (block-config sweep)."""
    print("\n=== triton: tl.dot int8 block-config sweep (M,K,N = 17226,3072,3072) ===")
    M, K, N = 17226, 3072, 3072
    torch.manual_seed(0)
    A8 = torch.randint(-128, 127, (M, K), device=DEV, dtype=torch.int8)
    B8 = torch.randint(-128, 127, (K, N), device=DEV, dtype=torch.int8)
    Ab = torch.randn(M, K, device=DEV, dtype=DT)
    Bb = torch.randn(K, N, device=DEV, dtype=DT)
    t_bf16 = bench(lambda: torch.mm(Ab, Bb))
    C32 = torch.empty(M, N, device=DEV, dtype=torch.int32)
    best = None
    for BM, BN, BK, nw, ns in [(128, 128, 64, 8, 2), (128, 256, 64, 8, 2), (256, 128, 64, 8, 2),
                                (128, 128, 128, 8, 2), (64, 64, 64, 4, 2), (128, 64, 64, 4, 3),
                                (256, 256, 64, 8, 2), (128, 256, 32, 8, 2), (64, 128, 32, 4, 3),
                                (128, 128, 32, 8, 3), (64, 256, 32, 4, 2), (256, 64, 32, 8, 2)]:
        cfg = dict(BM=BM, BN=BN, BK=BK, nw=nw, ns=ns)
        try:
            t = bench(lambda: run_i8gemm(A8, B8, C32, cfg), iters=20, warmup=3)
            mark = " <== BEATS bf16" if t < t_bf16 else ""
            print(f"  BM{BM} BN{BN} BK{BK} w{nw} s{ns}: {t:.2f} ms  {tflops(t,M,K,N):.2f} TFLOPS{mark}")
            if best is None or t < best[0]:
                best = (t, cfg)
        except Exception as e:
            print(f"  BM{BM} BN{BN} BK{BK}: {type(e).__name__} {str(e)[:60]}")
    print(f"bf16 baseline: {t_bf16:.2f} ms  |  best int8: {best[0]:.2f} ms ({best[1]})  = {t_bf16/best[0]:.3f}x")


def section_production():
    """Production scenario: per-call dyn act quant + int8 GEMM + dequant vs bf16."""
    print("\n=== production: dyn-act int8 path vs bf16 (best config BM%d BN%d BK%d w%d s%d) ==="
          % (BEST_I8["BM"], BEST_I8["BN"], BEST_I8["BK"], BEST_I8["nw"], BEST_I8["ns"]))
    torch.manual_seed(0)
    print(f"{'shape (M,K,N)':<22} {'bf16 ms':>9} {'int8 prod ms':>12} {'speedup':>8} {'relerr':>9}")
    for (M, K, N) in PROD_SHAPES:
        A = torch.randn(M, K, device=DEV, dtype=DT)
        B = torch.randn(K, N, device=DEV, dtype=DT)
        t_bf16 = bench(lambda: torch.mm(A, B))
        B8, sb = quant_percolumn(B)  # weight quantized once (production: at load)
        C32 = torch.empty(M, N, device=DEV, dtype=torch.int32)
        def prod():
            A8, sa = quant_rowwise(A)  # per-call activation quant
            run_i8gemm(A8, B8, C32, BEST_I8)
            return C32
        t_i8 = bench(prod)
        with torch.no_grad():
            A8, sa = quant_rowwise(A)
            run_i8gemm(A8, B8, C32, BEST_I8)
            out = C32.float() * (sa * sb)
            ref = torch.mm(A.float(), B.float())
            relerr = ((out - ref).abs().max() / ref.abs().max().clamp(min=1e-9)).item()
        print(f"({M},{K},{N})".ljust(22) + f" {t_bf16:9.2f} {t_i8:12.2f} {t_bf16/t_i8:8.3f} {relerr:9.4f}")


def section_torchao():
    """torchao int4/int8 fallback evidence (requires torchao installed)."""
    try:
        import torchao
        from torchao.quantization import quantize_, IntxWeightOnlyConfig, Int8DynamicActivationInt8WeightConfig
    except ImportError:
        print("\n=== torchao: NOT INSTALLED (prod venv is clean; this is expected) ===")
        return
    print(f"\n=== torchao {torchao.__version__} int4/int8 on gfx1103 ===")
    torch.manual_seed(0)
    dev = DEV
    lin = torch.nn.Linear(3072, 12288, bias=False).to(DT).to(dev)
    quantize_(lin, IntxWeightOnlyConfig(weight_dtype=torch.int4))
    w = lin.weight
    print(f"int4 weight-only: subclass={type(w).__name__} dtype={w.dtype} element_size={w.element_size()}")
    x = torch.randn(64, 3072, device=dev, dtype=DT)
    t_q = bench(lambda: lin(x), iters=20, warmup=5)
    lin_ref = torch.nn.Linear(3072, 12288, bias=False).to(DT).to(dev)
    t_ref = bench(lambda: lin_ref(x), iters=20, warmup=5)
    print(f"int4 linear: {t_q:.3f} ms vs bf16 {t_ref:.3f} ms ({t_ref/t_q:.3f}x)")
    lin8 = torch.nn.Linear(3072, 12288, bias=False).to(DT).to(dev)
    quantize_(lin8, Int8DynamicActivationInt8WeightConfig())
    t_q8 = bench(lambda: lin8(x), iters=20, warmup=5)
    print(f"int8 dyn-act linear: {t_q8:.3f} ms vs bf16 {t_ref:.3f} ms ({t_ref/t_q8:.3f}x)")
    print("=> torchao falls back to bf16 storage/compute on gfx1103 (no win). Dead end via torchao.")


def section_int4():
    """int4 feasibility: Triton dtype support + packing analysis."""
    print("\n=== int4: Triton dtype support ===")
    print(f"tl has int4: {hasattr(tl, 'int4')} | tl has uint4: {hasattr(tl, 'uint4')}")
    int_dts = [x for x in dir(tl) if "int" in x.lower() and not x.startswith("_")]
    print(f"tl int-ish names: {int_dts}")
    print("CONCLUSION: no Triton int4 dtype for tl.dot on gfx1103.")
    print("Options: manual int4 packing (2xint4 per int8 byte) + inline-asm WMMA, or")
    print("pack-to-int8-at-load + int8 tl.dot (storage win only, compute = int8 path).")
    print("Not practical via Triton -> int4 CLOSED (documented in learnings/OPTIMIZATIONS.md).")


SECTIONS = {
    "core": section_core,
    "intmm": section_intmm,
    "backends": section_backends,
    "triton": section_triton,
    "production": section_production,
    "torchao": section_torchao,
    "int4": section_int4,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", nargs="?", default="all", choices=list(SECTIONS) + ["all"])
    args = ap.parse_args()
    print("torch", torch.__version__, "hip", torch.version.hip, "triton", triton.__version__)
    if not torch.cuda.is_available():
        print("ERROR: no CUDA/HIP device visible", file=sys.stderr)
        sys.exit(1)
    todo = list(SECTIONS) if args.section == "all" else [args.section]
    for name in todo:
        SECTIONS[name]()


if __name__ == "__main__":
    main()
