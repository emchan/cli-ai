# FramePack on AMD Radeon 780M (gfx1103) — Roofline / headroom note

Date: 2026-12-24 (profile run `fullprof-amd`, commit `a927ea9` / artifacts `7c63df6`+`205d845`).
Compared against RTX 3060 12GB clean run (`longtier-fullprof-rtx3060-clean`, `3c4db1f`).
Workload: FramePack/HunyuanVideo packed, 5.0 s demo, 4 sections × 25 steps, 704×544, int4 weights,
preservation=20, TeaCache 0.15, seed 31337, 37 latent frames. 780M env: ROCm 7.2,
`FRAMEPACK_COMPILE_HOT=1`, `FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB=8192`, `FRAMEPACK_PROFILE=1`,
`FRAMEPACK_FLASH_LONGSEQ=1` (AOTriton SDPA), `FRAMEPACK_LOAD_ORDER=transformer_first`.

> Measurement note: numbers include PyTorch-profiler overhead on step 2 of each section (one profiled
> step/section). They are directionally accurate; a non-profiled run is marginally faster. Output
> equivalence across stacks is not established here (ROCm vs CUDA kernels/backends; compile-hot is
> 1-ULP non-bit-identical vs baseline on 780M per prior notes). This is a performance/energy analysis.

## 1. Measured reality (from profiles)

Both runs are GPU-bound (active-util mean ~93–94%, p50 97%, max 99–100%). The gap is real
throughput, not idle time.

| Metric | AMD 780M (ROCm 7.2, APU) | RTX 3060 12GB (CUDA 12.8) | ratio (AMD/RTX) |
|---|---:|---:|---:|
| Wall (Loading→Saved) | 5968.4 s (99.5 min) | 1790.7 s (29.8 min) | 3.33× slower |
| Sampling total (4 sections) | 5322 s (20.5/24.3/21.7/22.2 min) | 1508 s (6.9/6.0/6.2/6.0 min) | 3.53× |
| Sampling avg | 47.8 / 58.3 / 52.1 / 53.3 s/it | 16.6 / 14.4 / 14.8 / 14.4 s/it | ~3.5× |
| VAE decode total | 627.3 s | 227.3 s | 2.76× |
| Step-2 kernel busy (mean of 4) | **104.3 s** (93.3/122.0/99.4/102.5) | **20.1 s** (20.0/20.1/20.3/20.2) | **5.18×** |
| GPU util active (≥50%) | 93.4% mean (p50 97, max 99) | 93.8% mean (p50 97, max 100) | ~same |
| Power active mean / p50 / max | 51.5 W / 54.2 W / 65.1 W | 127.9 W / 131.5 W / 148.7 W | 0.40× power |
| Energy (active-mean × wall) | ~85.4 Wh (307 kJ) | ~63.6 Wh (229 kJ) | 1.34× more energy |
| Perf/W (throughput/energy) | 1.0× (baseline) | ~1.34× better | |
| Memory footprint (reported) | GTT 31.1 GB max (shared), torch alloc 28.9 / rsv 29.8 GB, host RAM used 41.9 GB | VRAM 6.23 / 12 GB, torch alloc 1.9 / rsv 6.0 GB, host 17.8 GB | |

Step-2 kernel composition (mean, per full profiled step):

| Bucket | AMD 780M | RTX 3060 clean |
|---|---:|---:|
| GEMM `addmm`+`mm` | ~50–63 s (807 calls: 514 addmm + 293 mm) ≈ 52% | ~8.9–9.2 s (515 calls: 257 addmm + 258 mm) ≈ 45% |
| Attention | 36–51 s, 60× `aten::_efficient_attention_forward` (AOTriton) ≈ 40% | 9.4–9.6 s, 60× `aten::_flash_attention_forward` (cuDNN flash) ≈ 47% |
| Other (cat/copy/add/gelu/norm/rope/...) | ~8–11 s ≈ 8% | ~1.6 s ≈ 8% |
| **Total kernel busy** | **104.3 s** | **20.1 s** |

(AMD call count differs from RTX — 807 vs 515 GEMM calls — reflecting different decomposition/fusion
paths on ROCm vs CUDA for the same model.)

## 2. Hardware ceilings (spec / theoretical)

| | AMD Radeon 780M (Phoenix, RDNA3, gfx1103) | RTX 3060 12GB (GA106) |
|---|---:|---:|
| Compute units | 12 CUs, 768 shaders, up to ~2.7–2.8 GHz | 28 SMs, 3584 CUDA cores, boost ~1.78 GHz |
| FP16/BF16 matrix peak (spec) | ~8.3 TFLOPS FP32; **~16.6 TFLOPS FP16** (2:1)¹ | 12.74 TFLOPS FP32; **~51 dense TFLOPS FP16 tensor** (much higher via tensor cores)² |
| Memory | **dual-channel DDR5-5600 system RAM, shared with CPU** | 12 GB GDDR6, 192-bit, 15 Gbps, dedicated |
| Peak memory bandwidth | **89.6 GB/s theoretical** (2×32-bit×5600 MT/s); practical ~70–75 GB/s; contended | **360 GB/s** |
| Power envelope (observed) | 51 W mean / 65 W max (APU package-reported) | 128 W mean / 149 W max (board) |
| Bandwidth / compute (ridge, FP16) | 16.6e12 / 89.6e9 = **~185 FLOP/byte** | 51e12 / 360e9 = **~142 FLOP/byte** (tensor) / 35 FLOP/byte (FP32 CUDA) |

¹ RDNA3 dual-issue FP16; AMD "up to 8.9 TFLOPS" class figure often quoted for 780M — order-of-magnitude
consistent. ² RTX 3060 GA106 dense FP16 tensor throughput (tensor cores); actual kernel path depends on
dtype/op (PyTorch addmm/mm/flash-attn).

## 3. Roofline interpretation

**Ridge point (FP16) = peak_FLOPS / peak_BW.**
- 780M: ~185 FLOP/byte. An operator must sustain >185 FLOPs per byte moved to be *compute*-bound;
  below that it is *memory-bandwidth*-bound.
- RTX 3060 (tensor FP16): ~142 FLOP/byte (and only ~35 FLOP/byte for plain FP32 CUDA).

**What this means for FramePack (bf16/fp16 diffusion, large weights, long seq):**
- The dominant work is large bf16 GEMMs (weight-streamed via DynamicSwap/offload) and attention over
  long packed sequences. For weight-streamed matmuls the effective arithmetic intensity collapses toward
  ~2 FLOP/byte per weight read when weights are not resident/reused (and DynamicSwap explicitly streams
  them) — i.e. **deeply memory-bound** on any device, and * catastrophically* so on an 89.6 GB/s shared
  bus.
- Attention (flash/efficient) is also largely bandwidth-sensitive at these sequence lengths; the
  780M runs the generic `_efficient_attention_forward` (AOTriton) vs RTX fused flash, adding a
  kernel-efficiency penalty on top of bandwidth.
- Therefore the expected kernel-speed ratio tracks the **bandwidth ratio** first, with a penalty for
  lower peak compute / less-mature kernels:

| Ratio | Value | Matches |
|---|---:|---|
| Peak bandwidth RTX/780M | 360 / 89.6 = **4.02×** | — |
| Measured step-kernel ratio (mean) | **5.18×** | bandwidth-limited + kernel-efficiency gap |
| Measured sampling ratio | **3.53×** | bandwidth-limited (amortizes fixed overhead) |
| Measured wall ratio | **3.33×** | bandwidth-limited (includes non-GPU stages) |
| GEMM ratio (sec1, ~comparable) | (38.15+11.57)/(6.63+2.32) = **5.56×** | >4× BW → also compute/kernel overhead on 780M |
| Attention ratio | 36.4/9.44 = **3.85×** (sec1) to 50.7/9.51 = **5.33×** (sec2) | BW + AOTriton vs cuDNN-flash |

**Conclusion of the roofline:** the 780M sits on the **memory-bandwidth roof** for this workload. Its
~4× bandwidth deficit (89.6 vs 360 GB/s, shared/contended) explains the bulk of the 3.3–5.2× slowdown.
The extra ~1.3× beyond pure bandwidth (5.2× vs 4.0× on kernels) is consistent with (a) lower sustained
compute / less-mature AOTriton+rocBLAS kernels on gfx1103 vs cuDNN+cuBLAS+flash on GA106, and (b) ROCm
dispatch/allocator overheads (copy_ 1.8–2.3 s/step on AMD vs 0.1 s on RTX). The 780M is already at
~93–97% util, mclk pinned 2800 MHz, ~51 W mean / 65 W max — there is no clock/power headroom.

## 4. Further optimization headroom on 780M (bounded)

**Big levers already captured:** contiguous-q/k/v flash-longseq SDPA (2.4×), compile_hot leaf fusion
(-8.6%), host-side transpose cache (-2.6%), weight-copy/mapping closed (GEMM+attn 81%, copies <1% of
step), rocBLAS GEMM retained (custom Tensile slower). Net ~2.8× per step, 2.3× end-to-end vs pre-fix.

**Remaining, realistic (small):**
- **VAE decode ~627 s (10.5% of wall, 2.76× slower than RTX):** the only sizable non-sampling block.
  MIOpen conv-bound. Tiling was attempted but blocked by MIOpen cold-find/shape sensitivity
  (`bench_vae_decode_tiles.py`). Concrete next experiment: persistent MIOpen user-db / pre-tuned
  `MIOPEN_FIND_ENFORCE` for the exact decode shapes, then re-bench tiling. Upside capped at this 10.5%
  slice (less in practice).
- **Marginal:** raising `FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB` above 8192 only if RAM headroom holds
  (min avail ~16.7 GB) — diminishing (first 8 GB gave -2.6%). Non-profiled runs drop profiler overhead
  (measurement, not optimization).

**Not real / ruled out (measured):** ROCm 10.2 pageable H2D regression (PR #10962, 50% slower);
whole-model / block-forward torch.compile (net 0% or slower); DynamicSwap GPU-copy cache (OOM/HSA hang);
custom Tensile GEMM (slower than rocBLAS); QKV fusion; VAE-resident (0.01%); clock/power tuning (no
headroom); bad/stock firmware (wedge risk; good fw is fast/equal). TeaCache threshold trades quality
for speed (breaks equivalence). No faster gfx1103 attention kernel than current AOTriton flash-longseq
path on ROCm 7.2 (masked/small forced to math for correctness).

## 5. Bottom line

- **780M is memory-bandwidth-roofed and ~93–97% utilized.** The 3.3× wall / 5.2× kernel gap vs RTX 3060
  is explained by the ~4× bandwidth deficit (89.6 GB/s shared DDR5 vs 360 GB/s dedicated GDDR6) plus a
  modest kernel-maturity penalty on ROCm/gfx1103. This is a silicon/bandwidth limit, not a software-idle
  limit.
- **Perf/W is close:** 780M draws 0.40× the power but runs 3.33× longer => ~1.34× worse perf/W (85.4 Wh
  vs 63.6 Wh). Low wattage does not translate to efficiency here because runtime grows faster than power
  drops.
- **Remaining software upside on 780M is small (≈ ≤10%), dominated by VAE-decode MIOpen tuning/tiling.**
  Further large gains require more bandwidth/compute (bigger dGPU or APU with much higher memory BW),
  not more code tuning.
