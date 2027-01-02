# FramePack on AMD Radeon 780M (gfx1103) — optimizations, timeline, bugs, and roofline

Date range: 2026-12-21 → 2026-12-24 (ROCm 7.2, gfx1103 APU, 56 GiB unified host RAM).
Scope: make the FramePack (HunyuanVideo packed) generation pipeline as fast as possible on this
machine while keeping output equivalent to the pre-fix baseline; compare against RTX 3060.

Primary artifacts/logs: `learnings/GFX1103.md` (full measurement log), `logs/perf/` (run logs,
traces, A/B scripts), `packages/framepack/framepack-cli.py`, `platform/profile_demo.sh`.

> Measurement honesty
> - **Per-step controlled A/B**: `logs/perf/longtier_run.sh`, 384 px, 1 section, `--seconds 1.2
>   --steps 8 --no-teacache` (unless noted), preservation 20, same ROCm env; step time read from
>   tqdm. This is the apples-to-apples gate for step speed.
> - **End-to-end full demo**: beach 1152x896 → 704×544 bucket, 5.0 s, 4 sections × 25 steps, int4,
>   preservation 20, seed 31337, TeaCache default 0.15 (the real workload).
> - **Output equivalence**: attention layout fix is per-call bit-identical (`torch.equal`, max diff
>   0.0) but end-to-end equivalence is *not* proven because the pipeline is run-to-run
>   nondeterministic on this stack (detA vs detB PSNR 27.22 dB, sha256 differs; same seed). Compile
>   fusion is 1-ULP different (PSNR 23.98/22.45 dB vs the same nondeterministic baseline class).
> - **Profiler numbers** include PyTorch-profiler overhead on step 2 of each section; directionally
>   accurate, marginally slower than a non-profiled run.

## 1. Baseline (original, = 1.0×)

"Original" = pre-attention-fix, eager, no host transpose cache (the state before this optimization
pass; production ROCm 7.2 stack already in place).

| Baseline metric | Value |
|---|---:|
| Controlled per-step (384 px, no TeaCache) | **~265 s/it** (steps 1-3,5 observed; anomalous 527 s/it once with profiler active — treated as suspect) |
| Full demo, 2 sections / 25 steps (704×544, TeaCache 0.15) | **113.5 min** wall (`len24`, pre-fix) |
| Full demo, 4 sections / 25 steps (704×544, TeaCache 0.15) | **228.6 min** wall (`test6`, 4/4 sections, 4,187,727 B, 0 resets) = era reference ~233 min |
| Per-section (4-section) | ~57 min / section (+54/58/58/58 min closes) |

All speedups below are reported against this 1.0× baseline unless stated (the compile-hot row also
notes delta vs the post-fix eager baseline it was A/B'd against).

## 2. Overall speedup (adopted stack)

Adopted (opt-in) stack: **contiguous q/k/v flash-longseq attention** + **`FRAMEPACK_COMPILE_HOT=1`**
(leaf Inductor fusion: rope / RMSNorm / AdaLayerNormZero / AdaLayerNormZeroSingle) +
**`FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB=8192`** (host-side pretransposed bf16 weight cache).

| Metric | Original 1.0× | After attention fix | + compile-hot | + host transpose cache (final) | Net |
|---|---:|---:|---:|---:|---:|
| Controlled step (384 px) | ~265 s/it | **~110 s/it** (109.6–110.6) | **97.7 s/it** steady (106.8 eager post-fix baseline) | **95.0 s/it** steady (120 s step 1 incl. compile+cache fill) | **~2.79× per step** |
| 2-section 25-step full (measured) | 113.5 min | **56.6 min** | (not end-to-end remeasured alone) | (extrapolated ~51 min) | **2.0×** (measured, attn fix) |
| 4-section 5s full demo | 228.6 min | ~113 min (extrapolated) | ~104 min (extrapolated) | **99.6 min measured** (profiled, 5968 s, 37 frames, 4.26 MB mp4) | **2.30× end-to-end** |

So: **~2.8× per sampling step, 2.3× end-to-end on the real 4-section demo** (profiled run includes
per-section step-2 profiler overhead, so non-profiled is marginally better).

**TunableOp: default-on since 12-27** when a retained tuned CSV exists — confirmed **~10.6%
per-step**, and it **stacks orthogonally** on the adopted stack. Two independent A/Bs agree: on
the *default* stack (12-25) base 103.6/105.1 → tuned 93.0/93.7/92.8 s/it; on the *optimized*
stack (12-25/26, `run_tunableop_combined_ab.sh`) opt-base 97.88/96.92 → opt-tunable
86.97/87.21 s/it. Both = **~10.6%**. TunableOp tunes GEMM kernel selection; compile-hot fuses
rope/RMSNorm/AdaLN — different buckets, so additive. Combined stack ≈ **~87 s/it ≈ 3.0× per
step** vs the original ~265. The retained CSV (`logs/perf/tunableop-cache/tunableop.csv`,
gfx1103/ROCm 7.2/PT 2.14.1, 94 entries incl. 18 `BFloat16_TN` = the prod `F.linear` form) is
now tracked in the repo and auto-loaded by `framepack-cli.py` on ROCm; `FRAMEPACK_TUNABLEOP=off`
disables, `=tune` rebuilds for new shapes (one-time ~53 min/recipe; CSV keys on exact problem
IDs, so it is per-recipe/per-arch — a stale CSV is harmless, misses fall back) (§4.2).

## 3. Timeline (what we discovered, in order)

| Date (2026) | Discovery / action | Outcome |
|---|---|---|
| 12-21 | Full demo baseline confirmed (test6). | 228.6 min / 4 sections, 0 resets, 0 OOM = **1.0× reference**. |
| 12-21 | TeaCache 0.20 vs 0.15 (default) full run + PSNR. | **-20.5% wall** (181.7 vs 228.6 min) but PSNR mean 21.80 dB / worst 13.53 dB (drifts; 0.30 was worse). **Kept opt-in, default stays 0.15** (quality trade, not a "free" win). |
| 12-21 | VAE-resident decode experiment (`FRAMEPACK_VAE_RESIDENT=1`). | Section-2 VAE decode hung (GPU 2%, cum_alloc frozen). **Not safe as-is** (rejected). |
| 12-22 | Offload/preservation sweep, block prefetch, grouped GEMM, int4-fused GEMM, AOTriton tuned build. | pres 0/12/20/30 measured → pres20 adopted; tuned AOTriton ≈ stock; prefetch/grouped/int4-fused gave no real win. |
| 12-23 | Profiling: per-step kernel attribution (step 2). | GEMM+attention dominate (81%); copies <1% of step; maps/hipMemMap off critical path (GPU 97% busy). Confirmed compute-bound inside sampling. |
| 12-23 | **Attention layout fix** (`.contiguous()` q/k/v on `flash-longseq` SDPA route). | **2.4× per step** (265 → ~110 s/it), bit-identical per call (max diff 0.0). Full 2-section: **113.5 → 56.6 min (2.0×)**. Biggest win. |
| 12-23 | Output-equivalence probe (detA/detB same code/seed) + determinism warn. | detA vs detB = 27.22 dB (nondeterministic). No single-op nondeterminism found (linear/SDPA/masked/conv repeat-identical). End-to-end bit-exact A/B impossible on this stack. |
| 12-23 | GEMM microbench / layout experiments. | Per-call ~4-5 TFLOPS bf16; pre-transposed NN mm mixed (-25% / +21%); per-call transpose cancels gain. rocBLAS offline tuning infra built but gemm-tune unusable / no headroom. |
| 12-23 | ROCm 10.2 pageable H2D regression root-caused. | 18.3 vs 36.5 GB/s (PR ROCm/rocm-systems#10962 forced staging on iGPUs). **Stay on ROCm 7.2**. |
| 12-23 | contiguous() ceiling + QKV fusion recheck. | Ceiling <1% (~0.8 s/step d2d); QKV fusion neutral earlier (204 vs 198 ms). Closed. |
| 12-23/24 | torch.compile deep-dive. | Microbench +5% (fullgraph, AOTRITON flag) but production **0% net**. Root cause of no-op: `runtime_log.py` TorchDispatchMode (`ignore_compile_internals()` False) skipped 17382 dynamo frames. Fixed (`1cc5238`). Then inductor sympy `ModularIndexing` crash + DynamicSwap guard/recompile churn; suppress_errors made it safe but net 0% (106.7 vs 106.83). Not adopted. |
| 12-24 | **compile_hot leaf fusion** (`FRAMEPACK_COMPILE_HOT=1`). | Rope 12.4×, RMSNorm 8.7×, AdaLN 1.6× (micro); steady **97.5–97.7 s/it vs 106.8 (-8.5/8.7%)**. Adopted (opt-in). |
| 12-24 | GPU-side transposed-weight cache. | **Rejected**: peak 33.1 GB, 135.5 s/it (+39%, memory pressure). |
| 12-24 | **Host-side pretransposed weight cache** (`FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB=8192`). | **95.0 vs 97.5 s/it (-2.6%)**, peak unchanged (27.6 GB), +5.5 GiB host RAM. Adopted (opt-in). Combined 2.79×/step vs original. |
| 12-24 | Block-forward compile extension. | 99–100 vs 97–98 s/it. **Rejected** (guard overhead > savings). |
| 12-24 | VAE decode tiling. | Blocked by MIOpen conv2d cold-find/shape sensitivity (warm 0.08 s vs cold minutes; raw conv3d path reset GPU). **Not adopted**; decode is 8–10% of wall but A/B uninterpretable without warmed per-shape MIOpen DB. |
| 12-24 | DynamicSwap GPU-copy cache + latent OOM cleanup. | **Rejected** (attempt 1 HSA copy hang; attempt 2 OOM peak 41.1 vs 27.8 GB). Latent-NoneType OOM handler crash fixed. |
| 12-24 | Clock/power / release-mode allocator / VAE-resident sizing. | No headroom (sclk/mclk pinned, 65 W max, not power-capped) / wall neutral / VAE-resident 276 ms (0.01%). Closed. |
| 12-24 | Full 5s profiled demo (optimized 780M) + RTX 3060 clean comparison. | 780M **99.6 min** (2.30× vs 228.6). RTX 3060 clean **29.8 min** (3.33× faster than 780M); 780M uses more energy (85.4 vs 63.6 Wh) so RTX ~1.34× better perf/W. |
| 12-24 | Roofline analysis. | 780M is memory-bandwidth-roofed (~89.6 GB/s shared DDR5) vs RTX 360 GB/s GDDR6; explains 3.3–5.2× gap. Remaining software headroom ≈ ≤10% (mostly VAE decode). |
| 12-25 | **TunableOp production A/B + confirmation (5 runs).** | **CONFIRMED ~10.6% per-step end-to-end** (base 103.6/105.1 vs tuned 93.0/93.7/92.8 s/it; base2 interleaved between cleans stayed ~105 → not drift). Opt-in workflow: tune once (~53 min/recipe) → retained CSV → ~10% at zero overhead. Earlier "may not transfer" speculation was wrong; corrected §4.2. |
| 12-25/26 | **TunableOp cache-verify + combined-stack A/B.** | Cache-verify: re-running `TUNING=1` + retained CSV → 92.82 s/it, CSV 84→84 (no growth) → tuning cost is **one-time per recipe** (`Tunable.cpp` ReadFile→Lookup→skip; append-only file). Combined A/B (`run_tunableop_combined_ab.sh`): on the *optimized* stack opt-base 97.88/96.92 → opt-tunable 86.97/87.21 s/it = **~10.6%, stacks orthogonally**. Combined stack ≈ **~87 s/it ≈ 3.0× per step** vs original ~265. |
| 12-26 | **fp8 GEMM probe (gfx1103 / RDNA3).** | **Hardware dead-end on RDNA3 — closed for gfx1103.** fp8 dtypes exist (storage) but `_scaled_mm` is gated to "ROCm MI300+" and plain fp8 matmul → `NotImplementedError: addmm_cuda not implemented for Float8_e4m3fn`. AMD's own precision-support table confirms RDNA3 matrix-core fp8 E4M3/E5M2 = ❌ (only CDNA3/MI300 + RDNA4/Strix ✅). No fp8 matrix instructions in RDNA3 silicon → not software-fixable. fp8-storage+emulation would be a *regression* (GEMM stays bf16; fp8 1 B > int4 0.5 B weight traffic). Probe: `platform/benchmark/bench_fp8_gemm.py`. |
| 12-26 | **fp8 shim for Strix Point (user has a second gfx1200 machine).** | **Gate is arch-aware, not CDNA-only.** Reading `aten/src/ATen/native/hip/ScaledBlasDeviceUtils.cpp`: the ROCm `scaled_mm_arch_allowed()` whitelist is `{gfx942, gfx1200, gfx1201 (ROCm≥6.3), gfx950 (≥6.5), gfx1250 (≥7.14)}` — **Strix Point/RDNA4 (gfx1200/gfx1201) IS whitelisted**; gfx1103 is correctly excluded (no silicon fp8). Shim added to `framepack-cli.py`: arch detection (`gcnArchName`), `_FP8_ARCHS` set, `fp8` quant mode (torchao `Float8WeightOnlyConfig`), auto-enable on capable archs (`FRAMEPACK_FP8=1/0` override), loud failure if torchao missing, startup diagnostic. Unit test: `platform/benchmark/test_fp8_shim.py` (11/11). |
| 12-27 | **int8 ENABLED via tuned Triton `tl.dot`; int4 characterized on silicon; all-shapes sweep.** | int8 WMMA engages: **1.29× raw / 1.17–1.18× prod FFN** (§4.3; shape-gated prod integration pending decision). int4: `v_dot8_i32_iu4` **exists and works** (0/4096 mismatches) but issue rate = 0.402× int8 → **0.80× int8 MAC throughput** → not a speed path for compute-bound GEMMs; sweep confirms int4 wins only in the bandwidth-bound regime (M≤256: 1.30–1.95×). Probes committed; `8355af8`. |
| 12-27 | **TunableOp default-on; wedge-package source tracked.** | `framepack-cli.py` now auto-enables TunableOp on ROCm when the retained CSV exists (`logs/perf/tunableop-cache/tunableop.csv`, now tracked; `FRAMEPACK_TUNABLEOP=off/tune` overrides) → the confirmed ~10.6% is in the default stack. `wedge-package-src/` (HSA-wedge reproducer + evidence, 1.2 MB) added to git; regenerable `GFX1103-wedge.zip` gitignored. |

## 4. Optimizations tried (detail, with measured effect)

### 4.1 Adopted (kept)

| Optimization | What changed | Measured effect | Evidence / notes |
|---|---|---:|---|
| **Attention layout fix (flash-longseq contiguous q/k/v)** | `.contiguous()` on q/k/v in the `flash-longseq` SDPA branch only (`framepack-cli.py`, around the SDPA dispatch). Pipeline fed transposed non-contiguous views (S=17962,H=24,D=128) into fused flash → 5× slower kernel. | **~265 → 110 s/it (2.4× per step)**; 2-section full **113.5 → 56.6 min (2.0×)** | Microbench S17962/H24/D128: strided 3064.7 ms vs contiguous 581.1 ms; output **`torch.equal` = True (max diff 0.0)**. 61 attn calls/step, all `route=flash-longseq`. Per-module before fix: blocks 264 s (single attn 142.4 s, double 72.0 s). Commit `fd9afa0`. |
| **`FRAMEPACK_COMPILE_HOT=1` leaf Inductor fusion** | Compile (inductor) hot leaves: `apply_rotary_emb_transposed`, `RMSNorm.forward` (pure `(hidden_states,weight,eps)` compiled; DynamicSwap weight access outside graph), `AdaLayerNormZero.forward`, `AdaLayerNormZeroSingle.forward`. Default off. Needs `/work/triton-rocm` on sys.path+PYTHONPATH before torch import; clears `has_triton_package/get_triton_version` caches; `suppress_errors=True`, cache/recompile limit 64. | Micro: rope 42.3→3.40 ms (**12.4×**), RMSNorm 29.9→3.42 ms (**8.7×**), AdaLN 10.6→6.57 ms (**1.6×**). Production steady **97.7 vs 106.83 s/it (-8.5%)** (step1 117–123 s incl. ~10 s compile). | A/B 384 px stop@3: eager 107.0/106.84/106.83 vs hot 117.13/97.0/98.0. Full 8-step: 123,97,98,98,98,98,97,98. Profile: rope kernel 0.47 s (120 calls, was ~5 s), RMSNorm 0.45 s (160, was ~3.6 s), AdaLN fused 0.25 s; GEMM 50.4 s + attn 37.3 s dominate. Output 1-ULP class (PSNR 23.98/22.45 dB vs detA/detB; detA/detB 27.22 dB). Commits `93545c3`,`3ca0eba`. |
| **Host pretransposed weight cache** (`FRAMEPACK_LINEAR_TRANSPOSE_HOST_CACHE_MB`, default 0; 8192 used) | Cache each square linear's dequantized transposed bf16 weight on CPU (293×18.9 MB ≈ 5.5 GiB host RAM); later calls H2D copy (pageable 0.76 ms) instead of GPU dequant+transpose (11.15 ms + 0.76 ms). Persists across sections. | **95.0 vs 97.5 s/it steady (-2.6%)**, peak GPU unchanged 27.6 GB, 0 resets. | 3-step A/B on top of compile-hot: 120\*/95/95 vs 117\*/97/98. Combined vs eager baseline 106.83 → **95.0 s/it (-11.1%)**; vs original 265 → **2.79×**. +5.5 GiB host RAM (budgeted). Commit `68a0521`. |

### 4.2 Tried but not adopted (neutral / negative / blocked)

| Optimization | Result | Measured effect | Why not kept |
|---|---|---:|---|
| **Whole-model / block-forward `torch.compile`** | **0% net / negative** | Microbench (clean block, fullgraph, `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1`, `/work/triton-rocm`) 1816.7→1731.4 ms (**1.05×**). Production A/B: 106.83 eager vs 106.90 compile (+0.06%, noise). After root-cause fix steady 106.7 vs 106.83 = 0%. Block-forward compile: 99–100 vs 97–98 s/it (worse). | Production no-op: `runtime_log.py` TorchDispatchMode defaulted `ignore_compile_internals()` False → 17382 dynamo frames skipped (fixed in `1cc5238`). Then inductor sympy `ModularIndexing` `ValueError` in var→0 substitution + DynamicSwap guard/recompile churn (`___check_type_id`), graph breaks; `suppress_errors` kept it safe but gains cancelled by guard/resume overhead. Block-forward added overhead > savings. |
| **GPU-side transposed-weight cache** | **Rejected (regression)** | 136.7/133.0/138.0 s/it, peak 33.1 GB (vs 27.6 GB) | Memory pressure (+5.3 GiB GPU) overwhelmed the ~2.0 s/step transpose saving. |
| **QKV fusion** | Neutral | 204 vs 198 ms (separate). | No win. |
| **contiguous() removal beyond the fix** | Closed, ceiling <1% | ~240 SDPA calls × 3 × ~106 MB ≈ 25 GB ≈ 0.8 s/step (<1% of 109 s). | Layout is load-bearing (strided 5.3× slower); would need fused QKV+transpose GEMM, and QKV fusion was neutral. |
| **Tensile / rocBLAS custom GEMM tuning** | No headroom / not usable | rocBLAS 5.45 TFLOPS vs custom 2.48 TFLOPS (earlier); gemm-tune ran >25 min no CSV (benchmarked every installed solution, no new kernels). | Default within ~5%; no practical win. |
| **PyTorch TunableOp (`PYTORCH_TUNABLEOP_ENABLED`)** | **Real ~10% end-to-end — CONFIRMED; default-on since 12-27 (CSV-gated); stacks orthogonally** | Prod A/B (short recipe, 5 runs): base 103.6/105.1 s/it vs TunableOp 93.0/93.7/92.8 s/it = **~10.6% per-step** (wall 991-1001→905-923 s). base2 run *between* the cleans stayed ~105 → not cache/thermal drift. **Combined-stack A/B** (`run_tunableop_combined_ab.sh`): on the *optimized* stack opt-base 97.88/96.92 → opt-tunable 86.97/87.21 s/it = **~10.6%, stacks** (TunableOp=GEMM vs compile-hot=rope/RMSNorm/AdaLN, different buckets). Isolated GEMM (TN,17962): square 67.4→55.8 (**17%**), up 287→225 (**22%**), down 264→228 (**14%**). GEMM = ~52% of step time (largest bucket). | **ADOPTED — default-on since 12-27.** `framepack-cli.py` auto-enables on ROCm when the retained CSV exists (`logs/perf/tunableop-cache/tunableop.csv`, tracked in-repo: gfx1103/ROCm 7.2/PT 2.14.1, 94 entries incl. 18 `BFloat16_TN` = the prod `F.linear` form); `FRAMEPACK_TUNABLEOP=off` disables, `=tune` rebuilds (one-time ~53 min/recipe, 84 shapes; tune leg 4174 s vs base 991 s), `FRAMEPACK_TUNABLEOP_CSV` relocates. The earlier fragility concern (CSV keys on *exact* problem ID: transpose form + packed token count, varies per input res/length) is handled by graceful fallback: misses → default kernel selection, never wrong results; a stale CSV just needs a re-tune. CSV is arch-specific — re-tune on different GPU archs (e.g., the Strix Point box). History: was opt-in via raw `PYTORCH_TUNABLEOP_*` env (12-25 A/Bs below); the first shipped-CSV attempt (`BFloat16_NN`, wrong form for the TN path) never hit and was removed. Harness: `bench_tunableop_gemm.py`; campaigns `run_tunableop_prod_ab.sh` / `run_tunableop_confirm.sh`. |
| **fp8 GEMM (`float8_e4m3fn` / `torch._scaled_mm`)** | **Hardware dead-end on RDNA3; live on RDNA4/Strix Point via shim** | Probe (`platform/benchmark/bench_fp8_gemm.py`): fp8 dtypes exist (storage) but `_scaled_mm` → "only supported on CUDA cc >= 9.0/8.9, or **ROCm MI300+**"; plain fp8 `matmul`/`F.linear` → `NotImplementedError: addmm_cuda not implemented for Float8_e4m3fn`. AMD ROCm precision-support table confirms: **RDNA3 matrix-core fp8 E4M3/E5M2 = ❌** (only CDNA3/MI300 + RDNA4/Strix have ✅); `__hip_fp8_e4m3/e5m2` HIP types are RDNA4-only. | **Closed for gfx1103 — not a removable software gate.** gfx1103 (RDNA3) has **no fp8 matrix instructions in silicon**; WMMA supports only fp16/bf16/int8/int4. fp8-as-storage + upcast-to-bf16 emulation is possible but **negative payoff** (GEMM stays bf16; fp8 1 B > int4 0.5 B weight traffic on a memory-BW-bound APU). **However the ROCm gate is arch-aware**: `hip/ScaledBlasDeviceUtils.cpp` whitelists `gfx1200/gfx1201` (RDNA4/Strix Point) when ROCm ≥ 6.3 — so fp8 *is* live on the Strix Point machine. Shim added (`framepack-cli.py`): arch detection + `fp8` quant mode + auto-enable on capable archs; needs torchao installed on that machine. True fp8 *GEMM* speed (vs weight-only storage) requires on-target verification there. |
| **TeaCache 0.20 (vs 0.15 default)** | Real speed, quality trade | **181.7 vs 228.6 min (-20.5%)**; PSNR mean 21.80 dB, worst 13.53 dB (frames 0/16/32 = 27.5/25.7/24.0 dB). 0.30 was worse (19.8/19.3/14.9). | Opt-in only; **default stays 0.15** (visible drift). Not an equivalent-output win. |
| **VAE-resident (`FRAMEPACK_VAE_RESIDENT=1`)** | Unsafe / no gain | ~276 ms/boundary (0.01% of sampling leg), sized; 2-section A/B structurally blind (flag started False). | Section-2 VAE decode hung (GPU 2%, cum_alloc frozen, py-spy identical frames 10 s apart in `_conv3d_decomp`). Killed. Not safe. |
| **VAE decode tiling (larger/smaller/untiled)** | Blocked | Decode ~280 s of 3354 s (8.3%) / 627 s of 5968 s (10.5%) of wall; 36 tile decodes = ~2.4–2.7× full-volume compute in principle. | MIOpen conv2d cold-find/shape-sensitive by orders of magnitude (warm 0.08 s vs cold >90–240 s; same shape flips with cache state). Raw conv3d path (no decomposition) caused 25 min timeout + **GPU ring timeout/reset**. A/B uninterpretable without warmed per-config MIOpen DB. Not adopted. |
| **DynamicSwap GPU-copy cache** | **Rejected** | Attempt 1: HSA copy hang (GPU idle) after run. Attempt 2: peak **41.1 vs 27.8 GB** OOM (`libhsa-runtime64` alloc fail). | Cached `hacked_get_attr` retained probe copies → double residency. |
| **DynamicSwap block prefetch / grouped GEMM / int4-fused GEMM** | No win | 0.7% noise / compute-neutral / dequant negligible. | Closed earlier. |
| **Offload/preservation sweep** | Tuned, not a new win | pres 0/12/20/30 measured. | pres20 adopted as baseline setting. |
| **Release-mode allocator** | Neutral | Wall 650.1 vs 643.9 s (neutral). | Robustness question only, not speed. |
| **Clock/power tuning** | No headroom | sclk max DPM 2700 under load, MCLK maxed, not power-capped (1/77 samples ≥63 W), no writable cap. | Memory-bound; ≤1% possible. |
| **ROCm 10.2** | Rejected for prod | Pageable H2D 18.3 vs 36.5 GB/s on 7.2. | PR #10962 forced staging on iGPUs. Stay on ROCm 7.2. |
| **AOTriton tuning (gfx1103 build)** | Ties stock | S4096 flash 33.6→33.6 ms, S8192 109.4→109.4, S17226 514.0→503.1 (-2.1%); errs ≤9.8e-4. | Parity; no meaningful gain. (Note: bench needed `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` set before torch import.) |
| **latent-window / roundup_power2_divisions** | Rejected earlier / quality-changing | roundup wedged at decode (bd959a2); latent window -26% @ step 6. | Wedge risk / quality trade. |

### 4.3 Low-precision (int8 / int4 / fp8) — what actually works on gfx1103

Consolidated probe suite: **`platform/benchmark/probe_lowbit_precision.py`** (sections:
`core` / `intmm` / `backends` / `triton` / `production` / `torchao` / `int4` / `all`).
All numbers below reproduced ≥2× via that script (torch 2.14.1a0, triton-rocm 3.5.1, py3.14).

| Path | Result at prod shape (M=17226,K=3072,N=3072) | Verdict |
|---|---|---|
| **Triton `tl.dot` int8→int32 (tuned)** | **BM128 BN256 BK32 w8 s2: 40.3 ms / 8.06 TFLOPS = 1.29× bf16** (bf16 torch.mm 52 ms / 6.25 TFLOPS). Reproduced 1.298×/1.283×/1.286× across runs. BK=32 variants fastest; some configs catastrophic (0.3–0.6 TFLOPS) → **per-shape tuning required**. | **WORKS — real int8 matrix-core engagement.** RDNA3 WMMA int8 is reachable from Triton; this is the only low-precision path that beats bf16 on gfx1103. |
| Same, full production path (per-call dyn act quant + GEMM + dequant) | Shape-dependent: FFN-up (17226,3072,**12288**) **1.17×**, FFN-down (17226,**12288**,3072) **1.18×**; square (17226,3072,3072) **0.91–0.93×**; small (4096,…) **0.91×**. relerr ~1.3–1.4% (low). | **Viably positive on the large FFN GEMMs only.** Per-call activation quant overhead (~4 torch ops) eats the win on small/square shapes. Production integration = quantized-weight module + per-shape config table; expected step-time win bounded by GEMM share (~52%) × FFN-share × 1.18 ≈ few %, only if square shapes stay bf16. |
| `torch._int_mm(int8,int8)` | Correct (max abs diff 0 vs fp32 ref) but **3.22 TFLOPS = 0.51× bf16**; full dyn-act path even slower. | Works, not the path (falls off the WMMA-tuned route; ~2× slower than bf16). |
| `torch.mm(int8,int8)` | `NotImplementedError: addmm_cuda not implemented for Int8`. | Unusable. |
| torchao `IntxWeightOnlyConfig(int4)` | Silently **bf16-backed** (`IntxUnpackedToInt8Tensor` subclass, element_size 1… actually stores unpacked int8-in-bf16); 7% output error vs bf16; **no memory or speed win** (GEMM 4.8% *slower*). | **Dead end via torchao** (no int4 kernel for gfx1103; falls back). torchao uninstalled from prod venv (clean state). |
| torchao `Int8DynamicActivationInt8WeightConfig` | **2.35× slower + 37% peak mem** vs bf16 (bf16 fallback + quant overhead). | Dead end via torchao. |
| fp8 (`_scaled_mm`, e4m3/e5m2) | RDNA3 silicon has **no fp8 matrix ops** (gate: MI300+/RDNA4 only). | Closed for gfx1103; **shim live on Strix Point/RDNA4** (`0935cfc`: arch-detect + auto fp8 when ROCm ≥ 6.3 whitelists gfx1200/1201). |
| **int4 (any route)** | **HW instruction EXISTS and WORKS on silicon — but is SLOWER than int8.** `v_dot8_i32_iu4` (8×int4 MACs/instr) is emitted by the gfx1103 LLVM backend via `__builtin_amdgcn_sudot8` and runs **correctly on the 780M** (semantics verified: builtin flag args (0,·,0,·,·,0)=unsigned nibbles, (1,·,1,·,·,0)=signed nibbles; 0/4096 mismatches vs CPU refs). BUT register-resident issue rate = **0.402× the int8 `v_dot4_i32_iu8`** (stable 0.402 across 3 runs; symmetric codegen verified) → int4 MAC throughput = 8×0.402/4 = **0.80× int8**. | **Enabled at instruction level, NOT a speed path.** int4 halves weight storage vs int8 but production GEMMs are compute-bound (measured ~5–7 GB/s traffic vs 89.6 GB/s BW), so storage doesn't convert to speed. **int8 remains the recommended low-precision path on gfx1103.** Triton has no int4 `tl.dot` dtype; the instruction is reachable only via clang builtins / inline asm — and an int4 GEMM would be ~0.8× the int8 Triton GEMM, so not worth integrating for speed. Probes: `platform/benchmark/int4_wmma_validate.hip`, `int4_throughput.hip`. |

**Enabling note (py3.14):** triton-rocm 3.5.1 `code_generator.py:1172/1174` uses removed
`ast.Num` → every `range`-loop Triton kernel fails on Python 3.14 until shimmed
(`ast.Num = lambda value: ast.Constant(value=value)`; the consolidated probe does this at import).

**All-shapes sweep (int4 vs int8, `platform/benchmark/int4_vs_int8_shapes.hip`):** one kernel
structure templated on dtype (int4 = `v_dot8_i32_iu4` via 8 nibbles/i32; int8 =
`v_dot4_i32_iu8` via 4 bytes/i32), W=(KW,N) n-fastest coalesced, 4 outputs/thread, split-K
for small M. Stable across runs:

| Regime | M | Winner | Ratio (int8 time / int4 time) | Why |
|---|---|---|---|---|
| Bandwidth-bound (weights read ~once) | 1–256 | **int4** | **1.30–1.95×** | Halved weight bytes dominate; M=1 runs at 54–76 GB/s ≈ the 89.6 GB/s ceiling, win ≈ the 2× byte ratio |
| Cache transition | 1024–4096 | int8 | 1.1–1.9× | Working set vs cache shifts the balance; near the 1.24× MAC-throughput ratio at M=1024 |
| Prod M, naive per-row kernel | 17226+ | int4 | 1.8–2.3× | **Access-pattern artifact, not a production effect**: each thread re-reads all of W → M× weight traffic (int8 logical 162 GB vs int4 81 GB); both hierarchy-bound at ~140–150 GB/s logical, int4 needs half the bytes. Production GEMMs are tiled (W reused across M) and compute-bound (measured 5–7 GB/s vs 89.6 ceiling) → int8's 1.24× MAC advantage governs there. Naive kernel hits only 0.28–0.65 TOPS vs tuned Triton int8's 8.06 TFLOPS. |

This empirically confirms the roofline analysis: **int4's bandwidth advantage converts to
speed only below the ridge point (M ≲ 80–205)** — the regime FramePack never enters (its
GEMM M = sequence length = 17k+). int4 remains valuable for VRAM *capacity* (½ int8, ¼ bf16)
and one-time weight load, but not for compute-bound production GEMM speed.

**Bottom line:** int8 is enabled and real (1.29× raw GEMM, 1.17–1.18× on prod FFN shapes with
per-call act quant) and remains the recommended low-precision path. int4 is enabled at the
instruction level and verified correct on silicon, but delivers only 0.80× int8 MAC throughput
(0.402× issue rate × 8 vs 4 MACs/instr) — a win only in the bandwidth-bound/small-M regime
(sweep above), which FramePack doesn't have; not worth hand-written asm kernels for speed here.
fp8 stays closed on gfx1103 and auto-enables on the Strix Point machine.

## 5. Bugs found and fixed along the way

| Bug | Symptom | Root cause | Fix |
|---|---|---|---|
| **Flash-longseq attention on strided q/k/v (major perf bug)** | ~265 s/it (attention 214 s of 264 s block time) despite "flash" route. | q/k/v arrived as transposed non-contiguous views; fused SDPA kernel ~5× slower on those strides (3065 vs 581 ms). | `.contiguous()` on q/k/v in flash-longseq branch only (bit-identical). `fd9afa0`. |
| **torch.compile a silent no-op in production** | `FRAMEPACK_TORCH_COMPILE` engaged but counters empty, 0 artifacts, 0% speedup. | `packages/runtime_log.py` installed `TorchDispatchMode` whose default `ignore_compile_internals()` False made dynamo skip every frame (17382 skips, "non-infra torch dispatch mode present"). | Override `ignore_compile_internals() -> True` (logging-mode pattern; mode disabled during trace, restored at runtime so logging still works). `1cc5238`. |
| **inductor sympy crash (compile path)** | `InductorError: ValueError: The argument '2*(ModularIndexing((0), 1, 22)) + 1' is not comparable` (var→0 substitution in inductor dependencies / `_sympy/functions.py`). | Inductor sympy bug on a shape/modular-indexing expression. | `torch._dynamo.config.suppress_errors=True` in the compile gate so a failing frame falls back to eager (kept runs alive; net still 0% for whole-model). |
| **compile_hot Triton import / codegen failures** | `TritonMissing` and `NameError: name 'AttrsDescriptor' is not defined` in generated kernels. | (1) Inductor worker subprocesses need `PYTHONPATH` (not just sys.path). (2) `has_triton_package` is `@functools.lru_cache` (stale False). (3) `torch/_inductor/runtime/hints.py` chooses AttrsDescriptor strategy at import time — if triton not importable then, namedtuple fallback breaks later. | Set triton path in `sys.path`+`PYTHONPATH` at TOP of `framepack-cli.py` before `import torch` when compile_hot; clear triton caches. `93545c3`. |
| **DynamicSwap retained-copy double residency (OOM)** | Peak 41.1 GB vs 27.8 GB, OOM (`libhsa-runtime64` alloc fail). | GPU-copy cache retained probe copies via `hacked_get_attr`. | Rejected the cache (not kept). |
| **Latent OOM cleanup crash** | `NoneType` during OOM handling on the latent path. | OOM handler assumed latent tensor present. | None-guard in latent cleanup (`framepack-cli.py`). (commit noted in session `25c1e2a` line.) |
| **End-of-run cleanup HSA copy hang (intermittent)** | Process spins at 100% CPU, GPU idle, after mp4 saved; `Module.to(cpu)` / `unload_complete_models` stuck in `libhsa-runtime64`. | ROCr 7.2.x AsyncEventsLoop bug class (upstream rocm-systems#7860, AMD-confirmed, fixed in 10.x, never backported to EOL 7.2.x); the exit-time multi-GB `Module.to(cpu)` copies are the hang site. | **Mitigation landed**: `FRAMEPACK_EOR_SKIP_UNLOAD=1` (default) skips the exit-time unload on the success path only — it is redundant work because the driver reclaims all GPU memory at process exit (verified gtt_used=0.04 GiB between runs). Validated 3/3 prod runs rc=0, valid mp4, clean GTT. ~75 stress trials of minimal reproducers produced 0 hangs (production-rarity dependent). `HSA_TOOLS_DISABLE_REGISTER=1` kills the spin but breaks profiler tracing → not usable globally. |
| **VAE decode raw-conv3d path** | 25 min hang then `ring gfx timeout` / `GPU reset(4)`. | MIOpen pathological conv3d without temporal-tap decomposition. | Benchmark/production must apply conv3d decomposition (as CLI does). Fresh boot needed after a wedged kill. |
| **AOTriton bench measured nothing** | "No available kernel" for flash/efficient both legs. | torch runtime-disables flash/efficient unless `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` set before `import torch`. | Setdefault before import in `bench_tuned_prod_shapes.py`. |
| **Chain/ops reliability (fixed in-repo)** | apt-layer loss on container recreate; 8192-pid cap hit by 8k zombies (clone EAGAIN); DNS dead after reboot; WORKDIR root discovery. | PID1 not reaping / container config / migrate gaps. | `--init`, `pids_limit=8192`, `--build-stack deps`, WORKDIR discovery, migrate/recreate notes. |
| **gfx1103 GPU wedge (firmware/module, separate track)** | `MES failed to respond to msg=REMOVE_QUEUE` → GPU reset / `unspecified launch failure`. | Job dispatch not quiesced before/during GPU-reset prep (upstream `5b40c07` class) + bad MES firmware. | Hold good GC 11.0.1 firmware (ME 0x62c5e749 / MEC 0xb0a4006b / MES_2 0x962f56c7 / PFP 0x449c72ca), patched amdgpu module (`44AF80E1E63E03A32B5F8DC`), `amdgpu.cwsr_enable=0`. (Wedge onset under GTT/SVM churn remained a separate open issue per notes; the profiling runs here were on the good-fw + patched-module stack, 0 resets.) |

## 6. Final profiled state (780M, optimized) — where time goes now

Full 5s demo, 4 sections × 25 steps (99.6 min, 2.30× vs baseline), step-2 profiler (mean kernel
busy 104.3 s; sec2 = 122 s unslipped full step, secs1/3/4 = 93–103 s; TeaCache skips ~half on avg):

| Bucket | per full step (mean) | share |
|---|---:|---:|
| GEMM `addmm`+`mm` | ~50–63 s | ~52% |
| Attention (`_efficient_attention_forward`, 60 calls) | ~36–51 s | ~40% |
| copy_/cat/add/gelu/norm/rope fused etc. | ~8–11 s | ~8% |
| **kernel busy** | **~104 s** | (GPU util 93.4% active) |

Wall split: sampling 5322 s (89%) + VAE decode 627 s (10.5%) + load/encodes 19 s.

## 7. Roofline / headroom (why it stops here)

### Hardware ceilings

| | AMD Radeon 780M (Phoenix, RDNA3, gfx1103) | RTX 3060 12GB (GA106) |
|---|---:|---:|
| Compute | 12 CUs, 768 shaders, up to ~2.7 GHz | 28 SMs, 3584 CUDA cores, ~1.78 GHz boost |
| FP16/BF16 matrix peak (spec) | ~8.3 TFLOPS FP32 / ~16.6 TFLOPS FP16 (2:1) | 12.74 TFLOPS FP32 / ~51 TFLOPS dense FP16 tensor |
| Memory | dual-channel DDR5-5600, **shared with CPU** | 12 GB GDDR6 192-bit, dedicated |
| Peak bandwidth | **89.6 GB/s** theoretical (practical ~70–75, contended) | **360 GB/s** |
| FP16 ridge (peak_FLOPS/peak_BW) | **~185 FLOP/byte** | ~142 FLOP/byte (tensor) |
| Observed power (this run) | 51.5 W mean / 65.1 W max (mclk 2800, sclk 2700 max) | 127.9 W mean / 148.7 W max |

### Roofline interpretation

- This workload is **memory-bandwidth-bound** on the 780M: weight-streamed bf16 GEMMs (DynamicSwap)
  and long-seq attention have effective arithmetic intensity far below the 185 FLOP/byte ridge (toward
  ~2 FLOP/byte when weights stream), so sustained throughput tracks memory BW, not peak FLOPS.
- Measured vs BW ratio: BW RTX/780M = 360/89.6 = **4.02×**; observed step-kernel **5.18×**, sampling
  **3.53×**, wall **3.33×**, GEMM ~**5.6×**, attention **3.9–5.3×**. The gap is BW-predicted plus a
  ~1.3× kernel-maturity/overhead penalty (AOTriton+rocBLAS on gfx1103 vs cuDNN-flash+cuBLAS on GA106;
  copy_ 1.8–2.3 s/step on AMD vs 0.1 s on RTX).
- 780M is already **93–97% utilized, mclk/sclk pinned, 65 W cap, no clock/power headroom**.

### RTX 3060 comparison (clean, same recipe; CUDA 12.8, torch 2.11+cu128)

| | AMD 780M | RTX 3060 clean | ratio |
|---|---:|---:|---:|
| Wall | 99.5 min | 29.8 min | 3.33× |
| Sampling | 5322 s (52.8 s/it mean) | 1508 s (15.1 s/it mean) | 3.53× |
| VAE decode | 627 s | 227 s | 2.76× |
| Step-2 kernel | 104.3 s | 20.1 s | 5.18× |
| Energy (active-mean × wall) | 85.4 Wh | 63.6 Wh | RTX 1.34× better perf/W |

(Second RTX run `longtier-fullprof-rtx3060` 60.2 min was host-RAM-thrash contaminated, not a GPU
regression — same ~20 s kernels, 87% active util, min MemAvailable 0.5 GB.)

### Remaining headroom

- **Small, realistic (≈ ≤10%)**: **TunableOp: ADOPTED, default-on (12-27)** — the confirmed ~10.6%
  per-step is now part of the default stack on ROCm (CSV-gated; re-tune per recipe/shape change).
  **Triton int8 tl.dot (probe-verified, §4.3): 1.29× raw GEMM, 1.17–1.18× on prod FFN shapes** — not yet integrated
  (needs quantized-weight module + per-shape config; bounded few-% step win). VAE decode (10.5% of wall) —
  only if MIOpen cold-find/shape issue is solved (persistent per-shape user-db / pre-tuned find) then
  re-bench tiling. Marginal: raise host transpose cache budget if RAM allows (diminishing; first 8 GB
  gave -2.6%); drop profiler overhead in production runs (measurement). Non-sampling stages are
  ~10.5%+tiny.
- **Not real / ruled out**: whole/block torch.compile, GPU transpose cache, DynamicSwap GPU-copy
  cache, Tensile custom GEMM, QKV fusion, contiguous-beyond-fix, VAE-resident, clock/power,
  ROCm 10.2 (H2D regression), AOTriton tune, bad firmware path. TeaCache/latent-window trade quality.
- **Bottom line**: software tuning captured the big available wins (**2.8×/step, 2.3× end-to-end**).
  The 780M now runs near its bandwidth roof at ~94% util; the remaining 3.3× gap to an RTX 3060 is a
  **silicon/bandwidth limit** (89.6 vs 360 GB/s), not fixable in code. Perf/W is close (RTX ~1.34×
  better) because low APU wattage is offset by proportionally longer runtime.

### Why Apple's unified memory is not our APU's "unified" (2027-01-02, concept note — no local Apple measurements; specs public)

Same *idea* (one physical pool for CPU+GPU), three different execution stories:

| | Apple Silicon | Radeon 780M (this box) | RTX 3060 (discrete) |
|---|---|---|---|
| Physical pool | one LPDDR5X, on-die fabric, **~68–800 GB/s** across lineup (M4 Max 546 > 3060's 360) | one DDR5-5600, **89.6 GB/s shared with CPU** | dedicated GDDR6 **360 GB/s** |
| Caching/translation | GPU shares a **System Level Cache** (tens of MB) + large TLBs over system page tables; reads of "host" memory cache normally | GPU caches GTT-backed "device" allocs; **mapped host pages pay IOMMU/fabric translation per miss** (measured +38 ms/GEMM → zero-copy 1.59× slower, dead end) | device memory only; host maps VRAM via Resizable BAR (reverse direction, PCIe latency) |
| Coherency/API | Metal `storageModeShared` is the **default**: same pointer CPU+GPU, no flush (no `didModifyRange` equivalent needed), zero-copy is the normal path, not an experiment | coherent in principle, but the stack is **discrete-first**: GTT carve-out plays "device VRAM", DynamicSwap plays "PCIe", pageable staging **bounces within the same DRAM** (cap 36.5 GB/s = 41% of peak) | CUDA two-pool model: `cudaMalloc` vs pinned host + `cudaMemcpy`; async overlap hides the bus (849 GB H2D ≈ 3% of link over the run) |
| Capacity | VM-managed (swap/compression), no device aperture | GTT **VA aperture lottery** (23.4 GiB → 56), transient **double residency** during moves | 12 GiB wall → DynamicSwap paging |

Key points:

- **The penalties we measured are software-stack artifacts, not inherent to unified memory.**
  Pageable-path cap, bounce copies, double residency, the VA aperture, and the 1.59× zero-copy
  regression all come from running a *discrete-GPU programming model* (ROCm/CUDA heritage: two pools,
  staging, page migration) on unified hardware. Apple's stack was designed unified-first since M1:
  Metal's default shared mode removes the copy by construction, and the hardware (SLC + coherent
  interconnect + wide bus) makes the zero-copy read fast instead of fabric-latency-bound.
- **Apple does not escape the roofline, it just starts higher**: bandwidth is still shared with the
  CPU cores (contention applies), capacity is still installed RAM (memory pressure/swap under load),
  and Metal still needs hazard/sync tracking. Unified ≠ free bandwidth — it removes the *copy pipeline*
  and the *double residency*, not the contention.
- **Discrete-world approximations of UMA** (Resizable BAR, CUDA/ROCm managed memory) only move the
  same cost: per-access PCIe latency or page-fault migration — the same failure class as our
  mapped-zero-copy result (fine for streaming, bad for per-access random reads like GEMM weights).
- Implication for our comparison table: the 780M↔3060 gap (3.33× wall) is *not* "unified vs discrete"
  as such — it is bandwidth (4.02×) + kernel maturity + the discrete-model-on-unified-hardware copy
  overhead; a true unified design (Apple class) shows the copy overhead term can be ~0.

### Fraction-of-peak bandwidth: derived estimates + queued measurement (2027-01-02)

Derived from existing runs (no DRAM counters yet — see the queued test below):

- **780M copy path**: pageable H2D probe 36.5 GB/s = **41% of 89.6** payload
  (~81% bus-inclusive: a copy reads *and* writes). Production is far worse —
  the per-call pipeline (0.76 ms × 293 linears ≈ 0.22 s raw) stretches to
  1.8–2.3 s/step of `copy_`, so weight streaming delivers ≈5 GB/s during copy
  windows (**~6% of peak**) and ~0.2% step-averaged. DRAM is idle; the
  copy pipeline/CPU serialization is the constraint, not bandwidth.
- **3060**: H2D 849 GB / 1675 s ≈ 0.5 GB/s ≈ **3% of the PCIe link** (async,
  far from saturated); analytic prod-GEMM traffic 230 MB / 12.16 ms ≈
  **18.9 GB/s = 5.2% of 360** — but that GEMM is *compute*-bound (26.7 TFLOPS,
  AI 1416 ≫ ridge 142), so low % is by design, not inefficiency.
- **Roofline cross-check**: bandwidth-bound phases at equal efficiency should
  scale at the BW ratio 4.02×; observed VAE 2.76 / sampling 3.53 / attention
  3.9–5.3 / GEMM 5.6 / wall 3.33 → NVIDIA converts **~1.0–1.4× more of its own
  peak** where bandwidth binds (attention/GEMM >4.02 also carries kernel-maturity).
  Production % of peak is single digits on the APU (pageable path cap 41% →
  latency-bound streaming) vs likely 60–80% of practical peak for the 3060's
  memory-bound kernels (expected, **not yet measured**).

**Queued test (2027-01-02)**: `platform/benchmark/bench_mem_bandwidth.py` +
`logs/perf/bwtest_run_cuda.sh <label>` — DRAM memset/copy/triad sweep
1 MiB–1 GiB (L2→DRAM crossover + derived read/write split), PCIe H2D/D2H
pageable vs pinned vs detected link peak (runner wakes the link first — idle
nvidia-smi reports Gen1), prod-GEMM achieved GB/s + TFLOPS, and best-effort
**ncu `dram__throughput.avg.pct_of_peak_sustained_elapsed`** on the GEMM for
the authoritative hardware-counter fraction. ~1 min GPU, no model load,
GPU-exclusivity pre-flight. Pushed to `origin/gfx1103` for popsycl; run there
with `bash logs/perf/bwtest_run_cuda.sh bwtest1` → `logs/perf/trials/bwtest-bwtest1/`.
Sanity guard: large pinned H2D must land in 55–105% of assumed link peak or
the script warns that gen/width detection is wrong.

## 8. Cross-hardware comparison (2026-12-28): GEMM shapes + full demo

Sources: `test_operators.py` GEMM rows (dummy resident weights, math only);
RTX `logs/perf/rtx3060/test_operators_results_int8int4.csv`, Intel
`logs/perf/intel/test_operators_results_xpu29.csv`, AMD numbers from §4/§7
and `platform/benchmark/probe_lowbit_precision.py` (int8/int4 characterization).

### 8.1 Dense GEMM throughput at the FramePack production shape (17226×3072×3072)

| precision / path | RTX 3060 (12 GB, CUDA) | Radeon 780M (gfx1103, ROCm) | Intel UHD 630 (Gen9, XPU) |
|---|---|---|---|
| fp32 | 9.28 TFLOPS | 0.85 | no row (skipped: pathological, see §8.3) |
| tf32 | 13.31 | — (no TF32 format) | — |
| bf16 | 26.55 | 6.32 | no row (timeout >15 min) |
| fp16 | 26.67 | 6.35 | no row (timeout) |
| int8 `torch._int_mm` | 25.47 | ~3.2 (0.51× bf16) | no row (timeout) |
| int8 tuned (Triton `tl.dot`) | — | **8.06** (1.29× bf16; FFN shapes 1.17–1.18× prod path) | — |
| int8 weight-only (torchao) | 25.94 | silently bf16-backed (~6.0, dead end) | no row (timeout) |
| int4 weight-only (torchao) | 25.87 | silently bf16-backed (dead end); HW int4 = 0.80× int8 MAC rate, bandwidth-regime win only (§4) | no row (timeout) |
| fp8 | (tensor-core capable silicon; not benched here) | **closed — no HW support on RDNA3** | — |

RTX at 4096³ (same run): fp32 7.44, tf32 12.72, bf16 25.80, fp16 25.90,
int8 25.18, int8_wo 22.82, int4_wo 22.81 TFLOPS. Note on method: wo rows
dequantize into a bf16 CUTLASS GEMM on CUDA, so they track bf16
(dequant overlapped at prod M); on gfx1103 torchao int4/int8 silently
fall back to bf16-backed tensors — the real int8 win there is the tuned
Triton kernel (8.06), not torchao.

### 8.2 Intel UHD 630 at 1024³ (the only completed Intel GEMM shape)

| precision / path | ms/iter | effective |
|---|---|---|
| bf16 | 364.1 | 5.9 GFLOPS |
| fp16 | 366.2 | 5.9 GFLOPS |
| int8 (`torch._int_mm`) | 1158.8 | 1.9 GFLOPS |
| int8_wo (torchao) | 354.1 | 6.1 GFLOPS |
| int4_wo (torchao) | 355.4 | 6.0 GFLOPS |
| fp32 | skipped by design (below) | — |

2.147 GFLOP/iter; profiler classification uninformative on XPU (CPU-side
activities only; top kernel `aten::mm` / `torchao::dequantize_affine`).
Quant correctness PASS: int8_wo err 0.0053, int4_wo 0.0688, NF4 manual 0.1161.

### 8.3 Intel shape ceiling (why §8.1 Intel column is empty)

- fp32: skipped (did not finish warmup in >10 min attempts; guard in
  `test_gemm_throughput`).
- bf16 at 2048³ / 4096³ / prod shape: no row in >15–19 min each; py-spy
  native stack = spin in L0 `urQueueFinish` (`sched_yield` loop in
  `libze_intel_gpu`), neo_compiler_cache static. bf16 1024³ works only
  after ~42 s first-kernel JIT.
- Stack that works at 1024³: NEO 24.22.29735 + L0 1.3.29735 (24.39 drops
  Gen9 enumeration) with torch 2.9.1+xpu (2.16+xpu hangs on first matmul).
  Details in `learnings/intel-gpu.md`.

### 8.4 Full-demo end-to-end (5 s, 4×25 steps, int4, seed 31337)

| device | wall (stages) | sampling/step (tqdm avg) | notes |
|---|---|---|---|
| RTX 3060 clean | **29.8 min** (1790.7 s) | 14.4–16.6 s/it | profiled step kernel busy ~19.9–20.3 s (TeaCache skips) |
| RTX 3060 int4 detailed (idle host) | **27.9 min** stages (1675 s) | 343–385 s/section | same tracing as -3; faster than Dec-24 clean (that host was loaded) |
| RTX 3060 int8 detailed (idle host) | 28.8 min stages (1726 s) | 348–419 s/section | **+3.0% vs int4**; packed-int8 GEMM path, +16% mmap/munmap churn (§8.5) |
| RTX 3060 int4packed resident (Triton W4A16) | **27.6 min stages (1654 s)** | 316–410 s/section | **−1.2% vs int4 host-cache**; H2D 849→55 GB, kernel busy +5%, VRAM max 8.91 GB; PSNR 18.79 dB vs int4 (quantizer change) |
| Radeon 780M optimized | 99.6 min (5968 s) | 47.8–58.3 s/it | §6; 3.33× slower than RTX |
| RTX 3060 + detailed tracing (-3) | 66.1 min wall | ~28–40 s/it sections | tracing overhead + loaded host; GPU kernel/step unchanged (~19.9 s) |
| Intel UHD 630 | — | — | no full demo; XPU smoke-test mode only (`learnings/intel-gpu.md`) |

### 8.5 RTX 3060 int4 vs int8 end-to-end (2026-12-31)

Full table + syscall/library-call breakdowns in `learnings/RTX3060.md`
("End-to-end int8 vs int4 detailed runs"). Headline: int8 is **+3.0%
slower** than int4 end-to-end on the 3060 (1726.0 vs 1675.0 s stages;
sampling Σ 1464.5 vs 1415.0 s), despite the microbench tie — its packed
GEMM path (`_weight_int8pack_mm`, mm 8.92 s/434 calls vs int4's
addmm+mm 8.89 s split) adds allocation churn (+16% mmap/munmap,
+3% launches/syncs). Kernel busy/step-2: 20.3 vs 19.9 s. Both runs:
sched_yield ≈73% of filtered syscalls, ioctl ≈59% `/dev/nvidia-uvm`.
