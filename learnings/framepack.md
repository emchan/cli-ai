# Porting FramePack to the Command Line

This document details the steps used to port [FramePack](https://github.com/lllyasviel/FramePack)
to a self-contained command-line utility.

## 1. Study upstream

- Read the upstream `README.md` and `requirements.txt` to understand dependencies
  (`torch`, `torchvision`, `torchaudio` with CUDA 12.6, `diffusers==0.33.1`,
  `transformers==4.46.2`, `accelerate`, `gradio`, `safetensors`, `einops`, `av`, etc.)
  and the GUI entry point `python demo_gradio.py`.
- Read `demo_gradio.py` to learn the generation pipeline: model loading (HunyuanVideo
  text encoders/VAE, Siglip image encoder, `HunyuanVideoTransformer3DModelPacked`),
  text/image encoding, latent section sampling loop, VAE decode, and MP4 saving via
  `save_bcthw_as_mp4`.
- Note the GUI uses an `AsyncStream` and Gradio progress updates; these need to be
  replaced for a non-interactive CLI.

## 2. Create the package folder

Created `packages/framepack/` with:
- `framepack-cli.py` (the CLI entry point)
- `requirements.txt` (upstream dependencies)
- `README.md`
- On-demand source download instead of vendoring `diffusers_helper` (kept lightweight).

## 3. Self-bootstrapping virtual environment

Followed the pattern from `fooocus-cli.py`:
- If `torch`/`diffusers`/`transformers` cannot be imported, create a venv at
  `~/cli-ai/framepack-cli` (overridable via `FRAMEPACK_VENV`).
- Reuse a pre-installed `fp311` environment by dropping a `.pth` file into the venv
  site-packages when available.
- Install `requirements.txt` with `--extra-index-url https://download.pytorch.org/whl/cu126`.
- Re-exec the script with the venv interpreter.

## 4. Resolve upstream source

Instead of vendoring `diffusers_helper`, locate it in `/tmp/FramePack` or
`~/.cache/framepack-src/FramePack`, cloning from GitHub on demand.

## 5. Hugging Face cache

Set `HF_HOME` and `HUGGINGFACE_HUB_CACHE` to `~/cli-ai/hf_downloads` so models are
stored in the shared location used by the other CLI ports.

## 6. Convert the Gradio worker to a CLI

- Reused `demo_gradio.py`'s `worker()` pipeline, removing Gradio/`AsyncStream` and
  progress-bar HTML.
- Replaced progress updates with simple console prints (`Text encoding ...`,
  `Sampling x/y`).
- Kept model loading, memory management, TeaCache, and section sampling unchanged.

## 7. Default output format

Output filename uses a sanitized prompt plus the seed:

```
outputs/<prompt>-<seed>.mp4
```

MP4 is written with `save_bcthw_as_mp4` at 30 fps using the configured CRF.

## 8. Documentation

Updated `README.md` with CLI usage, options, and the prompts used to steer this port.
Created this `learnings/framepack.md`.
## 9. Chunked attention (opt-in)

On GPUs without flash/xformers/sage kernels (e.g. Pascal), `attn_varlen_func`
falls back to PyTorch SDPA. For long sequences the non-fused backends are slow,
and the math backend materializes the full `Lq x Lkv` score matrix.

The opt-in patch (`framepack_chunked_attn_patch.diff`, applied idempotently from
`framepack-cli.py` when `FRAMEPACK_ATTENTION_CHUNKED` is set) adds a tiled
attention path in `diffusers_helper/models/hunyuan_video_packed.py`:

- online softmax over `[tile, tile]` Q/K/V tiles computed on the GPU;
- the running max, sum-exp and weighted output accumulate on a configurable
  device (CPU or GPU), so GPU memory is bounded by the tile rather than `Lq x Lkv`;
- `FRAMEPACK_ATTENTION_CHUNKED` values: unset/`0` off, `cpu`/`gpu` always with
  that accumulator device, `1`/`auto` chunk only when the estimated full
  attention (`2*B*H*Lq*Lkv*elem` + 512 MiB margin) exceeds free VRAM, `force`
  always with an automatic accumulator-device choice.

Benchmarks on the GTX 1080 (fp16, NHD, tile=1024, max error vs SDPA ~3e-4):

| H, C, N | sdpa | chunked-cpu | chunked-gpu |
|---|---|---|---|
| 8, 64, 8192 | 0.84 s / 40 MiB | 0.47 s / 113 MiB | 0.24 s / 115 MiB |
| 8, 64, 16384 | 3.29 s / 72 MiB | 1.89 s / 153 MiB | 1.01 s / 155 MiB |
| 24, 128, 4096 | 1.22 s / 104 MiB | 0.48 s / 326 MiB | 0.20 s / 338 MiB |
| 24, 128, 8192 | 4.84 s / 200 MiB | 1.75 s / 446 MiB | 0.87 s / 458 MiB |

Tile sweep (H=24, C=128, N=8192, chunked-gpu): 512 -> 0.98 s/306 MiB,
1024 -> 0.88 s/458 MiB, 2048 -> 0.88 s/1053 MiB, 4096 -> 0.91 s/3394 MiB.

Findings:
- GPU accumulation wins everywhere; CPU accumulation is 2-4x slower and only
  useful when the accumulator itself would not fit in VRAM.
- Chunked attention is faster than SDPA's mem-efficient kernel on Pascal at all
  tested sizes, and its memory is flat in N; SDPA still has lower peak memory.
- Small N favors SDPA (chunking overhead dominates) - `auto` mode avoids it.
- Tile 1024 is the sweet spot; larger tiles cost memory with no speedup.

Real-model check (`demo.sh`, 4 sections x 25 steps): with
`FRAMEPACK_ATTENTION_CHUNKED=gpu` sections 3 and 4 took 1 h 29 min each
(~213 s/it) versus 5 h 52-53 min each (~1105 s/it) with SDPA for sections
1-2 - a ~5x speedup on the GTX 1080 (weight paging through the 8 GB card
remains the dominant cost).
