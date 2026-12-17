# Porting Stable Audio 3 to the Command Line

This document details the steps used to port [Stable Audio 3](https://github.com/Stability-AI/stable-audio-3)
(using the public mirrors from [cocktailpeanut/stable-audio-3-small.pinokio](https://github.com/cocktailpeanut/stable-audio-3-small.pinokio))
to a self-contained command-line utility.

## 1. Study upstream

- Read the upstream `README.md` and `pyproject.toml` to understand dependencies
  (`torch==2.7.1`, `torchaudio==2.7.1`, `transformers>=5.8.0`, `huggingface-hub`, `soundfile`,
  `safetensors`, `einops`, `accelerate`, etc.) and the console entry point
  `stable-audio = "stable_audio_3.cli:main"`.
- Read `stable_audio_3/cli.py` to learn the CLI surface (`--model`, `-p/--prompt`,
  `--duration`, `--steps`, `-o/--output`, audio-to-audio, inpainting, LoRA, etc.).
- Read `stable_audio_3/model.py` and `model_configs.py` to understand model loading and
  how model names map to Hugging Face repos.
- Note the Pinokio launcher uses public mirrors (`cocktailpeanut/stable-audio-3-small-music`,
  `...-small-sfx`, `...-medium`) instead of the gated `stabilityai/...` repos, and registers
  them via `ModelConfig` before `StableAudioModel.from_pretrained(...)`.

## 2. Create the package folder

Created `packages/stable-audio-3/` with:
- `stable-audio-3-cli.py` (the CLI entry point)
- `requirements.txt` (upstream dependencies)
- `README.md`
- Vendored copy of the upstream `stable_audio_3/` package (all `.py` modules) so no
  source download is needed at runtime.

## 3. Self-bootstrapping virtual environment

Followed the pattern from `fooocus-cli.py` / `framepack-cli.py`:
- If `torch`/`torchaudio`/`transformers`/`stable_audio_3` cannot be imported, create a
  venv at `~/cli-ai/stable-audio-cli` (overridable via `STABLE_AUDIO_VENV`).
- Use `--system-site-packages` so a pre-installed torch is reused when available.
- If torch is already importable, filter `torch`/`torchaudio` lines out of
  `requirements.txt` before installing the rest.
- Re-exec the script with the venv interpreter.

## 4. Resolve upstream source

Instead of cloning at runtime (slow/unreliable), vendor the entire `stable_audio_3`
package into the script directory and put `SCRIPT_DIR` on `sys.path`.

## 5. Hugging Face cache

Set `HF_HOME` and `HUGGINGFACE_HUB_CACHE` to `~/cli-ai/hf_downloads` so models are
stored in the shared location used by the other CLI ports.

## 6. Register public mirrors

Before importing the CLI, mutate `stable_audio_3.model_configs` to point `small-music`,
`small-sfx`, and `medium` at the `cocktailpeanut/...` mirrors:

```python
config = ModelConfig("cocktailpeanut/stable-audio-3-small-music", "model_config.json", "model.safetensors")
model_configs.models["small-music"] = config
model_configs.all_models["small-music"] = config
model_module.all_models = model_configs.all_models
```

## 7. Delegate to upstream CLI

After setup, `import stable_audio_3.cli` and call its `main()`, which parses `sys.argv`
and runs generation.

## 8. Default output format

Changed the default output from `output.wav` to `output.mp3`. Since `torchaudio.save`
requires `torchcodec` in this environment, `_save_output` was rewritten to:
- save a temporary WAV via `soundfile`, then convert to MP3 with `ffmpeg` when the
  target extension is `.mp3`;
- otherwise write directly with `soundfile`.

## 9. Convenience aliases

Created `packages/stable-audio/` and `packages/stable-audio-3-small/` with thin wrapper
scripts that `exec` the canonical `packages/stable-audio-3/stable-audio-3-cli.py`, so the
port is reachable under several likely directory names.

## 10. Documentation

Added/updated `README.md` files in each package noting the link to the original project,
that this is a CLI port, and that the original license is retained. Created this
`learnings/stableaudio.md`.
## 11. First run attempt on gfx1103 (2026-12-15)

- Installed torchaudio from the ROCm 7.2 wheel index into the
  shared venv (`pip install --no-deps torchaudio --index-url
  https://download.pytorch.org/whl/rocm7.2`); `stable_audio_3`
  and its CLI then import cleanly (flash_attn absent -> SDPA
  fallback, as expected on ROCm).
- Ran: `stable-audio-3-cli.py -p "lo-fi hip hop beat, 90 BPM"
  --model small-music --duration 5` with
  `STABLE_AUDIO_CLI_SKIP_VENV=1` on the gfx1103 venv.
- Result: rc=1. Model download/loading proceeded to conditioner
  creation, then failed:
  `ImportError: cannot import name 'T5GemmaEncoderModel' from
  'transformers'` - the shared venv pins transformers 4.46.2
  (FramePack), upstream needs >=4.57.
- Next step: run via the CLI's own bootstrap venv
  (`~/cli-ai/stable-audio-cli`, without SKIP_VENV) instead of
  upgrading the shared FramePack venv's transformers.

## 12. Podman runs on gfx1103 (2026-12-15, late) - CPU success, then GPU success

Container: ./cli-ai-podman.sh (rocm/dev-ubuntu-24.04:7.2,
GPU passthrough, repo at /work). Built gfx1103 torch venv
used via the /work mount (/work/build-gfx1103/torch-venv)
with an in-container symlink /home/emchan/cli-ai -> /work
so editable paths resolve without flipping venv files.
Runner record: logs/crashdumps/stable_podman.sh.

Run 1 (CPU, rc=0): pip --target /work/stable-audio-deps
"transformers>=4.57" accelerate soundfile einops... -
resolved transformers 5.27.1 BUT pip also installed stock
torch 2.15.0+cu132 into the target (accelerate dep),
shadowing the built torch via PYTHONPATH. Generation
therefore ran on CPU (torch.cuda unavailable for cu wheel
in ROCm container): 8/8 steps, saved valid wav
(5.00s, 44.1kHz stereo pcm_s16le, 862K). Proves the full
pipeline + T5Gemma conditioner in podman; NOT a GPU run.
Lesson: pip --target installs deps unconditionally - a
torch dep in the target silently shadows the built torch.

Run 2 (GPU, rc=0): fresh target /work/stable-audio-depsgpu
with --no-deps pins: transformers==4.57.3,
huggingface-hub==0.36.0, tokenizers==0.22.1,
accelerate>=1.13, soundfile, einops, einops-exts
(iterated through: hub ResolvedRevision, httpx2 in latest
hub, tokenizers <=0.23.0 bound). Probe: built torch
2.14.1a0 from /work/build-gfx1103/src/pytorch, cuda True
(780M), transformers 4.57.3, T5Gemma OK, cli OK.
Generation with --device cuda:0: rc=0, 8/8 steps
(2.53s first step incl warmup, then ~3 it/s), SDPA
experimental-on-AMD warnings from the built torch,
saved valid wav (5.00s/44.1kHz/stereo, md5 differs from
CPU run as expected), GPU resets unchanged (5->5).
Artifacts: artifacts/stable-audio-3-podman-cpu.wav and
artifacts/stable-audio-3-podman-gpu.wav.

Verdict: Stable Audio 3 small-music E2E works in podman
on CPU and on the gfx1103 GPU (built stack, SDPA fallback,
exp=0 default so no AOTriton flash path - the SDPA
experimental warning confirms MEM_EFFICIENCY disabled).
Host-venv transformers pin remains the blocker for direct
host runs; podman + isolated pinned deps is the working
route. Longer durations / other models not yet trialed.
