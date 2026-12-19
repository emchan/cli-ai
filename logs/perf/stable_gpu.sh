#!/usr/bin/env bash
# Stable Audio 3 GPU run on gfx1103 — adapted 2026-12-18 from
# logs/crashdumps/stable_podman.sh (post-reinstall; repo path + home
# symlink re-derived). Deps: isolated --no-deps pins in
# stable-audio-depsgpu (a plain --target install pulls a stock torch
# wheel that shadows the built torch and silently falls back to CPU).
set -u
cd "$(dirname "$0")/../.."

OPENCODE_INSTALL=0 ./cli-ai-podman.sh bash -lc '
set -e
mkdir -p "$HOME" && ln -sfn /work "$HOME/cli-ai" 2>/dev/null || true
if [ ! -d /work/stable-audio-depsgpu/transformers ]; then
  /work/build-gfx1103/torch-venv/bin/python -m pip install -q \
    --no-deps --target /work/stable-audio-depsgpu \
    "transformers==4.57.3" "huggingface-hub==0.36.0" \
    "tokenizers==0.22.1" "accelerate>=1.13" \
    soundfile einops einops-exts
fi
env STABLE_AUDIO_CLI_SKIP_VENV=1 \
  PYTHONPATH=/work/stable-audio-depsgpu:/work/packages/stable-audio-3 \
  HF_HOME=/work/hf_downloads HSA_OVERRIDE_GFX_VERSION=11.0.3 \
  ROCM_PATH=/opt/rocm \
  LD_LIBRARY_PATH=/work/build-gfx1103/install/lib:/work/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib \
  /work/build-gfx1103/torch-venv/bin/python -u \
  /work/packages/stable-audio-3/stable-audio-3-cli.py \
  -p "lo-fi hip hop beat, 90 BPM" --model small-music \
  --duration 5 --device cuda:0 -o /work/stable-podman-gpu.wav
'
