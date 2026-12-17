#!/usr/bin/env bash
# Stable Audio 3 in podman on gfx1103 (2026-12-15, recorded after
# successful CPU + GPU runs - see learnings/stableaudio.md s12).
#
# Working GPU configuration:
#  - container via cli-ai-podman.sh (rocm/dev-ubuntu-24.04:7.2,
#    GPU passthrough, repo mounted at /work)
#  - built gfx1103 torch venv at /work/build-gfx1103/torch-venv,
#    in-container symlink /home/emchan/cli-ai -> /work so the
#    venv's editable paths resolve (no file flipping)
#  - isolated deps at /work/stable-audio-depsgpu installed with
#    --no-deps PINS (transformers==4.57.3, huggingface-hub==0.36.0,
#    tokenizers==0.22.1, accelerate>=1.13, soundfile, einops,
#    einops-exts). Plain --target installs pull a stock torch
#    wheel (via accelerate) that shadows the built torch via
#    PYTHONPATH and silently falls back to CPU - verified.
#  - HF_HOME=/work/hf_downloads reuses the cached small-music model
set -u
cd /home/emchan/cli-ai

OPENCODE_INSTALL=0 ./cli-ai-podman.sh bash -lc '
mkdir -p /home/emchan && ln -sfn /work /home/emchan/cli-ai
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
