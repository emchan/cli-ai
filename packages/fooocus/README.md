# fooocus-cli

Command-line interface for [Fooocus](https://github.com/lllyasviel/Fooocus).

## What is Fooocus?

Fooocus is an offline, open-source image generation tool built on Stable Diffusion XL. It is designed to be simple and user-friendly: users focus on prompts and images rather than manual parameter tuning, similar to online generators like Midjourney. It runs locally, requires a 4GB+ NVIDIA GPU, and downloads its models automatically.

## License

This is a command-line wrapper around the Fooocus core. Fooocus retains its original license: **GNU General Public License v3.0 (GPL-3.0)**. See the upstream project for full license terms.

## Usage

```bash
/tmp/fooocus-cli/bin/python fooocus-cli.py "a cute cat" [--negative "..."] [--seed N] [--output path]
```

Output images are written to `outputs/<prompt>-<seed>.png`. Paths given with
`--output` are resolved relative to the folder you run the command from, so
`--output beach.png` writes `beach.png` into your current folder.

## Environment

- Venv: `/tmp/fooocus-cli`
- Fooocus source is downloaded on demand into `~/.cache/fooocus-src/Fooocus` if not already present (or `/tmp/fooocus-src`).
- Models (including JuggernautXL) are downloaded by Fooocus on first run.

## Optional CUDA attention backends

On CUDA, Fooocus still uses its native xFormers/SDPA selection. The CLI adds
optional FlashAttention and SageAttention adapters for UNet/CLIP attention.
FlashAttention handles both self- and cross-attention; SageAttention is limited
to self-attention (equal query/key lengths) for accuracy, while cross-attention
falls back to SDPA. VAE attention and unsupported shapes also continue to use
PyTorch SDPA. The packages are never installed automatically; install matching
builds in the Fooocus environment when you want them:

```bash
python -m pip install -r requirements_cuda_attention.txt
```

Select a backend explicitly with:

```bash
python fooocus-cli.py "a cute cat" --attention-backend auto
python fooocus-cli.py "a cute cat" --attention-backend xformers
python fooocus-cli.py "a cute cat" --attention-backend flash
python fooocus-cli.py "a cute cat" --attention-backend sage
python fooocus-cli.py "a cute cat" --attention-backend sdpa
```

`auto` is the default and prefers xFormers when available, otherwise SDPA. If a
requested package is missing, or a tensor/shape/mask is unsupported, the CLI
falls back to SDPA. These options are CUDA-only; ROCm/TPU/CPU keep their
existing behavior.

## Steering prompts used for this port

The port was guided by these user requests:

1. "adapt https://github.com/lllyasviel/Fooocus to a cli interface accepting a prompt and producing an output image in outputs/<prompt>-<datestampe>.png, save the script as fooocus-cli.py in @packages/fooocus/. make a new venv in /tmp/fooocus-cli."
2. "is the full model used?" → switched from a converted SDXL-base checkpoint to Fooocus's default JuggernautXL model.
3. "remove the full source from @packages/fooocus/ and download the source on the fly upon first run while setting up the environment, also use the full juggernaut model"
4. "add the seed to the output file name"
5. "remove timestamp from the output file name"
6. "remove the source dependencies in @packages/fooocus/ and download the dependencies on demand"
7. "add a README.md to @packages/fooocus/ and explain the prompts used to steer this port"

## Notes

- Fooocus's Gradio UI is not started; `gr.Blocks.launch` is patched to a no-op.
- Generation reuses Fooocus's `AsyncTask` + worker thread, driven to completion by iterating `generate_clicked()`.
- The process exits with `os._exit(0)` after writing the output to avoid interpreter shutdown crashes from Fooocus's worker threads.

## License
This is a command-line port of [Fooocus](https://github.com/lllyasviel/Fooocus). Fooocus retains its original license: **GNU General Public License v3.0 (GPL-3.0)**. See the upstream project for full license terms.
PY
echo done