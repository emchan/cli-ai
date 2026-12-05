#!/usr/bin/env bash
set -euo pipefail

# Run both CLIs end-to-end with dummy random tensors (no model downloads).
# Force CPU backend for deterministic, hardware-independent test runs.
export CLI_AI_BACKEND=cpu

python packages/fooocus/fooocus-cli.py "test image" --test --output test.png
python packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4
