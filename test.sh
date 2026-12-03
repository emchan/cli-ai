#!/usr/bin/env bash
set -euo pipefail

# Run both CLIs end-to-end with dummy random tensors (no model downloads).
python packages/fooocus/fooocus-cli.py "test image" --test --output test.png
python packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4
