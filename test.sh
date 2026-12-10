#!/usr/bin/env bash
set -euo pipefail

# Default: run tests on GPU.
# CPU is only used when explicitly requested by the user via CLI_AI_BACKEND=cpu.

python packages/fooocus/fooocus-cli.py "test image" --test --output test.png
python packages/framepack/framepack-cli.py test.png "test video" --test --output test.mp4
