#!/usr/bin/env bash
set -euo pipefail

# Default: GPU. CPU is only when explicitly requested (CLI_AI_BACKEND=cpu ./demo.sh).
[ -f beach.png ] || python packages/fooocus/fooocus-cli.py "idyllic beach scape with roaring waves and a lighthouse" --output beach.png
python packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm"
