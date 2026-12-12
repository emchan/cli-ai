#!/usr/bin/env bash
set -euo pipefail

# Run inside the Podman container by default (opt out with CLI_AI_NO_CONTAINER=1).
if [[ "${CLI_AI_NO_CONTAINER:-}" != "1" && "${CLI_AI_IN_CONTAINER:-}" != "1" && ! -f /.dockerenv && ! -f /run/.containerenv ]]; then
  container_env=(env CLI_AI_IN_CONTAINER=1)
  [[ -n "${CLI_AI_BACKEND:-}" ]] && container_env+=("CLI_AI_BACKEND=$CLI_AI_BACKEND")
  exec ./cli-ai-podman.sh "${container_env[@]}" bash ./demo.sh "$@"
fi

# Default: GPU. CPU is only when explicitly requested (CLI_AI_BACKEND=cpu ./demo.sh).
[ -f beach.png ] || python packages/fooocus/fooocus-cli.py "idyllic beach scape with roaring waves and a lighthouse" --output beach.png
python packages/framepack/framepack-cli.py beach.png "big waves crashing before a storm"
