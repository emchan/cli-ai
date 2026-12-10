#!/usr/bin/env bash
# cli-ai-podman.sh - run the cli-ai tooling inside a Podman container.
#
# What it sets up:
#   - the current folder bind-mounted at /workspace (working directory)
#   - apt and pip download caches in named Podman volumes (survive rebuilds)
#   - OpenCode V2 installed inside the container
#   - the host OpenCode config (~/.config/opencode) linked in at
#     /root/.config/opencode, so edits on either side are shared
#
# Usage:
#   ./cli-ai-podman.sh                 # interactive shell
#   ./cli-ai-podman.sh opencode        # run a command inside the container
#   CLI_AI_RECREATE=1 ./cli-ai-podman.sh   # recreate the container
#
# Env overrides: CLI_AI_CONTAINER, CLI_AI_IMAGE, CLI_AI_WORKDIR.
set -euo pipefail

CONTAINER="${CLI_AI_CONTAINER:-cli-ai}"
IMAGE="${CLI_AI_IMAGE:-docker.io/library/ubuntu:24.04}"
WORKDIR="${CLI_AI_WORKDIR:-/workspace}"
HOST_DIR="$PWD"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"

mkdir -p "$CONFIG_DIR"

# Persistent caches so apt/pip downloads are reused across containers.
for vol in cli-ai-apt-cache cli-ai-apt-lists cli-ai-pip-cache; do
    podman volume inspect "$vol" >/dev/null 2>&1 || podman volume create "$vol" >/dev/null
done

# Pass the NVIDIA GPU through when the driver and a CDI spec are available.
gpu_args=()
if command -v nvidia-smi >/dev/null 2>&1 && \
   { [[ -e /etc/cdi/nvidia.yaml ]] || [[ -e /var/run/cdi/nvidia.yaml ]]; }; then
    gpu_args+=(--device nvidia.com/gpu=all)
fi

if podman container exists "$CONTAINER" && [[ "${CLI_AI_RECREATE:-0}" != "1" ]]; then
    podman start "$CONTAINER" >/dev/null
else
    podman rm -f "$CONTAINER" >/dev/null 2>&1 || true
    podman run -d --name "$CONTAINER" \
        --security-opt label=disable \
        --hostname cli-ai \
        -v "$HOST_DIR:$WORKDIR" \
        -v cli-ai-apt-cache:/var/cache/apt \
        -v cli-ai-apt-lists:/var/lib/apt/lists \
        -v cli-ai-pip-cache:/root/.cache/pip \
        -v "$CONFIG_DIR:/root/.config/opencode" \
        -w "$WORKDIR" \
        "${gpu_args[@]}" \
        "$IMAGE" sleep infinity

    podman exec "$CONTAINER" bash -c '
        set -euo pipefail
        export DEBIAN_FRONTEND=noninteractive
        apt-get update
        apt-get install -y --no-install-recommends \
            ca-certificates curl git jq less nano ripgrep \
            python3 python3-pip python3-venv
        if ! command -v opencode >/dev/null 2>&1; then
            curl -fsSL https://opencode.ai/v2/install | bash
            ln -sf /root/.opencode/bin/opencode /usr/local/bin/opencode
        fi
    '
fi

echo "[cli-ai-podman] container=$CONTAINER image=$IMAGE workdir=$WORKDIR config=$CONFIG_DIR"

exec_flags=(-i)
if [[ -t 0 ]] && [[ -t 1 ]]; then
    exec_flags+=(-t)
fi

if [[ $# -gt 0 ]]; then
    exec podman exec "${exec_flags[@]}" "$CONTAINER" "$@"
fi
exec podman exec "${exec_flags[@]}" "$CONTAINER" bash
