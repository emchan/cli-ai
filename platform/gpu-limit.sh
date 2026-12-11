#!/usr/bin/env bash
# gpu-limit.sh - cap the NVIDIA GPU power limit at a percentage of its default.
#
# Usage:
#   ./gpu-limit.sh          # 80% of the default power limit
#   ./gpu-limit.sh 70       # 70%
#
# Env:
#   GPU_INDEX=0             # which GPU to limit
#
# Setting a power limit requires root; the script uses sudo when not run as root.
set -euo pipefail

PCT="${1:-80}"
GPU="${GPU_INDEX:-0}"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "gpu-limit: nvidia-smi not found" >&2
    exit 1
fi

read -r default_w min_w max_w < <(
    nvidia-smi -i "$GPU" \
        --query-gpu=power.default_limit,power.min_limit,power.max_limit \
        --format=csv,noheader,nounits
)
default_w="${default_w%.*}"
min_w="${min_w%.*}"
max_w="${max_w%.*}"

target=$(awk -v d="$default_w" -v p="$PCT" 'BEGIN { printf "%d", d * p / 100 }')
(( target < min_w )) && target="$min_w"
(( target > max_w )) && target="$max_w"

echo "gpu-limit: GPU $GPU limits min=${min_w}W default=${default_w}W max=${max_w}W"
echo "gpu-limit: ${PCT}% of default -> ${target}W"

run=()
if (( EUID != 0 )); then
    run=(sudo)
fi

"${run[@]}" nvidia-smi -i "$GPU" -pl "$target"
nvidia-smi -i "$GPU" --query-gpu=power.limit,power.draw --format=csv
