#!/usr/bin/env bash
# cli-ai-podman.sh - run the cli-ai tooling inside a Podman container.
#
# What it sets up:
#   - the current folder bind-mounted at the workdir (default /work)
#   - apt and pip download caches in named Podman volumes (survive rebuilds)
#   - OpenCode V2 installed inside the container
#   - Miniforge (conda/mamba) at /opt/miniforge3 on a persistent volume, on PATH
#   - the host OpenCode config (~/.config/opencode) linked in at
#     /root/.config/opencode, so edits on either side are shared
#   - AMD GPU passthrough (/dev/kfd + /dev/dri, video/render/nogroup groups)
#     for ROCm work, plus NVIDIA CDI passthrough when available
#   - a persistent named container that is started once and reused via exec
#
# Usage:
#   ./cli-ai-podman.sh                 # interactive shell
#   ./cli-ai-podman.sh opencode        # run a command inside the container
#   ./cli-ai-podman.sh --build-stack rocblas miopen aotriton pytorch
#                                      # build the gfx1103 ROCm stack
#   ./cli-ai-podman.sh --directive "task text..."
#                                      # give a directive to the container's OpenCode (non-interactive)
#   ./cli-ai-podman.sh --directive-file DIRECTIVE.md
#                                      # same, directive read from a file
#   CLI_AI_RECREATE=1 ./cli-ai-podman.sh   # recreate the container
#
# Env overrides: CLI_AI_CONTAINER, CLI_AI_IMAGE, CLI_AI_WORKDIR,
#   PODMAN_CGROUP_MANAGER, OPENCODE_INSTALL (default 1; 0 to skip),
#   OPENCODE_VERSION (pin OpenCode v2 version), AMDGPU_TARGETS, JOBS.
set -euo pipefail

CONTAINER="${CLI_AI_CONTAINER:-cli-ai}"
IMAGE="${CLI_AI_IMAGE:-docker.io/rocm/dev-ubuntu-24.04:7.2}"
WORKDIR="${CLI_AI_WORKDIR:-/work}"
HOST_DIR="$PWD"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
OPENCODE_INSTALL="${OPENCODE_INSTALL:-1}"

mkdir -p "$CONFIG_DIR"

PODMAN=(podman)
if [[ -n "${PODMAN_CGROUP_MANAGER:-}" ]]; then
    PODMAN+=(--cgroup-manager="$PODMAN_CGROUP_MANAGER")
elif ! systemctl --user show-environment >/dev/null 2>&1; then
    echo "[cli-ai-podman] user systemd bus unavailable; using --cgroup-manager=cgroupfs (set PODMAN_CGROUP_MANAGER to override)" >&2
    PODMAN+=(--cgroup-manager=cgroupfs)
fi

# Persistent caches so apt/pip downloads are reused across containers.
# cli-ai-miniforge keeps the Miniforge install (/opt/miniforge3) across recreates.
for vol in cli-ai-apt-cache cli-ai-apt-lists cli-ai-pip-cache cli-ai-miniforge; do
    "${PODMAN[@]}" volume inspect "$vol" >/dev/null 2>&1 || "${PODMAN[@]}" volume create "$vol" >/dev/null
done

# GPU passthrough: AMD (ROCm) devices + groups, and NVIDIA via CDI when present.
gpu_args=()
if [[ -e /dev/kfd ]]; then
    gpu_args+=(--device=/dev/kfd)
fi
if [[ -d /dev/dri ]]; then
    gpu_args+=(--device=/dev/dri)
fi
if [[ -e /dev/kfd || -d /dev/dri ]]; then
    # Rootless podman: numeric --group-add GIDs do NOT map to the same host
    # GIDs inside the user namespace, so /dev/kfd (group nogroup) stays
    # permission-denied. keep-groups maps the host user's groups correctly
    # (verified: rocminfo then sees the GPU).
    gpu_args+=(--group-add keep-groups)
fi
if command -v nvidia-smi >/dev/null 2>&1 && \
   { [[ -e /etc/cdi/nvidia.yaml ]] || [[ -e /var/run/cdi/nvidia.yaml ]]; }; then
    gpu_args+=(--device nvidia.com/gpu=all)
fi

if "${PODMAN[@]}" container exists "$CONTAINER" && [[ "${CLI_AI_RECREATE:-0}" != "1" ]]; then
    "${PODMAN[@]}" start "$CONTAINER" >/dev/null
else
    "${PODMAN[@]}" rm -f "$CONTAINER" >/dev/null 2>&1 || true
    # gfx1103 build defaults (consumed by platform/build_gfx1103_stack.sh).
    build_env=(
        -e "AMDGPU_TARGETS=${AMDGPU_TARGETS:-gfx1103}"
        -e "ROCM_PATH=${ROCM_PATH:-/opt/rocm}"
        -e "WORKDIR=$WORKDIR/build-gfx1103"
        -e "PREFIX=$WORKDIR/build-gfx1103/install"
        -e "JOBS=${JOBS:-8}"
        -e "PATH=/opt/miniforge3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    )
    # Only pass these when set: an EMPTY HSA_OVERRIDE_GFX_VERSION breaks HSA
    # (HSA_STATUS_ERROR_OUT_OF_RESOURCES in rocminfo/torch).
    if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
        build_env+=(-e "HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION")
    fi
    if [[ -n "${OPENCODE_VERSION:-}" ]]; then
        build_env+=(-e "OPENCODE_VERSION=$OPENCODE_VERSION")
    fi
    "${PODMAN[@]}" run -d --name "$CONTAINER" \
        --security-opt label=disable \
        --security-opt seccomp=unconfined \
        --cap-add=SYS_PTRACE \
        --ipc=host \
        --hostname cli-ai \
        -v "$HOST_DIR:$WORKDIR" \
        -v cli-ai-apt-cache:/var/cache/apt \
        -v cli-ai-apt-lists:/var/lib/apt/lists \
        -v cli-ai-pip-cache:/root/.cache/pip \
        -v cli-ai-miniforge:/opt/miniforge3 \
        -v "$CONFIG_DIR:/root/.config/opencode" \
        -w "$WORKDIR" \
        "${build_env[@]}" \
        "${gpu_args[@]}" \
        "$IMAGE" sleep infinity

    # Name the host GPU groups inside the container (image defaults differ,
    # e.g. render is often gid 109 in the image vs 992 on the host), so
    # --group-add GIDs resolve to names and `groups`/`id` stay quiet.
    host_video_gid="$(getent group video 2>/dev/null | cut -d: -f3 || true)"
    host_render_gid="$(getent group render 2>/dev/null | cut -d: -f3 || true)"
    host_nogroup_gid="$(getent group nogroup 2>/dev/null | cut -d: -f3 || true)"
    "${PODMAN[@]}" exec "$CONTAINER" bash -c '
        set -euo pipefail
        for spec in "video '"${host_video_gid}"'" "render '"${host_render_gid}"'" "nogroup '"${host_nogroup_gid}"'"; do
            set -- $spec
            [[ -n "${2:-}" ]] || continue
            if getent group "$1" >/dev/null 2>&1; then
                groupmod -g "$2" "$1" 2>/dev/null || true
            else
                groupadd -g "$2" "$1" 2>/dev/null || true
            fi
        done
        export DEBIAN_FRONTEND=noninteractive
        apt-get update
        apt-get install -y --no-install-recommends \
            ca-certificates curl git jq less nano ripgrep \
            python3 python3-pip python3-venv
        if [[ "'"${OPENCODE_INSTALL}"'" != "0" ]] && ! command -v opencode >/dev/null 2>&1; then
            curl -fsSL https://opencode.ai/v2/install | bash
            ln -sf /root/.opencode/bin/opencode /usr/local/bin/opencode
        fi
        opencode --version || true
        # Miniforge (conda/mamba) for Python envs that need it; the install
        # lives on the cli-ai-miniforge volume so it survives recreates.
        if [[ ! -x /opt/miniforge3/bin/conda ]]; then
            echo "[cli-ai-podman] installing Miniforge to /opt/miniforge3 ..."
            curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
            bash /tmp/miniforge.sh -b -u -p /opt/miniforge3
        fi
        /opt/miniforge3/bin/conda --version || true
        # GPU passthrough sanity check (AMD ROCm devices passed via --device).
        if [[ -e /dev/kfd ]]; then
            if rocminfo >/dev/null 2>&1; then
                echo "[cli-ai-podman] GPU visible (rocminfo OK)"
            else
                echo "[cli-ai-podman] WARNING: rocminfo failed - AMD GPU may not be passed through (check /dev/kfd + video/render/nogroup groups)" >&2
            fi
        fi
    '
fi

echo "[cli-ai-podman] container=$CONTAINER image=$IMAGE workdir=$WORKDIR config=$CONFIG_DIR"

exec_flags=(-i)
if [[ -t 0 ]] && [[ -t 1 ]]; then
    exec_flags+=(-t)
fi

if [[ "${1:-}" == "--build-stack" ]]; then
    shift
    if [[ $# -gt 0 ]]; then
        stack_cmd="$(printf '%q ' ./platform/build_gfx1103_stack.sh "$@")"
    else
        stack_cmd="./platform/build_gfx1103_stack.sh all"
    fi
    exec "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" bash -lc "set -euo pipefail; cd '$WORKDIR'; export DEBIAN_FRONTEND=noninteractive; \
        apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git cmake ninja-build python3 python3-dev python3-venv python3-pip pkg-config build-essential libmsgpack-cxx-dev libmsgpack-dev libnuma-dev libsqlite3-dev libbz2-dev nlohmann-json3-dev libboost-filesystem-dev libboost-system-dev rocrand-dev hiprand-dev hipblas-dev hipblaslt-dev rocfft-dev rocthrust-dev rocprim-dev rccl-dev rocsparse-dev hipsparse-dev rocsolver-dev hipfft-dev hipcub-dev hipsolver-dev half clang-tidy liblzma-dev gfortran libssl-dev libdw-dev; \
        ${stack_cmd}"
fi

if [[ "${1:-}" == "--directive" || "${1:-}" == "--directive-file" ]]; then
    directive=""
    if [[ "$1" == "--directive-file" ]]; then
        [[ -n "${2:-}" && -f "$2" ]] || { echo "error: --directive-file needs a readable file" >&2; exit 1; }
        directive="$(cat "$2")"
    else
        shift
        directive="$*"
    fi
    [[ -n "$directive" ]] || { echo "error: empty directive" >&2; exit 1; }
    echo "[cli-ai-podman] giving directive to container OpenCode (${#directive} chars)" >&2
    exec "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" bash -lc 'cd "$1" && shift && exec opencode run --auto "$@"' _ "$WORKDIR" "$directive"
fi

if [[ $# -gt 0 ]]; then
    exec "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" "$@"
fi
exec "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" bash
