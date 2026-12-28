#!/usr/bin/env bash
# cli-ai-podman.sh - run the cli-ai tooling inside a Podman container.
#
# What it sets up:
#   - the current folder bind-mounted at the workdir (default /work)
#   - apt and pip download caches in named Podman volumes (survive rebuilds)
#   - fresh Fooocus/FramePack Python environments per container; hf_downloads
#     stays in the current folder so model weights are never re-downloaded
#   - OpenCode V2 installed inside the container
#   - Miniforge (conda/mamba) at /opt/miniforge3 on a persistent volume, on PATH
#   - the host OpenCode config (~/.config/opencode) linked in at
#     /root/.config/opencode, so edits on either side are shared
#   - a CUDA, ROCm or CPU base image selected from the host's GPU:
#       NVIDIA  -> nvidia/cuda devel image + NVIDIA CDI passthrough (when
#                  nvidia-container-toolkit has generated a CDI spec)
#       AMD     -> rocm/dev image + /dev/kfd, /dev/dri and host groups
#       neither -> plain ubuntu image
#   - a persistent named container that is started once and reused via exec
#
# Usage:
#   ./cli-ai-podman.sh                 # interactive shell
#   ./cli-ai-podman.sh opencode        # run a command inside the container
#   ./cli-ai-podman.sh --build-stack rocblas miopen aotriton pytorch
#                                      # build the gfx1103 ROCm stack (ROCm only)
#   ./cli-ai-podman.sh --directive "task text..."
#                                      # give a directive to the container's OpenCode (non-interactive)
#   ./cli-ai-podman.sh --directive-file DIRECTIVE.md
#                                      # same, directive read from a file
#   CLI_AI_RECREATE=1 ./cli-ai-podman.sh   # recreate the container
#
# Env overrides: CLI_AI_CONTAINER, CLI_AI_IMAGE, CLI_AI_WORKDIR, CLI_AI_ACCEL
#   (cuda/rocm/cpu), PODMAN_CGROUP_MANAGER, OPENCODE_INSTALL (default 1; 0 to
#   skip), OPENCODE_VERSION (pin OpenCode v2 version), AMDGPU_TARGETS, JOBS.
set -euo pipefail

CONTAINER="${CLI_AI_CONTAINER:-cli-ai}"
WORKDIR="${CLI_AI_WORKDIR:-/work}"
HOST_DIR="$PWD"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
OPENCODE_INSTALL="${OPENCODE_INSTALL:-1}"
OPENCODE_VERSION="${OPENCODE_VERSION:-}"

# Progress is appended to PROGRESS.md in the mapped folder so it is visible
# from the host while long container setup / commands run.
PROGRESS_FILE="${CLI_AI_PROGRESS_FILE:-$HOST_DIR/PROGRESS.md}"

progress() {
    local line
    line="$(date '+%Y-%m-%dT%H:%M:%S') $*"
    printf '%s\n' "$line" >> "$PROGRESS_FILE" 2>/dev/null || true
}

mkdir -p "$CONFIG_DIR"

# Shared Fooocus checkpoint cache: mounted at /opt/fooocus-checkpoints and
# symlinked into the Fooocus source during provisioning (a direct mount over
# models/checkpoints would break the CLI's clone-into-cache logic).
FOOOCUS_CKPT_HOST="${HOME}/.cache/fooocus-src/Fooocus/models/checkpoints"
mkdir -p "$FOOOCUS_CKPT_HOST"

# Pick the accelerator (and therefore the base image) from the host GPU.
detect_accel() {
    if [[ -n "${CLI_AI_ACCEL:-}" ]]; then
        printf '%s' "${CLI_AI_ACCEL,,}"
        return
    fi
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        printf 'cuda'
    elif [[ -e /dev/kfd ]] || command -v rocm-smi >/dev/null 2>&1 || command -v rocminfo >/dev/null 2>&1; then
        printf 'rocm'
    else
        printf 'cpu'
    fi
}
ACCEL="$(detect_accel)"

if [[ ! -f "$PROGRESS_FILE" || "${CLI_AI_PROGRESS_RESET:-0}" == "1" ]]; then
    {
        printf '# cli-ai progress\n\n'
        printf -- '- host: %s\n' "$(uname -n)"
        printf -- '- started: %s\n' "$(date '+%Y-%m-%dT%H:%M:%S')"
        printf -- '- accelerator: %s\n' "$ACCEL"
        printf -- '- container: %s\n\n' "$CONTAINER"
    } > "$PROGRESS_FILE"
fi
progress "accelerator=$ACCEL"

case "$ACCEL" in
    cuda)
        DEFAULT_IMAGE="docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04"
        ;;
    rocm)
        DEFAULT_IMAGE="docker.io/rocm/dev-ubuntu-24.04:7.2"
        ;;
    cpu)
        DEFAULT_IMAGE="docker.io/library/ubuntu:24.04"
        ;;
    *)
        echo "[cli-ai-podman] unknown CLI_AI_ACCEL='$ACCEL' (use cuda, rocm or cpu)" >&2
        exit 1
        ;;
esac
IMAGE="${CLI_AI_IMAGE:-$DEFAULT_IMAGE}"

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

# GPU passthrough: NVIDIA via CDI, AMD via device nodes + host groups.
gpu_args=()
case "$ACCEL" in
    cuda)
        if [[ -e /dev/dxg ]]; then
            # WSL2: the GPU is exposed as /dev/dxg and the driver libraries
            # live in /usr/lib/wsl/lib (no /dev/nvidia* nodes, no CDI spec).
            gpu_args+=(--device=/dev/dxg)
            if [[ -d /usr/lib/wsl/lib ]]; then
                gpu_args+=(-v /usr/lib/wsl:/usr/lib/wsl:ro)
                [[ -x /usr/lib/wsl/lib/nvidia-smi ]] && \
                    gpu_args+=(-v /usr/lib/wsl/lib/nvidia-smi:/usr/local/bin/nvidia-smi:ro)
                WSL_GPU=1
            fi
            progress "gpu: NVIDIA via WSL (/dev/dxg)"
        elif [[ -e /etc/cdi/nvidia.yaml || -e /var/run/cdi/nvidia.yaml ]]; then
            gpu_args+=(--device nvidia.com/gpu=all)
            progress "gpu: NVIDIA via CDI"
        else
            # No nvidia-container-toolkit CDI spec: pass the device nodes and
            # driver libraries directly (what the toolkit would do for us).
            echo "[cli-ai-podman] no NVIDIA CDI spec; passing device nodes and driver libraries directly" >&2
            for dev in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools /dev/nvidia-modeset; do
                [[ -e "$dev" ]] && gpu_args+=(--device "$dev")
            done
            [[ -x /usr/bin/nvidia-smi ]] && gpu_args+=(-v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro)
            for lib in /usr/lib/x86_64-linux-gnu/libcuda.so* \
                       /usr/lib/x86_64-linux-gnu/libnvidia-*.so* \
                       /usr/lib/x86_64-linux-gnu/libGLX_nvidia.so* \
                       /usr/lib/x86_64-linux-gnu/libEGL_nvidia.so* \
                       /usr/lib/x86_64-linux-gnu/libGLESv*_nvidia.so* \
                       /usr/lib/x86_64-linux-gnu/libcudadebugger.so*; do
                [[ -e "$lib" ]] && gpu_args+=(-v "$lib:$lib:ro")
            done
            # Vulkan ICD for NVIDIA (needed by vattention-vulkan backend)
            for icd in /usr/share/vulkan/icd.d/nvidia_icd*.json /usr/share/glvnd/egl_vendor.d/10_nvidia*.json; do
                [[ -e "$icd" ]] && gpu_args+=(-v "$icd:$icd:ro")
            done
            progress "gpu: NVIDIA device nodes + driver libraries (no CDI)"
        fi
        ;;
    rocm)
        if [[ -e /dev/dxg ]]; then
            # WSL2: the AMD GPU is exposed as /dev/dxg (paravirtualized); there
            # is no /dev/kfd and the /dev/dri nodes are permission-blocked
            # stubs. The ROCm HSA runtime reaches the GPU through /dev/dxg +
            # the WSL driver libraries in /usr/lib/wsl/lib (libdxcore.so).
            gpu_args+=(--device=/dev/dxg)
            if [[ -d /usr/lib/wsl/lib ]]; then
                gpu_args+=(-v /usr/lib/wsl:/usr/lib/wsl:ro)
            fi
            # The HSA runtime's DXG backend is librocdxg, which ships with the
            # host ROCm install (e.g. /opt/rocm-*/lib), not with the WSL libs.
            # Expose every SONAME variant at a stable path inside the container.
            # /opt/rocm is a symlink to /opt/rocm-<ver>, so dedupe by basename.
            _rocdxg_mounted=""
            for lib in /opt/rocm*/lib/librocdxg.so* /usr/lib/x86_64-linux-gnu/librocdxg.so*; do
                [[ -e "$lib" ]] || continue
                _base="$(basename "$lib")"
                [[ " $_rocdxg_mounted " == *" $_base "* ]] && continue
                _rocdxg_mounted+=" $_base"
                gpu_args+=(-v "$lib:/opt/rocdxg/$_base:ro")
            done
            # librocdxg resolves its supplemental PCI device-ID table relative
            # to its own directory: the /opt/rocdxg copy probes
            # /opt/share/rocdxg/dids.conf. Without the GPU's entry (e.g.
            # 0x15BF for the Radeon 780M) it logs "No WDDM adapters found",
            # hsa_init fails, and torch sees zero GPUs. Mount the host's table
            # (shipped with the host ROCm install) at exactly that path.
            for dids in /opt/rocm*/share/rocdxg/dids.conf; do
                [[ -e "$dids" ]] || continue
                gpu_args+=(-v "$dids":/opt/share/rocdxg/dids.conf:ro)
                break
            done
            WSL_GPU=1
            progress "gpu: AMD via WSL2 (/dev/dxg)"
        fi
        if [[ -e /dev/kfd ]]; then
            gpu_args+=(--device=/dev/kfd)
        fi
        if [[ -d /dev/dri ]]; then
            gpu_args+=(--device=/dev/dri)
        fi
        if [[ -e /dev/kfd || -d /dev/dri ]]; then
            # Rootless podman: numeric --group-add GIDs do NOT map to the same
            # host GIDs inside the user namespace, so /dev/kfd (group nogroup)
            # stays permission-denied. keep-groups maps the host user's groups
            # correctly, but only the crun runtime supports it.
            oci_runtime="$("${PODMAN[@]}" info --format '{{.Host.OCIRuntime.Name}}' 2>/dev/null || true)"
            if [[ "$oci_runtime" == "crun" ]]; then
                gpu_args+=(--group-add keep-groups)
                progress "gpu: AMD devices + keep-groups"
            else
                echo "[cli-ai-podman] WARNING: OCI runtime '$oci_runtime' does not support" >&2
                echo "  --group-add keep-groups; install crun or add the video/render groups manually." >&2
            fi
        fi
        ;;
esac

# The Intel iGPU (e.g. for OpenVINO / PyTorch XPU) uses the DRM render nodes,
# so pass them in any accelerator mode unless the vendor branch above already did.
if [[ -d /dev/dri ]] && [[ " ${gpu_args[*]:-} " != *"/dev/dri"* ]]; then
    gpu_args+=(--device=/dev/dri)
fi
if [[ -d /dev/dri ]] && [[ " ${gpu_args[*]:-} " != *"keep-groups"* ]]; then
    oci_runtime="$("${PODMAN[@]}" info --format '{{.Host.OCIRuntime.Name}}' 2>/dev/null || true)"
    if [[ "$oci_runtime" == "crun" ]]; then
        gpu_args+=(--group-add keep-groups)
    fi
fi

# Intel Level Zero / OpenCL GPU userspace drivers are installed on the host.
# Mount them into the container so torch.xpu / OpenCL can see the iGPU.
if [[ -d /dev/dri ]]; then
    for lib in /usr/lib/x86_64-linux-gnu/libze_intel_gpu.so* \
               /usr/lib/x86_64-linux-gnu/libze_loader.so* \
               /usr/lib/x86_64-linux-gnu/libze_tracing_layer.so* \
               /usr/lib/x86_64-linux-gnu/libze_validation_layer.so* \
               /usr/lib/x86_64-linux-gnu/libigdgmm.so* \
               /usr/lib/x86_64-linux-gnu/libigc.so* \
               /usr/lib/x86_64-linux-gnu/libigdfcl.so* \
               /usr/lib/x86_64-linux-gnu/libigdrcl.so* \
               /usr/lib/x86_64-linux-gnu/intel-opencl/libigdrcl.so*; do
        [[ -e "$lib" ]] || continue
        # Avoid duplicate mounts.
        [[ " ${gpu_args[*]:-} " == *" $lib:$lib:"* ]] && continue
        gpu_args+=(-v "$lib:$lib:ro")
    done
    if [[ -d /usr/lib/x86_64-linux-gnu/intel-opencl ]]; then
        gpu_args+=(-v /usr/lib/x86_64-linux-gnu/intel-opencl:/usr/lib/x86_64-linux-gnu/intel-opencl:ro)
    fi
fi

if "${PODMAN[@]}" container exists "$CONTAINER" && [[ "${CLI_AI_RECREATE:-0}" != "1" ]]; then
    progress "starting existing container $CONTAINER"
    "${PODMAN[@]}" start "$CONTAINER" >/dev/null
else
    progress "creating container $CONTAINER (image $IMAGE)"
    "${PODMAN[@]}" rm -f "$CONTAINER" >/dev/null 2>&1 || true
    build_env=(
        -e "PATH=/opt/miniforge3/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        # Keep pip/conda downloads on the persistent cache volumes.
        -e "PIP_CACHE_DIR=/root/.cache/pip"
        -e "CONDA_PKGS_DIRS=/opt/miniforge3/pkgs"
    )
    if [[ "$ACCEL" == "rocm" ]]; then
        # gfx1103 build defaults (consumed by platform/build_gfx1103_stack.sh).
        build_env+=(
            -e "AMDGPU_TARGETS=${AMDGPU_TARGETS:-gfx1103}"
            -e "ROCM_PATH=${ROCM_PATH:-/opt/rocm}"
            -e "WORKDIR=$WORKDIR/build-gfx1103"
            -e "PREFIX=$WORKDIR/build-gfx1103/install"
            -e "JOBS=${JOBS:-8}"
        )
        # Only pass when set: an EMPTY HSA_OVERRIDE_GFX_VERSION breaks HSA
        # (HSA_STATUS_ERROR_OUT_OF_RESOURCES in rocminfo/torch).
        if [[ -n "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
            build_env+=(-e "HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION")
        fi
        if [[ "${WSL_GPU:-0}" == "1" ]]; then
            # WSL driver libraries (libdxcore.so et al.) are not in the
            # default loader path of the image; the ROCm HSA runtime needs
            # them to reach the paravirtualized GPU via /dev/dxg. /opt/rocdxg
            # holds librocdxg (the HSA DXG backend) mounted from the host.
            build_env+=(-e "LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/rocdxg")
            # WSL2 exposes no /dev/kfd, so the rocprofiler registration scan
            # finds no agents and aborts the HSA runtime ("Found 0 rocprofiler
            # agents"); disable it. DXG detection must be on for /dev/dxg.
            build_env+=(-e "HSA_ENABLE_DXG_DETECTION=1")
            build_env+=(-e "ROCPROFILER_REGISTER_ENABLED=0")
            # The torch wheels ship Tensile kernels for gfx1100/1101/1102/1150
            # but not gfx1103, so native matmul fails with "Cannot read
            # TensileLibrary.dat". The 11.0.2 override maps the GPU onto the
            # gfx1102 kernels (same RDNA3 ISA); override via the environment
            # if a different mapping is ever needed.
            if [[ -z "${HSA_OVERRIDE_GFX_VERSION:-}" ]]; then
                build_env+=(-e "HSA_OVERRIDE_GFX_VERSION=11.0.2")
            fi
        fi
    elif [[ "$ACCEL" == "cuda" ]]; then
        build_env+=(-e "CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}")
        build_env+=(-e "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-all}")
        if [[ "${WSL_GPU:-0}" == "1" ]]; then
            # WSL driver libraries (libcuda.so et al.) are not in the default
            # loader path of the image.
            build_env+=(-e "LD_LIBRARY_PATH=/usr/lib/wsl/lib")
        fi
    fi
    if [[ -n "${OPENCODE_VERSION:-}" ]]; then
        build_env+=(-e "OPENCODE_VERSION=$OPENCODE_VERSION")
    fi
    "${PODMAN[@]}" run -d --name "$CONTAINER" \
        --init \
        --privileged \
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
        -v "$FOOOCUS_CKPT_HOST:/opt/fooocus-checkpoints" \
        -v "$CONFIG_DIR:/root/.config/opencode" \
        -w "$WORKDIR" \
        "${build_env[@]}" \
        "${gpu_args[@]}" \
        "$IMAGE" sleep infinity
    progress "container created"

    # Name the host GPU groups inside the container (image defaults differ,
    # e.g. render is often gid 109 in the image vs 992 on the host), so
    # --group-add GIDs resolve to names and `groups`/`id` stay quiet.
    if [[ "$ACCEL" == "rocm" ]]; then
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
        '
    fi

    progress "provisioning (apt, OpenCode, Miniforge)"
    "${PODMAN[@]}" exec "$CONTAINER" bash -c '
        set -euo pipefail
        export DEBIAN_FRONTEND=noninteractive
        # Base images ship docker-clean, which deletes .debs right after
        # install and defeats the apt-cache volume. Keep the archives.
        rm -f /etc/apt/apt.conf.d/docker-clean
        apt-get update
        apt-get install -y --no-install-recommends \
            ca-certificates curl git jq less nano ripgrep \
            python3 python3-pip python3-venv \
            libgl1 libglib2.0-0
        # Fresh CLI environments for this container. Model weights are NOT
        # touched: the CLIs keep their HF cache in hf_downloads on the
        # bind-mounted workspace, which survives container recreates.
        mkdir -p /root/cli-ai
        rm -rf /root/cli-ai/fooocus-cli /root/cli-ai/framepack-cli-uv
        if [[ "'"${OPENCODE_INSTALL}"'" != "0" ]]; then
            if ! command -v opencode >/dev/null 2>&1; then
                curl -fsSL https://opencode.ai/v2/install | bash
                ln -sf /root/.opencode/bin/opencode /usr/local/bin/opencode
            fi
            if [[ -n "'"${OPENCODE_VERSION}"'" ]]; then
                installed="$(opencode --version 2>/dev/null || true)"
                case "$installed" in
                    *"'"${OPENCODE_VERSION}"'"*) ;;
                    *) echo "[cli-ai-podman] WARNING: requested OpenCode '"${OPENCODE_VERSION}"' but got ${installed:-nothing}" >&2 ;;
                esac
            fi
            opencode --version
        fi
        # Miniforge (conda/mamba) for Python envs that need it; the install
        # lives on the cli-ai-miniforge volume so it survives recreates.
        if [[ ! -x /opt/miniforge3/bin/conda ]]; then
            echo "[cli-ai-podman] installing Miniforge to /opt/miniforge3 ..."
            curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
            bash /tmp/miniforge.sh -b -u -p /opt/miniforge3
        fi
        /opt/miniforge3/bin/conda --version || true
        # Pre-clone Fooocus source so its checkpoint dir can be replaced by a
        # symlink to the shared host cache mounted at /opt/fooocus-checkpoints.
        if [[ ! -d /root/.cache/fooocus-src/Fooocus/modules ]]; then
            mkdir -p /root/.cache/fooocus-src
            git clone --depth 1 https://github.com/lllyasviel/Fooocus.git /root/.cache/fooocus-src/Fooocus || true
        fi
        if [[ -d /root/.cache/fooocus-src/Fooocus/modules ]]; then
            rm -rf /root/.cache/fooocus-src/Fooocus/models/checkpoints
            ln -sfn /opt/fooocus-checkpoints /root/.cache/fooocus-src/Fooocus/models/checkpoints
        fi
    '
    progress "provisioning done"

    if [[ "$ACCEL" == "rocm" ]] && [[ -e /dev/kfd || -e /dev/dxg ]]; then
        if "${PODMAN[@]}" exec "$CONTAINER" rocminfo >/dev/null 2>&1; then
            echo "[cli-ai-podman] GPU visible (rocminfo OK)"
            progress "gpu check: OK (rocminfo)"
        else
            echo "[cli-ai-podman] WARNING: rocminfo failed - AMD GPU may not be passed through (check /dev/kfd or /dev/dxg + video/render/nogroup groups)" >&2
            progress "gpu check: FAILED (rocminfo)"
        fi
    elif [[ "$ACCEL" == "cuda" ]]; then
        if "${PODMAN[@]}" exec "$CONTAINER" nvidia-smi -L >/dev/null 2>&1; then
            echo "[cli-ai-podman] GPU visible (nvidia-smi OK)"
            progress "gpu check: OK (nvidia-smi)"
        else
            echo "[cli-ai-podman] WARNING: nvidia-smi not usable in the container (missing CDI spec?)" >&2
            progress "gpu check: FAILED (nvidia-smi)"
        fi
    fi
fi

progress "ready: container=$CONTAINER accel=$ACCEL"
echo "[cli-ai-podman] container=$CONTAINER image=$IMAGE accel=$ACCEL workdir=$WORKDIR config=$CONFIG_DIR"

exec_flags=(-i)
if [[ -t 0 ]] && [[ -t 1 ]]; then
    exec_flags+=(-t)
fi

if [[ "${1:-}" == "--build-stack" ]]; then
    if [[ "$ACCEL" != "rocm" ]]; then
        echo "error: --build-stack is ROCm-only (host accelerator: $ACCEL)" >&2
        exit 1
    fi
    shift
    if [[ $# -gt 0 ]]; then
        stack_cmd="$(printf '%q ' ./platform/build_gfx1103_stack.sh "$@")"
    else
        stack_cmd="./platform/build_gfx1103_stack.sh all"
    fi
    progress "running: --build-stack $*"
    exec "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" bash -lc "set -euo pipefail; cd '$WORKDIR'; export DEBIAN_FRONTEND=noninteractive; \
        apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git cmake ninja-build python3 python3-dev python3-venv python3-pip pkg-config build-essential libmsgpack-cxx-dev libmsgpack-dev libnuma-dev libsqlite3-dev libbz2-dev nlohmann-json3-dev libboost-filesystem-dev libboost-system-dev rocrand-dev hiprand-dev hipblas-dev hipblaslt-dev rocfft-dev rocthrust-dev rocprim-dev rccl-dev rocsparse-dev hipsparse-dev rocsolver-dev hipfft-dev hipcub-dev hipsolver-dev clang-tidy liblzma-dev gfortran libssl-dev libdw-dev; \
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
    progress "running: --directive (${#directive} chars)"
    exec "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" bash -lc 'cd "$1" && shift && exec opencode run --auto "$@"' _ "$WORKDIR" "$directive"
fi

if [[ $# -gt 0 ]]; then
    progress "running: $*"
    set +e
    if [[ -t 1 ]]; then
        "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" "$@"
        rc=$?
    else
        # Mirror command output into PROGRESS.md so long runs are observable
        # from the host.
        "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" "$@" 2>&1 | tee -a "$PROGRESS_FILE"
        rc=${PIPESTATUS[0]}
    fi
    set -e
    progress "finished: $* (exit $rc)"
    exit "$rc"
fi
exec "${PODMAN[@]}" exec "${exec_flags[@]}" "$CONTAINER" bash
