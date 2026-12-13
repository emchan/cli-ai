#!/usr/bin/env bash
# install-gpu-monitors.sh - install AMD GPU monitoring tools.
#
#   radeontop    - distro package (apt), simple utilisation/clock monitor
#   amdgpu_top   - Umio-Yasuno/amdgpu_top: TUI + --smi + JSON modes with
#                  per-process and detailed SMU metrics (nvtop-like, AMD only)
#
# Usage:
#   ./install-gpu-monitors.sh
#
# Env:
#   AMDGPU_TOP_METHOD=deb|cargo   amdgpu_top install method (default: deb)
#   AMDGPU_TOP_VARIANT=gui|nogui  .deb variant (default: nogui = TUI only,
#                                 smaller and no GUI library dependencies)
#   AMDGPU_TOP_VERSION=v0.11.5    pin a release tag (default: latest)
#
# Run as a normal user; apt steps go through sudo. The cargo method
# installs amdgpu_top into ~/.cargo/bin (rustup-managed if cargo is absent).
set -euo pipefail

METHOD="${AMDGPU_TOP_METHOD:-deb}"
VARIANT="${AMDGPU_TOP_VARIANT:-nogui}"
VERSION="${AMDGPU_TOP_VERSION:-}"

run=()
if (( EUID != 0 )); then
    run=(sudo)
fi

die() {
    echo "install-gpu-monitors: $*" >&2
    exit 1
}

echo "==> radeontop (apt)"
"${run[@]}" apt-get update
"${run[@]}" apt-get install -y radeontop

install_amdgpu_top_deb() {
    local tag ver arch asset url tmpdeb
    command -v curl >/dev/null 2>&1 || die "curl is required for the deb method"
    if [[ -n "$VERSION" ]]; then
        tag="$VERSION"
    else
        tag="$(curl -fsSL https://api.github.com/repos/Umio-Yasuno/amdgpu_top/releases/latest \
            | python3 -c 'import json,sys; print(json.load(sys.stdin)["tag_name"])')"
    fi
    ver="${tag#v}"
    arch="$(dpkg --print-architecture)"
    case "$arch" in
        amd64) deb_arch=amd64 ;;
        arm64) deb_arch=arm64 ;;
        *) die "unsupported architecture: $arch (use AMDGPU_TOP_METHOD=cargo)" ;;
    esac
    if [[ "$VARIANT" == "gui" ]]; then
        asset="amdgpu-top_${ver}-1_${deb_arch}.deb"
    else
        asset="amdgpu-top_without_gui_${ver}-1_${deb_arch}.deb"
    fi
    url="https://github.com/Umio-Yasuno/amdgpu_top/releases/download/${tag}/${asset}"
    tmpdeb="$(mktemp --suffix=.deb)"
    trap 'rm -f "$tmpdeb"' RETURN
    echo "==> amdgpu_top ${tag} (${asset})"
    curl -fL -o "$tmpdeb" "$url"
    "${run[@]}" apt-get install -y "$tmpdeb"
}

install_amdgpu_top_cargo() {
    echo "==> amdgpu_top (cargo)"
    "${run[@]}" apt-get install -y build-essential pkg-config libdrm-dev
    if ! command -v cargo >/dev/null 2>&1; then
        echo "==> installing Rust via rustup (minimal profile, user-local)"
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
            | sh -s -- -y --profile minimal --default-toolchain stable
    fi
    # shellcheck disable=SC1091
    [[ -f "$HOME/.cargo/env" ]] && . "$HOME/.cargo/env"
    cargo install amdgpu_top
}

case "$METHOD" in
    deb) install_amdgpu_top_deb ;;
    cargo) install_amdgpu_top_cargo ;;
    *) die "unknown AMDGPU_TOP_METHOD='$METHOD' (use deb or cargo)" ;;
esac

echo "==> verify"
for tool in radeontop amdgpu_top; do
    if command -v "$tool" >/dev/null 2>&1; then
        echo "  $tool: $(command -v "$tool")"
    else
        echo "  WARNING: $tool not found on PATH after install" >&2
    fi
done
amdgpu_top --version 2>/dev/null || true
amdgpu_top --list 2>/dev/null || echo "  (amdgpu_top --list failed; try it interactively)"

cat <<'EOF'

Installed. Try:
  radeontop            # simple utilisation monitor (sudo for full counters)
  amdgpu_top           # TUI        amdgpu_top --smi   # compact summary
  amdgpu_top --gui     # GUI build only (deb variant=gui / cargo default features)

Note: some fields (debugfs counters, power) may show N/A without elevated
privileges; try sudo if so. ~/.cargo/bin must be on PATH for the cargo method.
EOF
