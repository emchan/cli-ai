#!/usr/bin/env bash
set -euo pipefail

# WARNING: This script is AI-generated and provided "as is". Use at your own risk. Review before running with elevated privileges.

# Intel GPU (iGPU / Arc) compute runtime installer for Ubuntu 24.04 (Noble).
# Installs the userspace stack needed for OpenCL and PyTorch XPU (Level Zero):
#   - Intel graphics apt repository (repositories.intel.com/gpu)
#   - intel-opencl-icd, intel-level-zero-gpu, libigc1, libigdfcl1, libigdgmm12
#   - verification tools (clinfo, vainfo, hwinfo)
#
# Notes:
# - PyTorch XPU needs a working Level Zero GPU driver (intel-level-zero-gpu) AND
#   a matching OpenCL/IGC stack. Version mismatches can leave XPU with zero
#   devices even when OpenCL works; see learnings/intel-gpu.md.
# - The Intel "client" repo is used by default (suitable for iGPUs / client Arc).
# - Reboot or re-login may be required for /dev/dri render group changes.
# - Run as root: sudo bash ./platform/install_intel_gpu.sh
#
# Optional env vars:
#   INTEL_GPU_REPO_KIND=client|lts   (default: client)
#   INTEL_GPU_PACKAGES="..."         (space-separated package override)
#   INTEL_GPU_SKIP_REPO=1            (install packages only; don't add repo)
#   INTEL_GPU_INSTALL_LOG=/path      (default: ./install_intel_gpu.log; set to "none" to disable)
#   INTEL_GPU_LEGACY_GEN9=auto|1|0   (default: auto; Gen9/Gen11 uses legacy-compatible pinned versions)

log() { printf '\n==> %s\n' "$*"; }
warn() { printf '\n[WARN] %s\n' "$*" >&2; }
die() { printf '\n[ERROR] %s\n' "$*" >&2; exit 1; }

LOG_FILE=""

setup_logging() {
  # INTEL_GPU_INSTALL_LOG=none disables logging.
  case "${INTEL_GPU_INSTALL_LOG:-}" in
    none|off)
      LOG_FILE=""
      return 0
      ;;
  esac

  LOG_FILE="${INTEL_GPU_INSTALL_LOG:-${PWD}/install_intel_gpu.log}"

  if ! mkdir -p "$(dirname "${LOG_FILE}")" 2>/dev/null || ! touch "${LOG_FILE}" 2>/dev/null; then
    local fallback="${TMPDIR:-/tmp}/install_intel_gpu.log"
    if mkdir -p "$(dirname "${fallback}")" 2>/dev/null && touch "${fallback}" 2>/dev/null; then
      printf '\n[WARN] Cannot write install log at %s; using %s instead.\n' "${LOG_FILE}" "${fallback}" >&2
      LOG_FILE="${fallback}"
    else
      printf '\n[WARN] Cannot write install log; continuing without logging.\n' >&2
      LOG_FILE=""
      return 0
    fi
  fi

  chmod 0644 "${LOG_FILE}" 2>/dev/null || true
  if [[ -n "${SUDO_UID:-}" && -n "${SUDO_GID:-}" ]]; then
    chown "${SUDO_UID}:${SUDO_GID}" "${LOG_FILE}" 2>/dev/null || true
  fi

  exec > >(tee -a "${LOG_FILE}") 2>&1

  printf '\n============================================================\n'
  printf ' install_intel_gpu.sh started: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %z')"
  printf ' command: %s\n' "$*"
  printf ' user: %s (EUID=%s)\n' "$(id -un 2>/dev/null || echo unknown)" "${EUID}"
  printf ' log: %s (appending)\n' "${LOG_FILE}"
  printf '============================================================\n'
}

require_root() {
  if [[ "${EUID}" -ne 0 ]]; then
    die "Please run as root (e.g. sudo bash ./platform/install_intel_gpu.sh)"
  fi
}

check_ubuntu_noble() {
  if [[ ! -f /etc/os-release ]]; then
    die "Cannot detect OS: /etc/os-release not found."
  fi
  # shellcheck disable=SC1091
  . /etc/os-release
  if [[ "${ID:-}" != "ubuntu" ]]; then
    warn "This script is written for Ubuntu. Detected ID=${ID:-unknown}."
  fi
  if [[ "${VERSION_CODENAME:-}" != "noble" ]]; then
    warn "This script targets Ubuntu 24.04 (noble). Detected codename=${VERSION_CODENAME:-unknown}."
    warn "Continuing anyway..."
  fi
  log "Detected OS: ${PRETTY_NAME:-unknown}"
}

show_gpu_info() {
  log "Detected GPU(s) (lspci):"
  if command -v lspci >/dev/null 2>&1; then
    lspci -nn | grep -Ei 'vga|3d|display' || true
  else
    warn "lspci not found; install pciutils if you want GPU listing."
  fi

  log "DRM devices:"
  if [[ -d /dev/dri ]]; then
    ls -l /dev/dri/ || true
  else
    warn "/dev/dri not present (i915/kernel driver may not be loaded)."
  fi
}

install_prereqs() {
  log "Installing prerequisites"
  apt-get update
  apt-get install -y --no-install-recommends \
    ca-certificates curl gpg wget gnupg lsb-release \
    pciutils hwinfo vainfo clinfo
}

add_intel_repo() {
  if [[ "${INTEL_GPU_SKIP_REPO:-0}" == "1" ]]; then
    warn "INTEL_GPU_SKIP_REPO=1: skipping Intel apt repository setup."
    return 0
  fi

  local kind="${INTEL_GPU_REPO_KIND:-client}"
  case "$kind" in
    client|lts) ;;
    *) die "Unknown INTEL_GPU_REPO_KIND='$kind' (use client or lts)" ;;
  esac

  log "Adding Intel graphics apt repository (kind=${kind})"
  install -d -m 0755 /usr/share/keyrings
  curl -fsSL https://repositories.intel.com/gpu/intel-graphics.key \
    | gpg --dearmor --output /usr/share/keyrings/intel-graphics.gpg
  chmod a+r /usr/share/keyrings/intel-graphics.gpg

  # shellcheck disable=SC1091
  . /etc/os-release
  local codename="${VERSION_CODENAME:-noble}"
  cat > /etc/apt/sources.list.d/intel-gpu.list <<EOF
deb [arch=amd64,i386 signed-by=/usr/share/keyrings/intel-graphics.gpg] https://repositories.intel.com/gpu/ubuntu ${codename} ${kind}
EOF

  apt-get update
}

install_packages() {
  log "Installing Intel GPU compute/runtime packages"

  local packages=()
  local apt_extra=()

  # Gen9/Gen11 (Iris Plus, UHD 6xx, etc.) needs a legacy NEO build; Gen9 support
  # was removed from newer intel-opencl-icd releases. Use a matched build pair.
  local legacy_gen9="${INTEL_GPU_LEGACY_GEN9:-auto}"
  if [[ "$legacy_gen9" == "auto" ]]; then
    legacy_gen9=0
    if command -v lspci >/dev/null 2>&1; then
      local gpu_line
      gpu_line="$(lspci -nn 2>/dev/null | grep -Ei 'VGA|3D|Display' | grep -i 'Intel' || true)"
      if echo "$gpu_line" | grep -Eqi 'Iris Plus Graphics 6[0-9]{2}|UHD Graphics 6[0-9]{2}|HD Graphics [56][0-9]{2}|CoffeeLake|Kaby Lake|Skylake|Gemini Lake|Comet Lake.*UHD|Whiskey Lake'; then
        legacy_gen9=1
      fi
    fi
  fi

  if [[ "$legacy_gen9" == "1" ]]; then
    warn "Detected/selected legacy Intel Gen9/Gen11-class iGPU. Using Gen9-compatible package versions."
    warn "Set INTEL_GPU_LEGACY_GEN9=0 to force latest packages instead."
    packages=(
      intel-opencl-icd=24.22.29735.27-914~22.04
      intel-level-zero-gpu=1.3.29735.27-914~22.04
      libigc1=1.0.16900.24-914~22.04
      libigdfcl1=1.0.16900.24-914~22.04
      libigdgmm12=22.3.19-903~22.04
      libze1
      libze-dev
    )
    apt_extra+=(--allow-downgrades)
  else
    packages=(
      intel-opencl-icd
      intel-level-zero-gpu
      libze1
      libze-dev
      intel-metrics-discovery
      libigc1
      libigdfcl1
      libigdgmm12
    )
  fi

  if [[ -n "${INTEL_GPU_PACKAGES:-}" ]]; then
    # shellcheck disable=SC2206
    packages=(${INTEL_GPU_PACKAGES})
    log "Using INTEL_GPU_PACKAGES override: ${packages[*]}"
  fi

  apt-get install -y --no-install-recommends "${apt_extra[@]}" "${packages[@]}"
}

verify() {
  log "Verification"

  echo "== DRM devices =="
  ls -l /dev/dri/ 2>/dev/null || true

  echo
  echo "== Installed Intel GPU packages =="
  dpkg -l | grep -Ei 'intel-level-zero|intel-opencl|libigc|libigdgmm|libze1|level-zero' || true

  echo
  echo "== OpenCL (clinfo) =="
  if command -v clinfo >/dev/null 2>&1; then
    clinfo -l 2>&1 || true
  else
    warn "clinfo not installed; cannot show OpenCL devices."
  fi

  echo
  echo "== Level Zero (sycl-ls) =="
  if command -v sycl-ls >/dev/null 2>&1; then
    sycl-ls 2>&1 || true
  else
    echo "sycl-ls not found (optional; install oneAPI/DPC++ or a PyTorch XPU env to check further)."
  fi

  echo
  echo "== PyTorch XPU probe (if python+torch available) =="
  if command -v python3 >/dev/null 2>&1; then
    python3 - <<'PY' || true
try:
    import torch
except Exception as e:
    print(f"torch not available: {e}")
    raise SystemExit(0)
print(f"torch={torch.__version__}")
has_xpu = hasattr(torch, "xpu")
print(f"has_xpu={has_xpu}")
if has_xpu:
    try:
        print(f"xpu_available={torch.xpu.is_available()}")
        print(f"xpu_device_count={torch.xpu.device_count()}")
        if torch.xpu.is_available():
            print(f"xpu_device_name={torch.xpu.get_device_name(0)}")
    except Exception as e:
        print(f"xpu probe error: {e}")
PY
  fi

  cat <<'NOTE'

Notes:
- If clinfo shows your Intel GPU but PyTorch XPU reports zero devices, the
  Level Zero GPU driver / IGC / OpenCL stack may be mismatched. See
  learnings/intel-gpu.md for a known-good matched set example.
- Ensure your user is in the 'render' and 'video' groups for /dev/dri access:
    sudo usermod -aG render,video $USER   (then re-login)
NOTE
}

main() {
  require_root
  setup_logging "sudo bash ./platform/install_intel_gpu.sh $*"
  check_ubuntu_noble
  show_gpu_info
  install_prereqs
  add_intel_repo
  install_packages
  verify
  log "Intel GPU compute runtime install completed."
  if [[ -n "${LOG_FILE}" ]]; then
    log "Log saved to: ${LOG_FILE}"
  fi
}

main "$@"
