#!/usr/bin/env bash
set -euo pipefail

# WARNING: This script is AI-generated and provided "as is". Use at your own risk. Review before running with elevated privileges.

# Combined ROCm + bandwidth tools installer for Ubuntu 24.04 (Noble)
# - Installs ROCm via AMD amdgpu-install (latest noble package)
# - Then attempts to install ROCm bandwidth/validation tools (APT) and optionally builds rocBandwidthTest from source
#
# Tested target context: Ubuntu 24.04.5 LTS, AMD iGPU (e.g. Phoenix3/RDNA3 class)
# Notes:
# - ROCm support varies by hardware/kernel; verify with AMD docs.
# - Reboot recommended after ROCm install.
# - Run as root: sudo bash ./install_rocm.sh

log() { printf '\n==> %s\n' "$*"; }
warn() { printf '\n[WARN] %s\n' "$*" >&2; }
die() { printf '\n[ERROR] %s\n' "$*" >&2; exit 1; }

# True when stdin is interactive. The pty logging wrapper below makes stdin a
# pty even for piped input, so it records the original state in ROCM_STDIN_TTY.
stdin_is_tty() {
  case "${ROCM_STDIN_TTY:-}" in
    1) return 0 ;;
    0) return 1 ;;
  esac
  [[ -t 0 ]]
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# When logging is enabled, re-run the installer under a pseudo-terminal
# (script(1)) so TTY-aware tools (apt, dpkg, curl, git) stream live progress
# instead of disabling it and block-buffering on a pipe. The pty session is
# captured as the log; the log is sanitized afterwards. Set
# ROCM_INSTALL_LOG=none to skip logging (and this wrapper).
if [[ "${ROCM_PTY_WRAPPER:-}" != "1" ]]; then
  case "${ROCM_INSTALL_LOG:-}" in
    none|off) ;;
    *)
      if command -v script >/dev/null 2>&1; then
        log_target="${ROCM_INSTALL_LOG:-${PWD}/install_rocm.log}"
        if ! mkdir -p "$(dirname "${log_target}")" 2>/dev/null; then
          log_target="${TMPDIR:-/tmp}/install_rocm.log"
        fi
        if [[ -t 0 ]]; then stdin_tty=1; else stdin_tty=0; fi
        export ROCM_PTY_WRAPPER=1 ROCM_STDIN_TTY="${stdin_tty}" ROCM_LOG_TARGET="${log_target}"
        printf -v pty_cmd '%q ' "${BASH:-/bin/bash}" "${BASH_SOURCE[0]}" "$@"
        pty_rc=0
        script -q -e -a -c "${pty_cmd}" "${log_target}" || pty_rc=$?
        # Make the pty typescript readable: drop script(1) headers, strip ANSI
        # escape codes and expand carriage returns from progress meters.
        sed -i -e '/^Script started on /d' -e '/^Script done on /d' \
               -e 's/\x1b\[[0-9;]*[A-Za-z]//g' -e 's/\r$//' -e 's/\r/\n/g' \
               "${log_target}" 2>/dev/null || true
        chmod 0644 "${log_target}" 2>/dev/null || true
        if [[ -n "${SUDO_UID:-}" && -n "${SUDO_GID:-}" ]]; then
          chown "${SUDO_UID}:${SUDO_GID}" "${log_target}" 2>/dev/null || true
        fi
        exit "${pty_rc}"
      fi
      ;;
  esac
fi

# Mirror all output (stdout+stderr) to a log file while keeping it on screen.
# Default: ./install_rocm.log in the current directory (falls back to
# ${TMPDIR:-/tmp}). Override with ROCM_INSTALL_LOG=/path/to/file.
LOG_FILE=""
setup_logging() {
  # ROCM_INSTALL_LOG=none disables the log mirror (live terminal output only).
  case "${ROCM_INSTALL_LOG:-}" in
    none|off)
      LOG_FILE=""
      return 0
      ;;
  esac

  # Under the pty wrapper, output is already live and captured by script(1);
  # only print the run header here.
  if [[ "${ROCM_PTY_WRAPPER:-}" == "1" ]]; then
    LOG_FILE="${ROCM_LOG_TARGET:-}"
    printf '\n============================================================\n'
    printf ' install_rocm.sh started: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %z')"
    printf ' command: %s\n' "$*"
    printf ' user: %s (EUID=%s)\n' "$(id -un 2>/dev/null || echo unknown)" "${EUID}"
    printf ' log: %s (pty capture)\n' "${LOG_FILE:-<none>}"
    printf '============================================================\n'
    return 0
  fi

  LOG_FILE="${ROCM_INSTALL_LOG:-${PWD}/install_rocm.log}"

  if ! mkdir -p "$(dirname "${LOG_FILE}")" 2>/dev/null || ! touch "${LOG_FILE}" 2>/dev/null; then
    local fallback="${TMPDIR:-/tmp}/install_rocm.log"
    if mkdir -p "$(dirname "${fallback}")" 2>/dev/null && touch "${fallback}" 2>/dev/null; then
      printf '\n[WARN] Cannot write install log at %s; using %s instead.\n' "${LOG_FILE}" "${fallback}" >&2
      LOG_FILE="${fallback}"
    else
      printf '\n[WARN] Cannot write install log; continuing without logging.\n' >&2
      LOG_FILE=""
      return 0
    fi
  fi

  # The script normally runs as root (sudo). Make sure the invoking user can
  # still read the log afterwards, and hand it to them when possible.
  chmod 0644 "${LOG_FILE}" 2>/dev/null || true
  if [[ -n "${SUDO_UID:-}" && -n "${SUDO_GID:-}" ]]; then
    chown "${SUDO_UID}:${SUDO_GID}" "${LOG_FILE}" 2>/dev/null || true
  fi

  exec > >(tee -a "${LOG_FILE}") 2>&1

  # Piping through tee makes child processes non-TTY, so apt/dpkg/curl/git
  # block-buffer their output and long runs can look silent. If stdbuf is
  # available, propagate its line-buffering environment to children so output
  # appears more promptly while still being logged.
  if command -v stdbuf >/dev/null 2>&1; then
    local stdbuf_preload
    stdbuf_preload="$(stdbuf -oL -eL printenv LD_PRELOAD 2>/dev/null || true)"
    if [[ -n "${stdbuf_preload}" ]]; then
      export _STDBUF_O=L _STDBUF_E=L
      export LD_PRELOAD="${stdbuf_preload}${LD_PRELOAD:+:${LD_PRELOAD}}"
    fi
  fi

  printf '\n============================================================\n'
  printf ' install_rocm.sh started: %s\n' "$(date '+%Y-%m-%d %H:%M:%S %z')"
  printf ' command: %s\n' "$*"
  printf ' user: %s (EUID=%s)\n' "$(id -un 2>/dev/null || echo unknown)" "${EUID}"
  printf ' log: %s (appending)\n' "${LOG_FILE}"
  printf '============================================================\n'
}

require_root() {
  if [[ "${EUID}" -ne 0 ]]; then
    die "Please run as root (e.g. sudo bash ./install_rocm.sh)"
  fi
}

# ----------------------------
# ROCm install (from install_rocm.sh)
# ----------------------------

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

show_system_info() {
  log "Detected system configuration:"

  if [[ -r /proc/cpuinfo ]]; then
    local cpu_vendor="" cpu_model="" cpu_count="?"
    cpu_vendor="$(grep -m1 '^vendor_id' /proc/cpuinfo | sed 's/^[^:]*:[[:space:]]*//' || true)"
    cpu_model="$(grep -m1 '^model name' /proc/cpuinfo | sed 's/^[^:]*:[[:space:]]*//' || true)"
    cpu_count="$(nproc --all 2>/dev/null || grep -c '^processor' /proc/cpuinfo || echo '?')"
    if [[ -n "$cpu_model" ]]; then
      echo "  CPU: ${cpu_model} (${cpu_vendor:-unknown vendor}), ${cpu_count} logical CPU(s)"
    else
      echo "  CPU: ${cpu_vendor:-unknown vendor}, ${cpu_count} logical CPU(s)"
    fi
  else
    warn "/proc/cpuinfo not found; cannot detect CPU."
  fi

  if [[ -r /proc/meminfo ]]; then
    local mem_total
    mem_total="$(awk '/^MemTotal:/{printf "%.1f GiB", $2/1024/1024}' /proc/meminfo)"
    if [[ -n "$mem_total" ]]; then
      echo "  Memory: ${mem_total}"
    fi
  fi

  echo "  Kernel: $(uname -srm)"

  if command -v systemd-detect-virt >/dev/null 2>&1; then
    local virt
    virt="$(systemd-detect-virt 2>/dev/null || true)"
    if [[ -n "$virt" && "$virt" != "none" ]]; then
      echo "  Virtualization: ${virt}"
    fi
  fi
}

show_gpu_info() {
  log "Detected GPU(s) (lspci):"
  if command -v lspci >/dev/null 2>&1; then
    lspci -nn | grep -Ei 'vga|3d|display' || true
  else
    warn "lspci not found; install pciutils if you want GPU listing."
  fi

  # Per-device AMD display details from sysfs (BAR0 aperture, placement, ReBAR).
  local d vendor class bdf bar0_start bar0_end bar0_size above4g resize
  local amd_display_count=0
  for d in /sys/bus/pci/devices/*; do
    [[ -r "$d/vendor" && -r "$d/class" ]] || continue
    vendor="$(cat "$d/vendor" 2>/dev/null || true)"
    class="$(cat "$d/class" 2>/dev/null || true)"
    [[ "$vendor" == "0x1002" && "$class" == 0x03* ]] || continue
    amd_display_count=$((amd_display_count + 1))

    bdf="$(basename "$d")"
    bar0_start="" bar0_end="" bar0_size="" above4g="no" resize="no"
    if [[ -r "$d/resource" ]]; then
      read -r bar0_start bar0_end _ < "$d/resource" || true
      if [[ -n "${bar0_start:-}" && -n "${bar0_end:-}" ]]; then
        bar0_size=$(( bar0_end - bar0_start + 1 ))
      fi
    fi
    if [[ -n "${bar0_start:-}" ]]; then
      if (( bar0_start > 0xFFFFFFFF )); then
        above4g="yes"
      fi
    fi
    if [[ -e "$d/resource0_resize" ]]; then
      resize="yes ($(cat "$d/resource0_resize" 2>/dev/null || echo present))"
    fi

    if is_apu_igpu; then
      if [[ "$amd_display_count" -eq 1 ]]; then
        echo "  ${bdf} (device $(cat "$d/device" 2>/dev/null || echo "?")): integrated GPU (iGPU/APU)"
      else
        echo "  ${bdf} (device $(cat "$d/device" 2>/dev/null || echo "?")): AMD GPU (APU system: iGPU and/or dGPU)"
      fi
    else
      echo "  ${bdf} (device $(cat "$d/device" 2>/dev/null || echo "?")): discrete GPU (dGPU)"
    fi
    if [[ -n "${bar0_size:-}" ]]; then
      echo "    BAR0=$(( bar0_size / 1024 / 1024 )) MiB, BAR0 above 4G: ${above4g}, resizable BAR: ${resize}"
    else
      echo "    BAR0 size unknown, BAR0 above 4G: ${above4g}, resizable BAR: ${resize}"
    fi
  done

  if is_apu_igpu; then
    log "Known issues for AMD APU/iGPU (e.g. Radeon 780M / gfx1103):"
    cat <<'MSG'
  - "Bar size smaller than needed for binary header" can appear even with
    Above 4G Decoding / Resizable BAR enabled: the iGPU reports its UMA frame
    buffer as VRAM, which cannot fit in its fixed BAR0 aperture.
  - Resizable BAR does not enlarge an integrated GPU's BAR.
  - ROCm support for iGPUs varies by ROCm version and kernel.
  - If rocminfo already lists the GPU, continue with FALLBACK_GENERIC_ROCM=yes,
    or use amdgpu-install --gfxversion=<target> (e.g. gfx1103) directly.
MSG
  elif [[ "$amd_display_count" -gt 0 ]]; then
    log "AMD discrete GPU detected."
  fi
}

install_prereqs() {
  log "Installing prerequisites..."
  apt-get update
  apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    lsb-release \
    wget \
    software-properties-common \
    pciutils
}

# List installed packages that look like ROCm (both upstream "rocm-*" and the
# AMD-packaged "amdrocm*" variants). Prints one package name per line.
list_installed_rocm_packages() {
  if ! command -v dpkg-query >/dev/null 2>&1; then
    return 0
  fi
  dpkg-query -W -f='${Package} ${Status}\n' 2>/dev/null \
    | awk '$4=="installed" {print $1}' \
    | grep -E '^(amdrocm|rocm)' || true
}

purge_existing_rocm() {
  local pkgs
  pkgs="$(list_installed_rocm_packages)"

  if [[ -n "${pkgs}" ]]; then
    local count
    count="$(printf '%s\n' "${pkgs}" | wc -l | tr -d ' ')"
    log "Purging ${count} ROCm package(s) via apt-get (best effort)..."
    printf '%s\n' "${pkgs}" | sed 's/^/  - /'
    # Stop possible ROCm services before purging.
    systemctl stop rocm-smi 2>/dev/null || true
    # shellcheck disable=SC2086
    apt-get remove --purge -y ${pkgs} 2>&1 || warn "Some ROCm packages could not be purged automatically."
    apt-get autoremove -y 2>&1 || true
  else
    log "No ROCm packages found via dpkg; skipping package purge."
  fi

  # Remove leftover install trees so the next install is clean. The AMDGPU/ROCm
  # apt repo lists and keyring are shipped by the amdgpu-install package, so
  # they are kept here (removing them breaks the next install).
  local leftover
  for leftover in /opt/rocm /opt/rocm-*; do
    if [[ -e "${leftover}" ]]; then
      warn "Removing leftover: ${leftover}"
      rm -rf "${leftover}" 2>&1 || sudo rm -rf "${leftover}" 2>&1 || warn "Could not remove ${leftover}; remove manually if needed."
    fi
  done
  apt-get update || true
}

check_existing_rocm_install() {
  local has_existing=0
  local reasons=()

  if [[ -d /opt/rocm ]]; then
    has_existing=1
    reasons+=("/opt/rocm directory exists")
  fi

  local rocm_pkgs
  rocm_pkgs="$(list_installed_rocm_packages)"
  if [[ -n "${rocm_pkgs}" ]]; then
    has_existing=1
    local count
    count="$(printf '%s\n' "${rocm_pkgs}" | wc -l | tr -d ' ')"
    reasons+=("${count} ROCm-related package(s) installed (e.g. $(printf '%s\n' "${rocm_pkgs}" | head -n3 | paste -sd, -))")
  fi

  if [[ "${has_existing}" -eq 0 ]]; then
    log "No existing ROCm installation detected."
    return 0
  fi

  warn "Existing ROCm installation detected:"
  for r in "${reasons[@]}"; do
    echo "  - ${r}" >&2
  done

  local pur="${PURGE_EXISTING_ROCM:-}"
  if [[ -n "${pur}" ]]; then
    case "${pur,,}" in
      y|yes|1|true)
        log "PURGE_EXISTING_ROCM=${pur} set; purging existing ROCm install before continuing..."
        purge_existing_rocm
        return 0
        ;;
      n|no|0|false)
        log "PURGE_EXISTING_ROCM=${pur} set; keeping existing install."
        return 0
        ;;
      *) warn "Unknown PURGE_EXISTING_ROCM='${pur}', falling back to prompt behavior." ;;
    esac
  fi

  if stdin_is_tty; then
    echo "" >&2
    read -r -p "An existing ROCm install was detected. Remove/purge it before installing? [y/N] " ans
    case "${ans,,}" in
      y|yes)
        purge_existing_rocm
        ;;
      *)
        log "Keeping existing install; continuing may cause package conflicts."
        ;;
    esac
  else
    warn "No TTY to prompt about purging existing ROCm install."
    warn "Set PURGE_EXISTING_ROCM=yes to purge or PURGE_EXISTING_ROCM=no to keep it, non-interactively."
  fi
}

# Return 0 if this machine looks like an AMD APU with integrated graphics
# (e.g. Radeon 780M). On these iGPUs, IP discovery reports the UMA frame buffer
# as VRAM, which is normally larger than the fixed BAR0 aperture (often 256 MiB),
# so amdgpu-install prints "Bar size smaller than needed for binary header" no
# matter how the BIOS is configured. This is a known amd-ip-discovery limitation,
# not a BIOS misconfiguration. Override with ASSUME_APU_IGPU=yes|no.
is_apu_igpu() {
  case "${ASSUME_APU_IGPU:-}" in
    y|yes|1|true) return 0 ;;
    n|no|0|false) return 1 ;;
  esac
  grep -qi 'AuthenticAMD' /proc/cpuinfo 2>/dev/null || return 1
  grep -qiE 'Radeon|APU' /proc/cpuinfo 2>/dev/null
}

# Print BAR-related advice tailored to the first AMD display device:
# - detect whether Above 4G Decoding is already active (BAR0 above 4G)
# - detect whether the device exposes PCI resizable-BAR capability
# - detect APU/iGPU (integrated graphics), where a small BAR0 is expected
print_bios_bar_advice() {
  local devdir="" d vendor class
  for d in /sys/bus/pci/devices/*; do
    [[ -r "$d/vendor" && -r "$d/class" ]] || continue
    vendor="$(cat "$d/vendor" 2>/dev/null || true)"
    class="$(cat "$d/class" 2>/dev/null || true)"
    if [[ "$vendor" == "0x1002" && "$class" == 0x03* ]]; then
      devdir="$d"
      break
    fi
  done

  local bar0_start="" above4g=0 has_resize=0 resize_info="-"
  if [[ -n "$devdir" ]]; then
    if [[ -r "$devdir/resource" ]]; then
      read -r bar0_start _ _ < "$devdir/resource" || true
    fi
    if [[ -n "$bar0_start" ]] && (( bar0_start > 0xFFFFFFFF )); then
      above4g=1
    fi
    if [[ -e "$devdir/resource0_resize" ]]; then
      has_resize=1
      resize_info="$(cat "$devdir/resource0_resize" 2>/dev/null || echo present)"
    fi
  fi

  if is_apu_igpu; then
    echo "Known APU/iGPU BAR limitation (integrated AMD graphics, e.g. Radeon 780M):" >&2
    echo "  AMD IP discovery reports the UMA frame buffer as VRAM, but an iGPU's BAR0" >&2
    echo "  aperture is fixed (often 256 MiB). \"Above 4G Decoding\" / \"Resizable BAR\"" >&2
    echo "  cannot enlarge an integrated GPU's BAR, so this message can appear even" >&2
    echo "  with those BIOS options enabled. AMD notes the installation can still succeed." >&2
    echo "  Options:" >&2
    echo "  1. If rocminfo already lists the GPU, continue with FALLBACK_GENERIC_ROCM=yes" >&2
    echo "  2. Or use amdgpu-install --gfxversion=<target> (e.g. gfx1103) directly" >&2
    echo "  3. If you also have a discrete AMD GPU, disable the iGPU in BIOS" >&2
    return 0
  fi

  echo "Common fixes in BIOS/UEFI:" >&2
  if [[ "$above4g" -eq 1 && "$has_resize" -eq 0 ]]; then
    echo "  ! BAR0 is already mapped above 4G (${bar0_start}), so \"Above 4G Decoding\" appears enabled." >&2
    echo "  ! This device exposes no resizable-BAR capability (no resource0_resize), so the" >&2
    echo "    BIOS \"Resizable BAR\" setting cannot enlarge its BAR." >&2
    echo "  Other options:" >&2
    echo "    1. Update motherboard BIOS/firmware and the kernel (support may be added later)" >&2
    echo "    2. Reduce the iGPU UMA frame buffer size in BIOS so it fits within BAR0" >&2
    echo "    3. If rocminfo already detects the GPU, rerun with FALLBACK_GENERIC_ROCM=yes" >&2
  elif [[ "$has_resize" -eq 1 ]]; then
    echo "  ! Resizable BAR is supported by this device (resource0_resize present: ${resize_info})." >&2
    echo "    1. Enable/enlarge \"Resizable BAR\" in BIOS, or write a larger size to" >&2
    echo "       ${devdir}/resource0_resize and reboot" >&2
    echo "    2. Ensure \"Above 4G Decoding\" is enabled" >&2
    echo "    3. Disable \"Compatibility Support Module\" (CSM) / use UEFI mode" >&2
  else
    echo "  1. Enable \"Above 4G Decoding\"" >&2
    echo "  2. Enable \"Resizable BAR\" (Re-Size BAR) if available" >&2
    echo "  3. Disable \"Compatibility Support Module\" (CSM) / use UEFI mode" >&2
  fi
}

# Re-run the same read-only checks that amdgpu-install uses (see
# /usr/share/amdgpu-install/amd-ip-discovery/) and print the per-GPU results.
# Override PCI_SYSFS_DIR to point at a different sysfs tree (for testing).
print_bar_diagnostics() {
  log "AMD GPU BAR / IP-discovery checks (same logic as amdgpu-install, read-only)..."
  if ! command -v python3 >/dev/null 2>&1; then
    warn "python3 not found; cannot re-run BAR/IP-discovery checks."
    return 0
  fi

  local apu=0
  is_apu_igpu && apu=1
  APU_IGPU="${apu}" PCI_SYSFS_DIR="${PCI_SYSFS_DIR:-/sys/bus/pci/devices}" python3 - <<'PY'
import os
import struct

base = os.environ.get("PCI_SYSFS_DIR", "/sys/bus/pci/devices")
APU_IGPU = os.environ.get("APU_IGPU", "0") == "1"
AMD_VENDOR_ID = 0x1002
BINARY_SIGNATURE = 0x28211407
DISCOVERY_TABLE_SIGNATURE = 0x53445049
DISCOVERY_TMR_OFFSET = 64 * 1024          # 64 KiB from end of VRAM
MEM_SIZE_OFF = 0xde3 * 4                  # MM_RCC_CONFIG_MEMSIZE * 4


def human(n):
    if n is None:
        return "-"
    n = int(n)
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    v = float(n)
    for u in units:
        if v < 1024 or u == units[-1]:
            return f"{v:.0f} {u}" if u == "B" else f"{v:.1f} {u}"
        v /= 1024
    return f"{n} B"


def read_text(path):
    try:
        with open(path, "r") as f:
            return f.read().strip()
    except OSError:
        return None


def read_int(path):
    t = read_text(path)
    if t is None:
        return None
    try:
        return int(t, 0)
    except ValueError:
        return None


def pread(path, count, offset):
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return None
    try:
        return os.pread(fd, count, offset)
    except OSError:
        return None
    finally:
        os.close(fd)


def read_u32(path, offset):
    b = pread(path, 4, offset)
    return struct.unpack("<I", b)[0] if b is not None and len(b) == 4 else None


def read_u16(path, offset):
    b = pread(path, 2, offset)
    return struct.unpack("<H", b)[0] if b is not None and len(b) == 2 else None


def bar_size(path):
    try:
        return os.stat(path).st_size
    except OSError:
        return None


def bar0_location(devdir):
    """Return BAR0 start address (int) or None."""
    try:
        with open(os.path.join(devdir, "resource")) as f:
            parts = f.readline().split()
        return int(parts[0], 16) if parts else None
    except (OSError, ValueError):
        return None


def bar0_resize(devdir):
    """Return the resource0_resize contents if resizable BAR is exposed, else None."""
    path = os.path.join(devdir, "resource0_resize")
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            return f.read().strip() or "present"
    except OSError:
        return "present"


def explain():
    print("  Checks performed (mirroring /usr/share/amdgpu-install/amd-ip-discovery):")
    print(f"    - Enumerate AMD PCI devices in {base} (vendor 0x1002)")
    print("    - Read VRAM size from BAR5 (resource5) at offset 0x%x (MM_RCC_CONFIG_MEMSIZE*4)" % MEM_SIZE_OFF)
    print("    - Compute discovery header offset = VRAM - %d bytes (DISCOVERY_TMR_OFFSET)" % DISCOVERY_TMR_OFFSET)
    print("    - Require BAR0 (resource0) size >= header offset + 12 bytes")
    print("    - If readable, validate binary signature 0x%08x, checksum, and discovery-table signature 0x%08x"
          % (BINARY_SIGNATURE, DISCOVERY_TABLE_SIGNATURE))
    print("")


def classify(devdir):
    """Return (bar0, vram, required, verdict) for one PCI device dir."""
    res0 = os.path.join(devdir, "resource0")
    res5 = os.path.join(devdir, "resource5")
    b0 = bar_size(res0)

    if b0 is None:
        return b0, None, None, "SKIP: no resource0 (not an AMD gfx device)"
    if not os.path.exists(res5):
        return b0, None, None, "SKIP: no resource5 (not an AMD gfx device)"

    raw = read_u32(res5, MEM_SIZE_OFF)
    if raw is None:
        return b0, None, None, "FAIL: cannot read BAR5 VRAM size (permissions?)"
    if raw == 0xFFFFFFFF:
        return b0, None, None, "FAIL: VRAM size reads as -1"

    vram = raw * 1024 * 1024
    if vram < DISCOVERY_TMR_OFFSET:
        return b0, vram, None, "FAIL: VRAM too small to contain discovery data"

    header_off = vram - DISCOVERY_TMR_OFFSET
    required = header_off + 12
    if b0 < required:
        if APU_IGPU:
            return (b0, vram, required,
                    "WARN: BAR0 too small (have %s, need %s) - known APU/iGPU limitation; "
                    "if rocminfo sees the GPU, continue with FALLBACK_GENERIC_ROCM=yes or --gfxversion"
                    % (human(b0), human(required)))
        start = bar0_location(devdir)
        resize = bar0_resize(devdir)
        above4g = start is not None and start > 0xFFFFFFFF
        if above4g and resize is None:
            hint = ("BAR0 is already above 4G and this device exposes no resizable-BAR capability; "
                    "update BIOS/kernel or reduce the iGPU UMA frame buffer, or set FALLBACK_GENERIC_ROCM=yes")
        elif resize is not None:
            hint = ("resizable BAR supported (resource0_resize=%s); enable/enlarge it in BIOS or write "
                    "a larger size to resource0_resize, then reboot" % resize)
        else:
            hint = "enable Above 4G Decoding / Resizable BAR, disable CSM"
        return (b0, vram, required,
                "FAIL: BAR0 too small (have %s, need %s); %s"
                % (human(b0), human(required), hint))

    sig = read_u32(res0, header_off)
    if sig is None:
        return b0, vram, required, "FAIL: cannot read BAR0 binary header (permissions?)"
    if sig != BINARY_SIGNATURE:
        return b0, vram, required, "FAIL: bad binary signature 0x%08X" % sig

    bin_size = read_u16(res0, header_off + 10)
    bin_checksum = read_u16(res0, header_off + 8)
    if bin_size is None or bin_checksum is None or bin_size < 10:
        return b0, vram, required, "FAIL: invalid binary header size/checksum fields"
    body = pread(res0, bin_size - 10, header_off + 10)
    if body is None or len(body) != bin_size - 10:
        return b0, vram, required, "FAIL: cannot read binary header checksum data"
    calc = sum(body) & 0xFFFF
    if calc != bin_checksum:
        return b0, vram, required, "FAIL: binary checksum mismatch (calc 0x%04X, header 0x%04X)" % (calc, bin_checksum)

    tbl_off = read_u16(res0, header_off + 12)
    tbl_size = read_u16(res0, header_off + 16)
    if not tbl_off:
        return b0, vram, required, "FAIL: discovery table offset is zero"
    if not tbl_size:
        return b0, vram, required, "FAIL: discovery table size is zero"
    tsig = read_u32(res0, header_off + tbl_off)
    if tsig is None:
        return b0, vram, required, "FAIL: cannot read discovery table"
    if tsig != DISCOVERY_TABLE_SIGNATURE:
        return b0, vram, required, "FAIL: bad discovery-table signature 0x%08X" % tsig
    return b0, vram, required, "OK: IP discovery data is valid"


def main():
    explain()
    try:
        entries = sorted(os.listdir(base))
    except OSError as e:
        print(f"  [WARN] Cannot read {base}: {e}")
        return 0

    rows = []
    for bdf in entries:
        devdir = os.path.join(base, bdf)
        if not os.path.isdir(devdir):
            continue
        if read_int(os.path.join(devdir, "vendor")) != AMD_VENDOR_ID:
            continue
        device = read_int(os.path.join(devdir, "device"))
        b0, vram, required, verdict = classify(devdir)
        rows.append((bdf, device, b0, vram, required, verdict))

    if not rows:
        print("  Result: no AMD PCI devices (vendor 0x1002) found; checks did not run.")
        return 0

    print("  %-16s %-8s %-12s %-12s %-12s %s" % ("BDF", "Device", "BAR0", "VRAM", "Required", "Result"))
    print("  " + "-" * 100)
    failed = False
    for bdf, device, b0, vram, required, verdict in rows:
        dev = ("0x%04X" % device) if device is not None else "-"
        print("  %-16s %-8s %-12s %-12s %-12s %s"
              % (bdf, dev, human(b0), human(vram), human(required), verdict))
        if verdict.startswith("FAIL"):
            failed = True
    print("")
    return 2 if failed else 0


raise SystemExit(main())
PY
}

# Run a command, streaming its output live while capturing it in the variable
# named by $1 (the command's exit code is returned). Keeps long amdgpu-install /
# apt runs from looking silent when their output would otherwise be captured.
run_streaming() {
  local __var="$1"; shift
  local __tmp __rc=0
  __tmp="$(mktemp "${TMPDIR:-/tmp}/install_rocm_cmd.XXXXXX")"
  if "$@" 2>&1 | tee "${__tmp}"; then
    __rc=0
  else
    __rc=${PIPESTATUS[0]}
  fi
  printf -v "${__var}" '%s' "$(cat "${__tmp}" 2>/dev/null || true)"
  rm -f "${__tmp}"
  return "${__rc}"
}

add_rocm_repo() {
  # ROCm repository setup for Ubuntu 24.04 (noble).
  # AMD’s installer package/versioning changes over time; this fetches the current
  # “latest” .deb listed in the noble directory.
  local noble_dir="https://repo.radeon.com/amdgpu-install/latest/ubuntu/noble"
  local amdgpu_deb

  log "Fetching latest amdgpu-install package for Ubuntu noble from ${noble_dir} ..."
  amdgpu_deb="$(curl -fsSL "${noble_dir}/" | sed -n 's/.*href="\([^"]*amdgpu-install_[^"]*\.deb\)".*/\1/p' | head -n1)"
  [[ -n "${amdgpu_deb}" ]] || die "Could not find amdgpu-install .deb in ${noble_dir}/"

  log "Downloading: ${amdgpu_deb}"
  tmp_deb="/tmp/amdgpu-install_latest_noble.deb"
  curl -fsSL -o "${tmp_deb}" "${noble_dir}/${amdgpu_deb}"
  apt-get install -y "${tmp_deb}"

  # A previous purge (or manual cleanup) may have removed the AMDGPU/ROCm apt
  # repo lists and keyring that the amdgpu-install package ships. Without them
  # apt cannot find any amdrocm/rocm packages, so restore missing conffiles.
  if [[ ! -f /etc/apt/sources.list.d/amdgpu.list || ! -f /etc/apt/sources.list.d/rocm.list || ! -f /etc/apt/keyrings/amdgpu.gpg ]]; then
    warn "AMDGPU apt repo configuration is incomplete (missing amdgpu.list/rocm.list/amdgpu.gpg); restoring from the amdgpu-install package..."
    apt-get install --reinstall -y "${tmp_deb}" || true
    # apt/dpkg keep a conffile that was deleted as "removed by user" on a plain
    # reinstall; --force-confmiss explicitly restores missing conffiles.
    if [[ ! -f /etc/apt/sources.list.d/amdgpu.list || ! -f /etc/apt/sources.list.d/rocm.list || ! -f /etc/apt/keyrings/amdgpu.gpg ]]; then
      dpkg -i --force-confmiss "${tmp_deb}" \
        || warn "Could not restore the AMDGPU repo configuration; ROCm package installation may fail."
    fi
  fi
  rm -f "${tmp_deb}"
  apt-get update || warn "apt-get update reported an error after (re)configuring the AMDGPU repositories."
  if [[ -f /etc/apt/sources.list.d/amdgpu.list && -f /etc/apt/sources.list.d/rocm.list ]]; then
    log "AMDGPU/ROCm apt repositories configured."
  else
    warn "AMDGPU/ROCm apt repositories are still missing; amdgpu-install will likely fail."
  fi

  log "Adding ROCm repositories (amdgpu-install --usecase=rocm) ..."

  # On APUs/iGPUs, AMD recommends targeting the actual gfx version instead of
  # the generic packages (the iGPU IP-discovery limitation). Ask first;
  # GFX_OVERRIDE=yes|no and GFX_OVERRIDE_TARGET control it non-interactively.
  # The targeted meta-package (amdrocm-<target>) is not published by every
  # repo, so only offer the override when apt can actually resolve it.
  local gfx_args=()
  local gfx_target="${GFX_OVERRIDE_TARGET:-gfx1103}"
  if is_apu_igpu; then
    if ! apt-cache show "amdrocm-${gfx_target}" >/dev/null 2>&1; then
      warn "amdrocm-${gfx_target} is not published by the configured repositories; using the generic ROCm package set instead."
    else
      local use_gfx_override=1
      case "${GFX_OVERRIDE:-}" in
        y|yes|1|true) use_gfx_override=1 ;;
        n|no|0|false) use_gfx_override=0 ;;
        *)
          if stdin_is_tty; then
            read -r -p "AMD APU/iGPU detected. Install with the ${gfx_target} override (amdgpu-install --gfxversion=${gfx_target}) instead of generic ROCm packages? [Y/n] " ans
            case "${ans,,}" in
              n|no) use_gfx_override=0 ;;
            esac
          fi
          ;;
      esac
      if [[ "${use_gfx_override}" -eq 1 ]]; then
        warn "Using --gfxversion=${gfx_target} for ROCm packages (set GFX_OVERRIDE=no to disable)."
        gfx_args=(--gfxversion="${gfx_target}")
      else
        warn "Using generic ROCm packages (gfx override disabled)."
      fi
    fi
  fi

  local out rc
  rc=0
  run_streaming out amdgpu-install --usecase=rocm --no-dkms -y "${gfx_args[@]}" || rc=$?
  if echo "$out" | grep -qiE "Bar size smaller than needed for binary header|All AMD devices failed IP discovery|No AMD GPU detected for auto-detection"; then
    echo "" >&2
    echo "WARNING/ERROR indicators from amdgpu-install:" >&2
    echo "  - Bar size smaller than needed for binary header (or similar)" >&2
    echo "  - All AMD devices failed IP discovery / No AMD GPU detected for auto-detection" >&2
    echo "" >&2
    print_bios_bar_advice
    echo "" >&2
    print_bar_diagnostics || true
    local fb="${FALLBACK_GENERIC_ROCM:-}"
    if [[ -n "${fb}" ]]; then
      case "${fb,,}" in
        y|yes|1|true) warn "FALLBACK_GENERIC_ROCM=${fb} set; continuing with generic ROCm install despite warnings." ;;
        n|no|0|false) die "Aborting due to BAR/IP-discovery warnings (FALLBACK_GENERIC_ROCM=${fb}). Fix BIOS/UEFI and reboot, then re-run." ;;
        *) warn "Unknown FALLBACK_GENERIC_ROCM='${fb}', treating as no."; fb="" ;;
      esac
    fi
    if [[ -z "${fb}" ]]; then
      if is_apu_igpu; then
        warn "Known APU/iGPU IP-discovery limitation; continuing with the ROCm install."
      elif stdin_is_tty; then
        read -r -p "Continue with a generic ROCm install anyway? [y/N] " ans
        case "${ans,,}" in
          y|yes) warn "Continuing with generic ROCm install as requested (may not work correctly)." ;;
          *) die "Aborting. Fix BIOS/UEFI settings and reboot, then re-run this script." ;;
        esac
      else
        die "Non-interactive session and BAR/IP-discovery warnings detected. Re-run interactively or set FALLBACK_GENERIC_ROCM=yes to force generic install (not recommended)."
      fi
    fi
  fi
  if [[ $rc -ne 0 ]]; then
    if [[ "${#gfx_args[@]}" -gt 0 ]]; then
      warn "amdgpu-install with --gfxversion=${gfx_target} failed (rc=$rc). Retrying with generic ROCm packages (--no-dkms)..."
      rc=0
      run_streaming out amdgpu-install --usecase=rocm --no-dkms -y || rc=$?
    else
      warn "amdgpu-install with --no-dkms failed (rc=$rc). Retrying without --no-dkms flag..."
      rc=0
      run_streaming out amdgpu-install --usecase=rocm -y || rc=$?
    fi
    if echo "$out" | grep -qiE "Bar size smaller than needed for binary header|All AMD devices failed IP discovery|No AMD GPU detected for auto-detection"; then
      echo "" >&2
      echo "WARNING/ERROR indicators from amdgpu-install (retry):" >&2
      print_bios_bar_advice
      print_bar_diagnostics || true
      local fb2="${FALLBACK_GENERIC_ROCM:-}"
      if [[ -n "${fb2}" ]]; then
        case "${fb2,,}" in
          y|yes|1|true) warn "FALLBACK_GENERIC_ROCM=${fb2} set; continuing despite warnings." ;;
          *) die "Aborting due to BAR/IP-discovery warnings. Fix BIOS/UEFI and reboot, then re-run." ;;
        esac
      elif is_apu_igpu; then
        warn "Known APU/iGPU IP-discovery limitation; continuing with the ROCm install."
      elif stdin_is_tty; then
        read -r -p "Continue with a generic ROCm install anyway? [y/N] " ans
        case "${ans,,}" in
          y|yes) warn "Continuing with generic ROCm install as requested." ;;
          *) die "Aborting. Fix BIOS/UEFI settings and reboot, then re-run this script." ;;
        esac
      else
        die "Non-interactive session with BAR/IP-discovery warnings. Set FALLBACK_GENERIC_ROCM=yes to force, or fix BIOS/UEFI and re-run."
      fi
    fi
    if [[ $rc -ne 0 ]]; then
      die "amdgpu-install failed with rc=$rc"
    fi
  fi
}

install_rocm_packages() {
  log "Installing ROCm packages..."
  apt-get update
  # Core/meta packages. You can trim this list if you want a smaller install.
  apt-get install -y \
    rocm \
    rocm-dev \
    rocm-libs \
    rocm-hip-runtime \
    rocm-opencl-runtime || {
      warn "Some packages may not exist with this setup. Trying minimal/AMD-packaged set..."
      apt-get install -y rocm-hip-runtime rocm-opencl-runtime rocm-smi-lib \
        || apt-get install -y amdrocm amdrocm-core amdrocm-runtime amdrocm-base \
        || true
    }
}

install_gfx1103_build_deps() {
  # Dev packages needed to build ROCm/PyTorch components for gfx1103 from source
  # (platform/build_gfx1103_stack.sh). Package names differ across ROCm distros.
  log "Installing ROCm build dependencies for gfx1103 stack builds (best effort)..."
  apt-get update

  local pkgs=()
  # Common build tools / libs
  pkgs+=(
    build-essential cmake ninja-build git pkg-config
    python3 python3-dev python3-venv python3-pip
    libmsgpack-dev libmsgpack-cxx-dev
    libnuma-dev libsqlite3-dev libbz2-dev libdrm-dev libelf-dev zlib1g-dev libomp-dev
  )

  # ROCm cmake modules / HIP dev headers (provides hip-config.cmake, HIPConfig.cmake)
  pkgs+=(
    rocm-cmake
    hip-dev hip-runtime-amd rocm-hip-sdk
    hipblas-common-dev
  )

  # AMD-packaged ROCm 10.x naming (as seen on Ubuntu noble AMD repo)
  pkgs+=(
    amdrocm-runtime-dev amdrocm-runtime-dev10.2
    amdrocm-llvm-dev amdrocm-llvm-dev10.2
    amdrocm-hipblas-common-dev amdrocm-hipblas-common-dev10.2
    amdrocm-blas-dev amdrocm-blas-dev10.2
    amdrocm-ck amdrocm-ck10.2
  )

  local to_install=()
  local p
  for p in "${pkgs[@]}"; do
    if apt-cache show "$p" >/dev/null 2>&1; then
      to_install+=("$p")
    fi
  done

  if [[ ${#to_install[@]} -eq 0 ]]; then
    warn "No gfx1103 build dependency packages were found in configured APT repos."
    return 0
  fi

  log "Installing build deps: ${to_install[*]}"
  apt-get install -y --no-install-recommends "${to_install[@]}" || {
    warn "Some build dependency packages failed to install; retrying one-by-one."
    for p in "${to_install[@]}"; do
      apt-get install -y --no-install-recommends "$p" || warn "Failed to install $p"
    done
  }
}

check_bios_bar_warnings() {
  log "Checking for common ROCm/AMD GPU BAR/firmware warning signs (dmesg/journal)..."
  local found=0
  local out=""
  if command -v dmesg >/dev/null 2>&1; then
    out="$(dmesg 2>&1 | tail -n 200 || true)"
  fi
  if [[ -z "${out}" ]] && command -v journalctl >/dev/null 2>&1; then
    out="$(journalctl -k -n 200 --no-pager 2>&1 || true)"
  fi
  if echo "${out}" | grep -qiE "Bar size smaller than needed for binary header|All AMD devices failed IP discovery|No AMD GPU detected for auto-detection|failed IP discovery"; then
    found=1
  fi
  if [[ "${found}" -eq 1 ]]; then
    echo "" >&2
    echo "ERROR: Detected AMD/ROCm BAR/IP-discovery warning patterns in recent kernel messages." >&2
    echo "This typically means the GPU may not be usable by ROCm until BIOS/UEFI settings are fixed." >&2
    echo "" >&2
    print_bios_bar_advice
    echo "" >&2
    print_bar_diagnostics || true
    echo "Example warning patterns:" >&2
    echo "  - WARNING: Skipping device: ... Bar size smaller than needed for binary header." >&2
    echo "  - ERROR: All AMD devices failed IP discovery." >&2
    echo "  - WARNING: No AMD GPU detected for auto-detection. Using generic rocm packages." >&2
    echo "" >&2
    if is_apu_igpu && [[ "${FALLBACK_GENERIC_ROCM:-}" != "no" && "${FALLBACK_GENERIC_ROCM:-}" != "0" && "${FALLBACK_GENERIC_ROCM:-}" != "false" ]]; then
      warn "APU/iGPU detected; continuing despite BAR/IP-discovery warning patterns (set FALLBACK_GENERIC_ROCM=no to abort)."
    else
      die "Aborting because ROCm GPU detection is likely broken due to BAR/firmware settings. Fix BIOS/UEFI and reboot, then re-run this script."
    fi
  else
    log "No obvious BAR/IP-discovery warning patterns found in recent kernel messages (this is not a guarantee)."
  fi
}

configure_user_groups() {
  local target_user="${SUDO_USER:-${USER:-}}"
  if [[ -z "${target_user}" || "${target_user}" == "root" ]]; then
    warn "Could not determine a non-root target user (SUDO_USER/USER). Skipping group add."
    warn "Manually add your user to groups: sudo usermod -aG video,render <username>"
    return 0
  fi
  log "Adding user '${target_user}' to groups: video, render ..."
  usermod -aG video,render "${target_user}" || warn "Failed to add groups (maybe already set)."
}

print_post_steps() {
  log "Post-install steps (ROCm)"
  cat <<'MSG'

1) Reboot recommended:
   sudo reboot

2) After reboot, verify ROCm installation:
   - Check ROCm SMI:
       rocm-smi
   - Check HIP:
       rocminfo | less
       hipconfig --full

3) Environment variables (usually handled by packages). If needed, add to ~/.bashrc:
   export PATH=/opt/rocm/bin:$PATH
   export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH

4) For PyTorch (ROCm) or other frameworks, follow their ROCm install docs for the matching ROCm version.

5) If something fails, check AMD docs:
   https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/quick-start.html
MSG
}


# ----------------------------
# ROCm bandwidth / validation tools (from install_bandwidth_package.sh, integrated)
# ----------------------------

check_os_bw() {
  if [[ -f /etc/os-release ]]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    log "Detected OS: ${PRETTY_NAME:-unknown}"
  else
    warn "Cannot read /etc/os-release"
  fi
}

check_rocm_bw() {
  if [[ -d /opt/rocm ]]; then
    log "Found /opt/rocm"
    if [[ -x /opt/rocm/bin/rocminfo ]]; then
      log "rocminfo available: /opt/rocm/bin/rocminfo"
    fi
  else
    warn "/opt/rocm not found. ROCm may not be installed."
  fi

  log "APT policy/info for ROCm core packages (if installed/configured):"
  if command -v apt >/dev/null 2>&1; then
    apt policy rocm-core 2>&1 | sed -n '1,20p' || true
    echo ""
    apt policy rocm 2>&1 | sed -n '1,20p' || true
    echo ""
    log "Installed amdrocm core packages (sample):"
    dpkg -l 2>&1 | grep -E '^ii[[:space:]]+amdrocm-core' | sed -n '1,10p' || true
  else
    warn "apt not found; cannot show package policy."
  fi
}

apt_update_safe_bw() {
  log "Running apt-get update..."
  apt-get update
}

install_if_available_bw() {
  local pkg="$1"
  if apt-cache show "${pkg}" >/dev/null 2>&1; then
    log "Installing package: ${pkg}"
    apt-get install -y "${pkg}"
    return 0
  else
    warn "Package not found in APT repos: ${pkg}"
    return 1
  fi
}

try_install_bandwidth_tools() {
  log "Attempting to install ROCm bandwidth/validation tools..."

  local installed_any=0

  if install_if_available_bw "rocbandwidthtest"; then
    installed_any=1
  fi
  if install_if_available_bw "rocm-bandwidth-test"; then
    installed_any=1
  fi

  if install_if_available_bw "rocm-validation-suite"; then
    installed_any=1
  fi
  if install_if_available_bw "rvs"; then
    installed_any=1
  fi

  install_if_available_bw "rocm-dev" >/dev/null 2>&1 || true

  if [[ "${installed_any}" -eq 0 ]]; then
    warn "No known bandwidth/validation packages were installed from APT."
    warn "Try searching manually, e.g.: apt search rocbandwidth | cat; apt search rvs | cat"
  fi
}

ask_build_from_source_bw() {
  if [[ -n "${BUILD_FROM_SOURCE:-}" ]]; then
    case "${BUILD_FROM_SOURCE,,}" in
      y|yes|1|true) return 0 ;;
      n|no|0|false) return 1 ;;
      *) warn "Unknown BUILD_FROM_SOURCE='${BUILD_FROM_SOURCE}', ignoring." ;;
    esac
  fi

  if ! stdin_is_tty; then
    warn "No TTY available to prompt; skipping build-from-source. Set BUILD_FROM_SOURCE=yes to force."
    return 1
  fi

  echo ""
  read -r -p "No ROCm bandwidth packages found via APT. Build rocBandwidthTest from source now? [y/N] " ans
  case "${ans,,}" in
    y|yes) return 0 ;;
    *) return 1 ;;
  esac
}

build_rocbandwidthtest_from_source_bw() {
  log "Attempting to build rocBandwidthTest from source (best effort)..."

  if [[ ! -d /opt/rocm ]]; then
    warn "/opt/rocm not found. ROCm is likely required; build may fail."
  fi

  local build_deps=(git cmake build-essential)
  log "Installing build dependencies (git, cmake, build-essential) if needed..."
  apt-get update
  apt-get install -y --no-install-recommends "${build_deps[@]}" pkg-config || {
    warn "Failed to install some build dependencies. Continuing anyway..."
  }

  local src_dir="${ROCBWTEST_SRC_DIR:-/tmp/rocBandwidthTest}"
  local repo_url="${ROCBWTEST_REPO:-https://github.com/ROCm/rocBandwidthTest.git}"
  local branch="${ROCBWTEST_BRANCH:-}"

  if [[ -d "${src_dir}/.git" ]]; then
    log "Using existing source dir: ${src_dir}"
    if [[ ! -w "${src_dir}" || ! -w "${src_dir}/.git" ]]; then
      warn "Source dir ${src_dir} is not writable (possible root-owned files)."
      if [[ -n "${CLEAN_SRC_DIR:-}" ]]; then
        case "${CLEAN_SRC_DIR,,}" in
          y|yes|1|true) sudo rm -rf "${src_dir}" 2>&1 || rm -rf "${src_dir}" 2>&1 || die "Failed to remove ${src_dir}." ;;
          *) die "Cannot proceed with non-writable ${src_dir}. Set CLEAN_SRC_DIR=yes to auto-remove or remove it manually (sudo rm -rf ${src_dir})." ;;
        esac
      elif stdin_is_tty; then
        read -r -p "Remove and re-clone ${src_dir}? [y/N] " ans
        case "${ans,,}" in
          y|yes) sudo rm -rf "${src_dir}" 2>&1 || rm -rf "${src_dir}" 2>&1 || die "Failed to remove ${src_dir}." ;;
          *) die "Aborted. Remove ${src_dir} manually (e.g. sudo rm -rf ${src_dir}) then re-run." ;;
        esac
      else
        die "Source dir ${src_dir} not writable and no TTY to prompt. Run: sudo rm -rf ${src_dir} (or set CLEAN_SRC_DIR=yes)."
      fi
    else
      GIT_TERMINAL_PROMPT=0 git -C "${src_dir}" pull --ff-only || warn "git pull failed; continuing with existing tree."
    fi
  fi

  if [[ ! -d "${src_dir}/.git" ]]; then
    log "Cloning ${repo_url} into ${src_dir} ..."
    if [[ -e "${src_dir}" ]]; then
      warn "Existing path ${src_dir} found."
      if [[ -n "${CLEAN_SRC_DIR:-}" ]]; then
        case "${CLEAN_SRC_DIR,,}" in
          y|yes|1|true) sudo rm -rf "${src_dir}" 2>&1 || rm -rf "${src_dir}" 2>&1 || die "Failed to remove ${src_dir}." ;;
          *) die "Refusing to overwrite ${src_dir}. Set CLEAN_SRC_DIR=yes or remove it manually (sudo rm -rf ${src_dir})." ;;
        esac
      elif stdin_is_tty; then
        read -r -p "Remove existing ${src_dir} and clone fresh? [y/N] " ans
        case "${ans,,}" in
          y|yes) sudo rm -rf "${src_dir}" 2>&1 || rm -rf "${src_dir}" 2>&1 || die "Failed to remove ${src_dir}." ;;
          *) die "Aborted. Remove ${src_dir} manually (e.g. sudo rm -rf ${src_dir}) then re-run." ;;
        esac
      else
        die "Existing ${src_dir} present and no TTY. Run: sudo rm -rf ${src_dir} (or set CLEAN_SRC_DIR=yes)."
      fi
    fi
    if [[ -n "${branch}" ]]; then
      GIT_TERMINAL_PROMPT=0 git clone --depth 1 --branch "${branch}" "${repo_url}" "${src_dir}" || die "git clone failed. Tried: ${repo_url} (branch ${branch})."
    else
      GIT_TERMINAL_PROMPT=0 git clone --depth 1 "${repo_url}" "${src_dir}" || die "git clone failed. Tried: ${repo_url}. Set ROCBWTEST_REPO to a valid repo if needed."
    fi
  fi

  local build_dir="${src_dir}/build"
  mkdir -p "${build_dir}"
  log "Configuring with CMake (ROCM_PATH=/opt/rocm if present)..."
  local rocm_path="/opt/rocm"
  if [[ ! -d "${rocm_path}" ]]; then
    rocm_path="${ROCM_PATH:-}"
  fi

  pushd "${build_dir}" >/dev/null
  if [[ -n "${rocm_path}" && -d "${rocm_path}" ]]; then
    cmake .. -DCMAKE_BUILD_TYPE=Release -DROCM_PATH="${rocm_path}" -DCMAKE_PREFIX_PATH="${rocm_path}"
  else
    cmake .. -DCMAKE_BUILD_TYPE=Release
  fi

  log "Building..."
  cmake --build . --parallel "$(nproc || echo 2)"

  log "Build finished. Looking for rocBandwidthTest binary..."
  local found_bin
  found_bin="$(find "${build_dir}" -maxdepth 3 -type f -name 'rocBandwidthTest*' -perm -111 2>&1 | head -n1 || true)"
  if [[ -z "${found_bin}" ]]; then
    found_bin="$(find "${build_dir}" -maxdepth 3 -type f -name 'rocbandwidthtest*' 2>&1 | head -n1 || true)"
  fi
  if [[ -n "${found_bin}" ]]; then
    log "Built binary: ${found_bin}"
    echo "You can run it directly, e.g.: ${found_bin}"
    if [[ -w /usr/local/bin ]]; then
      cp -f "${found_bin}" /usr/local/bin/rocBandwidthTest 2>&1 || true
      log "Copied to /usr/local/bin/rocBandwidthTest (if copy succeeded)."
    else
      warn "Cannot write to /usr/local/bin. Copy manually if desired."
    fi
  else
    warn "Could not locate built rocBandwidthTest binary under ${build_dir}. Check build output above."
  fi
  popd >/dev/null
}

print_bw_hints() {
  log "Done (bandwidth tools). Quick checks / next steps:"
  cat <<'MSG'

Try to locate installed binaries:
  find /opt/rocm -name 'rocbandwidthtest*' -not -path '*/proc/*' 2>&1 | sed -n '1,80p'
  find /opt/rocm -name 'rvs*' -not -path '*/proc/*' 2>&1 | sed -n '1,80p'
  command -v rocBandwidthTest 2>&1 || true
  command -v rvs 2>&1 || true

Examples:
  rocBandwidthTest

MSG
}

main() {
  echo "WARNING: This script is AI-generated and provided \"as is\". Use at your own risk. Review before running." >&2
  require_root
  check_ubuntu_noble
  show_system_info
  show_gpu_info
  local fb_early="${FALLBACK_GENERIC_ROCM:-}"
  if ! print_bar_diagnostics; then
    case "${fb_early,,}" in
      y|yes|1|true)
        warn "FALLBACK_GENERIC_ROCM=${fb_early} set; continuing despite failed BAR/IP-discovery checks."
        ;;
      *)
        echo "" >&2
        warn "The AMD GPU BAR/IP-discovery checks FAILED (see results above)."
        print_bios_bar_advice
        # On an APU/iGPU the BAR0-too-small failure is a known limitation, so
        # default to continuing instead of stopping (unless the user explicitly
        # set FALLBACK_GENERIC_ROCM=no).
        local apu_continue=0
        if is_apu_igpu && [[ -z "${fb_early}" ]]; then
          apu_continue=1
          warn "AMD APU/iGPU detected: these failures are usually the known iGPU limitation, not a BIOS problem."
        else
          warn "It is recommended to STOP the installer now and fix the GPU BAR situation first."
          warn "Reboot after changing settings, then re-run."
        fi
        if [[ "${apu_continue}" -eq 1 ]]; then
          if stdin_is_tty; then
            read -r -p "Continue with the installer? [Y/n] " ans
            case "${ans,,}" in
              n|no)
                die "Stopped at user request. Fix the GPU BAR situation and reboot, then re-run."
                ;;
              *)
                warn "Continuing with the install (default for APU/iGPU)."
                ;;
            esac
          else
            warn "Continuing with the install (non-interactive default for APU/iGPU)."
          fi
        elif stdin_is_tty; then
          read -r -p "Stop the installer now? [Y/n] " ans
          case "${ans,,}" in
            n|no)
              warn "Continuing anyway at your request; ROCm GPU support may be broken."
              ;;
            *)
              die "Stopped at user request. Fix BIOS/UEFI (Above 4G Decoding / Resizable BAR / CSM) and reboot, then re-run."
              ;;
          esac
        else
          die "Stopping: BAR/IP-discovery checks failed (non-interactive). Set FALLBACK_GENERIC_ROCM=yes to continue anyway."
        fi
        ;;
    esac
  fi
  install_prereqs
  check_existing_rocm_install
  add_rocm_repo
  install_rocm_packages
  case "${INSTALL_GFX1103_BUILD_DEPS:-1}" in
    y|yes|1|true) install_gfx1103_build_deps ;;
    *) log "Skipping gfx1103 build deps (INSTALL_GFX1103_BUILD_DEPS=${INSTALL_GFX1103_BUILD_DEPS:-})" ;;
  esac
  check_bios_bar_warnings
  configure_user_groups
  print_post_steps

  log "Now installing/configuring ROCm bandwidth/validation tools (best effort)..."
  check_os_bw
  check_rocm_bw
  apt_update_safe_bw
  try_install_bandwidth_tools

  if ! command -v rocBandwidthTest >/dev/null 2>&1 && ! command -v rocbandwidthtest >/dev/null 2>&1; then
    if ask_build_from_source_bw; then
      build_rocbandwidthtest_from_source_bw
    else
      log "Skipping build-from-source for rocBandwidthTest."
    fi
  else
    log "rocBandwidthTest already found in PATH; skipping build-from-source prompt."
  fi

  print_bw_hints
  log "All done. A reboot is recommended if ROCm was just installed/updated."
}

# ----------------------------
# Entry point: report the result and verify the install
# ----------------------------

# Runs on any exit, so `set -e` aborts are reported too instead of ending silently.
report_on_exit() {
  local rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    printf '\n[ERROR] install_rocm.sh exited with code %d (see messages above).\n' "${rc}" >&2
  fi
}

trap report_on_exit EXIT

setup_logging "$@"

main_rc=0
main "$@" || main_rc=$?

if [[ "${main_rc}" -ne 0 ]]; then
  warn "ROCm install FAILED (exit code ${main_rc}). See the errors above."
  exit "${main_rc}"
fi

log "ROCm install completed successfully."

check_script="${SCRIPT_DIR}/check_rocm_install.sh"
if [[ ! -f "${check_script}" ]]; then
  warn "check_rocm_install.sh not found next to this script (${check_script}); skipping verification."
  exit 0
fi

log "Running post-install verification: ${check_script}"
check_rc=0
# The kernel was already printed at the start of this installer; skip it in the check.
ROCM_CHECK_SKIP_KERNEL=1 PATH="/opt/rocm/bin:${PATH}" bash "${check_script}" || check_rc=$?
case "${check_rc}" in
  0)
    log "Post-install verification PASSED."
    exit 0
    ;;
  1)
    warn "Post-install verification passed with warnings (review them above)."
    exit 0
    ;;
  *)
    warn "Post-install verification FAILED (exit code ${check_rc}). The install may be incomplete."
    exit "${check_rc}"
    ;;
esac
