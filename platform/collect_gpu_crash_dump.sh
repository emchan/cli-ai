#!/usr/bin/env bash
# Collect AMD GPU crash diagnostics for debugging GPU wedges/resets.
#
# MUST be run as root (devcoredump and debugfs register/ring dumps are
# root-only):   sudo bash platform/collect_gpu_crash_dump.sh
#
# Collects, in order:
#   1. amdgpu devcoredump (/sys/class/drm/card*/device/devcoredump/data)
#      — copied FIRST because reading it consumes/clears the dump.
#   2. debugfs dumps — OPT-IN ONLY (--debugfs <file>...): on kernel
#      7.0.0-44/gfx1103, reading amdgpu debugfs files blocks even on an
#      idle fresh-boot GPU (observed 2026-12-12: every file timed out
#      and the system hung, requiring reboot). Default: skipped.
#   3. Kernel journal (full boot + today) and extracted wedge context
#      (MES REMOVE_QUEUE failures, GPU reset sequences).
#   4. Full dmesg.
#   5. rocm-smi snapshots (product/power/temp/clocks/memory/RAS).
#   6. Sysfs snapshots: mem_info_*, pp_dpm_*, power_state, fw_version,
#      gpu_metrics binary, KFD topology.
#   7. /var/crash listing and coredumpctl output (if available).
# Output: <repo>/logs/gpu-crash/amd-gpu-crash-<timestamp>/ and .tar.gz
# next to it (persistent across reboots; NOT /tmp which is tmpfs).
# Override parent dir with AMD_GPU_CRASH_OUT=<dir>.
set -u

DEBUGFS_FILES=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --debugfs) shift; while [[ $# -gt 0 && "$1" != --* ]]; do DEBUGFS_FILES+=("$1"); shift; done ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ $EUID -ne 0 ]]; then
  echo "error: must run as root: sudo $0" >&2
  exit 1
fi

TS="$(date +%Y%m%d-%H%M%S-%N)"
# Persistent output (NOT /tmp: it is tmpfs here and is lost on reboot,
# which is exactly when you may need the dump). Override with
# AMD_GPU_CRASH_OUT=<dir>. Default: <repo>/logs/gpu-crash/.
SCRIPT_DIR="$(dirname "$(readlink -f "$0")")"
OUT_PARENT="${AMD_GPU_CRASH_OUT:-${SCRIPT_DIR}/../logs/gpu-crash}"
mkdir -p "${OUT_PARENT}"
OUT="${OUT_PARENT}/amd-gpu-crash-${TS}"
# Nanosecond timestamp + exclusive create: successive dumps never overwrite.
mkdir "${OUT}" || { echo "error: ${OUT} already exists, refusing to overwrite" >&2; exit 1; }
mkdir -p "${OUT}/sysfs" "${OUT}/debugfs" "${OUT}/kfd"
TIMEOUTS_LOG="${OUT}/debugfs-timeouts.txt"
echo "collector started $(date -Is) host=$(hostname)" > "${TIMEOUTS_LOG}"
echo "collecting AMD GPU crash dump -> ${OUT}"

# 1. devcoredump FIRST (reading consumes it; do not delay)
for d in /sys/class/drm/card*/device/devcoredump/data; do
  [[ -e "$d" ]] || continue
  card="$(basename "$(dirname "$(dirname "$d")")")"
  echo "found devcoredump at ${d} (card=${card}); copying before anything else reads it"
  timeout 10 cp -v "$d" "${OUT}/devcoredump-${card}.bin" || echo "WARN: failed to copy $d"
  break
done
[[ -e "${OUT}"/devcoredump-*.bin ]] || echo "no devcoredump present (it only exists briefly after a reset, before being consumed)"

# 2. debugfs — OPT-IN ONLY. Full sweeps hang this kernel/GPU (see header):
#    read only explicitly requested files, 2s timeout each, and STOP the
#    whole debugfs phase on the first timeout (a timed-out read leaves a
#    kernel thread blocked on GPU locks; further reads only pile up).
if [[ ${#DEBUGFS_FILES[@]} -eq 0 ]]; then
  echo "debugfs: skipped (pass --debugfs <file>... to opt in; full sweeps hang 7.0.0-44/gfx1103)" | tee -a "${TIMEOUTS_LOG}"
else
  stop_debugfs=0
  for base in /sys/kernel/debug/dri/*/; do
    [[ -d "$base" ]] || continue
    [[ $stop_debugfs -eq 1 ]] && break
    name="$(basename "$base")"
    mkdir -p "${OUT}/debugfs/${name}"
    for fname in "${DEBUGFS_FILES[@]}"; do
      f="${base}${fname}"
      [[ -e "$f" ]] || continue
      if timeout 2 cat "$f" > "${OUT}/debugfs/${name}/${fname}" 2>/dev/null; then
        echo "debugfs ok: $f" >> "${TIMEOUTS_LOG}"
      else
        echo "WARN: timed out/failed reading $f (stopping debugfs phase)" | tee -a "${TIMEOUTS_LOG}"
        stop_debugfs=1
        break
      fi
    done
  done
fi

# 3. Kernel journal: full boot log + wedge-focused extracts
journalctl -k -b 0 --no-pager > "${OUT}/journal-kernel-boot0.log" 2>/dev/null || true
journalctl -k --since today --no-pager > "${OUT}/journal-kernel-today.log" 2>/dev/null || true
grep -i -E "MES failed|GPU reset|device wedged|ring timeout|Failed to evict|doorbell" \
  "${OUT}/journal-kernel-boot0.log" > "${OUT}/journal-wedge-context.log" 2>/dev/null || true
dmesg > "${OUT}/dmesg.log" 2>/dev/null || true

# 4. rocm-smi snapshots (tolerant: some counters need KFD access)
{
  rocm-smi --showproductname 2>&1
  rocm-smi --showpower 2>&1
  rocm-smi --showtemp 2>&1
  rocm-smi --showclocks 2>&1
  rocm-smi --showmeminfo all 2>&1
  rocm-smi --showras 2>&1 || true
} > "${OUT}/rocm-smi.log" 2>&1 || true

# 5. Sysfs snapshots (DRM device + KFD topology)
for card in /sys/class/drm/card[0-9]*/device; do
  [[ -d "$card" ]] || continue
  cname="$(basename "$(dirname "$card")")"
  mkdir -p "${OUT}/sysfs/${cname}"
  for f in mem_info_* pp_dpm_* pp_cur_state power_state power_dpm_state \
           power_dpm_force_performance_level fw_version gpu_busy_percent \
           gpu_metrics throttle_status product_name device; do
    [[ -e "${card}/${f}" ]] && cp -r "${card}/${f}" "${OUT}/sysfs/${cname}/" 2>/dev/null || true
  done
done
cp -r /sys/class/kfd/kfd/topology "${OUT}/kfd/" 2>/dev/null || true

# 6. Userspace crash artifacts
ls -la /var/crash/ > "${OUT}/var-crash-listing.txt" 2>/dev/null || true
if command -v coredumpctl >/dev/null 2>&1; then
  coredumpctl list > "${OUT}/coredumpctl-list.txt" 2>&1 || true
fi
lspci -vnn > "${OUT}/lspci-vnn.txt" 2>/dev/null || true
uname -a > "${OUT}/uname.txt" 2>/dev/null || true
cat /proc/cmdline > "${OUT}/proc-cmdline.txt" 2>/dev/null || true

# 7. Package it up
tar -czf "${OUT_PARENT}/amd-gpu-crash-${TS}.tar.gz" -C "${OUT_PARENT}" "amd-gpu-crash-${TS}" 2>/dev/null \
  && echo "saved: ${OUT_PARENT}/amd-gpu-crash-${TS}.tar.gz" \
  || echo "tar failed; collected files remain in ${OUT}"
sha256sum "${OUT_PARENT}/amd-gpu-crash-${TS}.tar.gz" 2>/dev/null || true
echo "contents: $(find "${OUT}" -type f | wc -l) files in ${OUT}"
echo "next: inspect devcoredump-*.bin (amdgpu register/IP state at wedge) and journal-wedge-context.log"
