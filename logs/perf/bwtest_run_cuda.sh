#!/usr/bin/env bash
# Memory-bandwidth fraction-of-peak test for the RTX 3060 (CUDA) box.
# Companion to longtier_run_cuda.sh: no model load, ~1 min GPU time.
# Measures device DRAM stream efficiency, PCIe H2D/D2H efficiency, and
# production-shape GEMM achieved bandwidth vs spec peaks; optionally
# profiles the GEMM with ncu dram__ counters (Nsight Compute) for the
# authoritative % of peak.
#
# Usage (on the 3060 box, repo root):
#   bash logs/perf/bwtest_run_cuda.sh <label>
# Env:
#   PEAK_GBPS=360       device DRAM spec (RTX 3060 12GB = 360)
#   NCU=0               skip the ncu profiling stage (default 1, best-effort)
#
# Into logs/perf/trials/bwtest-<label>/: bwtest.json, bwtest.log,
# profile-meta.txt, nvidiasmi.log, nvidia-smi-q.txt (incl. PCIe link
# gen/width), ncu-gemm.txt (if available).
set -u
LABEL="${1:?usage: bwtest_run_cuda.sh <label>}"
PEAK_GBPS="${PEAK_GBPS:-360}"
NCU="${NCU:-1}"
REPO="$PWD"
OUT="$REPO/logs/perf/trials/bwtest-$LABEL"
mkdir -p "$OUT"
LOG=$OUT/bwtest.log

# GPU exclusivity pre-flight (2026-12-20 orphan lesson).
if podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py'" >/dev/null 2>&1; then
  echo "ABORT: another framepack-cli is already running - refusing to start"
  exit 1
fi

# Negotiated PCIe link: gen + width -> per-direction peak GB/s.
# gen3 x16 = 15.75, gen4 x16 = 31.5 (raw payload, ~98.5% with 128b/130b).
# Wake the link first: an idle GPU reports Gen1 (link downclocks), which
# would understate the peak by ~4x. A short pinned H2D loop renegotiates.
podman exec cli-ai /work/build-cuda/torch-venv/bin/python -c "
import torch
a = torch.empty(1 << 26, dtype=torch.uint8, pin_memory=True)
d = torch.empty(1 << 26, dtype=torch.uint8, device='cuda')
for _ in range(8):
    d.copy_(a, non_blocking=True)
torch.cuda.synchronize()
" >/dev/null 2>&1 || true
PCIE_INFO="$(nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
PCIE_GEN="$(echo "$PCIE_INFO" | cut -d, -f1)"
PCIE_WIDTH="$(echo "$PCIE_INFO" | cut -d, -f2)"
per_lane_gb() { # raw payload per lane per direction: gen1 .25 gen2 .5 gen3 .985 gen4 1.969
  case "$1" in
    1) echo 0.25 ;; 2) echo 0.5 ;; 3) echo 0.985 ;; 4) echo 1.969 ;; 5) echo 3.938 ;;
    *) echo 0.985 ;;
  esac
}
PCIE_PEAK="$(awk -v g="$(per_lane_gb "${PCIE_GEN:-3}")" -v w="${PCIE_WIDTH:-16}" 'BEGIN{printf "%.2f", g*w}')"

NVSMI_BEFORE="$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used,clocks.current.sm,clocks.current.memory --format=csv,noheader 2>/dev/null || true)"
echo "=== bwtest $LABEL start $(date -Is) peak=$PEAK_GBPS pcie=gen${PCIE_GEN}x${PCIE_WIDTH} peak=$PCIE_PEAK GB/s nvidia-smi=[$NVSMI_BEFORE] out=$OUT" | tee -a "$LOG"

COUT="/work/${OUT#"$REPO"/}"
RC=0
# shellcheck disable=SC2086
podman exec cli-ai /work/build-cuda/torch-venv/bin/python \
  /work/platform/benchmark/bench_mem_bandwidth.py \
  --peak-gbps "$PEAK_GBPS" --pcie-peak-gbps "$PCIE_PEAK" \
  > "$OUT/bwtest.json" 2> "$LOG.stderr" || RC=$?
cat "$LOG.stderr" >> "$LOG"; rm -f "$LOG.stderr"
echo "=== bench rc=$RC" | tee -a "$LOG"

# Optional ncu stage: authoritative dram__ counters on the prod GEMM.
if [ "$NCU" = "1" ] && [ "$RC" = "0" ]; then
  # ncu is often not on PATH in the container (nsight-compute-* subdir).
  NCU_BIN="$(podman exec cli-ai bash -c 'command -v ncu || ls -d /usr/local/cuda/nsight-compute-*/bin/ncu 2>/dev/null | head -1' 2>/dev/null | tail -1)"
  if [ -n "$NCU_BIN" ]; then
    echo "=== ncu profiling prod GEMM (dram__ counters) via $NCU_BIN" | tee -a "$LOG"
    podman exec cli-ai bash -c \
      "$NCU_BIN --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed --target-processes all -f -o $COUT/ncu-gemm \
       /work/build-cuda/torch-venv/bin/python /work/platform/benchmark/bench_mem_bandwidth.py --gemm-only --peak-gbps $PEAK_GBPS" \
      >> "$LOG" 2>&1 || echo "WARN: ncu failed (see $LOG)" | tee -a "$LOG"
    podman exec cli-ai bash -c "$NCU_BIN --import $COUT/ncu-gemm.ncu-rep --page details" \
      > "$OUT/ncu-gemm.txt" 2>&1 || true
  else
    echo "=== ncu not found in container - skipping dram counters" | tee -a "$LOG"
  fi
fi

# Evidence bundle (mirrors longtier_run_cuda.sh).
nvidia-smi --query-gpu=name,driver_version,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks.current.sm,clocks.current.memory,pstate,pcie.link.gen.current,pcie.link.width.current --format=csv > "$OUT/nvidiasmi.log" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi-q.txt" 2>&1 || true
{
  echo "label=$LABEL start=$(date -Is) rc=$RC"
  echo "git=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "gpu=NVIDIA GeForce RTX 3060 driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  echo "pcie=gen${PCIE_GEN}x${PCIE_WIDTH} peak=${PCIE_PEAK}GB/s peak_gbps=$PEAK_GBPS"
  echo "torch=$(podman exec cli-ai /work/build-cuda/torch-venv/bin/python -c 'import torch; print(torch.__version__)' 2>/dev/null | tail -1)"
  echo "ncu=$NCU"
} > "$OUT/profile-meta.txt"
echo "done $(date -Is) rc=$RC -> $OUT"
[ "$RC" = "0" ]
