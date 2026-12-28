#!/usr/bin/env bash
set -euo pipefail

# Watch Intel GPU utilization via intel_gpu_top and flag sustained idle periods.
# Useful for detecting a workload that is "running" but not driving the GPU.
#
# Usage:
#   ./platform/watch_intel_gpu.sh
#   ./platform/watch_intel_gpu.sh --interval 2 --idle-busy 1 --idle-rc6 95 --warn-seconds 30
#
# Notes:
# - Requires intel-gpu-tools (intel_gpu_top).
# - May need: sudo sysctl -w kernel.perf_event_paranoid=2   (or run as root)
#   if counters are unavailable.

INTERVAL_MS=1000
IDLE_BUSY_PCT=1.0      # Render/3D busy <= this is considered idle
IDLE_RC6_PCT=95.0      # RC6 >= this is considered idle
WARN_SECONDS=30        # warn after this many consecutive idle samples
DEVICE=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --interval <ms>        Sample interval in milliseconds (default: ${INTERVAL_MS})
  --idle-busy <pct>      Render/3D busy percent threshold for idle (default: ${IDLE_BUSY_PCT})
  --idle-rc6 <pct>       RC6 percent threshold for idle (default: ${IDLE_RC6_PCT})
  --warn-seconds <sec>   Warn after this many seconds of sustained idle (default: ${WARN_SECONDS})
  --device <spec>        intel_gpu_top device filter (e.g. drm:/dev/dri/renderD128)
  -h, --help             Show help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --interval) INTERVAL_MS="$2"; shift 2 ;;
    --idle-busy) IDLE_BUSY_PCT="$2"; shift 2 ;;
    --idle-rc6) IDLE_RC6_PCT="$2"; shift 2 ;;
    --warn-seconds) WARN_SECONDS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ! command -v intel_gpu_top >/dev/null 2>&1; then
  echo "error: intel_gpu_top not found (install intel-gpu-tools)" >&2
  exit 1
fi

cmd=(intel_gpu_top -J -s "$INTERVAL_MS")
if [[ -n "$DEVICE" ]]; then
  cmd+=(-d "$DEVICE")
fi

echo "Watching Intel GPU (interval=${INTERVAL_MS}ms, idle_busy<=${IDLE_BUSY_PCT}%, idle_rc6>=${IDLE_RC6_PCT}%, warn_after=${WARN_SECONDS}s)"
echo "Press Ctrl-C to stop."
echo

stdbuf -oL "${cmd[@]}" | stdbuf -oL python3 -u -c '
import json, sys, signal, datetime

interval_ms = float(sys.argv[1])
idle_busy = float(sys.argv[2])
idle_rc6 = float(sys.argv[3])
warn_seconds = float(sys.argv[4])

warn_samples = max(1, int(round(warn_seconds / (interval_ms / 1000.0))))
idle_streak = 0
warned = False

def handle_sigint(sig, frame):
    print("\nStopped.")
    sys.exit(0)
signal.signal(signal.SIGINT, handle_sigint)

buf = ""
depth = 0
in_obj = False
for line in sys.stdin:
    for ch in line:
        if ch == "{":
            depth += 1
            in_obj = True
        if in_obj:
            buf += ch
        if ch == "}":
            depth -= 1
            if in_obj and depth == 0:
                try:
                    obj = json.loads(buf)
                except Exception:
                    buf = ""
                    in_obj = False
                    continue
                buf = ""
                in_obj = False

                ts = datetime.datetime.now().strftime("%H:%M:%S")
                rc6 = float(obj.get("rc6", {}).get("value", 0.0))
                power = obj.get("power", {})
                gpu_power = power.get("GPU", power.get("gpu", 0.0))
                pkg_power = power.get("Package", power.get("package", 0.0))
                freq = obj.get("frequency", {}).get("actual", 0.0)

                engines = obj.get("engines", {})
                render = engines.get("Render/3D/0") or engines.get("Render/3D") or {}
                render_busy = float(render.get("busy", 0.0))
                render_sema = float(render.get("sema", 0.0))
                render_wait = float(render.get("wait", 0.0))

                imc = obj.get("imc-bandwidth", {})
                reads = imc.get("reads")
                writes = imc.get("writes")

                is_idle = (render_busy <= idle_busy and rc6 >= idle_rc6)
                if is_idle:
                    idle_streak += 1
                else:
                    idle_streak = 0
                    warned = False

                idle_for = idle_streak * (interval_ms / 1000.0)
                status = "IDLE" if is_idle else "BUSY"
                bw = ""
                if reads is not None and writes is not None:
                    bw = f" imc_r={float(reads):.0f} imc_w={float(writes):.0f} MiB/s"
                line = (f"[{ts}] {status} render={render_busy:.2f}% rc6={rc6:.1f}% "
                        f"gpu={float(gpu_power):.2f}W pkg={float(pkg_power):.2f}W "
                        f"freq={float(freq):.0f}MHz sema={render_sema:.2f}% wait={render_wait:.2f}%{bw}")
                if is_idle:
                    line += f" idle_for={idle_for:.0f}s"
                print(line, flush=True)

                if is_idle and (not warned) and idle_streak >= warn_samples:
                    print(f"[{ts}] WARNING: GPU has been idle for ~{idle_for:.0f}s (render <= {idle_busy}%, rc6 >= {idle_rc6}%). "
                          f"Workload may be stuck or not using the GPU.", flush=True)
                    warned = True
' "$INTERVAL_MS" "$IDLE_BUSY_PCT" "$IDLE_RC6_PCT" "$WARN_SECONDS"
