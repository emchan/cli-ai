#!/usr/bin/env bash
# Generic long-tier runner for the RTX 3060 (CUDA) box, executed inside the
# cli-ai podman container. Mirrors logs/perf/longtier_run.sh (gfx1103/ROCm)
# but uses record-nvidia-perf.sh for CPU + GPU + power telemetry.
#
# Usage:
#   EXTRA_ENV="K=V ..." PRESERVATION=20 STOP_AT=complete \
#     ARGS="--seconds 5.0 --steps 25" \
#     bash logs/perf/longtier_run_cuda.sh <label>
#   STOP_AT=complete  -> run until the process exits (produce the mp4)
#   STOP_AT (default) -> "Sampling 6/25" early-stop methodology
#
# Into logs/perf/trials/longtier-<label>/: wedge-test.log, wedge-test.mp4,
# nvidia-perf.csv, recorder.out, journal-tail80.log, dmesg.log, nvidiasmi.log,
# step2-trace-secN.json, profile-meta.txt, profile-<HW>-summary.txt, ...
set -u
LABEL="${1:?usage: longtier_run_cuda.sh <label>}"
PRESERVATION="${PRESERVATION:-20}"
STOP_AT="${STOP_AT:-Sampling 6/25}"
ARGS="${ARGS:-}"
IMAGE="${IMAGE:-/work/beach.png}"
EXTRA_ENV="${EXTRA_ENV:-}"
# DETAIL=1: full strace of the demo python, CLI_AI_TRACE op log, a timed
# targeted ltrace attach window during sampling, and best-effort perf
# attempts (hardware events are expected to be blocked by
# perf_event_paranoid=4; the attempt output is kept as labelled evidence).
DETAIL="${DETAIL:-0}"
LTRACE_WINDOW_S="${LTRACE_WINDOW_S:-120}"
REPO="$PWD"
OUT="$REPO/logs/perf/trials/longtier-$LABEL"
mkdir -p "$OUT"
LOG=$OUT/wedge-test.log

# GPU exclusivity pre-flight (see the 2026-12-20 orphan lesson in GFX1103.md).
if podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py'" >/dev/null 2>&1; then
  echo "ABORT: another framepack-cli is already running - refusing to start"
  exit 1
fi

NVSMI_BEFORE="$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true)"
echo "=== longtier-cuda $LABEL start $(date -Is) pres=$PRESERVATION stop=[$STOP_AT] args=[$ARGS] extra=[$EXTRA_ENV] nvidia-smi=[$NVSMI_BEFORE] out=$OUT"

# 1) the run, in-container. The podman container bind-mounts this repo at /work.
COUT="/work/${OUT#"$REPO"/}"
TRACE_PREFIX=""
if [ "$DETAIL" = "1" ]; then
  # Lean detailed mode (2026-12-26, after -1/-2 lessons): full unfiltered
  # strace + CLI_AI_TRACE dispatch logging slowed sampling ~10x and
  # destroyed timing fidelity. Instead: FILTERED strace (ioctl/file/memory/
  # process/sync classes only) + LD_PRELOAD CUDA shim (library calls, no
  # ptrace, coexists with strace; see platform/benchmark/cuda_trace_shim.c).
  # Set DETAIL_OPS=1 to additionally enable CLI_AI_TRACE op logging.
  if [ "${DETAIL_OPS:-0}" = "1" ]; then
    EXTRA_ENV="$EXTRA_ENV CLI_AI_TRACE=1 CLI_AI_TRACE_LOG=$COUT/trace-runtime.jsonl CLI_AI_TRACE_ALL_OPS=${CLI_AI_TRACE_ALL_OPS:-0} CLI_AI_TRACE_INTERVAL=2"
  fi
  EXTRA_ENV="$EXTRA_ENV LD_PRELOAD=/work/build-cuda/cuda_trace_shim.so CUDA_TRACE_LOG=$COUT/cuda-libcalls.log"
  # Gzip on the way: strace writes to a FIFO, a setsid gzip -1 feeder
  # (started inside the container below, before the demo) compresses the
  # stream to strace.log.gz. When the demo exits, strace closes the FIFO
  # and gzip finishes the archive. (Compressing a plain strace.log after
  # the fact is the fallback; never gzip/rm a live-traced log file.)
  TRACE_PREFIX="strace -f -tt -T -yy -s 128 -e trace=ioctl,mmap,munmap,mprotect,brk,openat,close,futex,clone,clone3,read,pread64,write,pwrite64,lseek,execve,fork,vfork,wait4,poll,ppoll,sched_yield -o $COUT/strace.fifo"
  podman exec cli-ai bash -lc "rm -f $COUT/strace.fifo $COUT/strace.log.gz; mkfifo $COUT/strace.fifo; setsid bash -c 'gzip -1 -c < $COUT/strace.fifo > $COUT/strace.log.gz' >/dev/null 2>&1 < /dev/null &" || echo "WARN: strace fifo/gzip feeder failed to start"
  echo "=== DETAIL=1 strace=[$TRACE_PREFIX] -> gzip -1 -> $COUT/strace.log.gz ltrace_window=${LTRACE_WINDOW_S}s"
fi
# shellcheck disable=SC2086
setsid ./cli-ai-podman.sh env \
  FRAMEPACK_MEMSTATS_LOG=1 CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 \
  $EXTRA_ENV \
  $TRACE_PREFIX \
  /work/build-cuda/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py \
  $IMAGE "big waves crashing before a storm" \
  --gpu-memory-preservation "$PRESERVATION" --quantization "${QUANT:-int4}" --seed 31337 \
  $ARGS \
  --output "$COUT/wedge-test.mp4" > "$LOG" 2>&1 &
PID=$!

# 2) perf recorder sidecar: prefer the real in-container python PID (visible in
# the host PID namespace) for per-process CPU/IO; fall back to the podman
# wrapper PID if it cannot be resolved.
REC_PID=0
for _i in $(seq 1 10); do
  # Match the actual in-container python process, not the bash/podman wrapper
  # whose command line also contains the CLI args.
  _p="$(pgrep -f '^/work/build-cuda/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py ' | head -1 || true)"
  if [ -n "${_p:-}" ]; then REC_PID="$_p"; break; fi
  sleep 1
done
echo "=== recorder pid=$REC_PID (wrapper pid=$PID)"
bash platform/benchmark/record-nvidia-perf.sh 5 0 "$OUT/nvidia-perf.csv" "$REC_PID" > "$OUT/recorder.out" 2>&1 &
RPID=$!

# 2b) DETAIL instrumentation: /proc maps + thread snapshot (early), a
# timed targeted ltrace attach during sampling, and best-effort perf.
if [ "$DETAIL" = "1" ]; then
  echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)" > "$OUT/perf-attempt.log"
  podman exec cli-ai bash -lc '/tmp/perf stat -e task-clock,cycles,instructions,context-switches,cpu-migrations,page-faults -- sleep 0.2' >> "$OUT/perf-attempt.log" 2>&1 || true
  podman exec cli-ai bash -lc 'rm -f /tmp/perf.data; /tmp/perf record -o /tmp/perf.data -e cycles -F 99 -- sleep 0.2' >> "$OUT/perf-attempt.log" 2>&1 || true
  echo "perf attempts done (see perf-attempt.log; hardware events blocked if paranoid>=2)" >> "$OUT/perf-attempt.log"
  (
    sleep 20
    podman exec cli-ai bash -lc "cat /proc/\$(pgrep -f '^/work/build-cuda/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py ' | head -1)/maps" > "$OUT/proc-maps-early.txt" 2>/dev/null || true
    # Wait for sampling (marker is the latent_padding_size print, which
    # precedes the tqdm "Sampling N/25" lines), then attach ltrace for a
    # bounded window. NOTE: ltrace must use the *container-namespace* PID
    # (podman exec pgrep), not the host PID. Also a process can have only
    # one tracer: if strace (TRACE_PREFIX) is already following the python
    # process, ltrace -p fails with "Operation not permitted" (verified
    # 2026-12-26) - in that case the ltrace window is skipped and a
    # separate targeted ltrace run is needed as supplementary evidence.
    for _i in $(seq 1 900); do
      grep -q "latent_padding_size" "$LOG" 2>/dev/null && break
      sleep 2
    done
    _pid="$(podman exec cli-ai pgrep -f '^/work/build-cuda/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py ' | head -1 || true)"
    echo "ltrace attach container_pid=$_pid window=${LTRACE_WINDOW_S}s" > "$OUT/ltrace-window.out"
    if [ -n "${_pid:-}" ]; then
      podman exec cli-ai bash -lc "timeout ${LTRACE_WINDOW_S} ltrace -f -p ${_pid} -e 'malloc+free+calloc+realloc+memcpy+memset+memmove+memcmp+strlen+strcmp+open+openat+fopen64+dlopen+dlsym+pthread_create+pthread_mutex_lock+pthread_mutex_unlock+pthread_cond_wait+pthread_cond_timedwait' -tt -T -o $COUT/ltrace-window.log" >> "$OUT/ltrace-window.out" 2>&1 || true
    fi
    echo "ltrace window done" >> "$OUT/ltrace-window.out"
  ) &
  echo "=== DETAIL watcher pid=$! ltrace_window=${LTRACE_WINDOW_S}s"
fi

# 3) stop condition
if [ "$STOP_AT" = "complete" ]; then
  wait "$PID"
  RC=$?
  echo "=== process exited rc=$RC (complete mode)"
else
  for i in $(seq 1 2160); do   # up to 720 min for long runs
    grep -q "$STOP_AT" "$LOG" 2>/dev/null && { echo "=== reached [$STOP_AT]"; break; }
    grep -q "AcceleratorError\|CUDA out of memory\|OutOfMemoryError" "$LOG" 2>/dev/null && { echo "=== error detected"; sleep 5; break; }
    kill -0 $PID 2>/dev/null || { echo "=== process died"; break; }
    sleep 2
  done
fi

# 4) kill the trial for real: process group + in-container, then wait.
kill -TERM -- "-$PID" 2>/dev/null || kill -TERM $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -TERM -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
sleep 5
kill -9 -- "-$PID" 2>/dev/null || kill -9 $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -9 -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
for i in $(seq 1 15); do
  podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py .*wedge-test.mp4'" >/dev/null 2>&1 && sleep 2 || break
done
sleep 5
kill $RPID 2>/dev/null || true

# 5) evidence
journalctl -b -k --no-pager 2>/dev/null | tail -n 80 > "$OUT/journal-tail80.log" || true
dmesg 2>/dev/null | tail -n 80 > "$OUT/dmesg.log" || true
nvidia-smi --query-gpu=name,driver_version,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used,memory.total,clocks.current.sm,clocks.current.memory,pstate --format=csv > "$OUT/nvidiasmi.log" 2>&1 || true
nvidia-smi -q > "$OUT/nvidia-smi-q.txt" 2>&1 || true
lsmod | grep -i nvidia > "$OUT/nvidia-modules.txt" 2>/dev/null || true
podman exec cli-ai bash -lc 'ldd /work/build-cuda/torch-venv/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so; echo ---; ls /work/build-cuda/torch-venv/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/ /work/build-cuda/torch-venv/lib/python3.12/site-packages/torch/lib/ | head -60; echo ---; cat /proc/driver/nvidia/version 2>/dev/null; ls -l /dev/nvidia* 2>/dev/null' > "$OUT/ldd-torch-libs.txt" 2>&1 || true
NVSMI_AFTER="$(nvidia-smi --query-gpu=power.draw,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || true)"
echo "nvidia-smi before=[$NVSMI_BEFORE] after=[$NVSMI_AFTER]"
echo "last memstats:"; grep "\[memstats\]" "$LOG" | tail -n 3
if [ -f "$OUT/wedge-test.mp4" ]; then ls -lh "$OUT/wedge-test.mp4" | awk '{print "mp4:", $5}'; else echo "mp4: none"; fi
echo "done $(date -Is) -> $OUT"
