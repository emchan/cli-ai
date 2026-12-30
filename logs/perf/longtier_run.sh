#!/usr/bin/env bash
GPU_CARD="${GPU_CARD:-$(for d in /sys/class/drm/card[0-9]*/device; do [ "$(basename "$(readlink -f "$d/driver")")" = amdgpu ] && basename "$(dirname "$d")" && break; done)}"
# Generic long-tier runner (2026-12-21): same pattern as
# logs/crashdumps/trial_wedge_capture.sh but with VARIABLE CLI args and a
# configurable stop condition, because the long-tier items need things the
# step-6 harness hardcodes:
#   - 2-section runs (--seconds 2.0 -> 2 latent sections)
#   - full-to-completion runs (TeaCache full-run, structural timing)
#   - different latent-window sizes
#
# Usage:
#   EXTRA_ENV="K=V ..." PRESERVATION=20 STOP_AT="Sampling 6/25" \
#     ARGS="--seconds 2.0" bash logs/perf/longtier_run.sh <label>
#   STOP_AT=complete  -> run until the process exits (produce the mp4)
#   STOP_AT (default) -> "Sampling 6/25" like the era step-6 methodology
#
# Into logs/perf/trials/longtier-<label>/: wedge-test.log, amd-perf.csv,
# journal/dmesg tails, watcher.log (devcoredump poll).
set -u
LABEL="${1:?usage: longtier_run.sh <label>}"
PRESERVATION="${PRESERVATION:-20}"
STOP_AT="${STOP_AT:-Sampling 6/25}"
ARGS="${ARGS:-}"
IMAGE="${IMAGE:-/work/beach.png}"
EXTRA_ENV="${EXTRA_ENV:-}"
# DETAIL=1: AMD mirror of logs/perf/longtier_run_cuda.sh's DETAIL mode (the
# RTX 3060 "-3 keeper" trace set, see learnings/RTX3060.md): filtered strace
# (syscalls) via FIFO -> gzip -1, LD_PRELOAD hip_trace_shim.so (HIP library
# calls without ptrace, coexists with strace), early /proc/<pid>/maps, a
# timed ltrace attach attempt during sampling (expected to hit the one-tracer-
# per-tracee EPERM while strace runs - kept as labelled evidence), and a
# best-effort perf attempt (perf_event_paranoid may block it).
DETAIL="${DETAIL:-0}"
LTRACE_WINDOW_S="${LTRACE_WINDOW_S:-120}"
REPO="$PWD"
OUT="$REPO/logs/perf/trials/longtier-$LABEL"
mkdir -p "$OUT"
LOG=$OUT/wedge-test.log

# GPU exclusivity pre-flight (see 2026-12-20 orphan lesson).
if podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py'" >/dev/null 2>&1; then
  echo "ABORT: another framepack-cli is already running - refusing to start"
  exit 1
fi

RESETS_BEFORE=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
GTT_BEFORE=$(cat /sys/class/drm/${GPU_CARD}/device/mem_info_gtt_used 2>/dev/null || echo 0)
START_TS=$(date -Is)
echo "=== longtier $LABEL start $START_TS pres=$PRESERVATION stop=[$STOP_AT] args=[$ARGS] extra=[$EXTRA_ENV] resets_before=$RESETS_BEFORE gtt_before=$GTT_BEFORE out=$OUT"

# DETAIL=1 instrumentation setup (mirrors longtier_run_cuda.sh):
TRACE_PREFIX=""
COUT="/work/${OUT#"$REPO"/}"   # in-container path of the trial dir (repo is bind-mounted at /work)
if [ "$DETAIL" = "1" ]; then
  # (Re)build the HIP library-call shim from source so it is never stale.
  podman exec cli-ai bash -lc 'gcc -shared -fPIC -O2 -o /work/build-gfx1103/hip_trace_shim.so /work/platform/benchmark/hip_trace_shim.c -ldl' \
    || { echo "ABORT: hip_trace_shim.so build failed"; exit 1; }
  # HIP library-call shim (LD_PRELOAD, no ptrace): interposes the hip* runtime
  # entry points libtorch_hip.so imports (symbol-versioned @hip_4.2+; unversioned
  # preload exports satisfy those refs - verified 2026-12-30).
  EXTRA_ENV="$EXTRA_ENV LD_PRELOAD=/work/build-gfx1103/hip_trace_shim.so HIP_TRACE_LOG=$COUT/hip-libcalls.log"
  # Filtered strace (same syscall classes as the 3060 -3 run) -> FIFO -> gzip -1.
  # Never gzip/rm a live-traced log; compress on the way (2026-12-26 lesson).
  TRACE_PREFIX="strace -f -tt -T -yy -s 128 -e trace=ioctl,mmap,munmap,mprotect,brk,openat,close,futex,clone,clone3,read,pread64,write,pwrite64,lseek,execve,fork,vfork,wait4,poll,ppoll,sched_yield -o $COUT/strace.fifo"
  podman exec cli-ai bash -lc "rm -f $COUT/strace.fifo $COUT/strace.log.gz; mkfifo $COUT/strace.fifo; setsid bash -c 'gzip -1 -c < $COUT/strace.fifo > $COUT/strace.log.gz' >/dev/null 2>&1 < /dev/null &" || echo "WARN: strace fifo/gzip feeder failed to start"
  echo "=== DETAIL=1 strace=[$TRACE_PREFIX] -> gzip -1 -> $COUT/strace.log.gz; shim HIP_TRACE_LOG=$COUT/hip-libcalls.log ltrace_window=${LTRACE_WINDOW_S}s"
fi

# 1) devcoredump watcher.
(
  END=$(( $(date +%s) + 7200 ))
  while [ "$(date +%s)" -lt "$END" ]; do
    for d in /sys/class/drm/card*/device/devcoredump/data; do
      if [ -e "$d" ]; then
        sudo -n cat "$d" > "$OUT/devcd.bin" 2>/dev/null
        sz=$(stat -c%s "$OUT/devcd.bin" 2>/dev/null || echo 0)
        if [ "$sz" -gt 100000 ]; then echo "$(date -Is) captured size=$sz" > "$OUT/watcher.log"; exit 0; fi
        rm -f "$OUT/devcd.bin"
      fi
    done
    sleep 2
  done
  echo "watcher timeout no capture" > "$OUT/watcher.log"
) &
WPID=$!

# 2) the run, in-container (built stack lives in /work there)
COUT="/work/${OUT#"$REPO"/}"
# shellcheck disable=SC2086
setsid ./cli-ai-podman.sh env \
  FRAMEPACK_MEMSTATS_LOG=1 CLI_AI_SKIP_VENV=1 FRAMEPACK_CLI_SKIP_VENV=1 \
  HSA_OVERRIDE_GFX_VERSION=11.0.3 \
  $EXTRA_ENV \
  ROCM_PATH=/opt/rocm \
  LD_LIBRARY_PATH=/work/build-gfx1103/install/lib:/work/build-gfx1103/src/pytorch/build/lib:/opt/rocm/lib \
  $TRACE_PREFIX \
  /work/build-gfx1103/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py \
  $IMAGE "big waves crashing before a storm" \
  --gpu-memory-preservation "$PRESERVATION" --quantization int4 --seed 31337 \
  $ARGS \
  --output "$COUT/wedge-test.mp4" > "$LOG" 2>&1 &
PID=$!

# 3) perf recorder sidecar.
bash platform/benchmark/record-amd-perf.sh 5 0 "$OUT/amd-perf.csv" $PID > "$OUT/recorder.out" 2>&1 &
RPID=$!

# 3b) DETAIL instrumentation (mirrors longtier_run_cuda.sh): early /proc maps
# snapshot, a timed ltrace attach attempt during sampling, best-effort perf.
if [ "$DETAIL" = "1" ]; then
  echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null)" > "$OUT/perf-attempt.log"
  podman exec cli-ai bash -lc 'command -v perf >/dev/null 2>&1 && perf stat -e task-clock,cycles,instructions,context-switches,cpu-migrations,page-faults -- sleep 0.2' >> "$OUT/perf-attempt.log" 2>&1 || true
  echo "perf attempts done (hardware events blocked if paranoid>=2)" >> "$OUT/perf-attempt.log"
  (
    sleep 20
    podman exec cli-ai bash -lc "cat /proc/\$(pgrep -f '^/work/build-gfx1103/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py ' | head -1)/maps" > "$OUT/proc-maps-early.txt" 2>/dev/null || true
    # Wait for sampling to start, then attempt a bounded ltrace window. NOTE:
    # one ptrace tracer per tracee - while strace follows the python process this
    # attach fails with EPERM (same as the 3060 -3 run, learnings/RTX3060.md);
    # the attempt + output is kept as labelled evidence.
    for _i in $(seq 1 900); do
      grep -q "Sampling 1/" "$LOG" 2>/dev/null && break
      sleep 2
    done
    _pid="$(podman exec cli-ai pgrep -f '^/work/build-gfx1103/torch-venv/bin/python -u /work/packages/framepack/framepack-cli.py ' | head -1 || true)"
    echo "ltrace attach container_pid=$_pid window=${LTRACE_WINDOW_S}s" > "$OUT/ltrace-window.out"
    if [ -n "${_pid:-}" ]; then
      podman exec cli-ai bash -lc "timeout ${LTRACE_WINDOW_S} ltrace -f -p ${_pid} -e 'malloc+free+calloc+realloc+memcpy+memset+memmove+memcmp+strlen+strcmp+open+openat+fopen64+dlopen+dlsym+pthread_create+pthread_mutex_lock+pthread_mutex_unlock+pthread_cond_wait+pthread_cond_timedwait' -tt -T -o $COUT/ltrace-window.log" >> "$OUT/ltrace-window.out" 2>&1 || true
    fi
    echo "ltrace window done" >> "$OUT/ltrace-window.out"
  ) &
  echo "=== DETAIL watcher pid=$! ltrace_window=${LTRACE_WINDOW_S}s"
fi

# 4) stop condition
if [ "$STOP_AT" = "complete" ]; then
  wait "$PID"
  RC=$?
  echo "=== process exited rc=$RC (complete mode)"
else
  for i in $(seq 1 2160); do   # up to 720 min for long runs
    grep -q "$STOP_AT" "$LOG" 2>/dev/null && { echo "=== reached [$STOP_AT]"; break; }
    grep -q "AcceleratorError" "$LOG" 2>/dev/null && { echo "=== wedge detected"; sleep 5; break; }
    kill -0 $PID 2>/dev/null || { echo "=== process died"; break; }
    sleep 2
  done
fi

# 5) kill the trial for real: process group + in-container, then wait.
kill -TERM -- "-$PID" 2>/dev/null || kill -TERM $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -TERM -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
sleep 5
kill -9 -- "-$PID" 2>/dev/null || kill -9 $PID 2>/dev/null || true
podman exec cli-ai bash -c "pkill -9 -f 'framepack-cli[.]py .*wedge-test.mp4'" 2>/dev/null || true
for i in $(seq 1 15); do
  podman exec cli-ai bash -c "pgrep -f 'framepack-cli[.]py .*wedge-test.mp4'" >/dev/null 2>&1 && sleep 2 || break
done
sleep 10
kill $WPID $RPID 2>/dev/null || true

# 6) evidence
journalctl -b -k --no-pager 2>/dev/null | tail -n 80 > "$OUT/journal-tail80.log" || true
sudo -n dmesg > "$OUT/dmesg.log" 2>/dev/null || true
RESETS_AFTER=$(journalctl -b -k --no-pager 2>/dev/null | grep -cE "GPU reset\(" || true)
echo "resets_delta=$((RESETS_AFTER-RESETS_BEFORE)) (before=$RESETS_BEFORE after=$RESETS_AFTER)"
echo "last memstats:"; grep "\[memstats\]" "$LOG" | tail -n 3
if [ -f "$OUT/wedge-test.mp4" ]; then ls -lh "$OUT/wedge-test.mp4" | awk '{print "mp4:", $5}'; else echo "mp4: none"; fi

# 7) DETAIL evidence (mirrors the 3060 -3 trace set; see learnings/RTX3060.md)
if [ "$DETAIL" = "1" ]; then
  podman exec cli-ai bash -lc 'rocm-smi --showproductname --showuse --showmemuse --showpower --showclocks 2>/dev/null || rocm-smi 2>/dev/null' > "$OUT/rocm-smi.log" 2>&1 || true
  lsmod 2>/dev/null | grep -iE "amdgpu|kfd" > "$OUT/amdgpu-modules.txt" || true
  podman exec cli-ai bash -lc 'L=$(/work/build-gfx1103/torch-venv/bin/python -c "import torch,os;print(os.path.join(os.path.dirname(torch.__file__),\"lib\"))" 2>/dev/null); ldd "$L/libtorch_hip.so" 2>&1 | head -30; echo ---; ls "$L" 2>/dev/null | head -40; echo ---; cat /sys/module/amdgpu/version /sys/module/amdgpu/srcversion 2>/dev/null' > "$OUT/ldd-torch-libs.txt" 2>&1 || true
  {
    echo "strace.log.gz bytes=$(stat -c%s "$OUT/strace.log.gz" 2>/dev/null || echo 0) lines=$(zgrep -c . "$OUT/strace.log.gz" 2>/dev/null || echo 0)"
    echo "hip-libcalls.log bytes=$(stat -c%s "$OUT/hip-libcalls.log" 2>/dev/null || echo 0) lines=$(wc -l < "$OUT/hip-libcalls.log" 2>/dev/null || echo 0)"
    echo "ltrace-window.log bytes=$(stat -c%s "$OUT/ltrace-window.log" 2>/dev/null || echo 0)"
    echo "proc-maps-early.txt bytes=$(stat -c%s "$OUT/proc-maps-early.txt" 2>/dev/null || echo 0)"
  } > "$OUT/detail-artifacts.txt" 2>&1
  {
    echo "label=$LABEL start=$START_TS end=$(date -Is) rc=${RC:-na}"
    echo "hw=AMD780M (gfx1103, ROCm)"
    echo "git=$(git rev-parse HEAD 2>/dev/null)"
    echo "kernel=$(uname -r)"
    echo "amdgpu=$(cat /sys/module/amdgpu/version 2>/dev/null) srcversion=$(cat /sys/module/amdgpu/srcversion 2>/dev/null)"
    echo "torch=$(podman exec cli-ai /work/build-gfx1103/torch-venv/bin/python -c 'import torch;print(torch.__version__)' 2>/dev/null)"
    echo "python=$(podman exec cli-ai /work/build-gfx1103/torch-venv/bin/python -V 2>&1)"
    echo "extra_env=$EXTRA_ENV"
    echo "args=$ARGS preservation=$PRESERVATION seed=31337"
    echo "detail=1: filtered strace(FIFO->gzip -1) + hip_trace_shim.so(LD_PRELOAD) + ltrace attempt + perf attempt"
    cat "$OUT/detail-artifacts.txt" 2>/dev/null
  } > "$OUT/profile-meta.txt" 2>&1
  echo "=== DETAIL evidence written: $(ls "$OUT" | tr '\n' ' ')"
fi
echo "done $(date -Is) -> $OUT"
