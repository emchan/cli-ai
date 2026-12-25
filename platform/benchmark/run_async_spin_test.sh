#!/usr/bin/env bash
# Test whether the ROCr 7.2.x AsyncEventsLoop busy-spin class (rocm-systems#7860,
# TheRock#9283) manifests on this stack: after GPU work, does any runtime thread
# pin a core? Does HSA_TOOLS_DISABLE_REGISTER=1 change it? Does torch-profiler
# (rocprofiler-sdk registration) trigger it?
# Usage: run_async_spin_test.sh [SECONDS]
set -u
SECS="${1:-12}"
podman exec -i cli-ai bash -lc '
SECS='"$SECS"'
PY=/work/build-gfx1103/torch-venv/bin/python3
cat > /tmp/spin_work.py << "EOF"
import sys, time, os
mode = sys.argv[1]
import torch
x = torch.randn(4096, 4096, device="cuda")
if mode == "prof":
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        y = (x @ x).sum().item()
        torch.cuda.synchronize()
else:
    y = (x @ x).sum().item()
    torch.cuda.synchronize()
print("PID", os.getpid(), flush=True)
# check loaded tool libs
maps = open("/proc/self/maps").read()
for lib in ("rocprofiler", "roctracer", "hsa-runtime"):
    print("LOADED", lib, lib in maps, flush=True)
time.sleep(int(os.environ.get("SECS", "10")))
EOF
run_case() {
  local name="$1"; shift
  env "$@" $PY /tmp/spin_work.py "${CASE_MODE:-plain}" > /tmp/spin-$name.log 2>&1 &
  local pid=$!
  sleep 4
  # sample per-thread CPU over 3s
  local t0 t1
  declare -A u0
  for t in /proc/$pid/task/*; do
    tid=$(basename $t)
    u0[$tid]=$(awk "{print \$14+\$15}" $t/stat 2>/dev/null || echo 0)
  done
  sleep 3
  local hot=0 total=0
  for t in /proc/$pid/task/*; do
    tid=$(basename $t)
    u1=$(awk "{print \$14+\$15}" $t/stat 2>/dev/null || echo 0)
    d=$(( u1 - ${u0[$tid]:-0} ))
    total=$(( total + d ))
    # jiffies delta over ~3s; 100 jiffies/s per core => d>250 means >80% of a core... use 300 threshold
    [ $d -gt 200 ] && hot=$(( hot + 1 ))
  done
  wait $pid 2>/dev/null
  local rc=$?
  echo "CASE $name env=[$*] hot_threads(>66%core)=${hot} total_jiffies=${total} rc=${rc}"
  grep -E "^LOADED" /tmp/spin-$name.log | head -3
}
CASE_MODE=plain run_case base
CASE_MODE=plain run_case tools0 HSA_TOOLS_DISABLE_REGISTER=1
CASE_MODE=plain run_case sdma0 HSA_ENABLE_SDMA=0
CASE_MODE=plain run_case queues1 GPU_MAX_HW_QUEUES=1
CASE_MODE=prof run_case prof-base
CASE_MODE=prof run_case prof-tools0 HSA_TOOLS_DISABLE_REGISTER=1
' 2>&1 | grep -E "^CASE|^LOADED"
