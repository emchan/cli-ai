#!/usr/bin/env bash
# Identify the busy-spinning thread(s) after GPU work on this ROCm 7.2 stack:
# thread names (comm), kernel stacks (wchan/stack), and whether the spin is
# present in a plain torch process. Usage: identify_spin_threads.sh [SECS]
set -u
SECS="${1:-15}"
podman exec -i cli-ai bash -lc '
SECS='"$SECS"'
PY=/work/build-gfx1103/torch-venv/bin/python3
cat > /tmp/spin_ident.py << "EOF"
import os, time
import torch
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
y = (x @ x).sum().item()
torch.cuda.synchronize()
print("PID", os.getpid(), flush=True)
time.sleep(int(os.environ.get("SECS", "15")))
EOF
$PY /tmp/spin_ident.py > /tmp/spin-ident.log 2>&1 &
BG=$!
sleep 5
PID=$(awk "{print \$2}" /tmp/spin-ident.log 2>/dev/null || true)
[ -z "$PID" ] && PID=$BG
echo "target pid=$PID"
# sample per-thread CPU over 4s, print identity of hot threads
declare -A u0
for t in /proc/$PID/task/*; do
  tid=$(basename "$t")
  u0[$tid]=$(awk "{print \$14+\$15}" "$t/stat" 2>/dev/null || echo 0)
done
sleep 4
for t in /proc/$PID/task/*; do
  tid=$(basename "$t")
  u1=$(awk "{print \$14+\$15}" "$t/stat" 2>/dev/null || echo 0)
  d=$(( u1 - ${u0[$tid]:-0} ))
  comm=$(cat "$t/comm" 2>/dev/null || echo "?")
  wchan=$(cat "$t/wchan" 2>/dev/null || echo "?")
  kstack=$(cat "$t/stack" 2>/dev/null | head -3 | tr "\n" "|" || echo "?")
  [ "$d" -gt 50 ] && echo "HOT tid=$tid comm=$comm jiffies_delta=$d wchan=$wchan kstack=$kstack"
done
echo "--- all threads:"
for t in /proc/$PID/task/*; do
  tid=$(basename "$t")
  comm=$(cat "$t/comm" 2>/dev/null || echo "?")
  echo "  tid=$tid comm=$comm"
done
wait $BG 2>/dev/null
echo "ident rc=$?"
' 2>&1 | grep -vE "^\s*$"
