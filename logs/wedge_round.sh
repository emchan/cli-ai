#!/usr/bin/env bash
# One wedge-repro round INSIDE the cli-ai container (called by wedge_loop.sh).
# Sharper-trigger variant (2026-12-18): forces the SIGKILL child-kill phase
# in-container (AMD_GPU_TESTER_FORCE_KILL=1) and trims the in-process hold
# to 4 GiB so concurrent budgets fit GTT: 4 (in-process) + 16 (child) +
# 8 (step transient) = 28 of 29.3 GiB.
set -u
cd /work
PY=/work/build-gfx1103/torch-venv/bin/python
i="${1:-1}"
AMD_GPU_TESTER_FORCE_KILL=1 \
$PY platform/benchmark/tester/amd_gpu_tester.py --gen-hold-gb 4 --gen-steps 50 --gen-kill-delay 30 \
  --json-out "logs/wedge-loop-r$i.json" 2>&1 |
  grep -E 'PASS|FAIL|SKIP|SUMMARY|OutOfMemory|wedge|kill phase|Error'
