#!/usr/bin/env bash
# Unattended post-demo test chain (2026-12-21).
#
# Started by the systemd USER service `postdemo-tests.service` on the boot
# that follows the demo (that reboot is what activates the patched amdgpu.ko
# installed before the demo ended). Runs while the session/server is down, so
# the multi-hour steps are not lost to an OpenCode restart.
#
#   step 1/3  verify patched amdgpu (platform/verify_patched_amdgpu.sh)
#             -> abort the whole chain if its GATEs fail (RC!=0)
#   step 2/3  AOTriton tuning build (container, GPU, ~5-6 h)
#   step 3/3  long-tier short battery (vae-resident, window13, window7)
#             (its own 40 GiB GTT skip-rule protects against tuning-build leaks)
#
# STOPS before the attended steps: md5-swap bench_tuned_prod_shapes.py
# (restore gate md5 3eb993e17be61af0a765e67d755d3d78) and MODE=all TeaCache
# full-run PSNR vs logs/perf/era-final-demo-20261219.mp4.
#
# Marker logs/.postdemo-chain.done makes the service ConditionPathExists skip
# it on every later boot.
set -uo pipefail
REPO=/home/opencode/cli-ai
LOG="$REPO/logs/postdemo-tests.log"
mkdir -p "$REPO/logs"
exec > >(tee -a "$LOG") 2>&1
cd "$REPO" || exit 1

say() { echo "[$(date -Is)] $*"; }
trap 'say "CHAIN EXIT rc=$? line=$LINENO"' EXIT

# Dry-run (POSTDEMO_DRYRUN=1): prove the service->script->tee wiring fires
# without touching GPU/marker. Used by the pre-reboot wiring test.
if [ "${POSTDEMO_DRYRUN:-}" = "1" ]; then
  say "DRYRUN: would run: 1) platform/verify_patched_amdgpu.sh 2) tuning build 3) longtier short battery"
  exit 0
fi

say "=== post-demo chain START (kernel $(uname -r), marker absent) ==="

say "step 1/3: verify patched amdgpu"
if ! bash platform/verify_patched_amdgpu.sh; then
  say "ABORT: amdgpu verification failed (reboot did not activate 44AF80E1, or module mismatch)"
  say "revert path: bash platform/install_patched_amdgpu.sh --revert && reboot"
  exit 1
fi
say "step 1/3 OK"

say "step 2/3: AOTriton tuning build in container (~5-6 h, GPU)"
if ! ./cli-ai-podman.sh bash -lc 'bash platform/build_aotriton_tuning.sh'; then
  say "ABORT: tuning build failed (see output above; configure cache may still be warm)"
  exit 1
fi
ls -lh build-gfx1103/install-tuning/lib/libaotriton_v2.so* 2>/dev/null || say "WARN: tuned lib listing failed"
say "step 2/3 OK"

say "step 3/3: long-tier short battery (vae-resident, window13, window7)"
bash logs/perf/longtier_battery.sh
LT_RC=$?
say "step 3/3 longtier rc=$LT_RC"

say "=== post-demo chain DONE (attended next: md5-swap bench_tuned_prod_shapes.py"
say "    restore md5 3eb993e17be61af0a765e67d755d3d78; then MODE=all + mp4_psnr.py) ==="
touch "$REPO/logs/.postdemo-chain.done"
