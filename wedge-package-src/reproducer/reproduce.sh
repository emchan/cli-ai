#!/usr/bin/env bash
# Run FramePack --test (dummy random weights, no downloads) N times and count GPU crashes.
# Needs: PY (torch build for gfx1103), FRAMEPACK_CLI (framepack-cli.py), IMAGE (384 px PNG).
# Wedged firmware: "unspecified launch failure" plus "MES failed ... REMOVE_QUEUE" in the kernel log.
set -u
: "${PY:?set PY}" "${FRAMEPACK_CLI:?set FRAMEPACK_CLI}" "${IMAGE:?set IMAGE}"
N=${ATTEMPTS:-5}
OUT=$(mktemp -d /tmp/gfx1103-repro.XXXX)
crashes=0
for i in $(seq "$N"); do
  HSA_OVERRIDE_GFX_VERSION=11.0.3 FRAMEPACK_CLI_SKIP_VENV=1 \
    "$PY" -u "$FRAMEPACK_CLI" --test --output "$OUT/$i.mp4" "$IMAGE" "wedge repro $i" > "$OUT/$i.log" 2>&1
  grep -q 'unspecified launch failure' "$OUT/$i.log" && crashes=$((crashes + 1))
done
for f in me mec mes_2 pfp; do
  echo "gc_11_0_1_$f $(zstd -dc /lib/firmware/amdgpu/gc_11_0_1_$f.bin.zst | sha256sum | cut -c1-8)"
done
echo "crashes=$crashes/$N  logs=$OUT"
journalctl -b -k --no-pager | grep -E 'MES failed|GPU reset begin' | tail -5
