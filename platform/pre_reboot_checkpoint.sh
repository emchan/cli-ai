#!/usr/bin/env bash
# Pre-reboot checkpoint: preserve debug state off-host BEFORE any reboot.
#
# Rule (GFX1103.md): doc update + commit + push MUST run before each
# reboot, so kernel experiments never lose their debug state with the
# machine. This script:
#   1. Appends a dated snapshot to learnings/GFX1103.md (kernel, uptime,
#      GPU reset count this boot, demo supervisor tail, devcoredump
#      captures, recent commits).
#   2. Commits all tracked changes (git add -u) plus learnings/GFX1103.md.
#   3. Pushes the current branch to origin.
#   4. Only with --reboot: reboots, and only if the push succeeded.
#
# Usage:
#   bash platform/pre_reboot_checkpoint.sh            # checkpoint only
#   bash platform/pre_reboot_checkpoint.sh --reboot   # checkpoint, then reboot
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
BRANCH="$(git branch --show-current)"
[[ -n "$BRANCH" ]] || { echo "error: detached HEAD; push manually first" >&2; exit 1; }

SNAP="$(mktemp)"
{
  echo
  echo "## Pre-reboot checkpoint $(date '+%Y-%m-%d %H:%M %Z')"
  echo
  # Redact identifiers before they reach the (public) repo: disk UUIDs,
  # tailnet/CGNAT IPs, MAC addresses.
  echo "- kernel: \`$(uname -r)\`  cmdline: \`$(cat /proc/cmdline | sed -E 's/UUID=[0-9a-f-]+/UUID=<redacted>/g; s/\b100\.[0-9]{1,3}(\.[0-9]{1,3}){2}\b/<tailnet-ip>/g; s/([0-9a-f]{2}:){5}[0-9a-f]{2}/<mac>/g')\`"
  echo "- uptime: $(uptime -p 2>/dev/null || uptime)"
  echo "- GPU resets this boot: $(journalctl -b -k --no-pager 2>/dev/null | grep -c 'GPU reset(' || true)"
  echo "- recent commits:"
  git log --oneline -3 | sed 's/^/  - /'
  if [[ -f logs/demo-reboot-supervisor.log ]]; then
    echo "- demo supervisor (last 3 lines):"
    tail -n 3 logs/demo-reboot-supervisor.log | sed 's/^/  - /'
  fi
  if [[ -s logs/gpu-crash/devcd-captures.log ]]; then
    echo "- devcoredump captures:"
    tail -n 5 logs/gpu-crash/devcd-captures.log | sed 's/^/  - /'
  else
    echo "- devcoredump captures: none yet"
  fi
  echo "- untracked-but-important (not committed): build-gfx1103/ trees, venvs,"
  echo "  patched .so binaries, kernel sources, logs/, framepack-gen-checkpoints/,"
  echo "  framepack-quant-cache/ — see platform/patches/ + learnings/GFX1103.md to rebuild."
} >> learnings/GFX1103.md
rm -f "$SNAP"

git add -u
git add learnings/GFX1103.md
# Secret gate: refuse to commit/push anything matching credential patterns
# (repo is PUBLIC). Patterns are value-shaped, not variable names.
if git diff --cached -U0 | grep -E "^\+.*(BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|github_pat_|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|xox[bpas]-)" ; then
  echo "error: staged diff contains a credential-shaped string; refusing to push" >&2
  exit 1
fi
if git diff --cached --quiet; then
  echo "no tracked changes to commit (doc snapshot may be identical)"
else
  git commit -m "GFX1103: pre-reboot checkpoint $(date '+%Y-%m-%d %H:%M')

Auto-snapshot by platform/pre_reboot_checkpoint.sh: kernel, reset
count this boot, supervisor/devcoredump state. Rule: doc update +
commit + push before every reboot."
fi

echo "pushing $BRANCH..."
git push origin "$BRANCH"
echo "pushed: $(git rev-parse --short HEAD) on origin/$BRANCH"

if [[ "${1:-}" == "--reboot" ]]; then
  echo "checkpoint pushed OK; rebooting..."
  sync
  sudo -n systemctl reboot || sudo -n reboot
else
  echo "checkpoint done (no reboot requested; pass --reboot to reboot after push)"
fi
