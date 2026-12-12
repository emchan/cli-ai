#!/usr/bin/env bash
# Install/update the OpenCode server as a systemd service that starts
# automatically at boot, in REMOTE mode (bound to all interfaces by
# default so it can be reached from other machines on the LAN).
#
#   sudo bash platform/install-opencode-service.sh [options]
#
# Options:
#   --user USER        OS user to run the service as (default: $SUDO_USER or $USER)
#   --hostname ADDR    Bind address (default: 0.0.0.0 = all interfaces / remote mode;
#                      use 127.0.0.1 for local-only)
#   --port PORT        Listen port (default: 4096)
#   --cors ORIGIN      Extra allowed CORS origin, repeatable
#   --password PASS    Set OPENCODE_SERVER_PASSWORD/USERNAME env for the service
#                      (NOTE: verified 2026-12-12 that opencode v2.5.1 does NOT
#                      enforce this on API endpoints — treat the server as
#                      unauthenticated regardless; see warning below)
#   --binary PATH      opencode binary (default: auto-detect ~/.opencode/bin/opencode)
#   --dry-run          Print the unit/env that would be written; no root needed
#   --uninstall        Disable and remove the service + env file
#
# Security warning: with --hostname 0.0.0.0 anyone on the LAN can reach
# this server and drive the agent (including shell commands) with no
# authentication in this build. Prefer a trusted LAN/VPN (e.g. Tailscale)
# or an SSH tunnel (-L 4096:127.0.0.1:4096 host) with --hostname 127.0.0.1.
set -euo pipefail

SVC_NAME="opencode.service"
UNIT_PATH="/etc/systemd/system/${SVC_NAME}"
ENV_DIR="/etc/opencode"
ENV_PATH="${ENV_DIR}/opencode.env"

RUN_USER="${SUDO_USER:-${USER:-}}"
HOSTNAME_BIND="0.0.0.0"
PORT="4096"
CORS_ORIGINS=()
PASSWORD=""
BINARY=""
DRY_RUN=0
UNINSTALL=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) RUN_USER="$2"; shift 2 ;;
    --hostname) HOSTNAME_BIND="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --cors) CORS_ORIGINS+=("$2"); shift 2 ;;
    --password) PASSWORD="$2"; shift 2 ;;
    --binary) BINARY="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --uninstall) UNINSTALL=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "error: unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ $DRY_RUN -ne 1 && $EUID -ne 0 ]]; then
  echo "error: must run as root: sudo $0 $*" >&2
  exit 1
fi

# --- resolve user / home / binary -------------------------------------------
if [[ -z "$RUN_USER" ]]; then
  echo "error: could not determine target user; pass --user USER" >&2; exit 1
fi
if ! id "$RUN_USER" >/dev/null 2>&1; then
  echo "error: user '$RUN_USER' does not exist" >&2; exit 1
fi
USER_HOME="$(getent passwd "$RUN_USER" | cut -d: -f6)"
USER_GROUP="$(id -gn "$RUN_USER")"
if [[ -z "$BINARY" ]]; then
  for cand in "${USER_HOME}/.opencode/bin/opencode" "$(command -v opencode 2>/dev/null || true)"; do
    if [[ -n "$cand" && -x "$cand" ]]; then BINARY="$cand"; break; fi
  done
fi
if [[ -z "$BINARY" || ! -x "$BINARY" ]]; then
  echo "error: opencode binary not found/executable (tried ${USER_HOME}/.opencode/bin/opencode); pass --binary PATH" >&2
  exit 1
fi
if ! [[ "$PORT" =~ ^[0-9]+$ ]] || (( PORT < 1 || PORT > 65535 )); then
  echo "error: invalid --port '$PORT'" >&2; exit 1
fi

# --- uninstall ---------------------------------------------------------------
if [[ $UNINSTALL -eq 1 ]]; then
  systemctl disable --now "${SVC_NAME}" 2>/dev/null || true
  rm -f "${UNIT_PATH}"
  echo "removed ${UNIT_PATH} (env file ${ENV_PATH} left in place; rm it manually if unwanted)"
  systemctl daemon-reload
  echo "opencode service uninstalled"
  exit 0
fi

# --- build unit + env ---------------------------------------------------------
EXEC_START="${BINARY} serve --hostname ${HOSTNAME_BIND} --port ${PORT}"
for origin in "${CORS_ORIGINS[@]:-}"; do
  [[ -n "$origin" ]] && EXEC_START+=" --cors ${origin}"
done

UNIT="$(cat <<EOF
[Unit]
Description=OpenCode Server (v2 API / web, remote mode)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${USER_GROUP}
WorkingDirectory=${USER_HOME}
Environment=HOME=${USER_HOME}
EnvironmentFile=-${ENV_PATH}
ExecStart=${EXEC_START}
Restart=on-failure
RestartSec=3
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF
)"

ENV_CONTENT=""
if [[ -n "$PASSWORD" ]]; then
  ENV_CONTENT="$(printf 'OPENCODE_SERVER_USERNAME=opencode\nOPENCODE_SERVER_PASSWORD=%s\n' "$PASSWORD")"
fi

if [[ $DRY_RUN -eq 1 ]]; then
  echo "=== ${UNIT_PATH} (dry-run) ==="
  echo "${UNIT}"
  if [[ -n "$ENV_CONTENT" ]]; then
    echo "=== ${ENV_PATH} (dry-run, would be mode 0600) ==="
    echo "${ENV_CONTENT}"
  fi
  echo "=== would run: systemctl daemon-reload && systemctl enable --now ${SVC_NAME}"
  exit 0
fi

# --- install ------------------------------------------------------------------
if [[ -f "${UNIT_PATH}" ]]; then
  cp -a "${UNIT_PATH}" "${UNIT_PATH}.bak.$(date +%Y%m%d-%H%M%S)"
  echo "backed up existing ${UNIT_PATH}"
fi
printf '%s\n' "${UNIT}" > "${UNIT_PATH}"
chmod 644 "${UNIT_PATH}"

if [[ -n "$ENV_CONTENT" ]]; then
  mkdir -p "${ENV_DIR}"
  ( umask 077; printf '%s\n' "${ENV_CONTENT}" > "${ENV_PATH}" )
  chmod 600 "${ENV_PATH}"
  echo "wrote ${ENV_PATH} (0600) with OPENCODE_SERVER_* (note: may not be enforced by this build)"
fi

if command -v systemd-analyze >/dev/null 2>&1; then
  systemd-analyze verify "${UNIT_PATH}" 2>&1 | grep -v "^$" || true
fi
systemctl daemon-reload
systemctl enable --now "${SVC_NAME}"
sleep 1
systemctl --no-pager --lines=5 status "${SVC_NAME}" || true

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo
echo "opencode service installed (remote mode: bind ${HOSTNAME_BIND}:${PORT})"
echo "  local:  http://127.0.0.1:${PORT}"
[[ -n "$LAN_IP" && "$HOSTNAME_BIND" != "127.0.0.1" ]] && echo "  remote: http://${LAN_IP}:${PORT}  (anyone on this LAN can connect)"
if [[ "$HOSTNAME_BIND" != "127.0.0.1" && "$HOSTNAME_BIND" != "::1" ]]; then
  echo "WARNING: no working authentication in opencode v2.5.1 (verified 2026-12-12:"
  echo "  OPENCODE_SERVER_PASSWORD is ignored; /session etc. return 200 unauthenticated)."
  echo "  Anyone who can reach this port can drive the agent, including shell commands."
  echo "  Prefer Tailscale/VPN, a firewall rule, --hostname 127.0.0.1 + SSH tunnel, or --cors restrictions."
fi
echo "logs: journalctl -u ${SVC_NAME} -f"
