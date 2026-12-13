#!/usr/bin/env bash
# Install/update the OpenCode server as a systemd service that starts
# automatically at boot. Default bind is localhost only (127.0.0.1);
# for remote access use Tailscale: re-run with --hostname <tailscale-ip>
# (binds only on the tailnet interface, not the LAN), e.g.:
#   sudo bash platform/install_opencode_service.sh --hostname "$(tailscale ip -4 | head -1)"
#
#   sudo bash platform/install_opencode_service.sh [options]
#
# Options:
#   --user USER        OS user to run the service as (default: $SUDO_USER or $USER)
#   --hostname ADDR    Bind address (default: 0.0.0.0 = all interfaces / remote mode;
#                      use 127.0.0.1 for local-only)
#   --port PORT        Listen port (default: 4096)
#   --cors ORIGIN      Extra allowed CORS origin, repeatable
#   --password PASS    Set OPENCODE_SERVER_PASSWORD/USERNAME env for the service
#                      Verified on v2.5.1: OPENCODE_PASSWORD enables HTTP
#                      Basic auth (user "opencode"); the *_SERVER_* name
#                      alone is ignored. See warning below.
#   --binary PATH      opencode binary (default: auto-detect ~/.opencode/bin/opencode)
#   --with-tailscale-serve  Also expose via Tailscale Serve (tailnet-only
#                      HTTP proxy to 127.0.0.1:PORT (HTTPS serve needs the
#                      Serve feature enabled in the tailnet admin console);
#                      config persists in
#                      tailscaled and autostarts with it at boot).
#                      Only with localhost bind. Requires tailscaled.
#   --dry-run          Print the unit/env that would be written; no root needed
#   --uninstall        Disable and remove the service + env file
#
# Security warning: binding beyond localhost/tailnet (e.g. 0.0.0.0)
# exposes this server to anyone who can reach the port, and this build
# has NO working authentication (see verified note below), so anyone
# reaching it can drive the agent including shell commands. Localhost
# + Tailscale binding (or an SSH tunnel) keeps it to your tailnet only.
set -euo pipefail

SVC_NAME="opencode.service"
UNIT_PATH="/etc/systemd/system/${SVC_NAME}"
ENV_DIR="/etc/opencode"
ENV_PATH="${ENV_DIR}/opencode.env"

RUN_USER="${SUDO_USER:-${USER:-}}"
HOSTNAME_BIND="127.0.0.1"
PORT="4096"
CORS_ORIGINS=()
PASSWORD=""
BINARY=""
BINARY_EXPLICIT=0
DRY_RUN=0
UNINSTALL=0
WITH_TS_SERVE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --user) RUN_USER="$2"; shift 2 ;;
    --hostname) HOSTNAME_BIND="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --cors) CORS_ORIGINS+=("$2"); shift 2 ;;
    --password) PASSWORD="$2"; shift 2 ;;
    --binary) BINARY="$2"; BINARY_EXPLICIT=1; shift 2 ;;
    --with-tailscale-serve) WITH_TS_SERVE=1; shift ;;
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
# Launch as if typed at the user's prompt: bash -c "opencode serve ..."
# (bare command name resolved via the service PATH below, which prepends
# ~/.opencode/bin — the same entry ~/.bashrc exports interactively.
# A plain bash -c under systemd would NOT source .bashrc, hence the
# explicit PATH Environment= in the unit.)
if [[ $BINARY_EXPLICIT -eq 1 ]]; then
  _oc_cmd="${BINARY}"
else
  _oc_cmd="opencode"
fi
OC_ARGS="serve --hostname ${HOSTNAME_BIND} --port ${PORT}"
for origin in "${CORS_ORIGINS[@]:-}"; do
  [[ -n "$origin" ]] && OC_ARGS+=" --cors ${origin}"
done
EXEC_START="/bin/bash -c \"${_oc_cmd} ${OC_ARGS}\""
SVC_PATH="${USER_HOME}/.opencode/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/snap/bin"

UNIT="$(cat <<EOF
[Unit]
Description=OpenCode Server (v2 API / web)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=${RUN_USER}
Group=${USER_GROUP}
WorkingDirectory=${USER_HOME}
Environment=HOME=${USER_HOME}
Environment=PATH=${SVC_PATH}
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
  # Verified on opencode v2.5.1: the server enforces HTTP Basic auth
  # (username "opencode") against OPENCODE_PASSWORD. The older
  # OPENCODE_SERVER_PASSWORD name alone is ignored for API auth.
  ENV_CONTENT="$(printf 'OPENCODE_PASSWORD=%s\nOPENCODE_SERVER_PASSWORD=%s\n' "$PASSWORD" "$PASSWORD")"
fi

if [[ $DRY_RUN -eq 1 ]]; then
  echo "=== ${UNIT_PATH} (dry-run) ==="
  echo "${UNIT}"
  if [[ -n "$ENV_CONTENT" ]]; then
    echo "=== ${ENV_PATH} (dry-run, would be mode 0600) ==="
    echo "${ENV_CONTENT}"
  fi
  echo "=== would run: systemctl daemon-reload && systemctl enable --now ${SVC_NAME}"
  if [[ $WITH_TS_SERVE -eq 1 ]]; then
    echo "=== would run: tailscale serve --bg --http=${PORT} http://127.0.0.1:${PORT}  (tailnet-only HTTP; WireGuard-encrypted, persists across reboot)"
  fi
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
  echo "wrote ${ENV_PATH} (0600) with OPENCODE_PASSWORD (Basic auth user: opencode)"
fi

# Sync the service password into the target user's shell environment so a
# manually typed `opencode` (TUI/API client) can authenticate to this
# service without manual credential handling. Without this, clients fail
# with: "Server at http://127.0.0.1:4096 requires a password; set
# OPENCODE_PASSWORD". Writes ~/.config/opencode/shell-env.sh (0600,
# user-owned) sourced once from ~/.bashrc (marker-guarded, idempotent).
sync_shell_env() {
  local pw=""
  if [[ -f "${ENV_PATH}" ]]; then
    pw="$(grep '^OPENCODE_PASSWORD=' "${ENV_PATH}" 2>/dev/null | cut -d= -f2- || true)"
  fi
  [[ -z "$pw" ]] && return 0
  local cfg_dir="${USER_HOME}/.config/opencode"
  mkdir -p "${cfg_dir}"
  ( umask 077; printf 'export OPENCODE_PASSWORD=%s\n' "$pw" > "${cfg_dir}/shell-env.sh" )
  chown "${RUN_USER}:${USER_GROUP}" "${cfg_dir}/shell-env.sh"
  chmod 600 "${cfg_dir}/shell-env.sh"
  local bashrc="${USER_HOME}/.bashrc"
  touch "${bashrc}"
  if ! grep -q "opencode/shell-env.sh" "${bashrc}" 2>/dev/null; then
    printf '\n# opencode service credentials (managed by install_opencode_service.sh)\n[[ -f "$HOME/.config/opencode/shell-env.sh" ]] && source "$HOME/.config/opencode/shell-env.sh"\n' >> "${bashrc}"
    chown "${RUN_USER}:${USER_GROUP}" "${bashrc}"
    echo "added shell-env hook to ${bashrc}"
  fi
  echo "synced OPENCODE_PASSWORD into ${cfg_dir}/shell-env.sh (0600) for interactive shells"
}
sync_shell_env

if command -v systemd-analyze >/dev/null 2>&1; then
  systemd-analyze verify "${UNIT_PATH}" 2>&1 | grep -v "^$" || true
fi
systemctl daemon-reload
systemctl enable --now "${SVC_NAME}"

if [[ $WITH_TS_SERVE -eq 1 ]]; then
  if [[ "$HOSTNAME_BIND" != "127.0.0.1" && "$HOSTNAME_BIND" != "::1" ]]; then
    echo "note: --with-tailscale-serve ignored (bind is ${HOSTNAME_BIND}, not localhost; serve proxies localhost backend)"
  elif ! command -v tailscale >/dev/null 2>&1; then
    echo "note: tailscale CLI not found; skipping Tailscale Serve setup"
  else
    echo "configuring Tailscale Serve: http tailnet:${PORT} -> http://127.0.0.1:${PORT}"
    tailscale serve --bg --http="${PORT}" "http://127.0.0.1:${PORT}" || echo "WARN: tailscale serve failed (is tailscaled up and logged in?)"
    tailscale serve status || true
  fi
fi
sleep 1
systemctl --no-pager --lines=5 status "${SVC_NAME}" || true

LAN_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
TS_IP=""
if command -v tailscale >/dev/null 2>&1; then
  TS_IP="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
fi
echo
echo "opencode service installed (bind ${HOSTNAME_BIND}:${PORT})"
echo "  local:  http://127.0.0.1:${PORT}"
if [[ -n "$TS_IP" && "$HOSTNAME_BIND" == "$TS_IP" ]]; then
  echo "  tailnet: http://${TS_IP}:${PORT}  (bound only on the Tailscale interface)"
elif [[ -n "$TS_IP" ]]; then
  echo "  tailscale IP: ${TS_IP} — for tailnet-only remote access re-run with:"
  echo "    sudo bash $0 --hostname ${TS_IP} --port ${PORT}   # binds only on tailnet, not LAN"
fi
if [[ "$HOSTNAME_BIND" != "127.0.0.1" && "$HOSTNAME_BIND" != "::1" && "$HOSTNAME_BIND" != "$TS_IP" ]]; then
  echo "WARNING: bind address ${HOSTNAME_BIND} is beyond localhost/tailnet."
  echo "  No working authentication in opencode v2.5.1 (verified 2026-12-12:"
  echo "  OPENCODE_SERVER_PASSWORD is ignored; /session etc. return 200 unauthenticated)."
  echo "  Anyone who can reach this port can drive the agent, including shell commands."
  echo "  Prefer --hostname 127.0.0.1 (local + SSH tunnel) or --hostname <tailscale-ip> (tailnet only)."
elif [[ "$HOSTNAME_BIND" == "$TS_IP" && -n "$TS_IP" ]]; then
  echo "Note: bound to Tailscale interface only (WireGuard-encrypted tailnet), but still"
  echo "  unauthenticated within the tailnet (OPENCODE_SERVER_PASSWORD unenforced in v2.5.1)."
fi
echo "logs: journalctl -u ${SVC_NAME} -f"
