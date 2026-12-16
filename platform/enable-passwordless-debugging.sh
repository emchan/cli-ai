#!/usr/bin/env bash
# enable-passwordless-debugging.sh - configure passwordless sudo for a single
# user at one of three scopes (chosen interactively at run time):
#
#   * broad       NOPASSWD: ALL - every sudo command is passwordless, with
#                 no restrictions at all. Opt-in only.
#   * reboot-only only 'systemctl reboot' is passwordless.
#   * reboot+logs reboot plus READ-ONLY log/debug inspection (the default;
#                 details below).
#
# The reboot+logs scope grants (all NOPASSWD, all pinned by exact command
# and argument pattern):
#   * /usr/bin/systemctl reboot                    (exact args, unchanged)
#   * journalctl with read-only arguments only     (regex allowlist, split
#     into two patterns to stay under sudo's 1024-char regex limit; the
#     log-modifying flags --vacuum-*/--rotate/--flush/--sync/
#     --relinquish-var/--cursor-file are NOT matched and keep prompting)
#   * dmesg with read-only arguments only          (regex allowlist;
#     --clear/--read-clear/--console-level/--buffer-size/--console-on/off
#     are NOT matched)
#   * cat/ls of a single path under /var/log/, /sys/kernel/debug/,
#     /sys/class/devcoredump/, /sys/class/drm/      (anchored regex; path
#     segments starting with '.' are rejected, so `..` traversal out of
#     those trees does not match)
#
# In every scope, commands outside the selected scope still require the
# account password. Argument patterns fail closed: unlisted flag
# combinations prompt for a password instead of matching. Caution: reading
# some /sys/kernel/debug files can hang this GPU/kernel (observed on
# 7.0.0-44); treat debugfs reads as opt-in.
#
# Examples that work passwordlessly under reboot+logs:
#   sudo systemctl reboot
#   sudo journalctl -b -k --no-pager
#   sudo dmesg -T
#   sudo cat /sys/kernel/debug/dri/0000:64:00.0/amdgpu_fw_info
#   sudo cat /sys/class/devcoredump/devcd0/data
#   sudo ls /sys/kernel/debug/dri
#
# This script also removes the legacy reboot-only file
# (passwordless-reboot-<user>) when enabling, since it is superseded.
# It does not remove pre-existing broad NOPASSWD rules; it warns if it
# finds one, since such a rule would defeat the limits of the narrower
# scopes.
#
# Usage:
#   sudo bash platform/enable-passwordless-debugging.sh [USER]                enable (asks for scope)
#   sudo bash platform/enable-passwordless-debugging.sh --scope=SCOPE [USER]  enable, no prompt
#   sudo bash platform/enable-passwordless-debugging.sh --disable [USER]      remove
#   bash platform/enable-passwordless-debugging.sh --dry-run [USER]           print + validate only
#
# SCOPE is broad, reboot (reboot-only), or debug (reboot + log reading).
# USER defaults to $SUDO_USER (the user who ran sudo), falling back to $USER.
set -euo pipefail

print_warning() {
    {
        echo "WARNING: passwordless sudo (NOPASSWD) permissions managed by this script, for '${TARGET_USER}':"
        case "$SCOPE" in
            broad)
                echo "WARNING:   * BROAD: NOPASSWD: ALL - EVERY command is passwordless."
                echo "WARNING:       No restrictions: installs, writes, shell escapes, everything."
                echo "WARNING:       Only choose this if you fully trust the user and this host."
                ;;
            reboot)
                echo "WARNING:   * EXACT: systemctl reboot - nothing else is passwordless."
                echo "WARNING:   * No log reading, no installs, no writes: those still need the password."
                ;;
            debug)
                echo "WARNING:   * EXACT: systemctl reboot"
                echo "WARNING:   * READ-ONLY system log: journalctl (read-only args only;"
                echo "WARNING:       no --vacuum/--rotate/--flush/--sync/--relinquish-var/--cursor-file)"
                echo "WARNING:   * READ-ONLY kernel log: dmesg (read-only args only;"
                echo "WARNING:       no --clear/--read-clear/--console-level/--buffer-size/--console-on/--console-off)"
                echo "WARNING:   * READ-ONLY debug/log files: cat/ls of a single path under"
                echo "WARNING:       /var/log/, /sys/kernel/debug/, /sys/class/devcoredump/, /sys/class/drm/"
                echo "WARNING:       (no '..' traversal segments)"
                echo "WARNING:   * Nothing else is passwordless: no package installs, no writes,"
                echo "WARNING:       no other commands - those still require the account password."
                echo "WARNING:   * Caution: reading some /sys/kernel/debug files can hang this"
                echo "WARNING:       GPU/kernel (observed on 7.0.0-44); read debugfs opt-in."
                ;;
        esac
    } >&2
}

MODE="enable"
TARGET_USER=""
SCOPE=""

usage() {
    echo "Usage:"
    echo "  sudo bash platform/enable-passwordless-debugging.sh [USER]                enable (asks for scope)"
    echo "  sudo bash platform/enable-passwordless-debugging.sh --scope=SCOPE [USER]  enable, no prompt"
    echo "  sudo bash platform/enable-passwordless-debugging.sh --disable [USER]      remove"
    echo "  bash platform/enable-passwordless-debugging.sh --dry-run [USER]           print + validate only"
    echo
    echo "SCOPE: broad (all commands), reboot (reboot-only), debug (reboot + log reading)"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) MODE="dry-run" ;;
        --disable) MODE="disable" ;;
        --scope=*) SCOPE="${1#--scope=}" ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        -*) echo "error: unknown option: $1" >&2; usage >&2; exit 2 ;;
        *)
            if [[ -n "$TARGET_USER" ]]; then
                echo "error: unexpected extra argument: $1" >&2; usage >&2; exit 2
            fi
            TARGET_USER="$1"
            ;;
    esac
    shift
done
while [[ $# -gt 0 ]]; do
    if [[ -n "$TARGET_USER" ]]; then
        echo "error: unexpected extra argument: $1" >&2; usage >&2; exit 2
    fi
    TARGET_USER="$1"; shift
done

if [[ -z "$TARGET_USER" ]]; then
    if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != "root" ]]; then
        TARGET_USER="$SUDO_USER"
    elif [[ $EUID -ne 0 && -n "${USER:-}" ]]; then
        TARGET_USER="$USER"
    else
        echo "error: no user specified (pass USER, or run via sudo as that user)" >&2
        exit 1
    fi
fi

# Strict username shape: prevents sudoers injection via a crafted name.
if ! [[ "$TARGET_USER" =~ ^[a-z_][a-z0-9_-]*$ ]]; then
    echo "error: invalid username: $TARGET_USER" >&2
    exit 1
fi

if [[ $MODE != "disable" ]] && ! id "$TARGET_USER" >/dev/null 2>&1; then
    echo "error: user does not exist: $TARGET_USER" >&2
    exit 1
fi

# --- Choose the privilege scope -------------------------------------------
# SCOPE may be supplied with --scope=SCOPE; otherwise ask interactively.
# Friendly aliases are normalized to the canonical names used below.
case "$SCOPE" in
    ""|broad|reboot|reboot-only|debug|reboot+logs|reboot-and-logs) ;;
    *) echo "error: invalid scope: $SCOPE (expected broad, reboot, or debug)" >&2; usage >&2; exit 2 ;;
esac
case "$SCOPE" in
    reboot-only|reboot+logs|reboot-and-logs)
        [[ "$SCOPE" == "reboot-only" ]] && SCOPE="reboot" || SCOPE="debug"
        ;;
esac

ask_scope() {
    if [[ ! -t 0 ]]; then
        echo "note: stdin is not a terminal; defaulting to 'debug' (use --scope to override)" >&2
        SCOPE="debug"
        return 0
    fi
    echo >&2
    echo "Select the passwordless sudo scope for '${TARGET_USER}':" >&2
    echo "  1) broad       - NOPASSWD: ALL (every sudo command passwordless, no limits)" >&2
    echo "  2) reboot-only - only 'systemctl reboot'" >&2
    echo "  3) reboot+logs - reboot + read-only journalctl/dmesg/cat/ls (default)" >&2
    local reply=""
    printf 'Select [1/2/3, default 3]: ' >&2
    read -r reply || true
    case "$reply" in
        1|broad) SCOPE="broad" ;;
        2|reboot|reboot-only) SCOPE="reboot" ;;
        ""|3|debug|reboot+logs|reboot-and-logs) SCOPE="debug" ;;
        *) echo "error: invalid selection: $reply" >&2; exit 1 ;;
    esac
}

# Disable does not need a scope. For enable/dry-run, prompt unless --scope
# was given; dry-run with no TTY falls back to the previous 'debug' policy.
if [[ "$MODE" != "disable" && -z "$SCOPE" ]]; then
    ask_scope
fi
if [[ "$MODE" != "disable" ]]; then
    print_warning
fi

resolve_bin() {
    local name="$1" raw path
    raw="$(command -v "$name" || true)"
    [[ -n "$raw" ]] || { echo "error: $name not found in PATH" >&2; exit 1; }
    path="$(readlink -f "$raw")"
    if [[ ! -x "$path" ]] || ! [[ "$path" =~ ^/[A-Za-z0-9._/+-]+$ ]]; then
        echo "error: unexpected $name path: $path" >&2
        exit 1
    fi
    printf '%s' "$path"
}

SYSTEMCTL="$(resolve_bin systemctl)"
JOURNALCTL="$(resolve_bin journalctl)"
DMESG_BIN="$(resolve_bin dmesg)"
CAT_BIN="$(resolve_bin cat)"
LS_BIN="$(resolve_bin ls)"

# No '.' in the filenames: sudo skips includedir files containing a dot.
DEST="/etc/sudoers.d/passwordless-debugging-${TARGET_USER}"
LEGACY_DEST="/etc/sudoers.d/passwordless-reboot-${TARGET_USER}"

# --- Argument allowlist regexes (POSIX ERE, anchored ^...$ per sudoers) ---
# journalctl/dmesg: sequences of known read-only flag tokens and bare
# values. Dangerous flags (--vacuum*, --flush, --clear, ...) appear in no
# alternative, and a bare value cannot start with '-' + letter/digit, so
# they cannot match. Each regex is kept under sudo's 1024-char limit by
# using compact [^ ]+ value classes and (for journalctl) two patterns:
# common short/mixed forms, and remaining long-only forms. Fails closed:
# unlisted combinations prompt for a password instead of matching.
JOURNAL1_TOKEN='(--system|--user|--merge|--dmesg|--boot|--no-pager|--reverse|--catalog|--follow|--since|--until|--unit|--priority|--grep|--output|--lines|-m|-k|-b|-r|-x|-a|-f|-n|-S|-U|-c|-u|-t|-p|-g|-o|--since=[^ ]+|--until=[^ ]+|--cursor=[^ ]+|--after-cursor=[^ ]+|--boot=[^ ]+|--unit=[^ ]+|--priority=[^ ]+|--grep=[^ ]+|--output=[^ ]+|--lines=[^ ]+|-[A-Za-z][^ ]+|-?[0-9][^ ]*|[A-Za-z_][^ ]*)'
JOURNAL_RE1='^('"${JOURNAL1_TOKEN}"'( '"${JOURNAL1_TOKEN}"')*)?$'
JOURNAL2_TOKEN='(--show-cursor|--utc|--no-hostname|--all|--list-boots|--disk-usage|--header|--verify|--case-sensitive|--no-full|--pager|--user-unit|--identifier|--facility|--output-fields|--machine|--namespace|--directory|--file|--cursor|--after-cursor|--user-unit=[^ ]+|--identifier=[^ ]+|--facility=[^ ]+|--output-fields=[^ ]+|--machine=[^ ]+|--namespace=[^ ]+|--directory=[^ ]+|--file=[^ ]+|--case-sensitive=[^ ]+|-?[0-9][^ ]*|[A-Za-z_][^ ]*)'
JOURNAL_RE2='^('"${JOURNAL2_TOKEN}"'( '"${JOURNAL2_TOKEN}"')*)?$'
DMESG_TOKEN='(--human|--json|--kernel|--nopager|--force-prefix|--raw|--noescape|--syslog|--userspace|--follow|--follow-new|--decode|--show-delta|--reltime|--ctime|--notime|--ignore-loglevel|--facility|--level|--time-format|--since|--until|-H|-J|-k|-P|-p|-r|-S|-u|-w|-W|-x|-d|-e|-T|-t|-i|-f|-l|--color=[^ ]+|--facility=[^ ]+|--level=[^ ]+|--time-format=[^ ]+|--since=[^ ]+|--until=[^ ]+|-[flL][^ ]+|-?[0-9][^ ]*|[A-Za-z_][^ ]*)'
DMESG_RE='^('"${DMESG_TOKEN}"'( '"${DMESG_TOKEN}"')*)?$'
# cat/ls: optional read-only flag token, then ONE path under a log/debug
# tree (bare tree root allowed, for ls). Path segments must start
# alphanumerically, so '.'/'..' segments (traversal) cannot match.
PATH_TAIL='[A-Za-z0-9_][A-Za-z0-9._:+-]*(/[A-Za-z0-9_][A-Za-z0-9._:+-]*)*'
OPT_FLAG='((--[A-Za-z-]+|-[A-Za-z]+) )?'
CAT_RE_VARLOG='^'"${OPT_FLAG}"'/var/log(/'"${PATH_TAIL}"')?/?$'
CAT_RE_DEBUGFS='^'"${OPT_FLAG}"'/sys/kernel/debug(/'"${PATH_TAIL}"')?/?$'
CAT_RE_DEVCOREDUMP='^'"${OPT_FLAG}"'/sys/class/devcoredump(/'"${PATH_TAIL}"')?/?$'
CAT_RE_DRM='^'"${OPT_FLAG}"'/sys/class/drm(/'"${PATH_TAIL}"')?/?$'

render_rules() {
    case "$SCOPE" in
        broad)
            cat <<EOF
# Managed by platform/enable-passwordless-debugging.sh
# Broad passwordless sudo for ${TARGET_USER}: NOPASSWD: ALL.
# WARNING: every sudo command is passwordless, with no restrictions at all.
${TARGET_USER} ALL=(root) NOPASSWD: ALL
EOF
            ;;
        reboot)
            cat <<EOF
# Managed by platform/enable-passwordless-debugging.sh
# Passwordless sudo for ${TARGET_USER}: exact 'systemctl reboot' only.
# No log reading, no installs, no writes, nothing else.
${TARGET_USER} ALL=(root) NOPASSWD: ${SYSTEMCTL} reboot
EOF
            ;;
        debug)
            cat <<EOF
# Managed by platform/enable-passwordless-debugging.sh
# Passwordless sudo for ${TARGET_USER}: exact 'systemctl reboot', plus
# READ-ONLY log/debug inspection (journalctl/dmesg read-only args,
# cat/ls under log/debug trees). No installs, no writes, nothing else.
${TARGET_USER} ALL=(root) NOPASSWD: ${SYSTEMCTL} reboot, ${JOURNALCTL} ${JOURNAL_RE1}, ${JOURNALCTL} ${JOURNAL_RE2}, ${DMESG_BIN} ${DMESG_RE}, ${CAT_BIN} ${CAT_RE_VARLOG}, ${CAT_BIN} ${CAT_RE_DEBUGFS}, ${CAT_BIN} ${CAT_RE_DEVCOREDUMP}, ${CAT_BIN} ${CAT_RE_DRM}, ${LS_BIN} ${CAT_RE_VARLOG}, ${LS_BIN} ${CAT_RE_DEBUGFS}, ${LS_BIN} ${CAT_RE_DEVCOREDUMP}, ${LS_BIN} ${CAT_RE_DRM}
EOF
            ;;
    esac
}

warn_broad_nopasswd() {
    local f
    for f in /etc/sudoers.d/*; do
        [[ -f "$f" && "$f" != "$DEST" && "$f" != "$LEGACY_DEST" && "$(basename "$f")" != "README" ]] || continue
        [[ -r "$f" ]] || continue
        if grep -Eq "^[[:space:]]*${TARGET_USER}[[:space:]]+[^#]*NOPASSWD:[[:space:]]*ALL([[:space:]]|\$)" "$f"; then
            echo "warning: $f already grants ${TARGET_USER} broad passwordless sudo (NOPASSWD: ALL)." >&2
            echo "warning: this script does not remove it; the limits above are" >&2
            echo "warning: ineffective until that rule is removed." >&2
        fi
    done
}

if [[ $MODE == "dry-run" ]]; then
    render_rules
    tmp="$(mktemp)"
    trap 'rm -f "$tmp"' EXIT
    render_rules > "$tmp"
    visudo -cf "$tmp" >/dev/null
    echo "dry-run: sudoers syntax OK (visudo); nothing installed" >&2
    exit 0
fi

if [[ $EUID -ne 0 ]]; then
    echo "error: must run as root, e.g.: sudo bash platform/enable-passwordless-debugging.sh" >&2
    exit 1
fi

if [[ $MODE == "disable" ]]; then
    removed=0
    for f in "$DEST" "$LEGACY_DEST"; do
        if [[ -e "$f" ]]; then
            rm -f "$f"
            echo "removed $f"
            removed=1
        fi
    done
    visudo -c >/dev/null
    if [[ $removed -eq 1 ]]; then
        echo "disabled passwordless reboot/debugging for ${TARGET_USER}"
    else
        echo "nothing to disable: no managed sudoers files for ${TARGET_USER}"
    fi
    exit 0
fi

tmp="$(mktemp)"
tmp_install=""
backup=""
legacy_backup=""
cleanup() {
    [[ -n "$tmp" && -e "$tmp" ]] && rm -f "$tmp" || true
    [[ -n "$tmp_install" && -e "$tmp_install" ]] && rm -f "$tmp_install" || true
    [[ -n "$backup" && -e "$backup" ]] && rm -f "$backup" || true
    [[ -n "$legacy_backup" && -e "$legacy_backup" ]] && rm -f "$legacy_backup" || true
}
trap cleanup EXIT

render_rules > "$tmp"
visudo -cf "$tmp" >/dev/null

tmp_install="$(mktemp "/etc/sudoers.d/.passwordless-debugging.XXXXXX")"
install -m 0440 -o root -g root "$tmp" "$tmp_install"

if [[ -e "$DEST" ]]; then
    backup="$(mktemp)"
    cp -a "$DEST" "$backup"
fi
if [[ -e "$LEGACY_DEST" ]]; then
    legacy_backup="$(mktemp)"
    cp -a "$LEGACY_DEST" "$legacy_backup"
fi

rollback() {
    echo "error: validation failed; rolling back" >&2
    if [[ -n "$backup" && -e "$backup" ]]; then
        install -m 0440 -o root -g root "$backup" "$DEST"
    else
        rm -f "$DEST"
    fi
    if [[ -n "$legacy_backup" && -e "$legacy_backup" ]]; then
        install -m 0440 -o root -g root "$legacy_backup" "$LEGACY_DEST"
    fi
}

mv "$tmp_install" "$DEST"
tmp_install=""
if ! visudo -cf "$DEST" >/dev/null 2>&1; then
    rollback
    exit 1
fi

# Superseded by DEST: remove the legacy reboot-only file, then revalidate
# the full sudoers config.
if [[ -e "$LEGACY_DEST" ]]; then
    rm -f "$LEGACY_DEST"
    if ! visudo -c >/dev/null 2>&1; then
        rollback
        exit 1
    fi
    echo "removed legacy reboot-only file: $LEGACY_DEST"
fi

# --- Self-test: match probe command lines against the installed policy ---
# NOTE: `sudo -l <command>` returns success for commands allowed WITH a
# password too, so it cannot distinguish NOPASSWD from PASSWD (verified
# empirically). Execution probes via `su` from root also proved context-
# dependent in testing (2026-12-13: probes failed under su-from-root
# while the identical commands succeeded passwordlessly as the user).
# The checks below therefore match probe command lines against the
# NOPASSWD specs reported by `sudo -l -U <user>`, using grep -E (the
# same glibc POSIX ERE engine sudo uses). Dangerous commands (vacuum,
# clear, poweroff, installs) are matched against policy text only and
# are never executed. Debugfs-file and devcoredump reads are likewise
# policy-checked only (reads can hang the GPU / consume the dump).
SELFTEST_FAIL=0
NOPASSWD_ENTRIES=()
BROAD_NOPASSWD=0
LISTING="$(sudo -l -U "$TARGET_USER" 2>/dev/null || true)"
while IFS= read -r line; do
    case "$line" in
        *NOPASSWD:*)
            specs_part="${line##*NOPASSWD: }"
            IFS=',' read -ra entries <<< "$specs_part"
            for e in "${entries[@]}"; do
                e="${e# }"
                [[ "$e" == "ALL" ]] && BROAD_NOPASSWD=1
                NOPASSWD_ENTRIES+=("$e")
            done
            ;;
    esac
done <<< "$LISTING"

policy_matches() {
    local bin="$1" argstr="$2" spec spath sargs
    # A bare NOPASSWD: ALL matches every command line.
    [[ $BROAD_NOPASSWD -eq 1 ]] && return 0
    for spec in "${NOPASSWD_ENTRIES[@]}"; do
        spath="${spec%% *}"
        [[ "$spath" == "$bin" ]] || continue
        if [[ "$spec" != *" "* ]]; then
            return 0
        fi
        sargs="${spec#* }"
        if [[ "$sargs" == ^* && "$sargs" == *'$' ]]; then
            if printf '%s\n' "$argstr" | grep -Eq -- "$sargs"; then
                return 0
            fi
        elif [[ "$sargs" == "$argstr" ]]; then
            return 0
        fi
    done
    return 1
}
check_policy_allow() {
    local desc="$1" bin="$2"; shift 2
    if policy_matches "$bin" "$*"; then
        echo "self-test ok (passwordless allowed): $desc"
    else
        echo "self-test FAILED (expected passwordless allowed): $desc" >&2
        SELFTEST_FAIL=1
    fi
}
check_policy_deny() {
    local desc="$1" bin="$2"; shift 2
    if policy_matches "$bin" "$*"; then
        echo "self-test FAILED (expected NOT passwordless): $desc" >&2
        SELFTEST_FAIL=1
    else
        echo "self-test ok (not passwordless, as intended): $desc"
    fi
}

# Every scope includes reboot; a failure here means the installed rule is
# broken, so roll back rather than leave a system in an unknown state.
check_policy_allow "systemctl reboot (exact)" "$SYSTEMCTL" reboot
if [[ $SELFTEST_FAIL -eq 1 ]]; then
    rollback
    echo "error: critical self-test (reboot policy) failed; rolled back" >&2
    exit 1
fi

if [[ "$SCOPE" == "debug" ]]; then
    check_policy_allow "journalctl -b -k --no-pager" "$JOURNALCTL" -b -k --no-pager
    check_policy_allow "journalctl -k -b 0 --no-pager" "$JOURNALCTL" -k -b 0 --no-pager
    check_policy_allow "journalctl -k --since today --no-pager" "$JOURNALCTL" -k --since today --no-pager
    check_policy_allow "dmesg (no args)" "$DMESG_BIN"
    check_policy_allow "dmesg -T" "$DMESG_BIN" -T
    check_policy_allow "cat /var/log/dpkg.log" "$CAT_BIN" /var/log/dpkg.log
    check_policy_allow "cat debugfs amdgpu_fw_info" "$CAT_BIN" /sys/kernel/debug/dri/0000:64:00.0/amdgpu_fw_info
    check_policy_allow "cat devcoredump data" "$CAT_BIN" /sys/class/devcoredump/devcd0/data
    check_policy_allow "cat drm devcoredump data" "$CAT_BIN" /sys/class/drm/card0/device/devcoredump/data
    check_policy_allow "ls -la /var/log" "$LS_BIN" -la /var/log
    check_policy_allow "ls /sys/kernel/debug/dri" "$LS_BIN" /sys/kernel/debug/dri
fi

# Dangerous commands must stay passwordless-protected in the narrow scopes.
# In the broad scope they are intentionally allowed, so skip these checks.
if [[ "$SCOPE" != "broad" ]]; then
    check_policy_deny "systemctl poweroff" "$SYSTEMCTL" poweroff
    check_policy_deny "systemctl reboot --force" "$SYSTEMCTL" reboot --force
    check_policy_deny "journalctl --vacuum-size=1M" "$JOURNALCTL" --vacuum-size=1M
    check_policy_deny "journalctl --rotate" "$JOURNALCTL" --rotate
    check_policy_deny "journalctl --flush" "$JOURNALCTL" --flush
    check_policy_deny "dmesg --clear" "$DMESG_BIN" --clear
    check_policy_deny "dmesg -c (read-clear)" "$DMESG_BIN" -c
    check_policy_deny "dmesg --console-level=debug" "$DMESG_BIN" --console-level=debug
    check_policy_deny "cat /etc/shadow" "$CAT_BIN" /etc/shadow
    check_policy_deny "cat traversal" "$CAT_BIN" /var/log/../../etc/shadow
    check_policy_deny "apt-get update (install path)" /usr/bin/apt-get update
fi

# Prove the installed rule matches exactly the selected scope.
case "$SCOPE" in
    broad)
        if [[ $BROAD_NOPASSWD -eq 1 ]]; then
            echo "self-test ok (broad NOPASSWD: ALL is in effect)"
        else
            echo "self-test FAILED (broad NOPASSWD: ALL not found in policy):" >&2
            SELFTEST_FAIL=1
        fi
        ;;
    reboot)
        dest_bins="$(grep -oE '/usr/bin/[A-Za-z0-9._-]+' "$DEST" | sort -u)"
        expected_bins="$(printf '%s\n' "$SYSTEMCTL" | sort -u)"
        if [[ "$dest_bins" == "$expected_bins" ]]; then
            echo "self-test ok (binary allowlist exactly: systemctl)"
        else
            echo "self-test FAILED (unexpected binaries in policy):" >&2
            printf '%s\n' "$dest_bins" >&2
            SELFTEST_FAIL=1
        fi
        ;;
    debug)
        # Binary allowlist proof: the only binaries named in DEST are the five
        # expected ones (so apt-get etc. cannot be passwordless).
        dest_bins="$(grep -oE '/usr/bin/[A-Za-z0-9._-]+' "$DEST" | sort -u)"
        expected_bins="$(printf '%s\n' "$SYSTEMCTL" "$JOURNALCTL" "$DMESG_BIN" "$CAT_BIN" "$LS_BIN" | sort -u)"
        if [[ "$dest_bins" == "$expected_bins" ]]; then
            echo "self-test ok (binary allowlist exactly: systemctl journalctl dmesg cat ls)"
        else
            echo "self-test FAILED (unexpected binaries in policy):" >&2
            printf '%s\n' "$dest_bins" >&2
            SELFTEST_FAIL=1
        fi
        ;;
esac

case "$SCOPE" in
    broad)
        echo "enabled BROAD passwordless sudo (NOPASSWD: ALL) for ${TARGET_USER}:"
        echo "  EVERY sudo command is passwordless - no restrictions at all."
        ;;
    reboot)
        echo "enabled passwordless reboot-only for ${TARGET_USER}:"
        echo "  ${SYSTEMCTL} reboot (exact)"
        echo "all other sudo commands still require a password."
        ;;
    debug)
        echo "enabled passwordless reboot + read-only log/debug access for ${TARGET_USER}:"
        echo "  ${SYSTEMCTL} reboot (exact)"
        echo "  ${JOURNALCTL} <read-only args only>"
        echo "  ${DMESG_BIN} <read-only args only>"
        echo "  ${CAT_BIN} / ${LS_BIN} <single path under /var/log/, /sys/kernel/debug/, /sys/class/devcoredump/, /sys/class/drm/>"
        echo "all other sudo commands still require a password."
        ;;
esac
echo "verify with: sudo -l -U ${TARGET_USER}"
# A pre-existing broad rule is expected/irrelevant when we intentionally
# enable broad access; the warning only matters for the narrower scopes.
if [[ "$SCOPE" != "broad" ]]; then
    warn_broad_nopasswd
fi

if [[ $SELFTEST_FAIL -eq 1 ]]; then
    echo "error: some self-tests failed (rule installed but partially ineffective; see above)" >&2
    exit 1
fi
