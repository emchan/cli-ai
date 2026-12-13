# Auto-login, desktop OpenCode autostart, and remote access

Changes needed to reproduce this host's boot behavior from a fresh
install: SDDM auto-login into the desktop session, OpenCode desktop
app launched at login, OpenCode server as a boot service, and
tailnet-only remote access via Tailscale Serve. Verified against the
live host (2026-12-12).

## 1. Auto-login (SDDM)

Display manager is SDDM (`systemctl status display-manager`), default
target is `graphical.target`. Auto-login is configured in
`/etc/sddm.conf`:

```ini
[Autologin]
User=emchan
Session=Lubuntu
```

Notes:

- `Session=Lubuntu` must match an available session name in
  `/usr/share/xsessions/`; a wrong/absent value falls back to the
  greeter instead of logging in.
- Optional: add `Relogin=true` under `[Autologin]` to auto-relogin
  after logout.
- GDM alternative (`/etc/gdm3/custom.conf`):
  `[daemon] AutomaticLoginEnable=true` + `AutomaticLogin=<user>`.

## 2. Desktop OpenCode app autostart

The desktop app binary is installed system-wide at
`/opt/OpenCode/ai.opencode` (desktop entries:
`/usr/share/applications/ai.opencode.desktop.desktop` and the
duplicate `opencode-desktop.desktop` — same `Exec=` line).

Launch at login via a user autostart entry,
`~/.config/autostart/ai.opencode.desktop`:

```desktop
[Desktop Entry]
Name=OpenCode
Exec=/opt/OpenCode/ai.opencode %U
Terminal=false
X-GNOME-Autostart-enabled=true
Hidden=false
Type=Application
Icon=ai.opencode
StartupWMClass=ai.opencode.desktop
MimeType=x-scheme-handler/opencode;
Categories=Development;
```

- `X-GNOME-Autostart-enabled=true` and `Hidden=false` are both
  required; an existing but disabled/hidden entry silently won't run.
- This needs the graphical session from step 1 (auto-login); without
  a session the entry never fires.
- Fresh-install shortcut: copy the system entry and re-add the two
  lines above:
  `cp /usr/share/applications/ai.opencode.desktop.desktop ~/.config/autostart/`

## 3. OpenCode server service (headless, no login required)

Installed by `platform/install_opencode_service.sh` as
`/etc/systemd/system/opencode.service` (`WantedBy=multi-user.target`,
`Restart=on-failure`), running as user `emchan`, currently bound to
localhost only:

```bash
sudo bash platform/install_opencode_service.sh --hostname 127.0.0.1 --port 4096
```

- Starts at boot independent of any login — this is what actually
  provides always-on remote/session access; step 2 is only the
  desktop GUI.
- Password (optional, not currently set on this host — no
  `/etc/opencode/opencode.env`): `--password PASS` writes
  `OPENCODE_PASSWORD` (HTTP Basic auth, user `opencode`; verified on
  v2.5.1 — `OPENCODE_SERVER_PASSWORD` alone is ignored) to a 0600 env
  file and syncs it into `~/.config/opencode/shell-env.sh` for
  interactive shells. Without it the localhost/tailnet server is
  unauthenticated: anyone reaching the port can drive the agent.
  Keep the localhost/Tailscale binding (step 4) rather than
  `0.0.0.0` for that reason.
- Verify: `systemctl is-enabled opencode.service` → `enabled`,
  `curl -s http://127.0.0.1:4096/global/health` (or journal:
  `journalctl -u opencode.service`).

## 4. Remote access (Tailscale Serve, tailnet-only)

Tailscale is installed and logged in (`tailscale status` shows this
this host, tailnet IP `<tailnet-ipv4>`); `tailscaled` is enabled.
Current exposure is a persistent Serve proxy (survives reboots,
stored in `tailscaled` config):

```
$ tailscale serve status
http://<hostname>:4096 (tailnet only)
http://<hostname>.<tailnet>.ts.net:4096 (tailnet only)
|-- / proxy http://127.0.0.1:4096
```

Reproduce from scratch:

```bash
# 1. Install Tailscale and log in (adds /etc/apt/sources.list.d/tailscale.list)
#    then: sudo tailscale up
# 2. Enable the Serve feature in the tailnet admin console if HTTPS
#    serve URLs are wanted (plain http:// tailnet serve works without).
# 3. Install the service bound to localhost WITH serve proxying:
sudo bash platform/install_opencode_service.sh \
  --hostname 127.0.0.1 --port 4096 --with-tailscale-serve
#    (equivalent manual step: tailscale serve --bg --http=4096 http://127.0.0.1:4096)
```

Alternatives:

- Bind the service directly to the tailnet IP instead of Serve:
  `install_opencode_service.sh --hostname "$(tailscale ip -4 | head -1)"`
  (WireGuard-encrypted, not reachable from the LAN).
- SSH tunnel: `ssh -L 4096:127.0.0.1:4096 <hostname>` — note `ssh` is
  currently `disabled` on this host; enable with
  `sudo systemctl enable --now ssh` if wanted as fallback.

## Boot-sequence checklist

1. `systemctl get-default` → `graphical.target`
2. SDDM auto-login lands in the `Lubuntu` session as `emchan`
   (no password prompt; `whoami` in a terminal confirms).
3. OpenCode desktop app window appears (autostart entry, step 2).
4. `systemctl is-active opencode.service` → `active` (starts even
   before login; step 3).
5. `tailscale serve status` shows `http://<hostname>:4096 (tailnet only)`
   → proxy `http://127.0.0.1:4096` (step 4); remote clients connect
   via the tailnet name/IP, never the LAN IP.
