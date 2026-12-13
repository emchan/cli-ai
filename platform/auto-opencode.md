# Auto-login, desktop OpenCode autostart, and remote pairing

Generic setup for an always-on OpenCode host: a dedicated
unprivileged user (`opencode`) is auto-logged into the desktop
session, the OpenCode desktop app launches at login (which starts
OpenCode's per-user background server inside that session), and
remote access is granted per-connection with `opencode pair --remote`
(one-time OpenTunnel links).

Deliberately **not** used:

- No Tailscale (or any VPN/mesh requirement).
- No system `opencode.service` systemd unit
  (`platform/install_opencode_service.sh` is not needed here) — the
  logged-in desktop session is the service lifecycle.

## 0. Dedicated user

All state, config, and the desktop session belong to one ordinary
user. Create it if needed:

```bash
sudo useradd -m -s /bin/bash opencode   # home: /home/opencode
sudo -u opencode opencode --version     # verify the CLI resolves for this user
```

Install OpenCode (CLI + desktop app at `/opt/OpenCode/ai.opencode`)
by your normal channel, as that user where per-user.

## 1. Auto-login (SDDM)

Default target must be graphical, and SDDM auto-logs the dedicated
user into the desktop session. In `/etc/sddm.conf`:

```ini
[Autologin]
User=opencode
Session=<session-name>
```

- `<session-name>` must match a name in `/usr/share/xsessions/`
  (e.g. the session you pick at the greeter). A wrong/absent value
  falls back to the greeter instead of logging in.
- Optional: `Relogin=true` under `[Autologin]` to auto-relogin after
  logout.
- Verify: `systemctl get-default` → `graphical.target`.
- GDM alternative (`/etc/gdm3/custom.conf`):
  `[daemon] AutomaticLoginEnable=true` + `AutomaticLogin=opencode`.

This step is load-bearing: everything below lives inside this
logged-in graphical session. No session ⇒ no desktop app ⇒ no
background server ⇒ nothing to pair with.

## 2. Desktop OpenCode app autostart

Launch the desktop app at login with a user autostart entry for the
`opencode` user, `/home/opencode/.config/autostart/ai.opencode.desktop`:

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
- Fresh-install shortcut: copy the system entry and re-add the two
  lines above:
  `cp /usr/share/applications/ai.opencode.desktop.desktop ~/.config/autostart/`
  (adjust the source name to whatever your install provides).
- The desktop app starts OpenCode's background server for the user
  (`opencode service status`, run as `opencode`, shows it). That
  replaces any system service: server lifetime == session lifetime,
  which auto-login makes permanent in practice.

## 3. Remote access: `opencode pair --remote`

No inbound ports, VPN, or proxy configuration. From the logged-in
session (as the `opencode` user, terminal or desktop shell):

```bash
opencode pair --remote
```

This prints one-time pairing links (a localhost link and an
OpenTunnel HTTPS link). Open the link in a browser or the app to
connect remotely. Properties to rely on / respect:

- **One-time, short-lived:** links work once and expire in
  5 minutes. Treat an unused link as a credential — don't commit,
  log, or share it; just re-run the command for a fresh one.
- **`--remote` exposes the server via the OpenTunnel relay**
  (that's its documented purpose: "enabling remote access if
  needed"). The pairing link is the gate; only generate it when you
  actually intend to connect.
- **First remote use from a non-interactive shell** needs the
  exposure acknowledgement: `opencode pair --remote --yes`
  (`-y`): "Accept exposing the server to the internet when --remote
  enables remote access for the first time (required without an
  interactive terminal)".
- **Local-only pairing:** plain `opencode pair` (no `--remote`)
  prints only the local link for connecting a local browser/app.
- **External server URL variant:** `--url <url>` puts a specific
  external HTTP(S) server URL into the pairing links instead of the
  defaults.

## Boot-sequence checklist

1. `systemctl get-default` → `graphical.target`
2. SDDM auto-login lands in the desktop session as `opencode`
   (no password prompt; `whoami` in a terminal confirms).
3. OpenCode desktop app window appears (autostart entry, step 2).
4. As `opencode`: `opencode service status` → background server
   running (started by the desktop app, step 2).
5. As `opencode`: `opencode pair --remote` prints fresh one-time
   links; open one within 5 minutes to connect (step 3). Re-run
   whenever a new remote connection is needed.
