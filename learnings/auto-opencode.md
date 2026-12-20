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

## Crash-debug iteration loop

Methodology for isolating a GPU/driver crash (e.g. the gfx1103
wedge: MES `REMOVE_QUEUE` failures → GPU reset → "device wedged, but
recovered"). One variable per iteration, always in this order:

**1. Find a crash (smallest reproducer first).**
Run the cheapest trigger that reproduces, escalating only as needed:
unit sanity (small GEMM) → `platform/benchmark/tester/amd_gpu_tester.py` sections
(generation-pattern) → alloc-churn reproducer (~25 GiB live, clean
OOM, next launch wedges) → real workload under a retry supervisor.
Record the signature every time: failure step/op, journal messages,
`GPU reset(N)` count this boot, and uptime/boot age (confounders —
fresh-boot and aged-boot behavior differ). Treat one-time pairing
links and any addresses/UUIDs as credentials: never log them into
docs (the repo is public).

**2. Document status before touching anything.**
Run the checkpoint gate — it snapshots kernel/cmdline (redacted),
reset count, supervisor state, and captures into `GFX1103.md`,
commits, and pushes; it refuses to push credential-shaped strings:

```bash
bash platform/pre_reboot_checkpoint.sh        # document + commit + push
```

Note exact versions alongside: kernel release, module vermagic,
container/image, and which caches/checkpoints exist. Never reboot
on an unpushed working tree.

> **Step 2 is critical.** The reboot in step 3 can leave the system
> unbootable (bad kernel/module/cmdline), and anything not yet pushed
> is then unreachable — possibly permanently, if the disk must be
> wiped or the machine serviced. The pushed checkpoint (doc snapshot
> + commits) is the only surviving record of debug state, versions,
> and what was about to change; it is also what you recover from
> (fallback kernel from GRUB → pull last pushed checkpoint → resume
> at step 2, per step 7). Treat “documented, committed, pushed” as
> the precondition that makes the reboot safe to attempt, not as
> paperwork.

**3. Reboot (fresh variable state).**
Only through the gate, which reboots only after a successful push:

```bash
bash platform/pre_reboot_checkpoint.sh --reboot
```

After boot, re-baseline: kernel version, health check (small GEMM),
reset count (expect 0), `amdgpu.gttsize` and other cmdline params.

**4. Collect the crash dump immediately after the next wedge.**
Devcoredumps exist only briefly after a reset and reading one
consumes it, so capture during the reproducer run with a poller over
`/sys/class/devcoredump/devcd*/data` into the persistent crash dir.
Otherwise run the safe collector (devcoredump-first, **no** full
debugfs sweeps — they hang this kernel/GPU even when idle):

```bash
sudo bash platform/collect_gpu_crash_dump.sh   # -> logs/gpu-crash/
```

Keep the journal wedge context (reset/MES lines around the failure),
`dmesg`, and `rocm-smi` output with each capture. Redact UUIDs,
IPs, and MACs before anything from a capture is committed.

**5. Rebuild the stack — change exactly one variable.**
Cheapest first: (a) boot the other installed kernel version
(zero-build A/B); (b) module-only driver rebuilds — swap amdgpu/TTM
scheduler module sources *inside the running kernel's tree* so
vermagic matches, which allows A/B-testing different driver
snapshots on the **same** kernel (`CONFIG_MODVERSIONS=y` makes
incompatible builds fail load safely instead of corrupting);
(c) instrumented modules (MES queue-removal, reset sequence, TTM GTT
allocation paths) built the same way; (d) full kernel rebuild only
if the suspect code is built-in. Always keep the stock kernel/module
set bootable via GRUB as the fallback, and go through step 2 before
rebooting into a new stack.

**6. Retest with the identical reproducer, same order.**
Sanity GEMM → tester sections → generation-pattern → alloc-churn →
full workload. Compare against the previous cell: resets delta,
failure step, signature. Tabulate each cell (kernel × driver ×
result) in `GFX1103.md`.

**7. Repeat / bisect.**
Narrow by half each round: kernel versions → driver snapshots →
specific files/commits. A cell passes only when the reproducer that
reliably crashed before now runs clean (0 resets) repeatedly.
If the host becomes unbootable: boot the fallback kernel from GRUB,
pull the last pushed checkpoint, and resume the loop from step 2.
