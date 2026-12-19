# Linux Wayland and X11 Guide

On Linux, DeskDive detects your display server automatically and verifies that it answers, so a Wayland desktop that also exposes XWayland is recognized accurately. Run `deskdive doctor --json` to inspect the active backend and fix commands.

## Wayland is now built into official Linux releases

Starting with `v0.4.0`, both Linux release archives (`x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`, `GLIBC 2.39` baseline on Ubuntu 24.04) are compiled with `--features wayland`. If building from source, pass the feature flag explicitly:

```sh
cargo install --locked --features wayland --git https://github.com/lymvista/DeskDive
```

## Session selection

In rare ambiguous cases (such as nested compositors), an interactive terminal asks once and remembers your choice. In non-interactive contexts (pipes or `deskdive mcp`), DeskDive follows the declared session automatically.

```sh
deskdive run --session wayland                  # choose explicitly (also: --session x11)
DESKDIVE_SESSION=x11 deskdive run               # override from environment
deskdive run --forget-session                   # clear a remembered choice
deskdive mcp --print-config --session wayland   # keep --session in the printed MCP command
```

## Compositor matrix (`v0.4.0`)

| Compositor | Screen capture | Overlay & tray | Honest boundary |
| --- | --- | --- | --- |
| **KDE Plasma (KWin)** | `org.kde.KWin.ScreenShot2` (`21.24 ms` median on virtual KWin; `spectacle` fallback) | `wlr-layer-shell` Pill/Popover, 6 locales, `StatusNotifierWatcher` tray | Trusted `Confirm` / ACP approval cards refuse (`Unavailable`) without hardware input provenance |
| **Sway (wlroots)** | `grim` | `wlr-layer-shell` HUD, verified live `1.0 <-> 1.5` scale switching | Same hardware-origin boundary on trusted confirmation; click and type with `--features wlr-input` |
| **GNOME Shell** | `xdg-desktop-portal` ScreenCast (`266.5 ms` median nested) | No `wlr-layer-shell` on GNOME | Overlay unavailable; `doctor` and `self-check` report it explicitly |
| **Hyprland (wlroots)** | `grim` | `wlr-layer-shell` | Click and type with `--features wlr-input` (see below); nested container test lacked a usable output |
| **niri** | `grim` | `wlr-layer-shell` | Click and type with `--features wlr-input` (see below) |

## Native Wayland input on wlroots compositors (`wlr-input`)

Hyprland (Omarchy), niri and Sway can be driven natively, so DeskDive clicks and types into Wayland windows instead of capturing only. It is an opt-in cargo feature, not in the release archives:

```sh
# build dependencies: libxkbcommon headers and pkg-config
#   Debian/Ubuntu: sudo apt install libxkbcommon-dev pkg-config
#   Arch/Omarchy:  sudo pacman -S libxkbcommon pkgconf
cargo install --locked --features wlr-input --git https://github.com/lymvista/DeskDive
deskdive doctor --session wayland     # "Input injection  YES" when everything below holds
deskdive run --session wayland        # choose native Wayland; plain `run` still prefers XWayland/X11
```

It needs three compositor protocols (`doctor` names any that are missing): `zwlr_virtual_pointer_manager_v1`, `zwp_virtual_keyboard_manager_v1` and `zwlr_foreign_toplevel_manager_v1`. Input is delivered through [`wdotool-core`](https://github.com/cushycush/wdotool) 0.5.3 (pinned).

- **Focus check.** Before any key goes down, and every 16 typed characters, DeskDive reads the compositor's activated toplevel. It types only if that is the window the action targeted (the window named by a `focus_window` step, otherwise the window it saw when it last looked at the screen). If not, it waits up to 1.5 s for focus to arrive, then refuses with a `Refused, focus check failed` error and sends nothing. A mouse click clears the named target, since a click moves focus on purpose.
- **Layout-correct text.** Text is typed as keys of your active xkb layout (`XKB_DEFAULT_*`, or the system default). DeskDive never uploads a temporary keymap, which is how another tool turned `hello wayland` into `11234561578`. A character your layout has no key for (for example `é` on a US layout) makes DeskDive refuse the whole text before anything is typed; use the clipboard paste action for those.
- **Human takeover.** DeskDive keeps pausing when you touch the real mouse or keyboard, by reading `/dev/input/event*` (read-only). That needs read access to those devices, normally membership of the `input` group:

  ```sh
  sudo usermod -aG input "$USER"   # then log out and back in
  ```

  **Trade-off:** any process you run with `input` access can read raw keystrokes from every keyboard. A narrower udev rule that grants only your keyboard and mouse to your user is a safer alternative. If the devices cannot be read, DeskDive does not enable input at all (fail closed) and `doctor` says why. It never injects without the takeover watch.
- **Not covered:** GNOME and KDE (they need the libei RemoteDesktop portal) and COSMIC (virtual keyboard only). Those stay capture-only. Trusted `Confirm` cards still refuse on native Wayland: evdev proves a physical device but not which window a click reached.

## KDE Plasma registration

Run `deskdive register` once (or `deskdive register --overwrite` to update an existing entry while keeping unrelated keys) so KWin authorizes `ScreenShot2` in `~/.local/share/applications/deskdive.desktop`. `deskdive doctor` checks whether the entry is present without modifying it.

## Safety boundary on native Wayland

Because current Wayland pointer backends do not expose physical input origin, `Confirm` and ACP permission cards return `Unavailable` on native Wayland (fail-closed). On Wayland desktops that provide XWayland, `--session x11` remains available for full interactive confirmation.

Wayland compositors vary across distributions and GPU drivers. Issues and PRs with `deskdive doctor --json` output are welcome in the issue tracker or the Wayland thread in GitHub Discussions.
