"""ddperc-overlay: click-through display for the companion dot, mic-gate state,
dwell ring, radial menu and (optionally) a gaze dot.

Display only: it draws ddperc's events and never acts. Wayland uses
wlr-layer-shell (niri, Hyprland, Sway) via gtk-layer-shell; X11 uses an
override-redirect RGBA window. Input passes through everywhere (empty input
region), so it can't steal clicks or focus.

  ddperc-overlay [--show-gaze] [--socket PATH]

Needs PyGObject with GTK 3 (`python3-gi gir1.2-gtk-3.0`) and, on Wayland,
`gir1.2-gtklayershell-0.1`. Use the system Python or a venv created with
--system-site-packages so `gi` is importable.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from pathlib import Path

from .events import default_socket_path
from .overlay_draw import OverlayState, draw


def _reader(path: Path, on_event, on_state) -> None:
    while True:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(path))
            on_state(True)
            buf = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    try:
                        on_event(json.loads(line))
                    except ValueError:
                        pass
        except OSError:
            pass
        on_state(False)
        time.sleep(1.0)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ddperc-overlay")
    ap.add_argument("--socket", type=Path, default=default_socket_path())
    ap.add_argument("--show-gaze", action="store_true")
    a = ap.parse_args(argv)

    import cairo
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk

    wayland = bool(os.environ.get("WAYLAND_DISPLAY")) and os.environ.get("GDK_BACKEND", "wayland").startswith("wayland")
    LayerShell = None
    if wayland:
        try:
            gi.require_version("GtkLayerShell", "0.1")
            from gi.repository import GtkLayerShell as LayerShell  # type: ignore
        except (ValueError, ImportError):
            raise SystemExit("Wayland session: install gtk-layer-shell (gir1.2-gtklayershell-0.1) for the overlay")

    st = OverlayState(show_gaze=a.show_gaze)
    win = Gtk.Window(type=Gtk.WindowType.TOPLEVEL if LayerShell else Gtk.WindowType.POPUP)
    win.set_app_paintable(True)
    win.set_decorated(False)
    win.set_accept_focus(False)
    win.set_title("ddperc-overlay")
    visual = win.get_screen().get_rgba_visual()
    if visual is not None:
        win.set_visual(visual)

    if LayerShell:
        LayerShell.init_for_window(win)
        LayerShell.set_layer(win, LayerShell.Layer.OVERLAY)
        for edge in (LayerShell.Edge.TOP, LayerShell.Edge.BOTTOM, LayerShell.Edge.LEFT, LayerShell.Edge.RIGHT):
            LayerShell.set_anchor(win, edge, True)
        LayerShell.set_exclusive_zone(win, -1)
        try:
            LayerShell.set_keyboard_mode(win, LayerShell.KeyboardMode.NONE)
        except AttributeError:
            LayerShell.set_keyboard_interactivity(win, False)
        LayerShell.set_namespace(win, "ddperc-overlay")
        origin = (0, 0)
    else:
        scr = win.get_screen()
        win.move(0, 0)
        win.resize(scr.get_width(), scr.get_height())
        win.set_keep_above(True)
        origin = (0, 0)

    area = Gtk.DrawingArea()
    win.add(area)

    def on_draw(_w, ctx):
        draw(ctx, st, origin)
        return False

    area.connect("draw", on_draw)

    def make_click_through(*_):
        # Empty input region: every click and scroll goes to the window below.
        win.input_shape_combine_region(cairo.Region())

    win.connect("realize", make_click_through)
    win.connect("destroy", Gtk.main_quit)

    def handle(ev: dict) -> bool:
        if st.apply(ev):
            area.queue_draw()
        return False

    def set_connected(ok: bool) -> bool:
        if not ok:
            st.gate, st.petals, st.title, st.dwell = "closed", [], None, 0.0
            area.queue_draw()
        return False

    threading.Thread(
        target=_reader,
        args=(a.socket, lambda ev: GLib.idle_add(handle, ev), lambda ok: GLib.idle_add(set_connected, ok)),
        daemon=True,
    ).start()

    win.show_all()
    make_click_through()
    try:
        Gtk.main()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
