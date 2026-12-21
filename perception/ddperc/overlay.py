"""ddperc-overlay: click-through display for the companion dot, mic-gate state,
dwell ring, radial menu and (optionally) a gaze dot.

It draws ddperc's events. Wayland uses wlr-layer-shell (niri, Hyprland, Sway)
via gtk-layer-shell; X11 uses an override-redirect RGBA window. Input passes
through everywhere except on the dot itself, which the mouse can drag to a new
place; ddperc is told where over the same socket and remembers it.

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
from .overlay_draw import NOTES, OverlayState, draw


def _reader(path: Path, on_event, on_state, conn: list) -> None:
    """`conn` holds the live socket, for sending."""
    while True:
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(str(path))
            conn[:] = [s]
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
        conn.clear()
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

    conn: list[socket.socket] = []
    region: list = [None]  # the input region in use, to change it only when needed

    def set_input_region(*_):
        # Only the dot takes the mouse: every other click and scroll goes to the window below.
        rects = st.click_rects()
        if not st.drag and rects != region:
            region[:] = rects
            win.input_shape_combine_region(cairo.Region([cairo.RectangleInt(*r) for r in rects]))

    def send(msg: dict) -> None:
        if conn:
            try:
                conn[0].sendall((json.dumps(msg) + "\n").encode())
            except OSError:
                pass

    def send_place(done: bool) -> None:
        if st.sprite:
            send({"type": "companion_move", "x": st.sprite[0], "y": st.sprite[1], "done": done})

    pressed = [None]  # where the button went down on the dot, to tell a click from a drag

    def on_press(_w, e):
        if e.button != 1:
            return True
        if st.calib and st.calib.get("phase") in ("cal", "check", "working"):
            send({"type": "calibration_cancel"})
        elif st.petals:
            pid = st.petal_at(e.x, e.y)
            if pid:
                send({"type": "menu_click", "id": pid})
        elif st.grab_rect():
            st.drag = (e.x - st.sprite[0], e.y - st.sprite[1])
            pressed[0] = (e.x, e.y)
            send_place(False)
        return True

    def on_motion(_w, e):
        if st.drag:
            st.drag_to(e.x, e.y)
            send_place(False)
            area.queue_draw()
        return True

    def on_release(_w, e):
        if st.drag and e.button == 1:
            st.drag_to(e.x, e.y)
            st.drag = None
            send_place(True)
            if pressed[0] and abs(e.x - pressed[0][0]) + abs(e.y - pressed[0][1]) < 6:
                send({"type": "companion_click"})
            pressed[0] = None
            set_input_region()
            area.queue_draw()
        return True

    area.add_events(Gdk.EventMask.BUTTON_PRESS_MASK | Gdk.EventMask.BUTTON_RELEASE_MASK | Gdk.EventMask.POINTER_MOTION_MASK)
    area.connect("button-press-event", on_press)
    area.connect("motion-notify-event", on_motion)
    area.connect("button-release-event", on_release)
    win.connect("realize", set_input_region)
    win.connect("destroy", Gtk.main_quit)

    NOTE_MS = 2500
    note_timer = [0]
    ticking = [0.0]  # time of the last animation step; 0 = not running

    def clear_note() -> bool:
        note_timer[0], st.note = 0, None
        area.queue_draw()
        return False

    said_timer = [0]

    def clear_said() -> bool:
        said_timer[0], st.said = 0, None
        area.queue_draw()
        return False

    def spin() -> bool:
        """Turn the ring around the dot while DeskDive works."""
        if st.state != "running" or not st.sprite:
            spinning[0] = False
            area.queue_draw()
            return False
        st.spin = time.monotonic() % 1.2
        x, y, w, h = st.sprite
        area.queue_draw_area(x, y, w, h)
        return True

    spinning = [False]

    def tick() -> bool:
        """Glide the gaze spot and ease the menu in, redrawing only what moved."""
        g, t = st.glow, time.monotonic()
        if g is None:
            ticking[0] = 0.0
            return False
        old, dt = g.area(), t - ticking[0]
        g.step(dt)
        st.age += dt
        ticking[0] = t
        if st.petals:  # the whole menu, so the glow never redraws half a line
            area.queue_draw()
            return True
        for r in (old, g.area()):
            if r:
                area.queue_draw_area(*r)
        return True

    def handle(ev: dict) -> bool:
        redraw, note = st.apply(ev), st.note
        if ev.get("type") == "say" and st.said:
            if said_timer[0]:
                GLib.source_remove(said_timer[0])
            said_timer[0] = GLib.timeout_add(min(12000, 2500 + 60 * len(st.said)), clear_said)  # time to read it
        if st.state == "running" and not spinning[0]:
            spinning[0] = True
            GLib.timeout_add(33, spin)
        if st.glow and not ticking[0]:
            ticking[0] = time.monotonic()
            GLib.timeout_add(16, tick)
        if redraw and note and ev.get("type") in NOTES:
            if note_timer[0]:
                GLib.source_remove(note_timer[0])
            note_timer[0] = GLib.timeout_add(NOTE_MS, clear_note)
        if redraw:
            set_input_region()
            area.queue_draw()
        return False

    def set_connected(ok: bool) -> bool:
        if not ok:
            st.gate, st.petals, st.title, st.dwell, st.targets = "closed", [], None, 0.0, []
            area.queue_draw()
        return False

    threading.Thread(
        target=_reader,
        args=(a.socket, lambda ev: GLib.idle_add(handle, ev), lambda ok: GLib.idle_add(set_connected, ok), conn),
        daemon=True,
    ).start()

    win.show_all()
    set_input_region()
    try:
        Gtk.main()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
