"""Talon user script: relay Tobii gaze to the ddperc sidecar.

Copy (or symlink) into ~/.talon/user/ and run ddperc with --gaze talon.
Talon owns the Tobii 4C on Linux; this just forwards its gaze frames as UDP
datagrams to 127.0.0.1:47811, normalised to the main screen (0..1).

Verified on TURBO 2026-12-20 (~90 Hz). Written against Talon's tracking_system "gaze" event. If Talon's
log shows an AttributeError here, paste it back and we'll adjust the field names.
"""
import json
import socket
import time

from talon import tracking_system, ui

PORT = 47811
_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
_screen = ui.main_screen().rect


def _on_gaze(frame):
    g = frame.gaze  # Talon gives screen-normalised gaze
    x, y = float(g.x), float(g.y)
    if x == 0.0 and y == 0.0:  # Talon reports (0,0) when it has no gaze: not a real look
        return
    if x > 1.5 or y > 1.5:  # some versions report pixels
        x, y = (x - _screen.x) / _screen.width, (y - _screen.y) / _screen.height
    try:
        _sock.sendto(json.dumps({"x": x, "y": y, "t": time.monotonic()}).encode(), ("127.0.0.1", PORT))
    except OSError:
        pass


tracking_system.register("gaze", _on_gaze)
