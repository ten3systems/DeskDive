"""Sleep and wake: when to stop listening and watching, and what may start it again.

Asleep means: mic closed, menu, gestures and focus triggers off, camera looked at twice a
second only to see whether someone is there. `Sleeper` holds the rules; `ScreenLock` and
`Hotkey` are the two inputs that aren't the camera, the tracker or the menu.

`ddperc-sleep` switches a running ddperc between asleep and awake, for a compositor key
binding where ddperc can't take the key itself (Wayland).
"""
from __future__ import annotations

import json
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class Sleeper:
    seen_ms: int  # when a face or eyes were last there
    away_ms: int = 20_000
    by: Optional[str] = None  # what put it to sleep; None = awake
    locked: bool = False

    @property
    def asleep(self) -> bool:
        return self.by is not None

    def away(self, t_ms: int) -> bool:
        return not self.asleep and t_ms - self.seen_ms >= self.away_ms

    def sleep(self, by: str) -> bool:
        """True if this put it to sleep. Locking takes over from being away, so that
        unlocking wakes it; a sleep you asked for outlasts the lock."""
        if self.asleep:
            if by == "lock" and self.by == "away":
                self.by = by
            return False
        self.by = by
        return True

    def wake(self, t_ms: int) -> bool:
        """True if this woke it. Nothing wakes it behind a lock screen."""
        if not self.asleep or self.locked:
            return False
        self.by, self.seen_ms = None, t_ms
        return True


class ScreenLock:
    """`locked` follows the desktop's screen-lock service (GNOME, or the freedesktop name KDE uses)."""

    SERVICES = (("org.gnome.ScreenSaver", "/org/gnome/ScreenSaver"), ("org.freedesktop.ScreenSaver", "/org/freedesktop/ScreenSaver"))

    def __init__(self) -> None:
        self.locked = False
        self._proc: Optional[subprocess.Popen] = None
        self._stop = False
        self.service = next((s for s in self.SERVICES if self._ask(s) is not None), None)
        if self.service:
            self.locked = bool(self._ask(self.service))
            threading.Thread(target=self._follow, name="ddperc-lock", daemon=True).start()

    @staticmethod
    def _ask(service: tuple[str, str]) -> Optional[bool]:
        name, path = service
        try:
            r = subprocess.run(["gdbus", "call", "--session", "--timeout", "2", "--dest", name, "--object-path", path, "--method", f"{name}.GetActive"],
                               capture_output=True, text=True, timeout=4)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return "true" in r.stdout if r.returncode == 0 else None

    def _follow(self) -> None:
        name, path = self.service
        while not self._stop:
            self._proc = subprocess.Popen(["gdbus", "monitor", "--session", "--dest", name, "--object-path", path],
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            now = self._ask(self.service)  # after the monitor started, so no change falls in between
            if now is not None:
                self.locked = now
            for line in self._proc.stdout:
                m = re.search(r"\.ActiveChanged \((true|false)", line)
                if m:
                    self.locked = m[1] == "true"
            self._proc.wait()
            time.sleep(1)

    def stop(self) -> None:
        self._stop = True
        if self._proc:
            self._proc.terminate()


class Hotkey:
    """Super+Escape, taken from the X server so no other window gets it. X11 only."""

    def __init__(self) -> None:
        self._pressed: "queue.Queue[None]" = queue.Queue()
        self.works = False
        from .focus import x11_session

        if not x11_session():
            return
        try:
            from Xlib import X, XK, display, error

            d = display.Display()
            root = d.screen().root
            code = d.keysym_to_keycode(XK.XK_Escape)
            taken = error.CatchError(error.BadAccess)
            for locks in (0, X.LockMask, X.Mod2Mask, X.LockMask | X.Mod2Mask):  # whatever Caps and Num Lock say
                root.grab_key(code, X.Mod4Mask | locks, True, X.GrabModeAsync, X.GrabModeAsync, onerror=taken)
            d.sync()
        except Exception:  # no display, or no such key
            return
        if taken.get_error():
            d.close()
            return
        self.works = True
        threading.Thread(target=self._listen, args=(d, X), name="ddperc-hotkey", daemon=True).start()

    def _listen(self, d, X) -> None:
        released = None
        while True:
            try:
                e = d.next_event()
            except Exception:  # the display went away
                self.works = False
                return
            if e.type == X.KeyRelease:
                released = e.time
            elif e.type == X.KeyPress and (released is None or e.time - released > 30):  # a held key repeats as release + press at once
                self._pressed.put(None)

    def pressed(self) -> bool:
        """Whether it was pressed since the last call."""
        n = 0
        while not self._pressed.empty():
            self._pressed.get()
            n += 1
        return n % 2 == 1


def main(argv: list[str] | None = None) -> None:
    """Switch a running ddperc between asleep and awake, and say which it is now."""
    import argparse
    import socket
    from pathlib import Path

    from .events import default_socket_path

    ap = argparse.ArgumentParser(prog="ddperc-sleep", description=main.__doc__)
    ap.add_argument("--socket", type=Path, default=default_socket_path())
    a = ap.parse_args(argv)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(5)
    try:
        s.connect(str(a.socket))
        was = None
        for line in s.makefile():
            e = json.loads(line)
            if e.get("type") != "sleep":
                continue
            if was is None:
                was = e["asleep"]
                s.sendall(b'{"type":"sleep_toggle"}\n')
            elif e["asleep"] != was:
                print("asleep" if e["asleep"] else "awake")
                return
    except OSError as e:
        raise SystemExit(f"ddperc did not answer: {e}" + (" (it stays asleep while the screen is locked)" if isinstance(e, TimeoutError) else ""))


if __name__ == "__main__":
    main()
