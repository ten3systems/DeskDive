#!/usr/bin/env python3
"""Free a mouse that GNOME has frozen (X11). Does nothing when the mouse works.

GNOME can open a window's right-click menu while an app still holds the mouse.
The next click on another window then freezes the pointer for good: GNOME holds
it and never answers. Stopping hands-free can't cure that, so this does: it
closes the menu with Escape, then has the X server drop the hold, through a key
action that is switched on for that moment only. No window or program is closed.

Prints what it found. Exit 0: the mouse works. 1: still frozen.
"""

import os
import shutil
import subprocess as sp
import sys
import time
from ctypes import CDLL, byref, c_int, c_uint, c_ulong, c_void_p

UNGRAB = """    interpret XF86Ungrab+AnyOfOrNone(all) {
        action= Private(type=0x86,data[0]=0x55,data[1]=0x6e,data[2]=0x67,data[3]=0x72,data[4]=0x61,data[5]=0x62,data[6]=0x00);
    };
"""


def with_ungrab(keymap: str) -> str:
    """The same keymap, with the "drop all holds" key action added before the first rule."""
    at = keymap.index("    interpret ", keymap.index("xkb_compatibility"))
    return keymap[:at] + UNGRAB + keymap[at:]


class Pointer:
    def __init__(self, name: str):
        self.x, self.t = CDLL("libX11.so.6"), CDLL("libXtst.so.6")
        self.x.XOpenDisplay.restype = c_void_p
        self.d = c_void_p(self.x.XOpenDisplay(name.encode()))
        if not self.d:
            raise OSError(f"no X display {name}")
        self.x.XDefaultRootWindow.argtypes = [c_void_p]
        self.x.XDefaultRootWindow.restype = c_ulong
        self.root = self.x.XDefaultRootWindow(self.d)

    def at(self) -> tuple[int, int]:
        a, b, m = c_ulong(), c_ulong(), c_uint()
        x, y, i, j = c_int(), c_int(), c_int(), c_int()
        self.x.XQueryPointer(self.d, c_ulong(self.root), byref(a), byref(b), byref(x), byref(y), byref(i), byref(j), byref(m))
        return x.value, y.value

    def nudge(self, dx: int) -> None:
        self.t.XTestFakeRelativeMotionEvent(self.d, dx, 0, c_ulong(0))
        self.x.XSync(self.d, 0)

    def frozen(self) -> bool:
        """Whether the pointer ignores being moved, for a whole second (GNOME may be busy for a moment)."""
        for i in range(10):
            was = self.at()
            self.nudge(1 if i % 2 else -1)  # both ways: at a screen edge one of them can't move
            time.sleep(0.1)
            if self.at() != was:
                self.nudge(-1 if i % 2 else 1)
                return False
        return True

    def release_buttons(self) -> None:
        """Let go of software-pressed buttons. A button held by hand is another device and is left alone."""
        for button in (1, 2, 3):
            self.t.XTestFakeButtonEvent(self.d, c_uint(button), 0, c_ulong(0))
        self.x.XSync(self.d, 0)


def main() -> int:
    name = os.environ.get("DISPLAY")
    if not name or os.environ.get("XDG_SESSION_TYPE") == "wayland":
        return 0
    pointer = Pointer(name)
    pointer.release_buttons()
    if not pointer.frozen():
        print("Mouse: free.")
        return 0
    print("Mouse: frozen by GNOME. Freeing it")
    if not (shutil.which("xkbcomp") and shutil.which("xdotool")):
        print("This needs xkbcomp and xdotool: sudo apt install x11-xkb-utils xdotool")
        return 1
    keymap = sp.run(["xkbcomp", "-w", "0", name, "-"], capture_output=True, text=True, check=True).stdout
    sp.run(["xdotool", "key", "Escape"], check=False)
    time.sleep(0.3)
    try:
        sp.run(["xkbcomp", "-w", "0", "-", name], input=with_ungrab(keymap), text=True, check=True, stderr=sp.DEVNULL)
        sp.run(["xdotool", "key", "XF86Ungrab"], check=False)
        time.sleep(0.3)
    finally:
        sp.run(["xkbcomp", "-w", "0", "-", name], input=keymap, text=True, check=False, stderr=sp.DEVNULL)
    pointer.release_buttons()
    if pointer.frozen():
        print("Still frozen. Signing out and in clears it, but closes your windows.")
        return 1
    print("Mouse: free again. Clicks you made while it was frozen may have landed just now.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
