"""Which window is the user looking at? Compositor-specific window geometry.

  hyprland  `hyprctl -j clients` + `hyprctl -j monitors` (global layout px)
  niri      `niri msg --json windows|workspaces|outputs` (WindowLayout, niri >= 25.08)
  x11       EWMH: _NET_CLIENT_LIST_STACKING, frame-adjusted geometry

All return WindowInfo rects in the same global logical-pixel space the gaze
uses (the desktop's coordinate space). Parsing is pure and fixture-tested;
only `windows()` shells out / talks to the X server.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Optional, Protocol


@dataclass
class WindowInfo:
    id: str
    app: str
    title: str
    x: int
    y: int
    w: int
    h: int
    focused: bool = False
    floating: bool = False
    stack: int = 0  # higher = drawn above

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px < self.x + self.w and self.y <= py < self.y + self.h

    def to_event(self) -> dict:
        d = asdict(self)
        d["rect"] = [d.pop("x"), d.pop("y"), d.pop("w"), d.pop("h")]
        d.pop("stack")
        return d


def window_at(windows: list[WindowInfo], x: float, y: float) -> Optional[WindowInfo]:
    hits = [w for w in windows if w.contains(x, y)]
    if not hits:
        return None
    return max(hits, key=lambda w: (w.floating, w.stack, w.focused))


class Locator(Protocol):
    name: str

    def windows(self) -> list[WindowInfo]: ...


def _run_json(*cmd: str):
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=1.0, check=True).stdout
    return json.loads(out)


# ---- Hyprland ---------------------------------------------------------------

def parse_hyprland(clients: list[dict], monitors: list[dict]) -> list[WindowInfo]:
    visible = {m.get("activeWorkspace", {}).get("id") for m in monitors}
    visible |= {m.get("specialWorkspace", {}).get("id") for m in monitors if m.get("specialWorkspace", {}).get("id")}
    out = []
    for c in clients:
        if not c.get("mapped", True) or c.get("hidden", False):
            continue
        if c.get("workspace", {}).get("id") not in visible:
            continue
        (x, y), (w, h) = c["at"], c["size"]
        fh = c.get("focusHistoryID", 999)
        out.append(WindowInfo(str(c.get("address", "")), c.get("class", ""), c.get("title", ""), int(x), int(y), int(w), int(h),
                              focused=fh == 0, floating=bool(c.get("floating")), stack=-int(fh)))
    return out


class HyprlandLocator:
    name = "hyprland"

    def windows(self) -> list[WindowInfo]:
        return parse_hyprland(_run_json("hyprctl", "-j", "clients"), _run_json("hyprctl", "-j", "monitors"))


# ---- niri -------------------------------------------------------------------

def parse_niri(windows: list[dict], workspaces: list[dict], outputs: dict) -> list[WindowInfo]:
    active = {ws["id"]: ws.get("output") for ws in workspaces if ws.get("is_active")}
    out = []
    for win in windows:
        ws = win.get("workspace_id")
        if ws not in active:
            continue
        lay = win.get("layout") or {}
        tile = lay.get("tile_pos_in_workspace_view")
        if tile is None:
            continue  # scrolled out of view
        o = (outputs.get(active[ws]) or {}).get("logical") or {}
        off = lay.get("window_offset_in_tile") or (0, 0)
        w, h = lay.get("window_size") or (0, 0)
        x = o.get("x", 0) + tile[0] + off[0]
        y = o.get("y", 0) + tile[1] + off[1]
        floating = bool(win.get("is_floating")) or lay.get("pos_in_scrolling_layout") is None
        out.append(WindowInfo(str(win.get("id")), win.get("app_id") or "", win.get("title") or "", int(x), int(y), int(w), int(h),
                              focused=bool(win.get("is_focused")), floating=floating, stack=1 if win.get("is_focused") else 0))
    return out


class NiriLocator:
    name = "niri"

    def windows(self) -> list[WindowInfo]:
        return parse_niri(_run_json("niri", "msg", "--json", "windows"), _run_json("niri", "msg", "--json", "workspaces"),
                          _run_json("niri", "msg", "--json", "outputs"))


# ---- X11 --------------------------------------------------------------------

class X11Locator:
    name = "x11"

    def __init__(self):
        from Xlib import X, display  # type: ignore

        self._X = X
        self._d = display.Display()
        self._root = self._d.screen().root
        self._atom = lambda n: self._d.intern_atom(n)

    def _prop(self, win, name, kind=None):
        p = win.get_full_property(self._atom(name), kind if kind is not None else self._X.AnyPropertyType)
        return p.value if p else None

    def windows(self) -> list[WindowInfo]:
        stacking = self._prop(self._root, "_NET_CLIENT_LIST_STACKING") or []
        active = (self._prop(self._root, "_NET_ACTIVE_WINDOW") or [0])[0]
        desk = (self._prop(self._root, "_NET_CURRENT_DESKTOP") or [0])[0]
        hidden = self._atom("_NET_WM_STATE_HIDDEN")
        out = []
        for i, wid in enumerate(stacking):
            try:
                win = self._d.create_resource_object("window", wid)
                wdesk = self._prop(win, "_NET_WM_DESKTOP")
                if wdesk is not None and wdesk[0] not in (desk, 0xFFFFFFFF):
                    continue
                if hidden in (self._prop(win, "_NET_WM_STATE") or []):
                    continue
                g = win.get_geometry()
                pos = win.translate_coords(self._root, 0, 0)
                name = self._prop(win, "_NET_WM_NAME") or self._prop(win, "WM_NAME") or b""
                cls = win.get_wm_class() or ("", "")
                title = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
                out.append(WindowInfo(hex(wid), cls[1] or cls[0], title, -pos.x, -pos.y, g.width, g.height,
                                      focused=wid == active, stack=i))
            except Exception:  # windows vanish between list and query
                continue
        return out


def detect() -> Optional[Locator]:
    try:
        if os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"):
            return HyprlandLocator()
        if os.environ.get("NIRI_SOCKET"):
            return NiriLocator()
        if os.environ.get("DISPLAY") and os.environ.get("XDG_SESSION_TYPE", "x11") != "wayland":
            return X11Locator()
    except Exception:
        return None
    return None


class CachedLocator:
    """Rate-limits compositor queries; window lists change slowly vs fixations."""

    def __init__(self, inner: Locator, max_age_ms: int = 250):
        self.inner, self.max_age = inner, max_age_ms / 1000
        self.name = inner.name
        self._at = 0.0
        self._wins: list[WindowInfo] = []

    def at(self, x: float, y: float) -> Optional[WindowInfo]:
        now = time.monotonic()
        if now - self._at > self.max_age:
            try:
                self._wins = self.inner.windows()
            except Exception:
                self._wins = []
            self._at = now
        return window_at(self._wins, x, y)
