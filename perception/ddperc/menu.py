"""Radial fly-out menu driven by gaze.

Pure logic: the overlay process only draws what this emits, and DeskDive only
acts on `menu_select`. Petals fan out from the activation target towards the
screen centre, so a corner companion opens its menu into the screen.

  closed --(companion dwell)--> open --(petal dwell)--> select, closed
                                  |--(valid gaze away >= look_away_ms)--> closed
                                  |--(timeout_ms)--> closed
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .gaze import DwellTarget, GazeSample, Rect

DEFAULT_ITEMS = [
    {"id": "dictate", "label": "Dictate"},
    {"id": "mute", "label": "Mute"},
    {"id": "pause_resume", "label": "Pause / resume"},
    {"id": "stop", "label": "Stop"},
]


@dataclass
class MenuItem:
    id: str
    label: str
    command: Optional[str] = None  # free text sent to DeskDive as a command (goes through its gate)


@dataclass
class Petal:
    item: MenuItem
    rect: Rect
    target: DwellTarget


@dataclass
class MenuConfig:
    items: list[MenuItem] = field(default_factory=lambda: [MenuItem(**i) for i in DEFAULT_ITEMS])
    radius: int = 300  # px from companion centre to petal centre
    petal: int = 190  # px square; ~40 mm on Dave's panel, above the tracker's edge error
    spread_deg: float = 140.0  # total fan angle
    petal_dwell_ms: int = 450
    look_away_ms: int = 700
    timeout_ms: int = 8000

    @classmethod
    def load(cls, path: Path) -> "MenuConfig":
        m = json.loads(path.read_text())
        items = [MenuItem(str(i["id"]), str(i.get("label", i["id"])), i.get("command")) for i in m.get("items", DEFAULT_ITEMS)]
        kw = {k: m[k] for k in ("radius", "petal", "spread_deg", "petal_dwell_ms", "look_away_ms", "timeout_ms") if k in m}
        return cls(items=items, **kw)


def _fits(cx: float, cy: float, r: float, a: float, half: float, screen: tuple[int, int]) -> bool:
    px, py = cx + r * math.cos(a), cy + r * math.sin(a)
    return half <= px <= screen[0] - half and half <= py <= screen[1] - half


def _on_screen_arc(cx: float, cy: float, r: float, half: float, screen: tuple[int, int], toward: float) -> tuple[float, float]:
    """Largest arc of angles around `toward` where a petal fits unclamped."""
    step = math.radians(2)
    if not _fits(cx, cy, r, toward, half, screen):
        return toward, toward
    lo = hi = toward
    while hi - toward < math.pi and _fits(cx, cy, r, hi + step, half, screen):
        hi += step
    while toward - lo < math.pi and _fits(cx, cy, r, lo - step, half, screen):
        lo -= step
    return lo, hi


def layout(cfg: MenuConfig, anchor: Rect, screen: tuple[int, int]) -> list[tuple[MenuItem, Rect]]:
    """Place petals on an arc around `anchor`, fanned towards the screen centre.

    Only angles where a whole petal fits on screen are used (so a corner
    companion fans into the screen), and the radius grows until neighbouring
    petals don't overlap.
    """
    sw, sh = screen
    cx, cy = anchor.x + anchor.w / 2, anchor.y + anchor.h / 2
    toward = math.atan2(sh / 2 - cy, sw / 2 - cx)
    n = len(cfg.items)
    half = cfg.petal / 2
    min_gap = cfg.petal * 1.42  # centre distance that keeps squares apart at any angle
    r = float(cfg.radius)
    angles: list[float] = [toward]
    for _ in range(40):
        lo, hi = _on_screen_arc(cx, cy, r, half, screen, toward)
        span = min(hi - lo, math.radians(cfg.spread_deg))
        mid = min(max(toward, lo + span / 2), hi - span / 2)
        if n == 1:
            angles = [mid]
            break
        delta = span / (n - 1)
        angles = [mid - span / 2 + delta * i for i in range(n)]
        if 2 * r * math.sin(delta / 2) >= min_gap:
            break
        r += 20
    out = []
    for item, a in zip(cfg.items, angles):
        px, py = cx + r * math.cos(a), cy + r * math.sin(a)
        x = int(min(max(px - half, 0), sw - cfg.petal))
        y = int(min(max(py - half, 0), sh - cfg.petal))
        out.append((item, Rect(x, y, cfg.petal, cfg.petal)))
    return out


@dataclass
class MenuEvent:
    type: str  # menu_open | menu_hover | menu_select | menu_close
    fields: dict


class RadialMenu:
    def __init__(self, cfg: MenuConfig, anchor: Rect, screen: tuple[int, int]):
        self.cfg, self.anchor, self.screen = cfg, anchor, screen
        self.petals: list[Petal] = []
        self._opened_ms = 0
        self._away_since: Optional[int] = None
        self._hover: dict[str, float] = {}

    @property
    def is_open(self) -> bool:
        return bool(self.petals)

    def open(self, t_ms: int) -> MenuEvent:
        self.petals = [
            Petal(item, rect, DwellTarget(f"petal:{item.id}", rect, dwell_ms=self.cfg.petal_dwell_ms, pad=16))
            for item, rect in layout(self.cfg, self.anchor, self.screen)
        ]
        self._opened_ms, self._away_since, self._hover = t_ms, None, {}
        return MenuEvent("menu_open", {
            "anchor": [self.anchor.x, self.anchor.y, self.anchor.w, self.anchor.h],
            "petals": [{"id": p.item.id, "label": p.item.label, "rect": [p.rect.x, p.rect.y, p.rect.w, p.rect.h]} for p in self.petals],
        })

    def close(self, reason: str) -> MenuEvent:
        self.petals = []
        return MenuEvent("menu_close", {"reason": reason})

    def push(self, s: GazeSample) -> list[MenuEvent]:
        if not self.is_open:
            return []
        out: list[MenuEvent] = []
        if s.t_ms - self._opened_ms > self.cfg.timeout_ms:
            return [self.close("timeout")]
        for p in self.petals:
            progress, fired = p.target.push(s)
            if fired:
                fields = {"id": p.item.id, "label": p.item.label}
                if p.item.command:
                    fields["command"] = p.item.command
                return [MenuEvent("menu_select", fields), self.close("selected")]
            last = self._hover.get(p.item.id, 0.0)
            if (progress > 0 and abs(progress - last) >= 0.1) or (progress == 0 and last > 0):
                self._hover[p.item.id] = progress
                out.append(MenuEvent("menu_hover", {"id": p.item.id, "p": round(progress, 2)}))
        if s.valid:
            near = self.anchor.contains(s.x, s.y, 40) or any(p.rect.contains(s.x, s.y, 40) for p in self.petals)
            if near:
                self._away_since = None
            elif self._away_since is None:
                self._away_since = s.t_ms
            elif s.t_ms - self._away_since >= self.cfg.look_away_ms:
                return out + [self.close("look_away")]
        return out
