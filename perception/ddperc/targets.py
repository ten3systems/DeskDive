"""Rings on things you can click ("show me"): look at one to pick it.

DeskDive sends the list and does the clicking; this only says which one you
looked at. The ring nearest your gaze is the one that fills, so you see what
will be picked before it is. Nothing is picked in the first moment, because the
rings appear where you're already looking.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .gaze import GazeSample
from .menu import MenuEvent

MAX_TARGETS = 60


@dataclass
class TargetPicker:
    dwell_ms: int = 900
    settle_ms: int = 700  # time to see the rings first
    reach: int = 90  # px outside a box that still counts as looking at it (tracker error is about a centimetre)
    stick: int = 30  # px another box must be nearer by before the ring moves to it
    idle_ms: int = 8000  # with nothing looked at
    limit_ms: int = 30000
    targets: list[dict] = field(default_factory=list)
    _opened: int = 0
    _busy: int = 0  # last time a target was looked at
    _on: Optional[int] = None
    _since: int = 0
    _last_seen: int = 0
    _shown: float = 0.0

    @property
    def is_open(self) -> bool:
        return bool(self.targets)

    def open(self, targets: list, t_ms: int) -> list[MenuEvent]:
        good = []
        for t in targets[:MAX_TARGETS]:
            try:
                x, y, w, h = (int(v) for v in t["rect"])
                if w > 0 and h > 0:
                    good.append({"id": int(t["id"]), "name": str(t.get("name", ""))[:60], "rect": [x, y, w, h]})
            except (KeyError, TypeError, ValueError):
                continue
        self.targets, self._opened, self._busy, self._on, self._shown = good, t_ms, t_ms, None, 0.0
        return [MenuEvent("targets_open", {"targets": good})]

    def close(self, reason: str) -> list[MenuEvent]:
        if not self.targets:
            return []
        self.targets, self._on = [], None
        return [MenuEvent("targets_close", {"reason": reason})]

    def _distance(self, i: int, x: float, y: float) -> float:
        tx, ty, w, h = self.targets[i]["rect"]
        dx, dy = max(tx - x, 0, x - tx - w), max(ty - y, 0, y - ty - h)
        # The centre breaks ties between boxes that touch or overlap.
        return (dx * dx + dy * dy) ** 0.5 + 0.05 * (abs(x - tx - w / 2) + abs(y - ty - h / 2))

    def push(self, s: GazeSample) -> list[MenuEvent]:
        if not self.targets:
            return []
        t = s.t_ms
        if t - self._busy > self.idle_ms or t - self._opened > self.limit_ms:
            return self.close("timeout")
        if t - self._opened < self.settle_ms:
            return []
        if not s.valid:  # a blink neither counts nor cancels; losing the eyes for a second does
            if self._on is not None and t - self._last_seen > 1000:
                self._on = None
                return [MenuEvent("targets_hover", {"id": None, "p": 0.0})]
            return []
        near = [(self._distance(i, s.x, s.y), i) for i in range(len(self.targets))]
        d, i = min(near)
        if self._on is not None and i != self._on and near[self._on][0] <= self.reach and near[self._on][0] - d < self.stick:
            d, i = near[self._on]
        if d > self.reach:
            if self._on is not None and t - self._last_seen > 150:
                self._on = None
                return [MenuEvent("targets_hover", {"id": None, "p": 0.0})]
            return []
        self._busy = self._last_seen = t
        if i != self._on:
            self._on, self._since, self._shown = i, t, 0.0
            return [MenuEvent("targets_hover", {"id": self.targets[i]["id"], "p": 0.0})]
        p = min(1.0, (t - self._since) / self.dwell_ms)
        if p >= 1.0:
            hit = self.targets[i]
            return [MenuEvent("target_pick", {"id": hit["id"], "name": hit["name"]}), *self.close("picked")]
        if p - self._shown >= 0.1:
            self._shown = p
            return [MenuEvent("targets_hover", {"id": self.targets[i]["id"], "p": round(p, 2)})]
        return []
