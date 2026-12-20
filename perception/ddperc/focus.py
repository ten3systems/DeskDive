"""Ways to say "focus the window I'm looking at": wink, double blink, raised brows, a double "tsk".

Each one is switched on or off in the menu. They only say *that* you asked and when
you started; the caller looks up which window you were looking at just before that,
because closing an eye disturbs the gaze.

  wink    one eye shut for 0.2-1.2 s while the other keeps the gaze alive, head level
  blink   two deliberate (slower than natural) blinks in a row
  brows   brows up for 0.9 s, relative to your resting brows. Lively listening does it too
  click   two tongue clicks ("tsk tsk") in a quiet moment, with no key or mouse press near them
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Callable, Optional

TRIGGERS = {"wink": "Wink", "blink": "Double blink", "brows": "Raise brows", "click": "Tsk tsk"}


@dataclass
class FocusConfig:
    shut: float = 0.5            # eyeBlink score of a shut eye
    wink_diff: float = 0.3       # the shut eye's score over the other's
    wink_ms: tuple[int, int] = (200, 1200)
    level_deg: float = 8.0       # looking down at the keyboard also looks like one eye shut
    blink_ms: tuple[int, int] = (120, 600)   # natural blinks are mostly shorter than this
    blink_gap_ms: tuple[int, int] = (60, 450)
    blink_calm_ms: int = 800     # eyes open this long before the first one
    brow_delta: float = 0.12     # over the resting value
    brow_ms: int = 900
    rest_ms: int = 10000
    again_ms: int = 1500         # no second trigger this soon


def _mean(blend: dict, *keys: str) -> float:
    return sum(float(blend.get(k, 0.0)) for k in keys) / len(keys)


def brow_height(blend: dict) -> float:
    """Dave's raised brows hardly score as "up"; they show as "down" letting go."""
    return _mean(blend, "browInnerUp", "browOuterUpLeft", "browOuterUpRight") - _mean(blend, "browDownLeft", "browDownRight")


class FaceTriggers:
    def __init__(self, cfg: Optional[FocusConfig] = None):
        self.cfg = cfg or FocusConfig()
        self._rest: deque[tuple[int, float, float]] = deque()  # t, pitch, brow height
        self._last = -10**9
        self.reset()

    def reset(self) -> None:
        self._wink: Optional[tuple[int, str]] = None
        self._shut: Optional[int] = None
        self._blinks: deque[tuple[int, int]] = deque(maxlen=3)  # start, end
        self._brow: Optional[int] = None

    def push(self, t: int, blend: dict, pitch: float, present: bool, gaze: bool, on: set[str]) -> Optional[tuple[str, int]]:
        """(trigger, when it started). `gaze`: the tracker sees at least one eye right now."""
        c = self.cfg
        if not present:
            self.reset()
            return None
        brow = brow_height(blend)
        if not self._rest or t - self._rest[-1][0] >= 100:
            self._rest.append((t, pitch, brow))
            while t - self._rest[0][0] > c.rest_ms:
                self._rest.popleft()
        if len(self._rest) < 20:
            return None
        level = abs(pitch - median(r[1] for r in self._rest)) <= c.level_deg
        got = [x for x in (self._winked(t, blend, level, gaze), self._blinked(t, blend, level),
                           self._raised(t, brow - median(r[2] for r in self._rest), level)) if x]
        got = [x for x in got if x[0] in on]
        if not got or t - self._last < c.again_ms:
            return None
        self._last = t
        return got[0]

    def _winked(self, t: int, blend: dict, level: bool, gaze: bool) -> Optional[tuple[str, int]]:
        c = self.cfg
        left, right = float(blend.get("eyeBlinkLeft", 0)), float(blend.get("eyeBlinkRight", 0))
        side = "left" if left > right else "right"
        if max(left, right) >= c.shut and abs(left - right) >= c.wink_diff and level and gaze:
            if self._wink is None or self._wink[1] != side:
                self._wink = (t, side)
            return None
        was, self._wink = self._wink, None  # it counts when the eye opens, so a longer squint doesn't
        return ("wink", was[0]) if was and level and c.wink_ms[0] <= t - was[0] <= c.wink_ms[1] else None

    def _blinked(self, t: int, blend: dict, level: bool) -> Optional[tuple[str, int]]:
        c = self.cfg
        if min(float(blend.get(k, 0)) for k in ("eyeBlinkLeft", "eyeBlinkRight")) >= c.shut - 0.1:
            self._shut = self._shut or t
            return None
        if self._shut is None:
            return None
        self._blinks.append((self._shut, t))
        self._shut = None
        if len(self._blinks) < 2 or not level:
            return None
        before, (a0, a1), (b0, b1) = self._blinks[0] if len(self._blinks) == 3 else None, self._blinks[-2], self._blinks[-1]
        ok = all(c.blink_ms[0] <= d <= c.blink_ms[1] for d in (a1 - a0, b1 - b0)) and c.blink_gap_ms[0] <= b0 - a1 <= c.blink_gap_ms[1]
        return ("blink", a0) if ok and (before is None or a0 - before[1] >= c.blink_calm_ms) else None

    def _raised(self, t: int, over: float, level: bool) -> Optional[tuple[str, int]]:
        if over < self.cfg.brow_delta or not level:
            self._brow = None
        elif self._brow is None:
            self._brow = t
        elif 0 < self._brow <= t - self.cfg.brow_ms:
            start, self._brow = self._brow, -1  # once per raise
            return ("brows", start)
        return None


class ClickTrigger:
    """Two short, bright bursts in a quiet moment. Key and mouse clicks sound much the
    same, so `idle_ms` (time since the last key or mouse event) has to rule them out."""

    RATE, STEP = 16000, 80  # 5 ms steps

    def __init__(self, idle_ms: Callable[[], int], over: float = 8.0, floor: float = 25.0, gap_ms: tuple[int, int] = (120, 600)):
        self.idle_ms, self.over, self.floor, self.gap_ms = idle_ms, over, floor, gap_ms
        self._env: deque[float] = deque(maxlen=100)  # 500 ms of loudness
        self._pcm = None  # the last 500 ms of sound
        self._burst: Optional[list] = None  # start step, peak, last loud step
        self._n = 0
        self._clicks: deque[int] = deque(maxlen=3)
        self._last_noise = -10**9

    def push(self, t: int, pcm: bytes, talking: bool) -> Optional[tuple[str, int]]:
        import numpy as np

        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        self._pcm = x if self._pcm is None else np.concatenate((self._pcm, x))[-self.RATE // 2:]
        hi = np.diff(x, prepend=x[:1])  # clicks are bright; hum and rumble are not
        got = None
        for i in range(0, len(hi) - self.STEP + 1, self.STEP):
            at = t - (len(hi) - i) * 1000 // self.RATE
            got = self._step(at, float(np.sqrt(np.mean(hi[i:i + self.STEP] ** 2))), len(hi) - i, np) or got
        return None if talking else got

    def _step(self, t: int, e: float, from_end: int, np) -> Optional[tuple[str, int]]:
        self._n += 1
        base = max(sorted(self._env)[len(self._env) // 2] if self._env else e, self.floor)
        self._env.append(e)
        loud = e > self.over * base
        b = self._burst
        if b is None:
            if loud:
                self._burst = [t, e, t, from_end]
            return None
        b[3] += self.STEP
        if e > max(0.2 * b[1], 3 * base):
            b[1], b[2] = max(b[1], e), t
        if b[2] - b[0] > 60:  # goes on too long: speech, a chair, music
            self._burst, self._last_noise = None, t
            self._clicks.clear()
            return None
        if t - b[2] < 60:
            return None  # wait for quiet after it
        self._burst = None
        if not self._bright(b[3], np):
            self._last_noise = t
            return None
        self._clicks.append(b[0])
        if len(self._clicks) < 2:
            return None
        a, c = self._clicks[-2], self._clicks[-1]
        alone = len(self._clicks) < 3 or a - self._clicks[-3] > 800
        if not alone or not self.gap_ms[0] <= c - a <= self.gap_ms[1] or self._last_noise > a - 300:
            return None
        return ("click", a) if self.idle_ms() > t - a + 250 else None

    def _bright(self, from_end: int, np) -> bool:
        cut = self._pcm[-from_end:][:640]
        if len(cut) < 320:
            return False
        p = np.abs(np.fft.rfft(cut * np.hanning(len(cut)))) ** 2
        f = np.fft.rfftfreq(len(cut), 1 / self.RATE)
        return 1200 <= float((p * f).sum() / max(p.sum(), 1e-9)) <= 6500


def x11_session() -> bool:
    import os

    return bool(os.environ.get("DISPLAY")) and os.environ.get("XDG_SESSION_TYPE") != "wayland" and not os.environ.get("WAYLAND_DISPLAY")


def input_idle() -> Optional[Callable[[], int]]:
    """Milliseconds since the last key or mouse event; None where that can't be read (Wayland)."""
    if not x11_session():
        return None
    try:
        from Xlib import display
        from Xlib.ext import screensaver

        d = display.Display()
        root = d.screen().root
        screensaver.query_info(root)
        return lambda: int(screensaver.query_info(root).idle)
    except Exception:
        return None
