"""Head and hand gestures -> intent events.

Head (from the face tracker's yaw/pitch, no extra model):
  nod   = pitch zig-zag of >= 3 quick legs (down-up-down), yaw steady
  shake = yaw zig-zag of >= 3 quick legs (left-right-left), pitch steady
  A single look away and back is only 2 legs, so glances don't fire.

Hand (MediaPipe Gesture Recognizer on the same webcam frames, optional):
  swipe_left / swipe_right = one sideways stroke of an open hand, then it stops or turns back
  flick_up                 = the hand goes up and straight back down
  (flick_down needs the fingers, not just the palm; not detected yet)
  thumb_up / thumb_down / open_palm = held for 600 ms

Directions are from your point of view: the webcam image is not mirrored, so a hand
moving to your left moves right in the image (set mirrored=True if your camera flips).

These are intents, not input. Nothing here touches the desktop; DeskDive decides what
an intent does.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Optional, Sequence


# Gesture -> intent name DeskDive acts on. None = reported only.
# Nod/shake stay report-only by default: they are too common in conversation to act on,
# and never answer a DeskDive Confirm (that stays physical-only).
DEFAULT_INTENTS: dict[str, Optional[str]] = {
    "swipe_left": "workspace_prev",
    "swipe_right": "workspace_next",
    "flick_up": "scroll_up",
    "flick_down": "scroll_down",
    "nod": None,
    "shake": None,
    "thumb_up": None,
    "thumb_down": None,
    "open_palm": "sleep",
}


@dataclass
class GestureEvent:
    t_ms: int
    gesture: str
    detail: dict = field(default_factory=dict)


# ---- head --------------------------------------------------------------------------------

@dataclass
class HeadConfig:
    nod_amp: float = 6.0       # degrees per leg
    shake_amp: float = 8.0
    legs: int = 3
    max_leg_ms: int = 450      # each leg this quick or faster
    window_ms: int = 1400      # all legs inside this
    cross_ratio: float = 0.6   # other axis range must stay under this x amplitude
    refractory_ms: int = 1500


class _ZigZag:
    """Turning points of a 1-D signal with hysteresis `amp`.

    `turns` holds the confirmed points (the first is where the first leg started);
    (ext_t, ext_v) is the running extreme of the leg in progress."""

    def __init__(self, amp: float):
        self.amp = amp
        self.reset()

    def reset(self):
        self.ext_t: Optional[int] = None
        self.ext_v = 0.0
        self.lo = self.hi = None  # (t, v) while the direction is unknown
        self.dir = 0
        self.turns: deque[tuple[int, float]] = deque(maxlen=8)

    def push(self, t: int, v: float) -> bool:
        """True when a new turning point was confirmed."""
        if self.dir == 0:
            if self.lo is None:
                self.lo = self.hi = (t, v)
                return False
            if v < self.lo[1]:
                self.lo = (t, v)
            if v > self.hi[1]:
                self.hi = (t, v)
            if v - self.lo[1] >= self.amp:
                self.turns.append(self.lo)
                self.dir, self.ext_t, self.ext_v = 1, t, v
            elif self.hi[1] - v >= self.amp:
                self.turns.append(self.hi)
                self.dir, self.ext_t, self.ext_v = -1, t, v
            return False
        if (v - self.ext_v) * self.dir > 0:
            self.ext_t, self.ext_v = t, v
            return False
        if abs(v - self.ext_v) >= self.amp:
            self.turns.append((self.ext_t, self.ext_v))
            self.dir = -self.dir
            self.ext_t, self.ext_v = t, v
            return True
        return False


class HeadGestures:
    def __init__(self, cfg: HeadConfig | None = None):
        self.cfg = cfg or HeadConfig()
        self._pitch = _ZigZag(self.cfg.nod_amp)
        self._yaw = _ZigZag(self.cfg.shake_amp)
        self._hist: deque[tuple[int, float, float]] = deque()
        self._last_fire = -10**9

    def reset(self):
        self._pitch.reset()
        self._yaw.reset()
        self._hist.clear()

    def _range(self, idx: int, t0: int) -> float:
        vals = [h[idx] for h in self._hist if h[0] >= t0]
        return max(vals) - min(vals) if vals else 0.0

    def _check(self, zz: _ZigZag, t: int, v: float, cross_idx: int, amp: float) -> bool:
        # The current extreme counts as the last point of the final leg.
        pts = list(zz.turns) + [(zz.ext_t, zz.ext_v)]
        need = self.cfg.legs + 1
        if len(pts) < need:
            return False
        pts = pts[-need:]
        if t - pts[0][0] > self.cfg.window_ms:
            return False
        for (ta, va), (tb, vb) in zip(pts, pts[1:]):
            if tb - ta > self.cfg.max_leg_ms or abs(vb - va) < amp:
                return False
        return self._range(cross_idx, pts[0][0]) < self.cfg.cross_ratio * min(abs(b[1] - a[1]) for a, b in zip(pts, pts[1:]))

    def push(self, t: int, yaw: float, pitch: float, present: bool = True, suppressed: bool = False) -> Optional[GestureEvent]:
        if not present:
            self.reset()
            return None
        self._hist.append((t, yaw, pitch))
        while self._hist and t - self._hist[0][0] > self.cfg.window_ms + 500:
            self._hist.popleft()
        p_turn = self._pitch.push(t, pitch)
        y_turn = self._yaw.push(t, yaw)
        if t - self._last_fire < self.cfg.refractory_ms:
            return None
        ev = None
        if p_turn and self._check(self._pitch, t, pitch, 1, self.cfg.nod_amp):
            ev = GestureEvent(t, "nod")
        elif y_turn and self._check(self._yaw, t, yaw, 2, self.cfg.shake_amp):
            ev = GestureEvent(t, "shake")
        if ev:
            self._last_fire = t
            self._pitch.reset()
            self._yaw.reset()
            if suppressed:  # e.g. while you're talking: people nod mid-sentence
                return None
        return ev


class AnswerGesture:
    """One small nod or head shake, read as yes or no while a question is open.

    The head leaves the pose it was resting in by `nod_deg` or `shake_deg` and is
    back within `max_ms`. On Dave's recorded sitting this reads 8 of 10 nods and 10
    of 10 shakes, none swapped. It also fires about 3 times a minute in lively
    conversation, so it must only run while a question is open.
    """

    def __init__(self, nod_deg: float = 3.0, shake_deg: float = 4.0, max_ms: int = 900, rest_ms: int = 600, back: float = 0.5):
        self.nod_deg, self.shake_deg, self.max_ms, self.rest_ms, self.back = nod_deg, shake_deg, max_ms, rest_ms, back
        self.reset()

    def reset(self) -> None:
        self._rest: deque[tuple[int, float, float]] = deque()
        self._move: Optional[list[float]] = None  # start ms, resting yaw and pitch, largest yaw and pitch change

    def push(self, t: int, yaw: float, pitch: float, present: bool = True) -> Optional[str]:
        """"nod", "shake" or None."""
        if not present:
            self.reset()
            return None
        if self._move is None:
            self._rest.append((t, yaw, pitch))
            while t - self._rest[0][0] > self.rest_ms:
                self._rest.popleft()
            if t - self._rest[0][0] < 0.6 * self.rest_ms:
                return None
            y0, p0 = (median(r[k] for r in self._rest) for k in (1, 2))
            if abs(pitch - p0) < self.nod_deg and abs(yaw - y0) < self.shake_deg:
                return None
            self._move = [t, y0, p0, 0.0, 0.0]
        m = self._move
        dy, dp = abs(yaw - m[1]), abs(pitch - m[2])
        m[3], m[4] = max(m[3], dy), max(m[4], dp)
        if t - m[0] > self.max_ms:
            self.reset()
            return None
        if t - m[0] < 60 or dp > self.back * max(m[4], self.nod_deg) or dy > self.back * max(m[3], self.shake_deg):
            return None
        self.reset()
        if m[4] >= self.nod_deg and 1.2 * m[4] >= m[3]:
            return "nod"
        return "shake" if m[3] >= self.shake_deg and m[3] > 1.2 * m[4] else None


# ---- hand --------------------------------------------------------------------------------

@dataclass
class HandSample:
    t_ms: int
    x: float              # palm centre, 0..1 of frame width (image coords)
    y: float              # 0..1 of frame height, down is +
    open: bool            # >= 3 fingers extended
    gesture: str = ""     # recogniser label, e.g. "Thumb_Up"
    score: float = 0.0
    points: Optional[list] = None  # the 21 landmarks, for recordings to tune on


def palm_sample(t_ms: int, lm: Sequence, gesture: str = "", score: float = 0.0) -> HandSample:
    """From 21 MediaPipe hand landmarks (objects with .x/.y or (x, y) pairs)."""
    def xy(i):
        p = lm[i]
        return (p.x, p.y) if hasattr(p, "x") else (p[0], p[1])
    palm = [xy(i) for i in (0, 5, 9, 13, 17)]
    cx = sum(p[0] for p in palm) / 5
    cy = sum(p[1] for p in palm) / 5
    wx, wy = xy(0)
    extended = 0
    for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17)):
        tx, ty = xy(tip)
        mx, my = xy(mcp)
        if (tx - wx) ** 2 + (ty - wy) ** 2 > 1.4 * ((mx - wx) ** 2 + (my - wy) ** 2):
            extended += 1
    return HandSample(t_ms, cx, cy, extended >= 3, gesture, score, [(round(x, 4), round(y, 4)) for x, y in map(xy, range(21))])


@dataclass
class HandConfig:
    """Tuned on Dave's gesture test of 2026-12-20: 23 of 24 swipes and upward flicks
    read right, about 1 false one a minute in a recorded meeting where he talks with his hands."""

    swipe_left: float = 0.08     # sideways travel, in frame widths; his strokes to the left are shorter
    swipe_right: float = 0.10
    swipe_slope: float = 0.6     # sideways travel must be at least this x vertical travel: his hand rises as it swipes
    swipe_ms: int = 650          # a resting hand drifts as far, but slower
    swipe_max: float = 0.45      # further than this is the tracker jumping to something else
    raised_y: float = 0.8        # a stroke gets the hand at least this high (0 = top of the frame)
    flick_dist: float = 0.18     # upward travel, in frame heights
    flick_ms: int = 700
    flick_slope: float = 0.3     # sideways travel must be at most this x upward travel
    flick_back: float = 0.5      # this much of the way back down ...
    flick_back_ms: int = 600     # ... this soon after the top; a hand raised to hold a pose stays up
    calm_ms: int = 800           # before a stroke the hand was out of view or still this long: talking hands aren't
    calm_dist: float = 0.08
    refractory_ms: int = 1500    # also covers the hand coming back
    hold_ms: int = 600
    palm_ms: int = 1500  # an open palm puts everything to sleep, so it takes longer
    hold_score: float = 0.5
    mirrored: bool = False


HOLD_GESTURES = {"Thumb_Up": "thumb_up", "Thumb_Down": "thumb_down", "Open_Palm": "open_palm"}


class HandGestures:
    def __init__(self, cfg: HandConfig | None = None):
        self.cfg = cfg or HandConfig()
        self._hist: deque[HandSample] = deque()
        self._last_fire = -10**9
        self._hold_name = ""
        self._hold_since = 0
        self._hold_fired = False

    def push(self, t_ms: int, s: Optional[HandSample], suppressed: bool = False) -> Optional[GestureEvent]:
        """suppressed: you're talking, and people move their hands when they talk."""
        if s is None or suppressed:
            if suppressed or (self._hist and t_ms - self._hist[-1].t_ms > 250):  # the tracker drops a frame now and then
                self._hist.clear()
            self._hold_name, self._hold_fired = "", False
            return None
        self._hist.append(s)
        while t_ms - self._hist[0].t_ms > 2400:
            self._hist.popleft()
        return self._hold(t_ms, s) or self._stroke(t_ms, s)

    def _stroke(self, t_ms: int, s: HandSample) -> Optional[GestureEvent]:
        c = self.cfg
        if t_ms - self._last_fire < c.refractory_ms:
            return None
        recent = [h for h in self._hist if t_ms - h.t_ms <= 1600]
        for image_dir, dist in ((1, c.swipe_right if c.mirrored else c.swipe_left), (-1, c.swipe_left if c.mirrored else c.swipe_right)):
            end = max(recent, key=lambda h: image_dir * h.x)  # furthest sideways
            if t_ms - end.t_ms > 400 or (image_dir * (end.x - s.x) < 0.015 and t_ms - end.t_ms < 130):
                continue  # long past, or still moving that way
            for start in recent:
                dx = image_dir * (end.x - start.x)
                if 0 < end.t_ms - start.t_ms <= c.swipe_ms and dist <= dx <= c.swipe_max and dx >= c.swipe_slope * abs(end.y - start.y):
                    stroke = [h for h in recent if start.t_ms <= h.t_ms <= end.t_ms]
                    raised = min(h.y for h in stroke) <= c.raised_y  # not down on the desk or keyboard
                    if raised and 2 * sum(h.open for h in stroke) >= len(stroke) and self._calm_before(end, c.swipe_ms):
                        # image +x is the user's left unless the camera mirrors
                        return self._fire(t_ms, "swipe_left" if (image_dir > 0) != c.mirrored else "swipe_right", dx, end.t_ms - start.t_ms)
                    break
        top = min(recent, key=lambda h: h.y)
        if 0 < t_ms - top.t_ms <= c.flick_back_ms and top.y <= c.raised_y:
            ups = [h for h in recent if 0 < top.t_ms - h.t_ms <= c.flick_ms and h.y - top.y >= c.flick_dist
                   and abs(h.x - top.x) <= c.flick_slope * (h.y - top.y)]
            if ups:
                start = max(ups, key=lambda h: h.y)
                if s.y - top.y >= c.flick_back * (start.y - top.y) and self._calm_before(top, c.swipe_ms):
                    return self._fire(t_ms, "flick_up", start.y - top.y, top.t_ms - start.t_ms)
        return None

    def _calm_before(self, end: HandSample, within_ms: int) -> bool:
        """The hand was out of view or still before it set off towards `end`."""
        start = max((h for h in self._hist if 0 <= end.t_ms - h.t_ms <= within_ms),
                    key=lambda h: (h.x - end.x) ** 2 + (h.y - end.y) ** 2)
        return all(abs(h.x - start.x) + abs(h.y - start.y) <= self.cfg.calm_dist
                   for h in self._hist if 0 < start.t_ms - h.t_ms <= self.cfg.calm_ms)

    def _fire(self, t_ms: int, kind: str, dist: float, ms: int) -> GestureEvent:
        self._last_fire = t_ms
        top = min((h.y for h in self._hist), default=0.0)  # how high the hand got, to explain a false one later
        self._hist.clear()
        return GestureEvent(t_ms, kind, {"dist": round(dist, 2), "ms": ms, "top": round(top, 2)})

    def _hold(self, t_ms: int, s: HandSample) -> Optional[GestureEvent]:
        name = HOLD_GESTURES.get(s.gesture, "") if s.score >= self.cfg.hold_score else ""
        if name != self._hold_name:
            self._hold_name, self._hold_since, self._hold_fired = name, t_ms, False
            return None
        if name and not self._hold_fired and t_ms - self._hold_since >= (self.cfg.palm_ms if name == "open_palm" else self.cfg.hold_ms):
            # moving hands aren't holds
            if max(abs(h.x - s.x) + abs(h.y - s.y) for h in self._hist if t_ms - h.t_ms <= 400) > 0.08:
                return None
            self._hold_fired = True
            return GestureEvent(t_ms, name, {"score": round(s.score, 2)})
        return None
