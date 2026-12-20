"""Live expression state: smoothed, baseline-relative blendshape groups -> one named state.

Context only (suggest, never act). The state is relative to *your* resting face, learned
online: a slow per-group baseline (mean and mean absolute deviation) tracks drift in
lighting and posture, and adapts more slowly while an expression is showing so a long
smile is not absorbed as the new neutral.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from .intent import FaceSignals
from .reactions import GROUPS

STATE_NAMES = {
    "smile": "smiling",
    "brow_raise": "brows raised",
    "brow_down": "brows down",
    "eye_wide": "eyes wide",
    "squint": "squinting",
    "lip_press": "lips pressed",
    "frown": "mouth corners down",
    "sneer": "nose wrinkled",
    "brow_asym": "one brow raised",
    "look_away": "looking away",
}

# What a state means, kept only where Dave's own labels back it up (75 moments from one
# recording, 2026-12-20): he called 22 of the 31 moments shown as smiling amused or
# agreeing. No other state had a majority meaning, so those are reported without a guess.
READINGS = {"smiling": ("amused or agreeing", 0.71)}


def frame_signals(blend: dict, yaw_rel: float) -> dict[str, float]:
    out = {g: sum(float(blend.get(m, 0.0)) for m in ms) / len(ms) for g, ms in GROUPS.items()}
    out["brow_asym"] = abs(float(blend.get("browOuterUpLeft", 0.0)) - float(blend.get("browOuterUpRight", 0.0)))
    out["look_away"] = abs(yaw_rel) / 90.0
    return out


@dataclass
class ExpressionConfig:
    warmup_ms: int = 8000        # learn a baseline before reporting anything
    tau_ms: float = 60000.0      # baseline time constant
    tau_warm_ms: float = 3000.0  # faster while warming up
    tau_active_ms: float = 600000.0  # nearly frozen while that group is showing
    z_on: float = 3.0
    z_off: float = 1.5
    min_delta: float = 0.08      # raw units above baseline, as in reactions.segment
    look_away_delta: float = 0.2  # ~18 deg
    on_ms: int = 300             # a group must hold this long to show
    off_ms: int = 500            # neutral only after everything has been quiet this long
    lost_ms: int = 1000          # no face this long -> "no face"
    # One-brow-raised fired during speech and head turns on TURBO (7x in a meeting,
    # unprompted): the landmark model's brow asymmetry follows yaw and articulation.
    asym_max_yaw: float = 10.0
    asym_delta: float = 0.12


@dataclass
class _Group:
    mean: float = 0.0
    dev: float = 0.05
    active: bool = False
    since: int = 0
    shown: bool = False
    z: float = 0.0


@dataclass
class ExpressionEvent:
    t_ms: int
    state: str
    groups: dict[str, float]
    reading: Optional[str]
    confidence: float
    talking: bool

    def fields(self) -> dict:
        return {"state": self.state, "groups": self.groups, "reading": self.reading,
                "confidence": self.confidence, "talking": self.talking}


@dataclass
class ExpressionTracker:
    cfg: ExpressionConfig = field(default_factory=ExpressionConfig)

    def __post_init__(self):
        self._g = {name: _Group() for name in STATE_NAMES}
        self._t0: Optional[int] = None
        self._last_t: Optional[int] = None
        self._yaw0: Optional[float] = None
        self._last_face = -10**9
        self._quiet_since: Optional[int] = None
        self.state = "neutral"
        self._key: tuple = ("neutral",)

    def _ema(self, old: float, new: float, dt: float, tau: float) -> float:
        a = 1.0 - math.exp(-dt / tau)
        return old + a * (new - old)

    def push(self, f: FaceSignals, talking: bool = False) -> Optional[ExpressionEvent]:
        t = f.t_ms
        if not f.present:
            if t - self._last_face > self.cfg.lost_ms and self.state != "no face" and self._t0 is not None:
                for g in self._g.values():
                    g.active = g.shown = False
                return self._emit(t, "no face", {}, None, 0.0, talking)
            return None
        self._last_face = t
        if self._t0 is None:
            self._t0 = t
            self._yaw0 = f.yaw
            sig = frame_signals(f.blend, 0.0)
            for name, g in self._g.items():
                g.mean = sig[name]
            self._last_t = t
            return None
        dt = max(1.0, float(t - (self._last_t or t)))
        self._last_t = t
        warm = t - self._t0 < self.cfg.warmup_ms
        self._yaw0 = self._ema(self._yaw0, f.yaw, dt, self.cfg.tau_warm_ms if warm else self.cfg.tau_ms)
        yaw_rel = f.yaw - self._yaw0
        sig = frame_signals(f.blend, yaw_rel)
        for name, g in self._g.items():
            x = sig[name]
            delta = x - g.mean
            g.z = delta / (1.25 * g.dev + 0.02)
            need = self.cfg.look_away_delta if name == "look_away" else self.cfg.min_delta
            blocked = False
            if name == "brow_asym":
                need = self.cfg.asym_delta
                blocked = talking or abs(yaw_rel) > self.cfg.asym_max_yaw
                if blocked:
                    g.active = g.shown = False
            if not blocked and not g.active and g.z >= self.cfg.z_on and delta >= need and not warm:
                g.active, g.since = True, t
            elif g.active and (g.z < self.cfg.z_off or delta < need / 2):
                g.active = g.shown = False
            if g.active and not g.shown and t - g.since >= self.cfg.on_ms:
                g.shown = True
            tau = self.cfg.tau_warm_ms if warm else (self.cfg.tau_active_ms if g.active else self.cfg.tau_ms)
            if name != "look_away":
                g.mean = self._ema(g.mean, x, dt, tau)
                g.dev = self._ema(g.dev, abs(delta), dt, tau)
            else:
                g.mean, g.dev = 0.0, 0.05  # yaw baseline handled above
        if warm:
            return None
        shown = {n: round(g.z, 1) for n, g in self._g.items() if g.shown}
        if shown:
            self._quiet_since = None
            top = max(shown, key=shown.get)
            reading, conf = READINGS.get(STATE_NAMES[top], (None, 0.0))
            # keep the named state stable while the same groups are showing
            key = (STATE_NAMES[top], tuple(sorted(shown)), reading)
            if key != self._key:
                self._key = key
                return self._emit(t, STATE_NAMES[top], dict(sorted(shown.items(), key=lambda kv: -kv[1])), reading, conf, talking)
            return None
        if any(g.active for g in self._g.values()):
            return None
        if self.state != "neutral":
            if self._quiet_since is None:
                self._quiet_since = t
            if t - self._quiet_since >= self.cfg.off_ms or self.state == "no face":
                self._quiet_since = None
                self._key = ("neutral",)
                return self._emit(t, "neutral", {}, None, 0.0, talking)
        return None

    def _emit(self, t, state, groups, reading, conf, talking) -> ExpressionEvent:
        self.state = state
        if state in ("neutral", "no face"):
            self._key = (state,)
        return ExpressionEvent(t, state, groups, reading, conf, talking)
