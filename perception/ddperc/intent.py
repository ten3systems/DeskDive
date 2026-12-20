"""Speak-intent scoring from face signals, and the mic gate state machine.

Pure logic, no I/O, so it is unit-testable and replayable over recorded
feature logs when we tune thresholds on Dave's own data.

Gate states:
  CLOSED  audio stays in the local pre-roll ring only
  ARMED   face says "about to speak"; waiting for VAD to confirm
  OPEN    speech confirmed; pre-roll + live audio released to the Speech role
  HOLD    short trailing window after speech stops (mouth may still move)
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Optional


class Gate(str, Enum):
    CLOSED = "closed"
    ARMED = "armed"
    OPEN = "open"
    HOLD = "hold"


@dataclass
class FaceSignals:
    t_ms: int
    blend: Mapping[str, float]  # MediaPipe/ARKit blendshape scores 0..1
    yaw: float  # degrees, + = looking to camera's left
    pitch: float
    present: bool = True


@dataclass
class IntentConfig:
    max_yaw: float = 28.0
    max_pitch: float = 22.0
    arm_threshold: float = 0.45
    ema_alpha: float = 0.35
    armed_timeout_ms: int = 1500  # armed with no speech -> close
    hold_ms: int = 700  # silence after speech before closing
    min_open_ms: int = 400


def intent_score(f: FaceSignals, prev_jaw: Optional[float], cfg: IntentConfig) -> float:
    """0..1 'about to speak' score for one frame.

    Lips parting and jaw starting to drop while facing the screen are the
    strongest pre-speech cues; a rising jaw gets extra weight so a static
    open mouth (yawn, resting) scores lower than onset.
    """
    if not f.present:
        return 0.0
    b = f.blend
    jaw = b.get("jawOpen", 0.0)
    lips_apart = 1.0 - b.get("mouthClose", 0.0)
    shape = max(b.get("mouthFunnel", 0.0), b.get("mouthPucker", 0.0), b.get("mouthStretchLeft", 0.0), b.get("mouthStretchRight", 0.0))
    onset = max(0.0, jaw - prev_jaw) * 8.0 if prev_jaw is not None else 0.0
    facing = 1.0 if abs(f.yaw) <= cfg.max_yaw and abs(f.pitch) <= cfg.max_pitch else 0.0
    # big yawns are not speech
    yawn_penalty = 0.6 if jaw > 0.75 and b.get("eyeSquintLeft", 0.0) + b.get("eyeSquintRight", 0.0) > 0.8 else 0.0
    raw = 0.35 * min(1.0, jaw * 2.5) + 0.2 * lips_apart + 0.15 * shape + 0.3 * min(1.0, onset)
    return max(0.0, min(1.0, raw * facing - yawn_penalty))


@dataclass
class GateEvent:
    t_ms: int
    state: Gate
    prev: Gate
    reason: str


class MicGate:
    def __init__(self, cfg: IntentConfig | None = None):
        self.cfg = cfg or IntentConfig()
        self.state = Gate.CLOSED
        self.score = 0.0
        self._prev_jaw: Optional[float] = None
        self._since_ms = 0
        self._last_speech_ms = 0
        self._forced = False

    def _to(self, t: int, s: Gate, reason: str) -> GateEvent:
        ev = GateEvent(t, s, self.state, reason)
        self.state, self._since_ms = s, t
        return ev

    def force(self, t_ms: int, on: bool) -> Optional[GateEvent]:
        """Explicit open/close, e.g. from the radial menu or push-to-talk."""
        self._forced = on
        if on and self.state in (Gate.CLOSED, Gate.ARMED):
            self._last_speech_ms = t_ms
            return self._to(t_ms, Gate.OPEN, "forced")
        if not on and self.state != Gate.CLOSED:
            return self._to(t_ms, Gate.CLOSED, "forced")
        return None

    def on_face(self, f: FaceSignals) -> Optional[GateEvent]:
        s = intent_score(f, self._prev_jaw, self.cfg)
        self._prev_jaw = f.blend.get("jawOpen", 0.0) if f.present else None
        a = self.cfg.ema_alpha
        self.score = a * s + (1 - a) * self.score
        if self.state == Gate.CLOSED and self.score >= self.cfg.arm_threshold:
            return self._to(f.t_ms, Gate.ARMED, f"score={self.score:.2f}")
        return None

    def on_vad(self, t_ms: int, speech: bool) -> Optional[GateEvent]:
        if speech:
            self._last_speech_ms = t_ms
        st = self.state
        if st == Gate.ARMED:
            if speech:
                return self._to(t_ms, Gate.OPEN, "vad")
            if t_ms - self._since_ms > self.cfg.armed_timeout_ms:
                return self._to(t_ms, Gate.CLOSED, "armed_timeout")
        elif st == Gate.OPEN:
            if not speech and not self._forced and t_ms - self._last_speech_ms > 150 and t_ms - self._since_ms >= self.cfg.min_open_ms:
                return self._to(t_ms, Gate.HOLD, "silence")
        elif st == Gate.HOLD:
            if speech:
                return self._to(t_ms, Gate.OPEN, "resumed")
            if t_ms - self._last_speech_ms > self.cfg.hold_ms:
                return self._to(t_ms, Gate.CLOSED, "hold_elapsed")
        return None

    @property
    def releasing(self) -> bool:
        return self.state in (Gate.OPEN, Gate.HOLD)
