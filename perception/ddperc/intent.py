"""Speak-intent scoring from face signals, and the mic gate state machine.

Pure logic, no I/O, so it is unit-testable and replayable over recorded
feature logs when we tune thresholds on Dave's own data.

Gate states:
  CLOSED  audio stays in the local pre-roll ring only
  ARMED   face says "about to speak"; waiting for VAD to confirm
  VERIFY  VAD + mouth motion seen; audio is captured but held back until the
          jaw actually opens (head turns arm with almost no jaw movement)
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
    VERIFY = "verify"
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
    arm_threshold: float = 0.31  # TURBO mic-215843 replay: 4/4 phrases, 1 false open (0.45 missed 4/4)
    ema_alpha: float = 0.35
    armed_timeout_ms: int = 1500  # armed with no speech -> close
    hold_ms: int = 700  # silence after speech before closing
    min_open_ms: int = 400
    # Speech only counts as *yours* while your mouth is moving. Without this,
    # any other voice in the room (a podcast, a call on speaker) keeps the
    # gate open forever once it has armed.
    mouth_motion_threshold: float = 0.06  # summed |frame delta| of mouth blendshapes
    mouth_recent_ms: int = 350  # speech must coincide with movement this recent
    mouth_idle_close_ms: int = 900  # OPEN/HOLD with a still mouth for this long -> CLOSED
    # Held-audio check after VAD fires: real phrases peaked at jawOpen 0.10-0.40
    # within 700 ms, the two false opens (head turns) at 0.02. verify_ms=0 disables.
    verify_jaw: float = 0.07  # sweep on TURBO mic-215843 + mic-220524: 0.07-0.09 -> 0 false, 8/8 phrases; 0.06 -> 1 false. Live 12-22: real phrases were dropped at 0.07-0.08
    verify_ms: int = 700
    # The mouth opens a little before the sound: count the jaw from this long before
    # the voice was heard too, or a short phrase said mostly on its first syllable is dropped.
    verify_pre_ms: int = 400
    dictate_wait_ms: int = 5000  # one-shot dictation closes if no speech starts by then
    face_gone_ms: int = 1000  # face missing this long before dictation stops checking the mouth
    dictate_max_ms: int = 30000  # hard cap on one dictation, whatever is audible


MOUTH_SHAPES = ("jawOpen", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLowerDownLeft",
                "mouthLowerDownRight", "mouthUpperUpLeft", "mouthUpperUpRight", "mouthStretchLeft",
                "mouthStretchRight", "mouthRollLower", "mouthRollUpper")


def mouth_motion(prev: Optional[Mapping[str, float]], cur: Mapping[str, float]) -> float:
    """Summed absolute frame-to-frame change across mouth blendshapes."""
    if prev is None:
        return 0.0
    return sum(abs(cur.get(k, 0.0) - prev.get(k, 0.0)) for k in MOUTH_SHAPES)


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
        self._dictate = False  # one-shot open from the menu; ends on normal silence
        self._dictate_heard = False
        self._dictate_start_ms = 0
        self._dictate_peak_jaw = 0.0
        self._heard_blind = False
        self._last_talk_ms = -10**9  # mouth motion with the jaw actually open
        self._face_present = False
        self._last_face_ms = -10**9
        self._prev_blend: Optional[Mapping[str, float]] = None
        self._last_mouth_ms = -10**9
        self.motion = 0.0
        self._verify_peak_jaw = 0.0
        self._jaw_trail: list[tuple[int, float]] = []  # (t_ms, jawOpen) of the last verify_pre_ms

    def _to(self, t: int, s: Gate, reason: str) -> GateEvent:
        if s == Gate.CLOSED:
            self._dictate = self._dictate_heard = False
        ev = GateEvent(t, s, self.state, reason)
        self.state, self._since_ms = s, t
        return ev

    def force(self, t_ms: int, on: bool) -> Optional[GateEvent]:
        """Explicit open/close, e.g. from the radial menu or push-to-talk."""
        self._forced = on
        if on and self.state in (Gate.CLOSED, Gate.ARMED, Gate.VERIFY):
            self._last_speech_ms = t_ms
            return self._to(t_ms, Gate.OPEN, "forced")
        if not on and self.state != Gate.CLOSED:
            return self._to(t_ms, Gate.CLOSED, "forced")
        return None

    def dictate(self, t_ms: int) -> Optional[GateEvent]:
        """One-shot open (radial menu "dictate"): skips the face checks, then
        closes the normal way once you stop talking, or after dictate_wait_ms
        if you never start."""
        if self._forced:
            return None
        self._dictate, self._dictate_heard = True, False
        self._heard_blind = False
        self._dictate_start_ms = t_ms
        self._dictate_peak_jaw = 0.0
        if self.state in (Gate.OPEN, Gate.HOLD):
            return None
        self._last_speech_ms = t_ms
        return self._to(t_ms, Gate.OPEN, "dictate")

    @property
    def _exempt(self) -> bool:
        """Face checks are skipped while forced, and for dictation only until the
        first speech is heard. After that, speech must match mouth movement as
        usual, or a podcast would keep a dictation open indefinitely."""
        return self._forced or (self._dictate and not self._dictate_heard)

    def _own_speech(self, t_ms: int) -> bool:
        """Speech that is attributable to you: your mouth is moving, or you're
        dictating out of the camera's view (bounded by dictate_max_ms).
        Before a dictation has heard you, the jaw must also have opened to
        verify_jaw since the pick: small mouth motion alone is too common
        (TURBO: 32 of 39 podcast-only replays closed early without this)."""
        if self._dictate and self._face_gone(t_ms):
            return True
        if self._dictate and not self._dictate_heard and self._dictate_peak_jaw < self.cfg.verify_jaw:
            return False
        return self.mouth_active(t_ms)

    def _unhear_blind(self, t_ms: int) -> Optional[GateEvent]:
        """Speech heard while your face was out of view may have been someone
        else's (TURBO mic-215843: a podcast during 3 s off camera). When the face
        returns without the jaw ever reaching verify_jaw since the pick, go back
        to waiting for you, with the original dictate_wait_ms deadline."""
        if not (self._dictate and self._dictate_heard and self._heard_blind):
            return None
        self._heard_blind = False
        if self._dictate_peak_jaw >= self.cfg.verify_jaw:
            return None
        self._dictate_heard = False
        if t_ms - self._dictate_start_ms > self.cfg.dictate_wait_ms:
            return self._to(t_ms, Gate.CLOSED, "dictate_timeout")
        if self.state == Gate.HOLD:
            since = self._since_ms
            ev = self._to(t_ms, Gate.OPEN, "dictate_waiting")
            self._since_ms = since
            return ev
        return None

    def _face_gone(self, t_ms: int) -> bool:
        """No face for a while, not a dropped frame or two: a brief loss during
        a podcast counted it as your speech in 4 of 39 TURBO replays."""
        return not self._face_present and t_ms - self._last_face_ms > self.cfg.face_gone_ms

    def talking_recently(self, t_ms: int, within_ms: int = 1500) -> bool:
        """You've been talking lately, so gestures are ignored. Only mouth motion
        with the jaw open to verify_jaw counts: any small motion was true for
        ~90% of silent frames on TURBO."""
        return self.releasing or t_ms - self._last_talk_ms <= within_ms

    def _dictate_capped(self, t_ms: int) -> Optional[GateEvent]:
        if self._dictate and self.state != Gate.CLOSED and t_ms - self._dictate_start_ms > self.cfg.dictate_max_ms:
            return self._to(t_ms, Gate.CLOSED, "dictate_cap")
        return None

    def mouth_active(self, t_ms: int) -> bool:
        return t_ms - self._last_mouth_ms <= self.cfg.mouth_recent_ms

    def _verify_step(self, t_ms: int) -> Optional[GateEvent]:
        if self._verify_peak_jaw >= self.cfg.verify_jaw:
            return self._to(t_ms, Gate.OPEN, f"jaw={self._verify_peak_jaw:.2f}")
        if t_ms - self._since_ms > self.cfg.verify_ms:
            return self._to(t_ms, Gate.CLOSED, f"jaw_unconfirmed={self._verify_peak_jaw:.2f}")
        return None

    def on_face(self, f: FaceSignals) -> Optional[GateEvent]:
        self._face_present = f.present
        if f.present:
            self._last_face_ms = f.t_ms
            reverted = self._unhear_blind(f.t_ms)
            if reverted:
                return reverted
        capped = self._dictate_capped(f.t_ms)
        if capped:
            return capped
        if f.present:
            self._jaw_trail = [(t, j) for t, j in self._jaw_trail if f.t_ms - t <= self.cfg.verify_pre_ms]
            self._jaw_trail.append((f.t_ms, f.blend.get("jawOpen", 0.0)))
        if self.state == Gate.VERIFY and f.present and f.t_ms >= self._since_ms:
            self._verify_peak_jaw = max(self._verify_peak_jaw, f.blend.get("jawOpen", 0.0))
        s = intent_score(f, self._prev_jaw, self.cfg)
        self._prev_jaw = f.blend.get("jawOpen", 0.0) if f.present else None
        self.motion = mouth_motion(self._prev_blend, f.blend) if f.present else 0.0
        self._prev_blend = f.blend if f.present else None
        if self.motion >= self.cfg.mouth_motion_threshold:
            self._last_mouth_ms = f.t_ms
            if f.blend.get("jawOpen", 0.0) >= self.cfg.verify_jaw:
                self._last_talk_ms = f.t_ms
        if self._dictate and f.present and f.t_ms >= self._dictate_start_ms:
            self._dictate_peak_jaw = max(self._dictate_peak_jaw, f.blend.get("jawOpen", 0.0))
        a = self.cfg.ema_alpha
        self.score = a * s + (1 - a) * self.score
        if self.state == Gate.CLOSED and self.score >= self.cfg.arm_threshold:
            return self._to(f.t_ms, Gate.ARMED, f"score={self.score:.2f}")
        if self.state == Gate.VERIFY:
            return self._verify_step(f.t_ms)
        if (self.state in (Gate.OPEN, Gate.HOLD) and not self._exempt and (f.present or not self._dictate)
                and f.t_ms - self._last_mouth_ms > self.cfg.mouth_idle_close_ms):
            return self._to(f.t_ms, Gate.CLOSED, "mouth_idle")
        return None

    def on_vad(self, t_ms: int, speech: bool) -> Optional[GateEvent]:
        # Only speech that coincides with mouth movement is attributed to the user.
        capped = self._dictate_capped(t_ms)
        if capped:
            return capped
        own = speech and self._own_speech(t_ms)
        mine = speech and (self._forced or own)
        if self._dictate and not self._dictate_heard:
            # Until your own speech starts, stay open whatever else is audible
            # (a podcast must neither close nor extend the dictation).
            if own:
                self._dictate_heard = True
                self._heard_blind = self._face_gone(t_ms)
            elif self.state == Gate.OPEN:
                if t_ms - self._dictate_start_ms > self.cfg.dictate_wait_ms:
                    return self._to(t_ms, Gate.CLOSED, "dictate_timeout")
                return None
        if mine:
            self._last_speech_ms = t_ms
        st = self.state
        if st == Gate.ARMED:
            if mine:
                if self.cfg.verify_ms <= 0:
                    return self._to(t_ms, Gate.OPEN, "vad")
                self._verify_peak_jaw = max((j for t, j in self._jaw_trail if t_ms - t <= self.cfg.verify_pre_ms), default=0.0)
                return self._to(t_ms, Gate.VERIFY, "vad")
            if t_ms - self._since_ms > self.cfg.armed_timeout_ms:
                return self._to(t_ms, Gate.CLOSED, "armed_timeout")
        elif st == Gate.VERIFY:
            return self._verify_step(t_ms)
        elif st == Gate.OPEN:
            if not mine and not self._forced and t_ms - self._last_speech_ms > 150 and t_ms - self._since_ms >= self.cfg.min_open_ms:
                return self._to(t_ms, Gate.HOLD, "silence" if not speech else "foreign_speech")
        elif st == Gate.HOLD:
            if mine:
                return self._to(t_ms, Gate.OPEN, "resumed")
            if t_ms - self._last_speech_ms > self.cfg.hold_ms:
                return self._to(t_ms, Gate.CLOSED, "hold_elapsed")
        return None

    @property
    def capturing(self) -> bool:
        """Utterance audio is being collected (released or still held for verify)."""
        return self.state in (Gate.VERIFY, Gate.OPEN, Gate.HOLD)

    @property
    def releasing(self) -> bool:
        return self.state in (Gate.OPEN, Gate.HOLD)
