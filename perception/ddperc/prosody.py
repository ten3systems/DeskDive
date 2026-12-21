"""How something was said: pitch, loudness, pace and pauses, against how you usually sound.

Plain signal measures, no model and nothing leaves the machine. A cue is only
named when it stands out from your own running average, and none is named until
`MIN_HEARD` utterances have been heard. Only the averages are saved, never sound.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

RATE = 16000
HOP = 160           # 10 ms
WIN = 640           # 40 ms, two periods of a 50 Hz voice
F_MIN, F_MAX = 70, 400
MIN_HEARD = 8
MEMORY = 40         # utterances the running average remembers
KEYS = ("pitch", "range", "loud", "rate", "rise")


def measure(pcm: bytes) -> Optional[dict[str, float]]:
    """Measures of one utterance (16 kHz mono int16), or None when too little of it is speech."""
    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype=np.int16).astype(np.float64) / 32768
    if len(x) < RATE // 4:
        return None
    n = (len(x) - WIN) // HOP + 1
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP][:n]
    db = 10 * np.log10((frames ** 2).mean(axis=1) + 1e-10)
    floor, top = np.percentile(db, 10), np.percentile(db, 95)
    if top - floor < 9:  # noise all the way through, or no quiet to compare with
        return None
    speech = db > floor + 0.4 * (top - floor)
    at = np.flatnonzero(speech)
    if len(at) < 20:
        return None
    first, last = at[0], at[-1]
    # Pauses: quiet stretches of 300 ms or more between words.
    pauses, run = 0, 0
    for s in speech[first:last + 1]:
        if s:
            pauses, run = pauses + (run >= 30), 0
        else:
            run += 1
    # Pitch by autocorrelation, voiced frames only.
    f = np.fft.rfft((frames - frames.mean(axis=1, keepdims=True)) * np.hanning(WIN), 2 * WIN, axis=1)
    ac = np.fft.irfft(np.abs(f) ** 2, axis=1)[:, :WIN]
    lo, hi = RATE // F_MAX, RATE // F_MIN
    w = np.fft.irfft(np.abs(np.fft.rfft(np.hanning(WIN), 2 * WIN)) ** 2)[:WIN]
    norm = (ac / (ac[:, :1] + 1e-12)) / (w / w[0])
    lag = norm[:, lo:hi].argmax(axis=1) + lo
    voiced = speech & (norm[np.arange(n), lag] > 0.6)
    v = np.flatnonzero(voiced)
    if len(v) < 15:
        return None
    st = 12 * np.log2(RATE / lag[v] / 100.0)  # semitones above 100 Hz
    keep = np.abs(st - np.median(st)) < 9  # octave slips
    v, st = v[keep], st[keep]
    if len(v) < 15:
        return None
    tail = v > v[-1] - 25  # the last quarter second with a voice in it
    before = (v <= v[-1] - 25) & (v > v[-1] - 100)
    rise = 0.0
    if tail.sum() >= 6 and before.sum() >= 6:
        rise = float(np.median(st[tail][-max(3, tail.sum() // 3):]) - np.median(st[before]))
    # Pace: loudness peaks (about one per syllable) per second of speech.
    env = np.convolve(db, np.ones(5) / 5, "same")
    peak = (env[1:-1] > env[:-2]) & (env[1:-1] >= env[2:]) & speech[1:-1]
    count, prev = 0, -100
    for i in np.flatnonzero(peak):
        if i - prev >= 10:
            count, prev = count + 1, i
    return {"pitch": float(np.median(st)), "range": float(np.percentile(st, 90) - np.percentile(st, 10)),
            "loud": float(np.median(db[v])), "rate": float(count / max(0.2, speech.sum() * HOP / RATE)),
            "rise": rise, "pauses": float(pauses), "secs": float((last - first + 1) * HOP / RATE)}


class Voice:
    """Your usual voice, and what stood out in the latest utterance."""

    def __init__(self, path: Optional[Path] = None):
        self.path, self.n = path, 0
        self.mean = dict.fromkeys(KEYS, 0.0)
        self.var = dict.fromkeys(KEYS, 0.0)
        try:
            d = json.loads(path.read_text()) if path else None
            if d:
                self.n, self.mean, self.var = int(d["n"]), {k: float(d["mean"][k]) for k in KEYS}, {k: float(d["var"][k]) for k in KEYS}
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def hear(self, pcm: bytes) -> Optional[dict]:
        """Cues for one utterance, and learn from it: {heard, cues, unsure, z...}."""
        m = measure(pcm)
        if m is None:
            return None
        # A floor on the spread, so a few alike utterances don't make the next one look odd.
        floor = {"pitch": 1.0, "range": 1.0, "loud": 2.5, "rate": 0.6, "rise": 1.5}
        z = {k: (m[k] - self.mean[k]) / max(floor[k], math.sqrt(self.var[k])) for k in KEYS} if self.n >= MIN_HEARD else {}
        cues = []
        if z:
            if m["rise"] >= 2.5 and z["rise"] >= 1.5:  # some people end every phrase high
                cues.append("rising end")
            if m["pauses"] >= 2:
                cues.append(f"{int(m['pauses'])} pauses")
            for k, high, low in (("loud", "louder than usual", "quieter than usual"), ("rate", "faster than usual", "slower than usual"),
                                 ("range", "livelier than usual", "flatter than usual"), ("pitch", "higher than usual", "lower than usual")):
                if abs(z[k]) >= 1.8:
                    cues.append(high if z[k] > 0 else low)
        # Each of these alone is ordinary speech; together they are how doubt tends to sound.
        doubt = sum(c in cues for c in ("rising end", "slower than usual", "quieter than usual")) + (m["pauses"] >= 2)
        self._learn(m)
        return {"heard": self.n, "cues": cues, "unsure": {0: 0.0, 1: 0.3, 2: 0.6}.get(doubt, 0.8),
                "z": {k: round(v, 1) for k, v in z.items()}, "m": {k: round(v, 2) for k, v in m.items()}}

    def _learn(self, m: dict) -> None:
        self.n += 1
        a = 1 / min(self.n, MEMORY)
        for k in KEYS:
            d = m[k] - self.mean[k]
            self.mean[k] += a * d
            self.var[k] = (1 - a) * (self.var[k] + a * d * d)
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"n": self.n, "mean": self.mean, "var": self.var}))
            except OSError:
                pass
