"""Recalibrate the Tobii from the menu, while everything keeps running.

The tobiifree bridge holds the tracker, so it does the calibrating: ddperc asks it over
the same local UDP link the gaze comes in on (with the same token). ddperc shows the
dots (through the overlay), adds the points, then runs a check sweep over both halves
and the corners, and fits the edge correction (as perception/bridges/tobiifree
describes) from that sweep. The new calibration goes where the bridge's
`--calibration` points, the correction to ddperc's `--gaze-correction` file.
"""
from __future__ import annotations

from typing import Iterator, Optional

import numpy as np

from .gaze import PolyCorrection, UdpGaze

CAL = [(.5, .5), (.3, .15), (.7, .15), (.3, .85), (.7, .85)]
CHECK = [(.5, .5), (.35, .5), (.2, .5), (.04, .5), (.65, .5), (.8, .5), (.96, .5), (.5, .1), (.5, .9),
         (.04, .1), (.96, .1), (.04, .9), (.96, .9)]
DOT_MS, SETTLE_MS, WAIT_MS = 1200, 700, 4000


def fit(targets: list[tuple[float, float]], seen: list[tuple[float, float]], w_mm: float, h_mm: float) -> tuple[Optional[PolyCorrection], float]:
    """Correction from where you looked (normalised) to where the tracker put it; and its median error in mm."""
    T = np.array([((x - .5) * w_mm, (y - .5) * h_mm) for x, y in targets])
    P = np.array([((x - .5) * w_mm, (y - .5) * h_mm) for x, y in seen])
    A = np.c_[np.ones(len(P)), P, P[:, 0] ** 3 / 1e5, P[:, 0] ** 2 * P[:, 1] / 1e5, P[:, 0] * P[:, 1] / 1e2]
    if len(P) < 9:
        return None, float(np.median(np.hypot(*(P - T).T)))
    c = np.linalg.lstsq(A, T, rcond=None)[0]
    err = float(np.median(np.hypot(*(A @ c - T).T)))
    return PolyCorrection(w_mm, h_mm, c[:, 0].tolist(), c[:, 1].tolist()), err


class Recalibration:
    """Call `step(now)` every tick: it returns a `calibration` event to show, or None.
    When `finished`, `correction` is the new one (None if the check didn't give one)."""

    def __init__(self, gaze: UdpGaze, t_ms: int, w_mm: float = 1084, h_mm: float = 305):
        self.gaze, self.w_mm, self.h_mm = gaze, w_mm, h_mm
        self.finished = self.changed = False
        self.correction: Optional[PolyCorrection] = None
        self._now = t_ms
        self._started = self._applied = False
        self._run = self._steps()
        gaze.replies.clear()

    def step(self, t_ms: int) -> Optional[dict]:
        self._now = t_ms
        if self.finished:
            return None
        try:
            return next(self._run)
        except StopIteration:
            self.finished = True
            return None

    def cancel(self) -> dict:
        """Stop; a calibration not yet finished is put back as it was."""
        if self._started and not self._applied:
            self.gaze.send({"cmd": "cal_abort"})
        self.finished = True
        if self._applied:
            self.changed = True
            return self._end("Stopped. The new calibration stays, without the edge correction")
        return self._end("Stopped. Nothing changed")

    def _end(self, text: str, ok: bool = False) -> dict:
        return {"phase": "done" if ok else "failed", "text": text}

    def _wait(self, ms: int) -> Iterator[None]:
        end = self._now + ms
        while self._now < end:
            yield None

    def _ask(self, cmd: dict, ms: int) -> Iterator[Optional[dict]]:
        """Send to the bridge; the last value is its answer (None if none came)."""
        self.gaze.replies.clear()
        self.gaze.send(cmd)
        end = self._now + ms
        while self._now < end:
            for r in self.gaze.replies:
                if r.get("cal") == cmd["cmd"]:
                    yield r
                    return
            yield None
        yield None

    def _steps(self) -> Iterator[Optional[dict]]:
        show = lambda **k: {"phase": "cal", "text": "Look at the yellow dot", **k}
        yield {"phase": "cal", "text": "Starting the eye tracker calibration... click anywhere to stop"}
        if not self.gaze.peer:
            yield self._end("The eye tracker bridge isn't sending: is it running?")
            return
        r = None
        for r in self._ask({"cmd": "cal_start"}, 10_000):
            if r is None:
                yield None
        if not r or not r.get("ok"):
            yield self._end(f"The tracker refused to calibrate: {(r or {}).get('err', 'no answer')}")
            return
        self._started = True
        added = 0
        for i, (x, y) in enumerate(CAL):
            yield show(x=x, y=y, step=i + 1, of=len(CAL))
            yield from self._wait(DOT_MS)
            end = self._now + WAIT_MS
            while self.gaze.valid_share(self._now, 500) < 0.6 and self._now < end:
                yield None
            if self.gaze.valid_share(self._now, 500) < 0.6:
                continue
            for r in self._ask({"cmd": "cal_point", "x": x, "y": y}, 10_000):
                if r is None:
                    yield None
            added += bool(r and r.get("ok"))
        if added < 4:
            self.gaze.send({"cmd": "cal_abort"})
            yield self._end(f"Only {added} of {len(CAL)} points: is the tracker seeing both eyes? Nothing changed")
            return
        yield {"phase": "working", "text": "Working out the calibration..."}
        for r in self._ask({"cmd": "cal_finish"}, 120_000):
            if r is None:
                yield None
        if not r or not r.get("ok"):
            self.gaze.send({"cmd": "cal_abort"})
            yield self._end(f"The calibration didn't finish: {(r or {}).get('err', 'no answer')}. Nothing changed")
            return
        self._applied = self.changed = True
        targets, seen = [], []
        for i, (x, y) in enumerate(CHECK):
            yield {"phase": "check", "text": "Checking: follow the red dot", "x": x, "y": y, "step": i + 1, "of": len(CHECK)}
            t0 = self._now
            yield from self._wait(2000)
            got = self.gaze.raw_between(t0 + SETTLE_MS, t0 + 1950)
            if len(got) >= 15:
                targets.append((x, y))
                seen.append(tuple(np.median(np.array(got), axis=0)))
        self.correction, err = fit(targets, seen, self.w_mm, self.h_mm)
        if self.correction is None:
            yield self._end(f"New calibration in use; too few check points for the edge correction ({len(targets)} of {len(CHECK)})")
            return
        yield self._end(f"Done: new calibration in use, about {err:.0f} mm off on the check dots", ok=True)
