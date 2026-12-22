"""Reading mode: notice that you're reading, and scroll on as you read.

Reading looks like nothing else the eyes do: short hops to the right along a
line, then a sweep back to the same left edge a little further down. `Reader`
finds lines in finished fixations and counts how many follow each other down
the page. It offers reading mode after `offer_lines` of them, and while the
mode is on it asks for a scroll each time you go on to the next line in the lower
part of the window, so scrolling stops when you stop reading or look elsewhere.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from .windows import WindowInfo


@dataclass
class ReadingConfig:
    hop_min: int = 12      # px to the right between two fixations on a line
    hop_max: int = 260
    line_dy: int = 40      # px a line may wander up or down (tracker noise)
    hops: int = 2          # this many hops make a line
    left_dx: int = 200     # px between the left ends of lines that belong together
    down_min: int = 8      # px from one line read to the next
    down_max: int = 160
    line_gap_ms: int = 9000
    offer_lines: int = 4   # on Dave's recordings: 0 offers in 17 min of guided tests and menu use, 4 in 10 min of normal work
    ask_again_ms: int = 600_000  # after an offer that got no answer
    scroll_below: float = 0.6    # of the window's height
    scroll_every_ms: int = 600
    idle_off_ms: int = 120_000   # no line read for this long switches the mode off
    # Once you switched the mode on yourself, lingering near the bottom of a window
    # scrolls it too: tables, code and short lines don't look like lines of prose.
    low_below: float = 0.72      # of the window's height
    low_fixations: int = 3       # in a row down there
    low_within_ms: int = 2500


@dataclass
class Line:
    t_ms: int
    x0: float
    x1: float
    y: float
    window: WindowInfo
    count: int = 1  # lines read down the page so far, this one included


class Reader:
    def __init__(self, cfg: Optional[ReadingConfig] = None):
        self.cfg = cfg or ReadingConfig()
        self.on = False
        self.window_id: Optional[str] = None  # the window it's on for; None = the next one you read in
        self._run: list[tuple[int, float, float, Optional[WindowInfo]]] = []
        self._lines: deque[Line] = deque(maxlen=2)
        self._quiet_until: dict[str, float] = {}  # windows not to offer in for now
        self._last_scroll = -10**9
        self._last_line = 0
        self._low: list[int] = []  # times of the fixations in a row near the bottom

    def switch(self, on: bool, t_ms: int, window_id: Optional[str] = None) -> None:
        self.on, self.window_id, self._last_line = on, window_id if on else None, t_ms

    def offered(self, window_id: str, yes: bool, by: str, t_ms: int) -> None:
        """The offer was answered. A no counts for that window until ddperc restarts."""
        if yes:
            self.switch(True, t_ms, window_id)
        else:
            self._quiet_until[window_id] = t_ms + self.cfg.ask_again_ms if by == "timeout" else float("inf")

    def expired(self, t_ms: int) -> bool:
        return self.on and t_ms - self._last_line > self.cfg.idle_off_ms

    def fixation(self, t_ms: int, x: float, y: float, window: Optional[WindowInfo]) -> Optional[tuple[str, Line]]:
        """Feed one finished fixation. Returns ("offer", line) or ("scroll", line) when it's time for one."""
        line = self._line_ended_by(t_ms, x, y, window)
        low = self._lingering_low(t_ms, x, y, window)
        if low:
            return "scroll", low
        if line is None or not line.window.focused:
            return None
        w, c = line.window, self.cfg
        if self.on and self.window_id in (None, w.id):
            self.window_id, self._last_line = w.id, t_ms
            next_line = window is not None and window.id == w.id and abs(x - line.x0) < c.left_dx and abs(y - line.y) < c.down_max
            if next_line and line.y > w.y + c.scroll_below * w.h and t_ms - self._last_scroll >= c.scroll_every_ms:
                self._last_scroll = t_ms
                self._lines.clear()  # the text moves, so the next line may be higher up
                return "scroll", line
            return None
        if line.count >= c.offer_lines and t_ms >= self._quiet_until.get(w.id, 0):
            return "offer", line
        return None

    def _lingering_low(self, t_ms: int, x: float, y: float, window: Optional[WindowInfo]) -> Optional[Line]:
        c = self.cfg
        if not (self.on and window and self.window_id in (None, window.id) and window.contains(x, y)
                and y > window.y + c.low_below * window.h):
            self._low = []
            return None
        self._low = [t for t in self._low if t_ms - t < c.low_within_ms] + [t_ms]
        if len(self._low) < c.low_fixations or t_ms - self._last_scroll < c.scroll_every_ms:
            return None
        self._last_scroll = self._last_line = t_ms
        self._low = self._low[-1:]  # the text moves up; keep going only while you stay down here
        self._lines.clear()
        return Line(t_ms, x - 150, x + 150, y, window)

    def _line_ended_by(self, t_ms: int, x: float, y: float, window: Optional[WindowInfo]) -> Optional[Line]:
        c, run = self.cfg, self._run
        here = (t_ms, x, y, window)
        if run and c.hop_min < x - run[-1][1] < c.hop_max and abs(y - run[0][2]) < c.line_dy and t_ms - run[-1][0] < 1500 \
                and (window and window.id) == (run[-1][3] and run[-1][3].id):
            run.append(here)
            return None
        self._run = [here]
        if len(run) <= c.hops or run[0][3] is None:
            return None
        line = Line(run[-1][0], run[0][1], run[-1][1], sum(r[2] for r in run) / len(run), run[-1][3])
        for back, before in enumerate(reversed(self._lines), 1):  # one line read twice or missed is forgiven
            if before.window.id == line.window.id and line.t_ms - before.t_ms < c.line_gap_ms * back \
                    and abs(line.x0 - before.x0) < c.left_dx and c.down_min < line.y - before.y < c.down_max:
                line.count = max(line.count, before.count + 1)
        self._lines.append(line)
        return line
