"""How sure we are that you read a question and know your answer.

Watches the eyes from the moment a question is up: how much of the line they
covered, how often they went back to it from the answers, and how long you have
been deciding. A low number may only ever show more words. It never answers for
you, and it never makes a yes count.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class QuestionWatch:
    """One question. `title` and `answers` are screen rects (x, y, w, h)."""

    title: tuple[float, float, float, float]
    answers: list[tuple[float, float, float, float]]
    words: int
    t0: int
    _seen: set[int] = field(default_factory=set)  # tenths of the line looked at
    _place: str = ""
    lookbacks: int = 0  # from an answer back to the question
    checks: int = 0  # from one answer to the other
    first_ms: int = 0  # when the eyes first reached the question; 0 = not yet
    _last_answer: int = -1

    REACH = 70  # px of tracker error above and below the line

    def fixation(self, t_ms: int, x: float, y: float) -> None:
        tx, ty, tw, th = self.title
        if tx - self.REACH <= x <= tx + tw + self.REACH and ty - self.REACH <= y <= ty + th + self.REACH:
            self.first_ms = self.first_ms or t_ms
            i = int(min(max((x - tx) / max(tw, 1), 0), 0.999) * 10)
            # One look takes in about 200 px of text this size.
            reach = max(0, round(100 / max(tw, 1) * 10))
            self._seen |= {j for j in range(i - reach, i + reach + 1) if 0 <= j < 10}
            self.lookbacks += self._place == "answer"
            self._place = "title"
            return
        for i, (ax, ay, aw, ah) in enumerate(self.answers):
            if ax - 30 <= x <= ax + aw + 30 and ay - 30 <= y <= ay + ah + 30:
                self.checks += self._place == "answer" and i != self._last_answer
                self._place, self._last_answer = "answer", i
                return

    @property
    def coverage(self) -> float:
        return len(self._seen) / 10

    def state(self, t_ms: int, brow_down: bool = False) -> tuple[float, str]:
        """(confidence 0..1, what holds it back; empty when nothing does)."""
        spent = t_ms - self.t0
        fair = 1500 + 300 * self.words  # reading it once and deciding, unhurried
        lost = {
            "not read": 0.6 * (1 - self.coverage),
            "went back to it": 0.2 * min(2, max(0, self.lookbacks - 1)),
            "torn between answers": 0.15 * min(2, max(0, self.checks - 1)),
            "taking long": min(0.4, 0.4 * max(0, spent - fair) / fair),
            "brows down": 0.1 if brow_down else 0.0,
        }
        why = max(lost, key=lost.get)
        score = max(0.0, 1 - sum(lost.values()))
        return round(score, 2), why if lost[why] >= 0.1 else ""

    def wants_more(self, t_ms: int, brow_down: bool = False) -> str:
        """Why to add a line of explanation now, or empty. Never before there was time to read the question."""
        if t_ms - self.t0 < 1500 + 300 * self.words:
            return ""
        score, why = self.state(t_ms, brow_down)
        return why if score < 0.65 else ""
