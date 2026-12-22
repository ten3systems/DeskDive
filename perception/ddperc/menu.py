"""Radial fly-out menu driven by gaze.

Pure logic: the overlay process only draws what this emits, and DeskDive only
acts on `menu_select`. Petals fan out from the activation target towards the
screen centre, so a corner companion opens its menu into the screen.

  closed --(companion dwell)--> open --(petal dwell)--> select, closed
                                  |--(valid gaze away >= look_away_ms)--> closed
                                  |--(swipe left)--> closed
                                  |--(timeout_ms)--> closed

Each item has two separate places: its label, near the companion, which can be
read for as long as you like, and its petal further out, which is the only part
that picks it. The last petal opens Settings: both dwell times, the microphone, the
ways to focus a window, and the hints. A changed time or microphone is kept only after a yes; no answer counts as no. The same
question page (`ask`) is meant for questions from elsewhere later on.

A choice page (`choose`) puts DeskDive's options for a request around the spot you
were looking at when you asked: smaller circles, picked by look or click, each
sent back as if you had said it. Looking away closes it only once you have
looked at it; Never mind, or the ring at its centre, closes it.
"""
from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

from .focus import TRIGGERS
from .gaze import DwellTarget, GazeSample, Rect

DEFAULT_ITEMS = [
    {"id": "dictate", "label": "Dictate"},
    {"id": "mute", "label": "Mute"},
    {"id": "pause_resume", "label": "Pause"},
    {"id": "stop", "label": "Stop task"},
    {"id": "sleep", "label": "Sleep"},
]

# Commands DeskDive runs without a model, so they are quick; `command` is what you would say.
DEFAULT_QUICK = [
    {"id": "show_me", "label": "Show me", "command": "show me"},
    {"id": "next_tab", "label": "Next tab", "command": "next tab"},
    {"id": "previous_tab", "label": "Previous tab", "command": "previous tab"},
    {"id": "reload", "label": "Reload", "command": "reload"},
    {"id": "back_page", "label": "Page back", "command": "back"},
    {"id": "undo", "label": "Undo", "command": "undo"},
]

# DeskDive's execution modes, as its own panel names them.
MODES = {"standard": "Standard", "step_confirm": "Confirm each step", "dry_run": "Dry run", "guide": "Guide (look only)"}


# More words for a question that the eyes and head say isn't settled yet (confidence.py).
MORE = {
    "reading": "It scrolls when you finish a line low in the window. Look at the dot to stop it",
    "timing": "No puts the old times back",
    "mode:standard": "Risky steps still ask you first. No keeps the mode you're in",
    "recalibrate": "You follow dots with your eyes. A click stops it and keeps the old calibration",
    "mic": "Voice then comes only from that one. You can change it back here",
}


@dataclass
class MenuItem:
    id: str
    label: str
    command: Optional[str] = None  # free text sent to DeskDive as a command (goes through its gate)


@dataclass
class Petal:
    item: MenuItem
    rect: Rect
    target: DwellTarget
    label_rect: Rect


@dataclass
class Settings:
    """What the menu itself can change; saved to `path` when set."""

    open_ms: int = 900  # look at the companion this long to open the menu
    pick_ms: int = 900  # look at a petal this long to pick it
    mic: Optional[str] = None  # PulseAudio source name; None = the system default
    dot: Optional[tuple[int, int]] = None  # top-left of the companion dot once dragged; None = the default corner
    focus: list[str] = field(default_factory=lambda: ["wink", "click"])  # focus triggers switched on, see focus.py
    hints: bool = True  # say on screen what you can do, and what a gesture just did
    theme: str = "Night"  # menu colours, see overlay_draw.THEMES
    cues: bool = False  # tell the planner how you sounded and looked while speaking
    path: Optional[Path] = None

    STEP_MS = 200
    MIN_MS, MAX_MS = 300, 2500  # neither end can make the menu unusable

    def restore(self) -> None:
        """Use the saved times, if any; a missing or damaged file changes nothing."""
        try:
            saved = json.loads(self.path.read_text())
            self.open_ms, self.pick_ms = (self._clamp(int(saved[k])) for k in ("open_ms", "pick_ms"))
        except (OSError, ValueError, KeyError, TypeError):
            return
        self.mic = saved.get("mic") or None
        if isinstance(saved.get("focus"), list):
            self.focus = [f for f in TRIGGERS if f in saved["focus"]]
        self.hints = bool(saved.get("hints", True))
        self.theme = str(saved.get("theme", "Night"))
        self.cues = bool(saved.get("cues", False))
        try:
            x, y = saved["dot"]
            self.dot = (int(x), int(y))
        except (KeyError, ValueError, TypeError):
            self.dot = None

    def step(self, which: str, direction: int) -> None:
        setattr(self, which, self._clamp(getattr(self, which) + direction * self.STEP_MS))

    def save(self) -> None:
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text(json.dumps({"open_ms": self.open_ms, "pick_ms": self.pick_ms, "mic": self.mic, "dot": self.dot,
                                                 "focus": self.focus, "hints": self.hints, "theme": self.theme, "cues": self.cues}))
            except OSError as e:
                print(f"menu settings not saved: {e}")

    def _clamp(self, ms: int) -> int:
        return min(max(ms, self.MIN_MS), self.MAX_MS)


@dataclass
class MenuConfig:
    items: list[MenuItem] = field(default_factory=lambda: [MenuItem(**i) for i in DEFAULT_ITEMS])
    radius: int = 300  # px from companion centre to petal centre
    petal: int = 190  # px square; ~40 mm on Dave's panel, above the tracker's edge error
    spread_deg: float = 140.0  # total fan angle
    label_w: int = 230
    label_h: int = 44
    label_gap: int = 80  # px between a label and any petal: tracker error (~12 mm) plus dwell padding
    petal_dwell_ms: int = Settings.pick_ms
    look_away_ms: int = 700
    quick: list[MenuItem] = field(default_factory=lambda: [MenuItem(**i) for i in DEFAULT_QUICK])  # the Quick page
    macros: Optional[Path] = Path.home() / ".config/deskdive/macros.json"  # step lists taught to DeskDive, also on Quick
    agents: list[str] = field(default_factory=list)  # coding agents DeskDive says it can start, on Quick
    timeout_ms: int = 15000

    @classmethod
    def load(cls, path: Path) -> "MenuConfig":
        m = json.loads(path.read_text())
        items = [MenuItem(str(i["id"]), str(i.get("label", i["id"])), i.get("command")) for i in m.get("items", DEFAULT_ITEMS)]
        kw = {k: m[k] for k in ("radius", "petal", "spread_deg", "label_w", "label_h", "label_gap", "petal_dwell_ms", "look_away_ms", "timeout_ms") if k in m}
        quick = [MenuItem(str(i["id"]), str(i.get("label", i["id"])), i.get("command")) for i in m.get("quick", DEFAULT_QUICK)]
        return cls(items=items, quick=quick, **kw)

    def quick_items(self) -> list[MenuItem]:
        """What you taught DeskDive first, then the fixed ones. Read each time, so a new list shows up at once."""
        try:
            taught = [n for n in json.loads(self.macros.read_text()) if isinstance(n, str) and n.strip()] if self.macros else []
        except (OSError, ValueError, TypeError):
            taught = []
        return [*(MenuItem(f"macro:{n}", n.capitalize(), n) for n in sorted(taught)),
                *(MenuItem(f"agent:{n}", f"Ask {n.capitalize()}", f"ask {n}") for n in self.agents), *self.quick]


def _fits(cx: float, cy: float, r: float, a: float, half: float, screen: tuple[int, int]) -> bool:
    px, py = cx + r * math.cos(a), cy + r * math.sin(a)
    return half <= px <= screen[0] - half and half <= py <= screen[1] - half


def _on_screen_arc(cx: float, cy: float, r: float, half: float, screen: tuple[int, int], toward: float) -> tuple[float, float]:
    """Largest arc of angles around `toward` where a petal fits unclamped."""
    step = math.radians(2)
    if not _fits(cx, cy, r, toward, half, screen):
        return toward, toward
    lo = hi = toward
    while hi - toward < math.pi and _fits(cx, cy, r, hi + step, half, screen):
        hi += step
    while toward - lo < math.pi and _fits(cx, cy, r, lo - step, half, screen):
        lo -= step
    return lo, hi


def _gap(a: Rect, b: Rect) -> int:
    """Clear space between two rects along the axis that separates them best (negative = overlap)."""
    return max(b.x - (a.x + a.w), a.x - (b.x + b.w), b.y - (a.y + a.h), a.y - (b.y + b.h))


def layout(cfg: MenuConfig, anchor: Rect, screen: tuple[int, int], items: Optional[list[MenuItem]] = None) -> list[tuple[MenuItem, Rect, Rect]]:
    """Place (item, petal, label) on an arc around `anchor`, fanned towards the screen centre.

    Only angles where a whole petal fits on screen are used (so a corner
    companion fans into the screen). Labels sit between the companion and their
    petal. The radius grows until petals don't overlap and every label is
    `label_gap` clear of all petals.
    """
    items = cfg.items if items is None else items
    sw, sh = screen
    cx, cy = anchor.x + anchor.w / 2, anchor.y + anchor.h / 2
    toward = math.atan2(sh / 2 - cy, sw / 2 - cx)
    n = len(items)
    half = cfg.petal / 2
    min_gap = cfg.petal * 1.42  # centre distance that keeps squares apart at any angle

    def place(a: float, r: float, w: int, h: int) -> Rect:
        x, y = cx + r * math.cos(a) - w / 2, cy + r * math.sin(a) - h / 2
        return Rect(int(min(max(x, 0), sw - w)), int(min(max(y, 0), sh - h)), w, h)

    petals: list[Rect] = []
    labels: list[Rect] = []
    for spread, step in itertools.product((cfg.spread_deg, 200.0, 260.0, 300.0), range(60)):  # wider only where the usual fan never fits
        r = float(cfg.radius + 20 * step)
        lo, hi = _on_screen_arc(cx, cy, r, half, screen, toward)
        span = min(hi - lo, math.radians(spread))
        mid = min(max(toward, lo + span / 2), hi - span / 2)
        delta = span / (n - 1) if n > 1 else 0.0
        angles = [mid - span / 2 + delta * i for i in range(n)] if n > 1 else [mid]
        petals = [place(a, r, cfg.petal, cfg.petal) for a in angles]
        labels, ok = [], n == 1 or 2 * r * math.sin(delta / 2) >= min_gap
        for a in angles:
            lr = r
            while lr > 0 and any(_gap(place(a, lr, cfg.label_w, cfg.label_h), p) < cfg.label_gap for p in petals):
                lr -= 10
            label = place(a, lr, cfg.label_w, cfg.label_h)
            ok = ok and lr > 0 and _gap(label, anchor) >= 0 and all(_gap(label, other) >= 8 for other in labels)
            labels.append(label)
        if ok:
            break
    return list(zip(items, petals, labels))


def ring_layout(cfg: MenuConfig, anchor: Rect, screen: tuple[int, int], items: list[MenuItem]) -> list[tuple[MenuItem, Rect, Rect]]:
    """Petals evenly around `anchor`, first at the top, each label just outside its petal.

    For a page opened where you were looking, with screen all around it. The
    radius grows until labels clear every petal by `label_gap` and each other;
    then the whole ring moves just enough to stay on screen.
    """
    cx, cy = anchor.x + anchor.w / 2, anchor.y + anchor.h / 2
    n, half = len(items), cfg.petal / 2
    out: list[tuple[MenuItem, Rect, Rect]] = []
    for r in range(cfg.radius, cfg.radius + 600, 10):
        angles = [-math.pi / 2 + 2 * math.pi * i / n for i in range(n)]
        petals = [Rect(int(cx + r * math.cos(a) - half), int(cy + r * math.sin(a) - half), cfg.petal, cfg.petal) for a in angles]
        labels = []
        for a in angles:
            lr = r + half + cfg.label_gap
            while any(_gap(label := Rect(int(cx + lr * math.cos(a) - cfg.label_w / 2), int(cy + lr * math.sin(a) - cfg.label_h / 2),
                                         cfg.label_w, cfg.label_h), p) < cfg.label_gap for p in petals):
                lr += 6
            labels.append(label)
        out = list(zip(items, petals, labels))
        if all(_gap(a, b) >= 8 for i, a in enumerate(labels) for b in labels[i + 1:]):
            break
    boxes = [b for _, p, lab in out for b in (p, lab)]
    x0, y0 = min(b.x for b in boxes), min(b.y for b in boxes)
    x1, y1 = max(b.x + b.w for b in boxes), max(b.y + b.h for b in boxes)
    dx = max(0, 8 - x0) - max(0, x1 - (screen[0] - 8))
    dy = max(0, 8 - y0) - max(0, y1 - (screen[1] - 8))
    move = lambda b: Rect(b.x + dx, b.y + dy, b.w, b.h)
    return [(item, move(p), move(lab)) for item, p, lab in out]


@dataclass
class MenuEvent:
    type: str  # menu_open | menu_hover | menu_select | menu_close | menu_answer
    fields: dict


class RadialMenu:
    SETTINGS, TIMING, MIC, FOCUS, MORE, BACK = (MenuItem(i, l) for i, l in (
        ("settings", "Settings"), ("timing", "Timing"), ("mic", "Microphone"), ("focus", "Window focus"), ("more", "More"), ("back", "Back")))
    QUICK, MODE, DISPLAY = MenuItem("quick", "Quick"), MenuItem("mode", "Mode"), MenuItem("display", "Display")
    HINTS = {"question": "Nod or shake your head, or look at a circle", "choice": "Look at a circle or click it, or just say what you want", "mic": "Look at a circle to pick. Flick up for more. Swipe left to close",
             "quick": "Look at a circle to run it. Flick up for more. Swipe left to close"}
    HINT = "Look at a circle to pick. Swipe left or look away to close"
    NEVER = MenuItem("choice:never", "Never mind")
    CHOICE_MS = 30000  # it shows up while you may be looking elsewhere
    YES, NO = MenuItem("yes", "Yes (nod)"), MenuItem("no", "No (shake)")
    STEPS = {"open_slower": ("open_ms", 1), "open_faster": ("open_ms", -1), "pick_slower": ("pick_ms", 1), "pick_faster": ("pick_ms", -1)}
    MICS_SHOWN = 4

    def __init__(self, cfg: MenuConfig, anchor: Rect, screen: tuple[int, int], settings: Optional[Settings] = None,
                 mics: Callable[[], list[tuple[str, str]]] = list, on_mic: Callable[[str], None] = lambda name: None):
        """`mics` lists (source name, label); `on_mic` switches to one after a yes."""
        self.cfg, self.anchor, self.screen = cfg, anchor, screen
        self.settings = settings or Settings(pick_ms=cfg.petal_dwell_ms)
        self._list_mics, self._on_mic = mics, on_mic
        self._mics: list[tuple[str, str]] = []
        self._first_mic = 0
        self._quick: list[MenuItem] = []
        self._first_quick = 0
        self.mode = "standard"  # DeskDive's execution mode, as it last reported
        self.paused = self.muted = False  # likewise
        self.page = "main"
        self.petals: list[Petal] = []
        self._kept = (self.settings.open_ms, self.settings.pick_ms)  # times to go back to without a yes
        self._question: Optional[tuple[str, str, Callable[[bool], None]]] = None  # id, text, what to do with the answer
        self._question_ms = cfg.timeout_ms
        self.mouse = False  # opened or used with the mouse: looking away doesn't close it then
        self.can_recalibrate = False  # the eye tracker can be recalibrated from Settings
        self.triggers: list[str] = []  # focus triggers that work here; none = not in the menu
        self.reading: Optional[bool] = None  # whether reading mode is on; None = not available, so not in the menu
        self.panel: Optional[bool] = None  # whether the session log window is shown; None = there is none
        self._active_ms = 0  # opened, or last used a Settings item
        self._away_since: Optional[int] = None
        self._hover: dict[str, float] = {}
        self.picked: Optional[Rect] = None  # petal picked by the last push
        self._came_from: Optional[Rect] = None  # petal that led to this page; looking there is not looking away
        self._choice: Optional[tuple[str, list[MenuItem], Rect]] = None  # question, options, gaze anchor
        self._seen = False  # the choice page has been looked at
        self.compact = replace(cfg, radius=150, petal=110, label_w=210, label_h=38, label_gap=40)

    @property
    def is_open(self) -> bool:
        return bool(self.petals)

    @property
    def asking(self) -> bool:
        return self.is_open and self.page == "question"

    def _items(self) -> list[MenuItem]:
        if self.page == "main":
            on = {"pause_resume": "Carry on"} if self.paused else {}
            on |= {"mute": "Unmute"} if self.muted else {}
            return [*(MenuItem(i.id, on.get(i.id, i.label), i.command) for i in self.cfg.items), self.QUICK, self.SETTINGS]  # 7 at most: with 8 the circles land over 1000 px away
        if self.page == "quick":
            shown = self._quick[self._first_quick:self._first_quick + self.MICS_SHOWN]
            return [*shown, *([self.MORE] if len(self._quick) > self.MICS_SHOWN else []), self.BACK]
        if self.page == "mode":
            return [*(MenuItem(f"mode:{m}", label + (" (on)" if m == self.mode else "")) for m, label in MODES.items()), self.BACK]
        if self.page == "settings":
            return [self.MODE, self.TIMING, self.MIC, *([self.FOCUS] if self.triggers else []), self.DISPLAY, *([MenuItem("recalibrate", "Recalibrate eye tracker")] if self.can_recalibrate else []), self.BACK]
        if self.page == "display":
            return [MenuItem("hints", f"Hints: {'on' if self.settings.hints else 'off'}"),
                    MenuItem("theme", f"Theme: {self.settings.theme}"),
                    MenuItem("cues", f"Voice and face cues: {'on' if self.settings.cues else 'off'}"), self.BACK]
        if self.page == "focus":
            return [*(MenuItem(f"focus:{f}", f"{TRIGGERS[f]}: {'on' if f in self.settings.focus else 'off'}") for f in self.triggers), self.BACK]
        if self.page == "question":
            return [self.YES, self.NO]
        if self.page == "choice" and self._choice:
            return [*self._choice[1], self.NEVER]
        if self.page == "mic":
            shown = self._mics[self._first_mic:self._first_mic + self.MICS_SHOWN]
            items = [MenuItem(f"mic:{name}", label + (" (in use)" if name == self.settings.mic else "")) for name, label in shown]
            return [*items, *([self.MORE] if len(self._mics) > self.MICS_SHOWN else []), self.BACK]
        o, p = self.settings.open_ms / 1000, self.settings.pick_ms / 1000
        return [MenuItem("open_slower", f"Open slower ({o:.1f} s)"), MenuItem("open_faster", f"Open faster ({o:.1f} s)"),
                MenuItem("pick_slower", f"Pick slower ({p:.1f} s)"), MenuItem("pick_faster", f"Pick faster ({p:.1f} s)"), self.BACK]

    def open(self, t_ms: int, mouse: bool = False) -> MenuEvent:
        self.mouse = mouse
        return self._show("main", t_ms)

    def ask(self, qid: str, text: str, then: Callable[[bool], None], t_ms: int, picked: Optional[Petal] = None,
            timeout_ms: Optional[int] = None) -> MenuEvent:
        """Put a yes/no question up. `then` gets True only for a yes; no and no answer are both False."""
        self._question, self._question_ms = (qid, text, then), timeout_ms or self.cfg.timeout_ms
        return self._show("question", t_ms, picked)

    def choose(self, question: str, options: list[str], at: Optional[tuple[int, int]], t_ms: int) -> MenuEvent:
        """Offer DeskDive's options around `at`, where you looked when you asked (the dot when unknown)."""
        anchor = Rect(int(at[0]) - 12, int(at[1]) - 12, 24, 24) if at else self.anchor
        items = [MenuItem(f"choice:{i}", o[:60], o[:60]) for i, o in enumerate(options[:5])]
        self._choice, self._seen, self.mouse = (question[:160], items, anchor), False, False
        return self._show("choice", t_ms)

    @property
    def choice_anchor(self) -> Optional[Rect]:
        """The ring at the centre of the open choice page."""
        return self._choice[2] if self.is_open and self.page == "choice" and self._choice else None

    def question_covers(self, area: Rect) -> bool:
        """Whether a question's petals would land on `area`, where you'd pick one just by reading on."""
        return any(_gap(rect, area) < 40 for _, rect, _ in layout(self.cfg, self.anchor, self.screen, [self.YES, self.NO]))

    @property
    def question(self) -> Optional[tuple[str, str]]:
        """(id, text) of the question on screen."""
        return self._question[:2] if self.asking and self._question else None

    def move_to(self, anchor: Rect) -> None:
        """Fan out from `anchor` from now on. Only while closed."""
        self.anchor = anchor

    def answer(self, yes: bool, by: str) -> list[MenuEvent]:
        """Answer the open question; `by` is nod, shake, gaze, click, swipe_left, sleep or timeout."""
        if not self.asking or self._question is None:
            return []
        (qid, _, then), self._question = self._question, None
        then(yes)
        return [MenuEvent("menu_answer", {"id": qid, "yes": yes, "by": by}), self.close("answered")]

    def scroll(self, direction: int, t_ms: int) -> list[MenuEvent]:
        """Flick through a long list (microphones, quick commands); empty when there is nothing to scroll."""
        rows = {"mic": self._mics, "quick": self._quick}.get(self.page, [])
        if not self.is_open or len(rows) <= self.MICS_SHOWN:
            return []
        at = self._first_mic if self.page == "mic" else self._first_quick
        first = min(max(at + direction * self.MICS_SHOWN, 0), (len(rows) - 1) // self.MICS_SHOWN * self.MICS_SHOWN)
        if first == at:
            return []
        self._scroll_to(first)
        return [self._show(self.page, t_ms)]

    def _scroll_to(self, first: int) -> None:
        if self.page == "mic":
            self._first_mic = first
        else:
            self._first_quick = first

    def _show(self, page: str, t_ms: int, picked: Optional[Petal] = None) -> MenuEvent:
        self.page = page
        cfg, anchor = (self.compact, self._choice[2]) if page == "choice" and self._choice else (self.cfg, self.anchor)
        self.petals = [
            Petal(item, rect, DwellTarget(f"petal:{item.id}", rect, dwell_ms=self.settings.pick_ms, pad=16), label_rect)
            for item, rect, label_rect in (ring_layout if page == "choice" else layout)(cfg, anchor, self.screen, self._items())
        ]
        if picked:  # still being looked at: whatever is there now must be left before it can be picked
            for p in self.petals:
                p.target._fired = _gap(p.rect, picked.rect) < 2 * p.target.pad
        self._active_ms, self._away_since, self._hover = t_ms, None, {}
        self._came_from = picked.rect if picked else None
        return MenuEvent("menu_open", {
            "page": page,
            "title": self._question[1] if page == "question" and self._question else self._choice[0] if page == "choice" and self._choice else None,
            "hint": self._hint() if self.settings.hints else None,
            "anchor": [anchor.x, anchor.y, anchor.w, anchor.h],
            "ring": page == "choice",
            "petals": [{"id": p.item.id, "label": p.item.label, "rect": [p.rect.x, p.rect.y, p.rect.w, p.rect.h],
                        "label_rect": [p.label_rect.x, p.label_rect.y, p.label_rect.w, p.label_rect.h]} for p in self.petals],
        })

    def _hint(self) -> str:
        if self.page in ("mic", "quick") and len(self._mics if self.page == "mic" else self._quick) <= self.MICS_SHOWN:
            return self.HINT
        return self.HINTS.get(self.page, self.HINT)

    def close(self, reason: str) -> MenuEvent:
        self.petals, self._choice = [], None
        return MenuEvent("menu_close", {"reason": reason})

    def _leave_timing(self, t_ms: int, picked: Optional[Petal] = None) -> Optional[MenuEvent]:
        """Changed times apply while you try them, and stay only after a yes. None if nothing changed."""
        s = self.settings
        if (s.open_ms, s.pick_ms) == self._kept:
            return None

        def then(yes: bool) -> None:
            if yes:
                s.save()
                self._kept = (s.open_ms, s.pick_ms)
            else:
                s.open_ms, s.pick_ms = self._kept
        return self.ask("timing", f"Keep opening at {s.open_ms / 1000:.1f} s and picking at {s.pick_ms / 1000:.1f} s?", then, t_ms, picked)

    def cancel(self, t_ms: int, by: str = "swipe_left") -> list[MenuEvent]:
        """Close, as looking away does. On a question it's a no."""
        return self._leave(by, t_ms) if self.is_open else []

    def _leave(self, reason: str, t_ms: int) -> list[MenuEvent]:
        if self.page == "question":
            return self.answer(False, reason)
        ask = self._leave_timing(t_ms) if self.page == "timing" else None
        return [ask or self.close(reason)]

    def _picked(self, p: Petal, t_ms: int) -> list[MenuEvent]:
        i = p.item.id
        if self.page == "question":
            return self.answer(p.item is self.YES, "gaze")
        if p.item is self.NEVER:
            return [self.close("never_mind")]
        if self.page == "choice":
            return [MenuEvent("menu_select", {"id": i, "label": p.item.label, "command": p.item.command}), self.close("selected")]
        if self.page == "main" and p.item is self.SETTINGS:
            return [self._show("settings", t_ms, p)]
        if self.page == "main" and p.item is self.QUICK:
            reading = [] if self.reading is None else [MenuItem("reading", "Stop reading mode" if self.reading else "Reading mode")]
            log = [] if self.panel is None else [MenuItem("log", "Hide session log" if self.panel else "Session log")]
            self._quick, self._first_quick = [*reading, *log, *self.cfg.quick_items()], 0
            return [self._show("quick", t_ms, p)]
        if i.startswith("mode:"):
            if i == "mode:standard" and self.mode != "standard":  # the only pick that asks for less checking
                return [self.ask("mode:standard", "Go back to Standard, where routine steps run by themselves?", lambda yes: None, t_ms, p)]
            return [MenuEvent("menu_select", {"id": i, "label": p.item.label}), self.close("selected")]
        if self.page == "main" or (self.page == "quick" and i not in ("more", "back")):
            fields = {"id": i, "label": p.item.label}
            if p.item.command:
                fields["command"] = p.item.command
            return [MenuEvent("menu_select", fields), self.close("selected")]
        if i == "cues":
            self.settings.cues = not self.settings.cues
            self.settings.save()
            return [self._show("display", t_ms, p)]
        if i == "hints":
            self.settings.hints = not self.settings.hints
            self.settings.save()
            return [self._show("display", t_ms, p)]
        if i == "theme":
            from .overlay_draw import THEMES
            names = list(THEMES)
            self.settings.theme = names[(names.index(self.settings.theme) + 1) % len(names) if self.settings.theme in names else 0]
            self.settings.save()
            return [self._show("display", t_ms, p)]
        if i == "recalibrate":
            return [self.ask("recalibrate", "Recalibrate the eye tracker? It takes about a minute", lambda yes: None, t_ms, p)]
        if i.startswith("focus:"):
            on = set(self.settings.focus) ^ {i[6:]}
            self.settings.focus = [f for f in TRIGGERS if f in on]
            self.settings.save()
            return [self._show("focus", t_ms, p)]
        if self.page == "settings" and i != "back":
            if i == "mic":
                self._mics, self._first_mic = self._list_mics(), 0
            return [self._show(i, t_ms, p)]
        if self.page == "timing" and i != "back":
            self.settings.step(*self.STEPS[i])
            return [self._show("timing", t_ms, p)]
        if i == "more":
            rows, at = (self._mics, self._first_mic) if self.page == "mic" else (self._quick, self._first_quick)
            self._scroll_to((at + self.MICS_SHOWN) % (-(-len(rows) // self.MICS_SHOWN) * self.MICS_SHOWN))
            return [self._show(self.page, t_ms, p)]
        if i.startswith("mic:"):
            name = i[4:]
            label = next(text for n, text in self._mics if n == name)
            return [self.ask("mic", f"Use {label} as the microphone?", lambda yes: self._on_mic(name) if yes else None, t_ms, p)]
        ask = self._leave_timing(t_ms, p) if self.page == "timing" else None
        return [ask or self._show("main" if self.page in ("settings", "quick") else "settings", t_ms, p)]

    def click(self, item_id: str, t_ms: int) -> list[MenuEvent]:
        """A mouse click on a petal picks it, for when the eyes can't."""
        p = next((p for p in self.petals if p.item.id == item_id), None)
        if not p:
            return []
        self.mouse = True
        if self.page == "question":
            return self.answer(p.item is self.YES, "click")
        return self._picked(p, t_ms)

    def push(self, s: GazeSample) -> list[MenuEvent]:
        self.picked = None
        if not self.is_open:
            return []
        out: list[MenuEvent] = []
        limit = self._question_ms if self.page == "question" else self.CHOICE_MS if self.page == "choice" else self.cfg.timeout_ms
        if s.t_ms - self._active_ms > limit:
            return self._leave("timeout", s.t_ms)
        for p in self.petals:
            waiting = p.target._fired
            progress, fired = p.target.push(s)
            if fired:
                self.picked = p.rect
                return self._picked(p, s.t_ms)
            if waiting:
                continue
            last = self._hover.get(p.item.id, 0.0)
            if (progress > 0 and abs(progress - last) >= 0.1) or (progress == 0 and last > 0):
                self._hover[p.item.id] = progress
                out.append(MenuEvent("menu_hover", {"id": p.item.id, "p": round(progress, 2)}))
        if s.valid and self.page != "question" and not self.mouse:  # a question can be nodded at from anywhere
            anchor = self.choice_anchor or self.anchor
            near = anchor.contains(s.x, s.y, 40) or any(r.contains(s.x, s.y, 40) for p in self.petals for r in (p.rect, p.label_rect)) \
                or (self._came_from is not None and self._came_from.contains(s.x, s.y, 40))
            if self.page == "choice" and not self._seen:  # it came up wherever you were looking: wait until you find it
                self._seen = near
                return out
            if near:
                self._away_since = None
            elif self._away_since is None:
                self._away_since = s.t_ms
            elif s.t_ms - self._away_since >= self.cfg.look_away_ms:
                return out + self._leave("look_away", s.t_ms)
        return out
