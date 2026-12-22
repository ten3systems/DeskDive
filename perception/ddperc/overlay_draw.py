"""Pure cairo drawing for the perception overlay (testable without a display)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

GATE_RGB = {
    "closed": (0.55, 0.55, 0.58),
    "armed": (1.0, 0.72, 0.2),
    "verify": (0.2, 0.85, 0.85),
    "open": (0.25, 0.85, 0.35),
    "hold": (0.2, 0.65, 0.3),
}

# Menu colours, switched live from Settings > Theme. Every box has a bright edge so it
# stands out on dark-mode windows as well as light ones.
THEMES = {
    "Night": {"bg": (0.08, 0.09, 0.11), "fg": (1, 1, 1), "edge": (1, 1, 1), "pick": (0.25, 0.85, 0.35), "glow": (0.55, 0.85, 1.0)},
    "High contrast": {"bg": (0, 0, 0), "fg": (1, 0.95, 0.2), "edge": (1, 0.95, 0.2), "pick": (0.2, 0.9, 1.0), "glow": (1, 0.95, 0.2)},
    "Ocean": {"bg": (0.03, 0.12, 0.2), "fg": (1, 1, 1), "edge": (0.4, 0.85, 1.0), "pick": (0.3, 0.95, 0.7), "glow": (0.5, 0.9, 1.0)},
    "Day": {"bg": (0.97, 0.97, 0.95), "fg": (0.05, 0.05, 0.08), "edge": (0.05, 0.05, 0.08), "pick": (0.1, 0.6, 0.25), "glow": (0.1, 0.4, 1.0)},
}


@dataclass
class OverlayState:
    screen: tuple[int, int] = (1920, 1080)
    sprite: Optional[tuple[int, int, int, int]] = None
    zone: Optional[tuple[int, int, int, int]] = None
    gate: str = "closed"
    theme: str = "Night"
    asleep: bool = False
    calib: Optional[dict] = None  # a recalibration on screen: phase, text, maybe a dot
    dwell: float = 0.0
    title: Optional[str] = None  # the question on a yes/no or choice page
    ring: Optional[tuple] = None  # the gaze anchor of a choice page
    petals: list[dict] = field(default_factory=list)  # {id,label,rect,label_rect,p}
    gaze: Optional[tuple[int, int, bool]] = None
    show_gaze: bool = False
    hint: Optional[str] = None  # what you can do on the open page
    hints: bool = True
    note: Optional[str] = None  # what a gesture or focus trigger just did; the overlay clears it
    targets: list[dict] = field(default_factory=list)  # "show me" rings: {id,name,rect}
    target_on: Optional[tuple[int, float]] = None  # the one being looked at, and how far along
    glow: Optional["Glow"] = None  # soft gaze spot, only while the menu is open
    flash: Optional[str] = None  # label of the petal just selected
    said: Optional[str] = None  # DeskDive's last words to you; the overlay clears it
    state: str = ""  # DeskDive's session state
    mode: Optional[str] = "standard"
    muted: bool = False
    wake_word: Optional[str] = None  # what sleep still listens for; None = the mic is off then
    spin: float = 0.0  # seconds, for the ring that turns while DeskDive works
    age: float = 1.0  # seconds since the menu opened, for easing it in
    drag: Optional[tuple[float, float]] = None  # pointer offset inside the dot while it is being dragged

    GRAB = 56  # px square around the dot that takes the mouse; everything else is click-through

    def click_rects(self) -> list[tuple[int, int, int, int]]:
        """Where the mouse is taken: the whole screen while calibrating (a click stops it),
        the circles while the menu is open, else only the dot."""
        if self.calib and self.calib.get("phase") in ("cal", "check", "working"):
            return [(0, 0, *self.screen)]
        if self.petals:
            return [tuple(p["rect"]) for p in self.petals] + ([self.ring_rect()] if self.ring else [])
        r = self.grab_rect()
        return [r] if r else []

    def ring_rect(self) -> tuple[int, int, int, int]:
        """Where a click on the ring at the centre of a choice page lands: a little larger than the ring."""
        x, y, w, h = self.ring
        return x - 16, y - 16, w + 32, h + 32

    def petal_at(self, x: float, y: float) -> Optional[str]:
        if self.ring:
            rx, ry, rw, rh = self.ring_rect()
            if rx <= x < rx + rw and ry <= y < ry + rh:
                return "choice:never"
        return next((p["id"] for p in self.petals if p["rect"][0] <= x < p["rect"][0] + p["rect"][2] and p["rect"][1] <= y < p["rect"][1] + p["rect"][3]), None)

    def grab_rect(self) -> Optional[tuple[int, int, int, int]]:
        """Where the mouse can pick the dot up; None while the menu is open."""
        if not self.sprite or self.petals:
            return None
        x, y, w, h = self.sprite
        return x + (w - self.GRAB) // 2, y + (h - self.GRAB) // 2, self.GRAB, self.GRAB

    def drag_to(self, px: float, py: float) -> None:
        """Keep the dot under the pointer, whole on the screen."""
        if self.drag and self.sprite:
            _, _, w, h = self.sprite
            self.sprite = (int(min(max(px - self.drag[0], 0), self.screen[0] - w)), int(min(max(py - self.drag[1], 0), self.screen[1] - h)), w, h)

    def apply(self, ev: dict) -> bool:
        """Update from one ddperc event; returns True if a redraw is needed."""
        t = ev.get("type")
        if t == "companion":
            if not self.drag:
                self.sprite, self.zone = tuple(ev["sprite"]), tuple(ev["zone"])
            self.screen = tuple(ev.get("screen", self.screen))
            self.hints = bool(ev.get("hints", True))
            self.theme = ev.get("theme") if ev.get("theme") in THEMES else "Night"
        elif t == "gate":
            self.gate = ev.get("state", "closed")
        elif t == "calibration":
            self.calib = None if ev.get("phase") == "end" else ev
        elif t == "say":
            self.said = str(ev.get("text") or "") or None
        elif t == "state":
            if (self.state, self.muted) == (ev.get("state"), ev.get("muted")):
                return False
            self.state, self.muted = str(ev.get("state")), bool(ev.get("muted"))
            if self.state == "running":
                self.said = None  # an old answer says nothing about the new task
        elif t == "sleep":
            if self.asleep == ev.get("asleep"):
                return False
            self.asleep, self.dwell = bool(ev.get("asleep")), 0.0
            self.note = NOTES[t]({**ev, "wake_word": self.wake_word}) if self.hints else None
        elif t == "dwell_progress":
            self.dwell = float(ev.get("p", 0))
        elif t in ("dwell_cancel", "dwell_rearmed"):
            self.dwell = 0.0
        elif t == "dwell":
            self.dwell = 1.0
        elif t == "menu_open":
            self.petals = [dict(p, p=0.0) for p in ev.get("petals", [])]
            self.title, self.hint = ev.get("title"), ev.get("hint")
            self.ring = tuple(ev["anchor"]) if ev.get("ring") and ev.get("anchor") else None
            self.note, self.said, self.age = None, None, 0.0
            if self.glow is None:
                self.glow = Glow()
            self.flash = None
        elif t == "menu_more":  # a question you seem unsure about gets another line
            self.hint = ev.get("text")
        elif t == "menu_hover":
            for p in self.petals:
                if p["id"] == ev.get("id"):
                    p["p"] = float(ev.get("p", 0))
        elif t == "menu_select":
            self.flash = ev.get("label")
        elif t == "menu_close":
            self.petals, self.title, self.hint, self.glow, self.dwell, self.ring = [], None, None, None, 0.0, None
        elif t == "targets_open":
            self.targets, self.target_on = ev.get("targets", []), None
        elif t == "targets_hover":
            self.target_on = None if ev.get("id") is None else (ev["id"], float(ev.get("p", 0)))
        elif t == "targets_close":
            self.targets, self.target_on = [], None
        elif t in NOTES:
            if t == "mode":
                self.wake_word, same = ev.get("wake_word"), self.mode == ev.get("mode")
                self.mode = ev.get("mode")
                if same:
                    return False
            if not self.hints or not NOTES[t](ev):
                return False
            self.note = NOTES[t](ev)
        elif t == "gaze":
            if self.glow:
                self.glow.look(float(ev["x"]), float(ev["y"]), bool(ev.get("valid", True)))
            if not self.show_gaze:
                return False
            self.gaze = (int(ev["x"]), int(ev["y"]), bool(ev.get("valid", True)))
        else:
            return False
        return True


@dataclass
class Glow:
    """Where you're looking, as a slow soft spot: the eyes' small jumps never reach it.

    The spot follows a resting point that only moves once gaze is `SLACK` px away
    from it, and glides there on a critically damped spring, so it can't jitter,
    overshoot or start abruptly. It fades while the eyes are lost.
    """

    SLACK = 45.0
    SETTLE = 0.16  # s; about 0.5 s to glide to a new place
    RADIUS = 70

    x: Optional[float] = None
    y: float = 0.0
    alpha: float = 0.0
    _rest: tuple[float, float] = (0.0, 0.0)
    _v: tuple[float, float] = (0.0, 0.0)
    _seen: bool = False

    def look(self, x: float, y: float, valid: bool) -> None:
        self._seen = valid
        if not valid:
            return
        if self.x is None:
            self.x, self.y, self._rest = x, y, (x, y)
            return
        dx, dy = x - self._rest[0], y - self._rest[1]
        d = math.hypot(dx, dy)
        if d > self.SLACK:
            k = 1 - self.SLACK / d if d < 4 * self.SLACK else 1.0  # a real look elsewhere goes all the way
            self._rest = (self._rest[0] + dx * k, self._rest[1] + dy * k)

    def step(self, dt: float) -> None:
        if self.x is None:
            return
        dt, w = min(dt, 0.05), 1 / self.SETTLE
        p, v = [self.x, self.y], list(self._v)
        for i in (0, 1):  # exact critically damped step, so any frame rate gives the same path
            off = p[i] - self._rest[i]
            c = (v[i] + w * off) * dt
            e = math.exp(-w * dt)
            p[i], v[i] = self._rest[i] + (off + c) * e, (v[i] - w * c) * e
        self.x, self.y, self._v = p[0], p[1], (v[0], v[1])
        self.alpha += ((1.0 if self._seen else 0.0) - self.alpha) * min(1.0, dt * 5)

    def area(self) -> Optional[tuple[int, int, int, int]]:
        r = self.RADIUS + 2
        return None if self.x is None else (int(self.x) - r, int(self.y) - r, 2 * r, 2 * r)


INTENTS = {"workspace_prev": "previous workspace", "workspace_next": "next workspace", "scroll_up": "scroll up", "scroll_down": "scroll down"}
TRIGGER_NAMES = {"wink": "Wink", "blink": "Double blink", "brows": "Raised brows", "click": "Tsk tsk"}


def _short(s: str, n: int = 40) -> str:
    return s if len(s) <= n else s[: n - 1].rstrip() + "\u2026"


# What a petal does, shown while you look at it.
ITEM_HELP = {
    "stop": "Stop task: drop what DeskDive is doing. It keeps listening",
    "pause_resume": "Pause: mic off, you have control. Pick it again to carry on",
    "sleep": "Sleep: does nothing until you look at the dot",
    "mute": "Mute: mic off until you pick it again",
    "dictate": "Dictate: say \"type\" and then your words",
}


# What to say after something happened, by event type; None says nothing.
NOTES = {
    "gesture": lambda e: f"{e.get('gesture', '').replace('_', ' ').capitalize()}: {INTENTS[e['intent']]}" if e.get("intent") in INTENTS else None,
    "focus_window": lambda e: f"{TRIGGER_NAMES.get(e.get('by'), 'Focus')}: focus {_short(e.get('title') or e.get('app') or 'window')}",
    "sleep": lambda e: (("Asleep. Look here to wake me" + (f', or say "{e["wake_word"]}, ..."' if e.get("wake_word") and not e.get("locked") else "")) if e.get("by") != "away" else None) if e.get("asleep") else "Awake",
    "mode": lambda e: {"step_confirm": "Every step asks first", "dry_run": "Dry run: shows steps, does nothing", "guide": "Guide: points things out, never clicks",
                       "standard": "Standard mode"}.get(e.get("mode")),
    "reading": lambda e: "Reading mode on. Look at the dot to stop it" if e.get("on") else "Reading mode off",
}


def _rounded(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


EASE_S = 0.16  # the menu fades and grows in; its places are fixed from the start, so eyes never chase it


def icon(ctx, item: str, x: float, y: float, r: float) -> None:
    """A line icon for a petal, in the current colour, `r` px around (x, y). A dot when there is none."""
    kind = item.split(":")[0]
    if kind == "choice" and item[7:].isdigit():  # a choice shows its number
        ctx.select_font_face("Sans", 0, 1)  # normal, bold
        ctx.set_font_size(r * 1.6)
        n = str(int(item[7:]) + 1)
        ext = ctx.text_extents(n)
        ctx.move_to(x - ext.width / 2 - ext.x_bearing, y - ext.height / 2 - ext.y_bearing)
        ctx.show_text(n)
        return
    if item == "choice:never":
        kind = "no"  # the same cross as No
    name = {"macro": "play", "agent": "prompt", "previous_tab": "left", "next_tab": "right", "back_page": "left", "back": "left",
            "open_slower": "minus", "pick_slower": "minus", "open_faster": "plus", "pick_faster": "plus", "recalibrate": "show_me",
            "focus": "show_me", "timing": "clock", "mic": "dictate", "display": "sun", "mode": "shield", "theme": "sun"}.get(kind, kind)

    def line(*pts, close=False):
        ctx.new_sub_path()
        for px, py in pts:
            ctx.line_to(x + px * r, y + py * r)
        if close:
            ctx.close_path()

    def circle(cx, cy, cr, a0=0.0, a1=2 * math.pi):
        ctx.new_sub_path()
        ctx.arc(x + cx * r, y + cy * r, cr * r, a0, a1)

    ctx.save()
    ctx.set_line_width(max(3.0, r * 0.17))
    ctx.set_line_cap(1)  # round
    ctx.set_line_join(1)
    fill = False
    if name in ("dictate", "mute"):
        ctx.new_sub_path()
        ctx.arc(x, y - 0.5 * r, 0.35 * r, math.pi, 0)
        ctx.arc(x, y - 0.05 * r, 0.35 * r, 0, math.pi)
        ctx.close_path()
        circle(0, -0.05, 0.7, 0.15, math.pi - 0.15)
        line((0, 0.65), (0, 1))
        if name == "mute":
            line((-0.85, 0.85), (0.85, -0.85))
    elif name == "pause_resume":
        line((-0.35, -0.7), (-0.35, 0.7))
        line((0.35, -0.7), (0.35, 0.7))
    elif name == "stop":
        line((-0.6, -0.6), (0.6, -0.6), (0.6, 0.6), (-0.6, 0.6), close=True)
    elif name == "sleep":
        ctx.new_sub_path()
        ctx.arc(x, y, 0.85 * r, 0.2 * math.pi, 1.45 * math.pi)
        ctx.arc_negative(x + 0.45 * r, y - 0.3 * r, 0.72 * r, 1.2 * math.pi, 0.42 * math.pi)
        ctx.close_path()
    elif name == "quick":
        line((0.25, -1), (-0.55, 0.15), (0, 0.15), (-0.25, 1), (0.55, -0.15), (0, -0.15), close=True)
    elif name == "settings":
        for row, knob in ((-0.6, 0.35), (0, -0.35), (0.6, 0.2)):
            line((-0.9, row), (0.9, row))
            circle(knob, row, 0.14)
    elif name == "show_me":
        circle(0, 0, 0.85)
        circle(0, 0, 0.3)
    elif name in ("left", "right"):
        d = -1 if name == "left" else 1
        line((-0.8 * d, 0), (0.8 * d, 0))
        line((0.2 * d, -0.6), (0.8 * d, 0), (0.2 * d, 0.6))
    elif name in ("reload", "undo"):
        a0, a1 = (-0.35 * math.pi, 1.3 * math.pi) if name == "reload" else (-math.pi, 0.6 * math.pi)
        circle(0, 0, 0.75, a0, a1)
        if name == "reload":
            line((0.75, -0.95), (0.35, -0.67), (0.72, -0.3))
        else:
            line((-1.1, -0.35), (-0.75, 0.05), (-0.35, -0.3))
    elif name == "play":
        line((-0.45, -0.75), (0.75, 0), (-0.45, 0.75), close=True)
    elif name == "prompt":
        line((-0.8, -0.55), (-0.2, 0), (-0.8, 0.55))
        line((0.1, 0.6), (0.85, 0.6))
    elif name == "reading":
        for row, end in ((-0.65, 0.85), (-0.2, 0.85), (0.25, 0.85), (0.7, 0.2)):
            line((-0.85, row), (end, row))
    elif name == "yes":
        line((-0.75, 0.05), (-0.2, 0.6), (0.8, -0.6))
    elif name == "no":
        line((-0.6, -0.6), (0.6, 0.6))
        line((0.6, -0.6), (-0.6, 0.6))
    elif name in ("plus", "minus"):
        line((-0.7, 0), (0.7, 0))
        if name == "plus":
            line((0, -0.7), (0, 0.7))
    elif name == "more":
        fill = True
        for dx in (-0.65, 0, 0.65):
            circle(dx, 0, 0.17)
    elif name == "clock":
        circle(0, 0, 0.85)
        line((0, -0.5), (0, 0), (0.35, 0.2))
    elif name == "sun":
        circle(0, 0, 0.4)
        for k in range(8):
            a = k * math.pi / 4
            line((0.7 * math.cos(a), 0.7 * math.sin(a)), (math.cos(a), math.sin(a)))
    elif name == "shield":
        line((0, -0.95), (0.8, -0.6), (0.7, 0.3), (0, 0.95), (-0.7, 0.3), (-0.8, -0.6), close=True)
    elif name == "hints":
        line((-0.85, -0.7), (0.85, -0.7), (0.85, 0.35), (0, 0.35), (-0.4, 0.8), (-0.4, 0.35), (-0.85, 0.35), close=True)
    elif name == "cues":
        circle(0, 0, 0.85)
        circle(0, 0.05, 0.45, 0.15 * math.pi, 0.85 * math.pi)
        line((-0.3, -0.3), (-0.3, -0.28))
        line((0.3, -0.3), (0.3, -0.28))
    else:
        fill = True
        circle(0, 0, 0.25)
    ctx.fill() if fill else ctx.stroke()
    ctx.restore()


def draw(ctx, st: OverlayState, origin: tuple[int, int] = (0, 0)) -> None:
    """Draw in screen coordinates; `origin` is this surface's top-left on screen."""
    import cairo

    ctx.save()
    ctx.set_operator(cairo.OPERATOR_CLEAR)
    ctx.paint()
    ctx.set_operator(cairo.OPERATOR_OVER)
    ctx.translate(-origin[0], -origin[1])

    if st.sprite:
        x, y, w, h = st.sprite
        cx, cy, r = x + w / 2, y + h / 2, min(w, h) / 2 * 0.42
        rgb = GATE_RGB.get(st.gate, GATE_RGB["closed"])
        # soft halo while the mic is live
        if st.gate in ("open", "hold", "verify"):
            ctx.set_source_rgba(*rgb, 0.22)
            ctx.arc(cx, cy, r * 2.0, 0, 2 * math.pi)
            ctx.fill()
        ctx.set_source_rgba(*((0.1, 0.11, 0.16) if st.asleep else rgb), 0.92)
        ctx.arc(cx, cy, r, 0, 2 * math.pi)
        ctx.fill()
        ctx.set_source_rgba(1, 1, 1, 0.35 if st.asleep else 0.8)
        ctx.set_line_width(2)
        ctx.arc(cx, cy, r, 0, 2 * math.pi)
        ctx.stroke()
        if st.asleep:  # a crescent moon
            ctx.set_source_rgba(0.75, 0.8, 1.0, 0.85)
            ctx.arc(cx, cy, r * 0.55, -math.pi / 2, math.pi / 2)
            ctx.curve_to(cx + r * 0.25, cy + r * 0.3, cx + r * 0.25, cy - r * 0.3, cx, cy - r * 0.55)
            ctx.fill()
        if st.muted and not st.asleep:
            ctx.set_source_rgba(1, 0.35, 0.3, 0.95)
            ctx.set_line_width(4)
            ctx.move_to(cx - r * 0.6, cy + r * 0.6)
            ctx.line_to(cx + r * 0.6, cy - r * 0.6)
            ctx.stroke()
        if st.state in ("paused", "terminated") and not st.asleep:
            ctx.set_source_rgba(1, 1, 1, 0.95)
            for side in (-1, 1):
                ctx.rectangle(cx + side * r * 0.28 - r * 0.11, cy - r * 0.42, r * 0.22, r * 0.84)
            ctx.fill()
        if st.state == "running" and st.dwell <= 0:  # working on it
            ctx.set_source_rgba(1, 1, 1, 0.9)
            ctx.set_line_width(4)
            a0 = st.spin * 2 * math.pi / 1.2
            ctx.arc(cx, cy, r + 9, a0, a0 + 1.6)
            ctx.stroke()
        if st.dwell > 0 and not st.petals:
            ctx.set_source_rgba(1, 1, 1, 0.9)
            ctx.set_line_width(4)
            ctx.arc(cx, cy, r + 9, -math.pi / 2, -math.pi / 2 + 2 * math.pi * min(1.0, st.dwell))
            ctx.stroke()

    th = THEMES.get(st.theme, THEMES["Night"])
    if st.glow and st.glow.x is not None and st.glow.alpha > 0.01:  # under the menu, so it never changes how it looks
        g, a = st.glow, st.glow.alpha
        soft = cairo.RadialGradient(g.x, g.y, 0, g.x, g.y, g.RADIUS)
        for at, strength in ((0.0, 0.42), (0.25, 0.33), (0.5, 0.15), (0.75, 0.04), (1.0, 0.0)):  # close to a gaussian
            soft.add_color_stop_rgba(at, *th["glow"], strength * a)
        ctx.set_source(soft)
        ctx.arc(g.x, g.y, g.RADIUS, 0, 2 * math.pi)
        ctx.fill()

    for tg in st.targets:
        x, y, w, h = tg["rect"]
        on = st.target_on is not None and st.target_on[0] == tg["id"]
        for rgb, width in ((th["bg"], 7 if on else 4), (th["pick"] if on else th["glow"], 4 if on else 2)):  # dark under bright: visible on any window
            _rounded(ctx, x - 4, y - 4, w + 8, h + 8, 8)
            ctx.set_source_rgba(*rgb, 0.95 if on else 0.7)
            ctx.set_line_width(width)
            ctx.stroke()
        if on and st.target_on[1] > 0:
            ctx.set_source_rgba(*th["pick"], 0.95)
            ctx.rectangle(x - 4, y + h + 8, (w + 8) * min(1.0, st.target_on[1]), 7)
            ctx.fill()

    ease = 1 - (1 - min(1.0, st.age / EASE_S)) ** 3
    if st.petals:
        ctx.push_group()
    for p in st.petals:
        # the petal is the only part that picks; its label sits apart so reading it picks nothing
        x, y, w, h = p["rect"]
        px, py, pr = x + w / 2, y + h / 2, min(w, h) / 2 * 0.62 * (0.85 + 0.15 * ease)
        lx, ly, lw, lh = p.get("label_rect") or (x, y + h, w, 44)
        prog = min(1.0, float(p.get("p", 0)))
        ctx.set_source_rgba(*th["edge"], 0.45)
        ctx.set_line_width(2)
        ctx.move_to(lx + lw / 2, ly + lh / 2)
        ctx.line_to(px, py)
        ctx.stroke()
        ctx.set_source_rgba(*th["bg"], 0.92)
        ctx.arc(px, py, pr, 0, 2 * math.pi)
        ctx.fill_preserve()
        ctx.set_source_rgba(*th["edge"], 0.8)
        ctx.stroke()
        if prog > 0:
            ctx.set_source_rgba(*th["pick"], 0.9)
            ctx.set_line_width(9)
            ctx.arc(px, py, pr - 6, -math.pi / 2, -math.pi / 2 + 2 * math.pi * prog)
            ctx.stroke()
        ctx.set_source_rgba(*(th["pick"] if prog > 0 else th["fg"]), 0.95)
        icon(ctx, p.get("id", ""), px, py, pr * 0.42)
        _rounded(ctx, lx, ly, lw, lh, 12)
        ctx.set_source_rgba(*th["bg"], 0.97)
        ctx.fill_preserve()
        ctx.set_source_rgba(*(th["pick"] if prog > 0 else th["edge"]), 0.95)
        ctx.set_line_width(4 if prog > 0 else 2.5)
        ctx.stroke()
        ctx.set_source_rgba(*th["fg"], 1)
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(22)
        label = p.get("label", p.get("id", ""))
        ext = ctx.text_extents(label)
        if ext.width > lw - 20:
            ctx.set_font_size(22 * (lw - 20) / ext.width)
            ext = ctx.text_extents(label)
        ctx.move_to(lx + lw / 2 - ext.width / 2 - ext.x_bearing, ly + lh / 2 - ext.height / 2 - ext.y_bearing)
        ctx.show_text(label)

    if st.ring and st.petals:  # where you were looking when you asked; a click closes the page
        rx, ry, rw, rh = st.ring
        for rgb, width in ((th["bg"], 7), (th["pick"], 3)):
            ctx.set_source_rgba(*rgb, 0.9)
            ctx.set_line_width(width)
            ctx.new_sub_path()
            ctx.arc(rx + rw / 2, ry + rh / 2, rw / 2 + 6, 0, 2 * math.pi)
            ctx.stroke()
    if st.title and st.petals:
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(26)
        if ctx.text_extents(st.title).width > 1400:  # a long question gets smaller, never off the screen
            ctx.set_font_size(max(16.0, 26 * 1400 / ctx.text_extents(st.title).width))
        tx, ty, tw, tall = title_rect(st, ctx.text_extents(st.title).width)
        _rounded(ctx, tx, ty, tw, tall, 16)
        ctx.set_source_rgba(*th["bg"], 0.97)
        ctx.fill_preserve()
        ctx.set_source_rgba(*th["edge"], 0.95)
        ctx.set_line_width(2.5)
        ctx.stroke()
        ctx.set_source_rgba(*th["fg"], 1)
        ctx.move_to(tx + 28, ty + tall / 2 + 9)
        ctx.show_text(st.title)

    if st.petals:
        ctx.pop_group_to_source()
        ctx.paint_with_alpha(ease)

    looking = next((ITEM_HELP[p["id"]] for p in st.petals if p.get("p", 0) > 0 and p.get("id") in ITEM_HELP), None)
    if st.petals and (looking or st.hint):
        _text_box(ctx, looking or st.hint, hint_place(st), st.screen, th)
    elif st.targets and st.sprite and st.hints:
        _text_box(ctx, "Look at a ring to click it. Look away or swipe left to cancel", note_place(st), st.screen, th)
    elif st.said and st.sprite and not st.petals:  # what DeskDive answers outlasts the hints
        _text_box(ctx, st.said, note_place(st), st.screen, th)
    elif st.sprite and not st.petals and (st.note or (st.hints and 0.15 < st.dwell < 1.0)):
        _text_box(ctx, st.note or ("Keep looking to wake me" if st.asleep else "Keep looking to open the menu"), note_place(st), st.screen, th)

    if st.calib:
        c = st.calib
        if c.get("phase") in ("cal", "check", "working"):
            ctx.set_source_rgba(0.08, 0.08, 0.1, 0.9)
            ctx.paint()
        if "x" in c:
            dx, dy = c["x"] * st.screen[0], c["y"] * st.screen[1]
            ctx.set_source_rgb(*((1, 0.85, 0) if c.get("phase") == "cal" else (0.95, 0.15, 0.15)))
            ctx.arc(dx, dy, 28, 0, 2 * math.pi)
            ctx.fill()
            ctx.set_source_rgb(1, 1, 1)
            ctx.arc(dx, dy, 6, 0, 2 * math.pi)
            ctx.fill()
        text = c.get("text", "")
        if c.get("phase") in ("cal", "check") and "step" in c:
            text += f"  ({c['step']} of {c['of']}; click to stop)"
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        _text_box(ctx, text, (st.screen[0] * 0.75 + 400, st.screen[1] * 0.3, False), st.screen)

    if st.show_gaze and st.gaze:
        gx, gy, ok = st.gaze
        ctx.set_source_rgba(0.3, 1, 0.4, 0.55) if ok else ctx.set_source_rgba(1, 0.3, 0.3, 0.35)
        ctx.arc(gx, gy, 10, 0, 2 * math.pi)
        ctx.fill()
    ctx.restore()


def _wrap(ctx, text: str, width: float, lines: int) -> list[str]:
    out = [""]
    for word in text.split():
        longer = f"{out[-1]} {word}".strip()
        if out[-1] and ctx.text_extents(longer).width > width:
            out.append(word)
        else:
            out[-1] = longer
    return out if len(out) <= lines else [*out[:lines - 1], out[lines - 1] + " \u2026"]


def _text_box(ctx, text: str, place: tuple[float, float, bool], screen: tuple[int, int], th: Optional[dict] = None) -> None:
    """A few quiet lines. `place` is the right edge and the top, or the bottom if the last value is true."""
    ctx.set_font_size(20)
    rows = _wrap(ctx, text, min(720, screen[0] - 60), 5)
    w, h = max(ctx.text_extents(r).width for r in rows) + 36, 42 + 28 * (len(rows) - 1)
    right, y, above = place
    x = min(max(right - w, 12), screen[0] - w - 12)
    y = min(max(y - h if above else y, 8), screen[1] - h - 8)
    th = th or THEMES["Night"]
    _rounded(ctx, x, y, w, h, 12)
    ctx.set_source_rgba(*th["bg"], 0.95)
    ctx.fill_preserve()
    ctx.set_source_rgba(*th["edge"], 0.9)
    ctx.set_line_width(2)
    ctx.stroke()
    ctx.set_source_rgba(*th["fg"], 1)
    for i, row in enumerate(rows):
        ctx.move_to(x + 18, y + 28 + 28 * i)
        ctx.show_text(row)


def hint_place(st: OverlayState) -> tuple[float, float, bool]:
    """Above everything on the page, or below it when the menu opens at the top."""
    boxes = [r for p in st.petals for r in (p["rect"], p.get("label_rect") or p["rect"])]
    top, bottom = min(r[1] for r in boxes), max(r[1] + r[3] for r in boxes)
    right = max(r[0] + r[2] for r in boxes)
    extra = 64 + 24 if st.title else 0
    return (right, top - 20 - extra, True) if top - 20 - extra - 42 >= 8 else (right, bottom + 20 + extra, False)


def note_place(st: OverlayState) -> tuple[float, float, bool]:
    x, y, w, _ = st.sprite
    return (x + w, y - 8, True) if y > 80 else (x + w, y + st.sprite[3] + 8, False)


def title_rect(st: OverlayState, text_w: float) -> tuple[float, float, float, float]:
    """The question sits clear of the petals, towards the middle of the screen."""
    boxes = [r for p in st.petals for r in (p["rect"], p.get("label_rect") or p["rect"])]  # labels too: on a choice page they sit outermost
    top = min(r[1] for r in boxes)
    bottom = max(r[1] + r[3] for r in boxes)
    w, h = text_w + 56, 64
    x = min(max(min(r[0] for r in boxes), 20), st.screen[0] - w - 20)
    y = top - h - 24 if top - h - 24 >= 10 else bottom + 24
    return x, y, w, h


def damage_rect(st: OverlayState) -> Optional[tuple[int, int, int, int]]:
    """Bounding box of everything drawn (to size the surface's input/region hints)."""
    rects = [r for r in ([st.sprite] if st.sprite else []) + ([st.ring_rect()] if st.ring and st.petals else [])
             + [tuple(p[k]) for p in st.petals for k in ("rect", "label_rect") if k in p]]
    if not rects:
        return None
    x0 = min(r[0] for r in rects) - 40
    y0 = min(r[1] for r in rects) - 40
    x1 = max(r[0] + r[2] for r in rects) + 40
    y1 = max(r[1] + r[3] for r in rects) + 40
    return x0, y0, x1 - x0, y1 - y0
