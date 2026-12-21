"""Swipe-left cancel, hints, focus switches, hands-down swipes and the soft gaze spot."""
import json
import random

from ddperc.gaze import GazeSample, Rect
from ddperc.gestures import HandGestures, HandSample
from ddperc.menu import MenuConfig, RadialMenu, Settings
from ddperc.overlay_draw import Glow, OverlayState

ANCHOR = Rect(4880, 1200, 240, 240)


def menu(**kw):
    m = RadialMenu(MenuConfig(), ANCHOR, (5120, 1440), Settings(**kw))
    m.triggers = ["wink", "blink", "brows", "click"]
    return m


def pick(m, item, t):
    """Look at one petal until something happens; returns (events, time)."""
    r = next(p.rect for p in m.petals if p.item.id == item)
    off = next((x, 60) for x in range(4700, 2000, -50) if not any(p.rect.contains(x, 60, 40) for p in m.petals))
    for k in range(20):
        m.push(GazeSample(t - 400 + 20 * k, *off))  # look off it first
    for k in range(120):
        got = [e for e in m.push(GazeSample(t + 20 * k + 20, r.x + r.w / 2, r.y + r.h / 2)) if e.type != "menu_hover"]
        if got:
            return got, t + 20 * k + 400
    raise AssertionError(f"{item} was not picked")


def test_swipe_left_cancels_every_page():
    m = menu()
    assert m.cancel(0) == []
    m.open(0)
    assert [(e.type, e.fields) for e in m.cancel(100)] == [("menu_close", {"reason": "swipe_left"})]
    assert not m.is_open
    answers = []
    m.ask("q", "Sure?", answers.append, 200)
    assert m.cancel(300)[0].fields == {"id": "q", "yes": False, "by": "swipe_left"}
    assert answers == [False] and not m.is_open


def test_focus_switches_and_hints_are_saved(tmp_path):
    path = tmp_path / "s.json"
    m = menu(path=path)
    _, t = None, 0
    assert "Swipe left" in m.open(t).fields["hint"]
    _, t = pick(m, "settings", 100)
    _, t = pick(m, "focus", t)
    assert [p.item.label for p in m.petals][:2] == ["Wink: on", "Double blink: off"]
    got, t = pick(m, "focus:wink", t)
    assert got[0].fields["petals"][0]["label"] == "Wink: off"
    _, t = pick(m, "back", t)
    _, t = pick(m, "display", t)
    got, t = pick(m, "hints", t)
    assert got[0].fields["hint"] is None
    again = Settings(path=path)
    again.restore()
    assert again.focus == ["click"] and again.hints is False


def test_settings_from_before_these_switches_keep_the_defaults(tmp_path):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"open_ms": 900, "pick_ms": 700}))
    s = Settings(path=path)
    s.restore()
    assert s.pick_ms == 700 and s.focus == ["wink", "click"] and s.hints


def swipe(y, ms=400, dx=0.15):
    g, out = HandGestures(), []
    n = ms // 33
    for k in range(60):
        x = 0.5 + dx * min(max(k - 20, 0), n) / n
        out.append(g.push(33 * k, HandSample(33 * k, x, y, True)))
    return [e.gesture for e in out if e]


def test_a_hand_down_on_the_desk_does_not_swipe():
    assert swipe(0.6) == ["swipe_left"]
    assert swipe(0.92) == []
    assert swipe(0.6, ms=868, dx=-0.11) == []  # the slow drift that fired on 2026-12-20
    assert swipe(0.6, ms=400, dx=-0.15) == ["swipe_right"]


def test_glow_is_steady_and_glides():
    rnd, g = random.Random(2), Glow()
    seen = []
    for k in range(600):  # 10 s of a noisy fixation
        if k % 2 == 0:
            g.look(1000 + rnd.gauss(0, 14), 500 + rnd.gauss(0, 14), True)
        g.step(1 / 60)
        seen.append((g.x, g.y))
    late = seen[60:]
    assert max(x for x, _ in late) - min(x for x, _ in late) < 25
    assert max(abs(a[0] - b[0]) for a, b in zip(late, late[1:])) < 1.0  # no visible jumps
    xs = []
    for _ in range(90):
        g.look(1600, 500, True)
        g.step(1 / 60)
        xs.append(g.x)
    assert xs == sorted(xs) and xs[0] < 1060 and abs(xs[60] - 1600) < 50 and max(xs) <= 1601  # starts gently, no overshoot


def test_overlay_notes_respect_the_hints_switch():
    st = OverlayState()
    swipe_ev = {"type": "gesture", "gesture": "swipe_right", "intent": "workspace_next"}
    assert st.apply(swipe_ev) and st.note == "Swipe right: next workspace"
    assert not st.apply({"type": "gesture", "gesture": "open_palm", "intent": None})
    st.note = None
    st.apply({"type": "companion", "sprite": [0, 0, 96, 96], "zone": [0, 0, 240, 240], "hints": False})
    assert not st.apply(swipe_ev) and st.note is None
    st.apply({"type": "menu_open", "petals": [{"id": "a", "label": "A", "rect": [0, 0, 10, 10]}]})
    assert st.glow is not None
    st.apply({"type": "menu_close"})
    assert st.glow is None
