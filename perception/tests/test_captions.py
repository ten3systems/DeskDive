"""What DeskDive says and does, shown at the dot. Drawing needs pycairo, which
the overlay gets from the system Python: PYTHONPATH=perception /usr/bin/python3 -m pytest <this file>"""
import pytest

cairo = pytest.importorskip("cairo")

from ddperc.gaze import Rect  # noqa: E402
from ddperc.menu import DEFAULT_ITEMS, DEFAULT_QUICK, MODES, MenuConfig, RadialMenu, Settings
from ddperc.overlay_draw import OverlayState, _wrap, draw, icon

SCREEN = (1920, 1080)


def state(**kw):
    st = OverlayState(screen=SCREEN)
    st.apply({"type": "companion", "sprite": [1700, 900, 96, 96], "zone": [1650, 850, 200, 200], "screen": list(SCREEN), "hints": True})
    for k, v in kw.items():
        setattr(st, k, v)
    return st


def ctx():
    return cairo.Context(cairo.ImageSurface(cairo.FORMAT_ARGB32, *SCREEN))


def test_an_answer_shows_and_a_new_task_clears_it():
    st = state()
    st.apply({"type": "say", "text": "Done."})
    assert st.said == "Done."
    assert st.apply({"type": "state", "state": "running", "muted": False})
    assert st.said is None
    assert not st.apply({"type": "state", "state": "running", "muted": False})  # nothing new to draw


def test_sleep_names_the_wake_word_only_when_it_is_listened_for():
    for word, locked, named in (("computer", False, True), (None, False, False), ("computer", True, False)):
        st = state()
        st.apply({"type": "mode", "mode": "standard", "wake_word": word})
        st.apply({"type": "sleep", "asleep": True, "by": "menu", "locked": locked})
        assert ("computer" in (st.note or "")) is named


def test_pause_and_mute_labels_say_what_a_pick_does_now():
    m = RadialMenu(MenuConfig(), Rect(1650, 850, 200, 200), SCREEN, Settings())
    m.paused = m.muted = True
    labels = {p["id"]: p["label"] for p in m.open(0).fields["petals"]}
    assert labels["pause_resume"] == "Carry on" and labels["mute"] == "Unmute"


def test_long_answers_wrap_and_stop():
    c = ctx()
    c.set_font_size(20)
    rows = _wrap(c, "word " * 400, 700, 5)
    assert len(rows) == 5 and rows[-1].endswith("\u2026")


@pytest.mark.parametrize("item", [i["id"] for i in DEFAULT_ITEMS + DEFAULT_QUICK] + [f"mode:{m}" for m in MODES] + ["macro:x", "agent:codex", "unknown"])
def test_every_petal_has_an_icon_that_stays_inside_it(item):
    s = cairo.ImageSurface(cairo.FORMAT_A8, 100, 100)
    icon(cairo.Context(s), item, 50, 50, 20)
    buf, stride = bytes(s.get_data()), s.get_stride()
    ink = [(x, y) for y in range(100) for x in range(100) if buf[y * stride + x]]
    assert ink and all((x - 50) ** 2 + (y - 50) ** 2 <= 32 ** 2 for x, y in ink)


def test_a_question_and_every_dot_state_draw():
    st = state()
    st.apply({"type": "menu_open", "page": "question", "title": "Sure?", "hint": None, "anchor": [1650, 850, 200, 200],
              "petals": [{"id": "yes", "label": "Yes", "rect": [900, 500, 180, 180], "label_rect": [1200, 600, 220, 44]}]})
    draw(ctx(), st)
    for s in ("running", "paused", "ready"):
        draw(ctx(), state(state=s, muted=True, said="Hello there"))
