import random

from ddperc.gaze import Rect
from ddperc.menu import MenuConfig, RadialMenu
from ddperc.gaze import GazeSample
from ddperc.reading import Reader
from ddperc.windows import WindowInfo

WIN = WindowInfo("w1", "browser", "An article", 500, 0, 1600, 1400, focused=True)


def read(r, t=0, lines=6, y=300.0, step=28, win=WIN, seed=1):
    """Read down a page: four to six hops a line, with tracker noise. Returns (time, what was asked for)."""
    rnd, out = random.Random(seed), []
    for _ in range(lines):
        x = 900 + rnd.gauss(0, 25)
        for _ in range(rnd.randint(4, 6)):
            got = r.fixation(t, x + rnd.gauss(0, 5), y + rnd.gauss(0, 6), win)
            if got:
                out.append(got)
            t, x = t + 230, x + rnd.uniform(60, 150)
        y += step
    return t, out


def test_offers_once_you_have_read_a_few_lines():
    r = Reader()
    _, got = read(r, lines=4)
    assert got == []  # the fourth line isn't finished yet
    _, got = read(Reader(), lines=5)
    assert [w for w, _ in got] == ["offer"]


def test_looking_around_is_not_reading():
    rnd, r = random.Random(3), Reader()
    for i in range(2000):
        assert r.fixation(i * 250, rnd.uniform(500, 2100), rnd.uniform(0, 1400), WIN) is None
    # one line of instructions read over and over
    for i in range(40):
        for k in range(5):
            assert r.fixation(600_000 + i * 1500 + k * 230, 900 + 100 * k, 300, WIN) is None


def test_only_in_the_focused_window():
    other = WindowInfo("w2", "browser", "Another", 500, 0, 1600, 1400, focused=False)
    assert read(Reader(), lines=8, win=other)[1] == []
    assert read(Reader(), lines=8, win=None)[1] == []


def test_no_is_remembered_and_silence_asks_again_later():
    r = Reader()
    t, got = read(r, lines=5)
    r.offered(got[-1][1].window.id, False, "shake", t)
    assert read(r, t=t + 3_600_000, lines=8)[1] == []
    r = Reader()
    t, got = read(r, lines=5)
    r.offered("w1", False, "timeout", t)
    assert read(r, t=t + 5000, lines=8)[1] == []
    assert read(r, t=t + 700_000, lines=8)[1]


def test_scrolls_only_low_in_the_window_and_stops_when_you_do():
    r = Reader()
    r.offered("w1", True, "nod", 0)
    t, got = read(r, lines=8, y=200)
    assert got == []
    t, got = read(r, t=t, lines=6, y=900)
    assert got and all(w == "scroll" and line.y > 840 for w, line in got)
    elsewhere = WindowInfo("w2", "terminal", "", 2200, 0, 1600, 1400, focused=True)
    assert all(w == "offer" for w, _ in read(r, t=t, lines=6, y=900, win=elsewhere)[1])
    assert not r.expired(t + 60_000) and r.expired(t + 130_000)


def test_started_from_the_menu_it_takes_the_next_window_you_read_in():
    r = Reader()
    r.switch(True, 0)
    read(r, lines=3)
    assert r.window_id == "w1"


def test_menu_has_the_switch_only_when_available_and_the_offer_goes_away():
    m = RadialMenu(MenuConfig(), Rect(4928, 1208, 240, 240), (5120, 1440))
    assert "reading" not in [p["id"] for p in m.open(0).fields["petals"]]
    m.reading = True
    assert {"id": "reading", "label": "Stop reading mode"}.items() <= next(p for p in m.open(0).fields["petals"] if p["id"] == "reading").items()
    m.close("x")
    m.ask("reading", "Scroll for you while you read?", lambda yes: None, 1000, timeout_ms=8000)
    assert m.push(GazeSample(8900, 1000, 500)) == []
    gone = m.push(GazeSample(9100, 1000, 500))
    assert [e.type for e in gone] == ["menu_answer", "menu_close"] and gone[0].fields["by"] == "timeout"
    assert m.question_covers(m.anchor.grown_to(1200)) and not m.question_covers(Rect(600, 0, 900, 1400))
