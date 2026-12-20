"""Sleep and wake rules, the held palm, and what the overlay says."""
from ddperc.gestures import DEFAULT_INTENTS, HandGestures, HandSample
from ddperc.overlay_draw import OverlayState
from ddperc.sleep import Sleeper


def test_away_needs_the_whole_time_without_anyone():
    s = Sleeper(0)
    assert not s.away(19_999) and s.away(20_000)
    s.seen_ms = 15_000
    assert not s.away(30_000) and s.away(35_000)
    assert s.sleep("away") and not s.away(90_000)


def test_nothing_wakes_it_while_locked():
    s = Sleeper(0, locked=True)
    assert s.sleep("lock") and not s.wake(5) and s.asleep
    s.locked = False
    assert s.wake(10) and not s.asleep
    assert not s.away(20_009)  # the absence before the sleep doesn't count again


def test_unlocking_wakes_after_away_but_not_after_a_sleep_you_asked_for():
    s = Sleeper(0)
    s.sleep("away"), s.sleep("lock")
    assert s.by == "lock"
    s = Sleeper(0)
    s.sleep("menu"), s.sleep("lock")
    assert s.by == "menu"


def hold(ms):
    h, got = HandGestures(), []
    for t in range(0, ms, 66):
        e = h.push(t, HandSample(t, 0.5, 0.5, True, "Open_Palm", 0.8))
        if e:
            got.append(e.gesture)
    return got


def test_palm_sleeps_after_a_second_not_sooner():
    assert DEFAULT_INTENTS["open_palm"] == "sleep"
    assert hold(1450) == [] and hold(1800) == ["open_palm"]


def test_overlay_shows_sleep_and_says_how_to_wake():
    st = OverlayState(sprite=(0, 0, 96, 96))
    assert st.apply({"type": "sleep", "asleep": True, "by": "menu"}) and st.asleep and "wake" in st.note
    assert not st.apply({"type": "sleep", "asleep": True, "by": "menu", "locked": True})
    assert st.apply({"type": "sleep", "asleep": False}) and not st.asleep and st.note == "Awake"
