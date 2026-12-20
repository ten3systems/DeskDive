"""Recalibration from the menu: the steps, the bridge talk and the correction fit."""
import numpy as np

from ddperc.calibrate import CAL, CHECK, Recalibration, fit
from ddperc.menu import MenuConfig, RadialMenu, Settings
from ddperc.gaze import Rect


def warp(x, y):
    """A tracker that bends towards the edges, like the real one."""
    return x + 0.04 * (x - .5) ** 3 * 8 + 0.01, y - 0.015 + 0.02 * (x - .5) ** 2


def test_fit_undoes_an_edge_bend():
    T = CHECK
    c, err = fit(T, [warp(*t) for t in T], 1084, 305)
    assert err < 2
    for x, y in [(.1, .3), (.9, .7), (.5, .5)]:
        gx, gy = c(*warp(x, y))
        assert abs(gx - x) * 1084 < 6 and abs(gy - y) * 305 < 6


class FakeGaze:
    """The bridge and the eyes: looks wherever the last calibration event put the dot."""

    def __init__(self, answer=True):
        self.peer, self.replies, self.sent, self.answer, self.at = ("127.0.0.1", 1), [], [], answer, (.5, .5)
        self.raw = []

    def send(self, cmd):
        self.sent.append(cmd["cmd"])
        if self.answer:
            self.replies.append({"cal": cmd["cmd"], "ok": True})

    def valid_share(self, t, ms):
        return 1.0

    def raw_between(self, t0, t1):
        return [warp(*self.at)] * 40


def drive(r, g, until=200_000, stop_at=None):
    t, shown = 0, []
    while not r.finished and t < until:
        ev = r.step(t)
        if ev:
            shown.append(ev)
            if "x" in ev:
                g.at = (ev["x"], ev["y"])
        if stop_at and t == stop_at:
            shown.append(r.cancel())
        t += 20
    return shown


def test_full_run_calibrates_then_fits():
    g = FakeGaze()
    r = Recalibration(g, 0)
    shown = drive(r, g)
    assert g.sent == ["cal_start", *["cal_point"] * len(CAL), "cal_finish"]
    assert shown[-1]["phase"] == "done" and r.changed and r.correction is not None
    assert sum(e["phase"] == "check" for e in shown) == len(CHECK)


def test_stopping_before_the_end_puts_the_old_calibration_back():
    g = FakeGaze()
    r = Recalibration(g, 0)
    shown = drive(r, g, stop_at=3000)
    assert g.sent[-1] == "cal_abort" and not r.changed and "Nothing changed" in shown[-1]["text"]


def test_no_bridge_answer_changes_nothing():
    g = FakeGaze(answer=False)
    r = Recalibration(g, 0)
    shown = drive(r, g)
    assert shown[-1]["phase"] == "failed" and not r.changed


def test_settings_offers_recalibrate_and_a_click_picks():
    m = RadialMenu(MenuConfig(), Rect(4880, 1200, 240, 240), (5120, 1440), Settings())
    m.open(0)
    assert m.click("settings", 10)[0].fields["page"] == "settings"
    assert "recalibrate" not in [p.item.id for p in m.petals]
    m.can_recalibrate = True
    m.open(20)
    m.click("settings", 30)
    ev = m.click("recalibrate", 40)
    assert ev[0].fields["page"] == "question"
    assert m.click("yes", 50)[0].fields == {"id": "recalibrate", "yes": True, "by": "click"}
