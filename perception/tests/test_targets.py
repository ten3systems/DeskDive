from ddperc.gaze import GazeSample
from ddperc.overlay_draw import OverlayState
from ddperc.targets import TargetPicker

T = [{"id": 0, "name": "Save", "rect": [100, 100, 80, 30]}, {"id": 1, "name": "Open", "rect": [190, 100, 80, 30]}, {"id": 2, "name": "Far", "rect": [2000, 900, 80, 30]}]


def look(p, x, y, t0, ms, valid=True):
    out = []
    for t in range(t0, t0 + ms, 20):
        out += p.push(GazeSample(t, x, y, valid=valid))
    return out


def test_a_look_picks_the_nearest_one():
    p = TargetPicker()
    assert p.open(T, 0)[0].type == "targets_open"
    got = look(p, 235, 160, 0, 2000)  # 30 px below "Open"
    assert [e.fields["id"] for e in got if e.type == "target_pick"] == [1]
    assert got[-1].type == "targets_close" and not p.is_open


def test_nothing_is_picked_at_first_or_while_looking_around():
    p = TargetPicker()
    p.open(T, 0)
    assert look(p, 140, 115, 0, 700) == []
    got = []
    for k in range(6):  # half a second on each in turn
        got += look(p, *((140, 115) if k % 2 else (2040, 915)), 700 + 500 * k, 500)
    assert not [e for e in got if e.type == "target_pick"]


def test_jitter_between_neighbours_does_not_restart_the_ring():
    p = TargetPicker()
    p.open(T, 0)
    look(p, 160, 115, 700, 100)
    got = []
    for t in range(800, 2000, 20):
        got += p.push(GazeSample(t, 178 if t % 40 else 188, 115))
    assert [e.fields["id"] for e in got if e.type == "target_pick"] == [0]


def test_looking_away_closes_it_and_junk_is_dropped():
    p = TargetPicker()
    assert p.open([{"id": "x"}, {"id": 3, "rect": [0, 0, 0, 5]}, 7], 0)[0].fields["targets"] == [] and not p.is_open
    p.open(T, 0)
    got = look(p, 3000, 200, 0, 8200)
    assert [e.type for e in got] == ["targets_close"] and got[0].fields["reason"] == "timeout"


def test_overlay_follows_the_rings():
    st = OverlayState(sprite=(5, 5, 100, 100))
    p = TargetPicker()
    for e in p.open(T, 0) + look(p, 140, 115, 0, 1000):
        st.apply({"type": e.type, **e.fields})
    assert len(st.targets) == 3 and st.target_on[0] == 0
    assert st.click_rects() == [st.grab_rect()]  # the rings never take the mouse
    st.apply({"type": "targets_close", "reason": "timeout"})
    assert st.targets == [] and st.target_on is None
