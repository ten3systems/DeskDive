"""The Quick page (taught lists and instant commands) and the Mode page."""
import json

from ddperc.gaze import Rect
from ddperc.menu import MenuConfig, RadialMenu, Settings

from test_menu_extras import ANCHOR, pick


def menu(tmp_path, taught=()):
    path = tmp_path / "macros.json"
    path.write_text(json.dumps({n: {} for n in taught}))
    return RadialMenu(MenuConfig(macros=path), ANCHOR, (5120, 1440), Settings())


def ids(m):
    return [p.item.id for p in m.petals]


def test_taught_lists_come_first_and_send_their_name(tmp_path):
    m = menu(tmp_path, ["gmail"])
    m.open(0)
    _, t = pick(m, "quick", 100)
    assert ids(m) == ["macro:gmail", "show_me", "next_tab", "previous_tab", "more", "back"]
    got, _ = pick(m, "macro:gmail", t)
    assert got[0].type == "menu_select" and got[0].fields["command"] == "gmail"
    assert not m.is_open


def test_more_and_flick_page_through(tmp_path):
    m = menu(tmp_path)
    m.open(0)
    _, t = pick(m, "quick", 100)
    pick(m, "more", t)
    assert ids(m)[:2] == ["back_page", "undo"]
    assert m.scroll(-1, t + 9000) and ids(m)[0] == "show_me"
    m2 = menu(tmp_path)
    m2.open(0)
    _, t = pick(m2, "quick", 100)
    pick(m2, "back", t)
    assert m2.page == "main"


def test_a_broken_macro_file_leaves_the_fixed_ones(tmp_path):
    m = menu(tmp_path)
    m.cfg.macros.write_text("{oops")
    assert m.cfg.quick_items()[0].id == "show_me"


def test_mode_page_asks_only_before_less_checking(tmp_path):
    m = menu(tmp_path)
    m.open(0)
    _, t = pick(m, "settings", 100)
    _, t = pick(m, "mode", t)
    got, t = pick(m, "mode:guide", t)
    assert got[0].type == "menu_select" and got[0].fields["id"] == "mode:guide"
    m.mode = "guide"
    m.open(t)
    _, t = pick(m, "settings", t)
    _, t = pick(m, "mode", t)
    pick(m, "mode:standard", t)
    assert m.asking
    assert m.answer(True, "nod")[0].fields == {"id": "mode:standard", "yes": True, "by": "nod"}


def test_every_page_fits_on_screen_without_overlap(tmp_path):
    for anchor in (ANCHOR, Rect(0, 0, 240, 240), Rect(2440, 600, 240, 240)):
        m = RadialMenu(MenuConfig(macros=None), anchor, (5120, 1440), Settings())
        m.can_recalibrate, m.reading, m.triggers = True, False, ["wink", "click"]
        for page in ("main", "quick", "settings", "mode"):
            m._quick = m.cfg.quick_items()
            m._show(page, 0)
            rs = [p.rect for p in m.petals]
            for i, a in enumerate(rs):
                assert 0 <= a.x and a.x + a.w <= 5120 and 0 <= a.y and a.y + a.h <= 1440
                for b in rs[i + 1:]:
                    assert max(b.x - a.x - a.w, a.x - b.x - b.w, b.y - a.y - a.h, a.y - b.y - b.h) >= 0, (page, anchor)
            assert max(abs(r.x + 95 - anchor.x - 120) for r in rs) <= 1200, (page, anchor)


def test_quick_page_offers_the_agents_deskdive_can_start():
    cfg = MenuConfig(macros=None, agents=["codex"])
    first = cfg.quick_items()[0]
    assert (first.id, first.label, first.command) == ("agent:codex", "Ask Codex", "ask codex")
    assert not any(i.id.startswith("agent:") for i in MenuConfig(macros=None).quick_items())
