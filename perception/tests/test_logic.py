from ddperc.gaze import DwellTarget, FixationDetector, GazeSample, OneEuro, Rect
from ddperc.intent import FaceSignals, Gate, IntentConfig, MicGate, intent_score


def face(t, jaw=0.0, close=1.0, yaw=0.0, pitch=0.0, present=True):
    return FaceSignals(t, {"jawOpen": jaw, "mouthClose": close}, yaw, pitch, present)


def test_score_rises_on_jaw_onset_and_ignores_looking_away():
    cfg = IntentConfig()
    assert intent_score(face(0), None, cfg) < 0.1
    onset = intent_score(face(33, jaw=0.25, close=0.1), 0.05, cfg)
    assert onset > 0.5
    away = intent_score(face(33, jaw=0.25, close=0.1, yaw=45), 0.05, cfg)
    assert away == 0.0


def simulate(g, until_ms, jaw_at, speech_at):
    """Interleave 30 fps face frames and 30 ms VAD frames on one clock; return gate events."""
    evs, tf, ta = [], 0, 0
    while min(tf, ta) <= until_ms:
        if tf <= ta:
            j = jaw_at(tf)
            ev = g.on_face(face(tf, jaw=j, close=max(0.0, 1 - 4 * j)))
            tf += 33
        else:
            ev = g.on_vad(ta, speech_at(ta))
            ta += 30
        if ev:
            evs.append((ev.t_ms, ev.state, ev.reason))
    return evs


def talking(t0, t1):
    """Jaw oscillating like speech between t0 and t1, closed otherwise."""
    import math
    return lambda t: 0.05 + 0.3 * abs(math.sin(t / 90)) if t0 <= t < t1 else 0.0


def test_user_speech_opens_then_closes_after_hold():
    g = MicGate()
    evs = simulate(g, 4000, talking(1000, 2500), lambda t: 1100 <= t < 2500)
    states = [s for _, s, _ in evs]
    assert states[:3] == [Gate.ARMED, Gate.VERIFY, Gate.OPEN]
    assert states[-1] == Gate.CLOSED and evs[-1][0] < 3500
    assert all(r == "resumed" for _, s, r in evs[3:] if s == Gate.OPEN)


def test_podcast_never_opens_with_still_mouth():
    g = MicGate()
    evs = simulate(g, 60000, lambda t: 0.0, lambda t: True)
    assert evs == []


def test_podcast_after_a_false_arm_closes_and_never_resumes():
    """The TURBO failure: one false arm, then continuous foreign speech kept it open."""
    g = MicGate()
    # a brief mouth movement (sip, smile) arms; the podcast never stops
    evs = simulate(g, 60000, talking(36000, 36400), lambda t: True)
    states = [s for _, s, _ in evs]
    assert states[-1] == Gate.CLOSED
    released = sum(1 for s in states if s == Gate.OPEN)
    assert released <= 1
    assert evs[-1][0] < 38000


def test_podcast_during_pause_does_not_resume_hold():
    g = MicGate()
    # user talks 1-2 s, podcast continues after; gate must close, not ping-pong
    evs = simulate(g, 8000, talking(1000, 2000), lambda t: t >= 1100)
    opens = [e for e in evs if e[1] == Gate.OPEN]
    assert len(opens) == 1
    assert evs[-1][1] == Gate.CLOSED and evs[-1][0] < 3500


def test_forced_open_ignores_mouth():
    g = MicGate()
    g.force(0, True)
    evs = simulate(g, 5000, lambda t: 0.0, lambda t: True)
    assert g.state == Gate.OPEN and all(s != Gate.CLOSED for _, s, _ in evs)


def test_false_arm_times_out_without_speech():
    g = MicGate()
    evs = simulate(g, 4000, talking(500, 900), lambda t: False)
    assert [s for _, s, _ in evs] == [Gate.ARMED, Gate.CLOSED]


def test_resting_face_never_arms():
    g = MicGate()
    for i in range(300):
        g.on_face(face(33 * i, jaw=0.02, close=0.9))
    assert g.state == Gate.CLOSED


def test_dwell_fires_once_with_grace():
    d = DwellTarget("c", Rect(100, 100, 50, 50), dwell_ms=400, grace_ms=120)
    fired = []
    for t in range(0, 600, 16):
        # brief 60ms excursion outside at t=200..260 is tolerated
        x = 300 if 200 <= t < 260 else 120
        _, f = d.push(GazeSample(t, x, 120))
        if f:
            fired.append(t)
    assert len(fired) == 1 and 390 <= fired[0] <= 420


def test_dwell_resets_after_leaving():
    d = DwellTarget("c", Rect(0, 0, 10, 10), dwell_ms=100, grace_ms=50)
    for t in range(0, 200, 10):
        d.push(GazeSample(t, 5, 5))
    for t in range(200, 600, 10):  # re-arm needs 300 ms of valid gaze outside
        p, _ = d.push(GazeSample(t, 500, 500))
    assert p == 0.0


def test_fixation_detects_stable_gaze_then_saccade():
    fd = FixationDetector(dispersion_px=40, min_ms=100)
    starts, ends = [], []
    for t in range(0, 300, 10):
        s, e = fd.push(GazeSample(t, 500 + (t % 3), 300))
        starts += [s] if s else []
        ends += [e] if e else []
    s, e = fd.push(GazeSample(310, 1200, 700))
    assert len(starts) == 1 and e is not None and e.duration_ms >= 100


def test_one_euro_smooths_jitter():
    f = OneEuro(min_cutoff=1.0, beta=0.0)
    vals = [f(100 + (5 if i % 2 else -5), i / 60) for i in range(120)]
    assert max(vals[60:]) - min(vals[60:]) < 6


def test_replay_reads_face_and_vad_lines(tmp_path):
    import json
    from ddperc.intent import IntentConfig
    from ddperc.replay import load, replay

    p = tmp_path / "f.jsonl"
    with p.open("w") as fh:
        for t in range(0, 3000, 33):
            fh.write(json.dumps({"t": t, "present": True, "yaw": 0, "pitch": 0, "blend": {"jawOpen": 0.0, "mouthClose": 1.0}}) + "\n")
        for t in range(0, 3000, 30):
            fh.write(json.dumps({"kind": "vad", "t": t, "speech": True}) + "\n")
    events, released, total = replay(load(p), IntentConfig())
    assert events == [] and released == 0 and total > 2900


def _runtime(monkeypatch, tmp_path):
    import os
    tmp_path.chmod(0o700)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    from ddperc.gaze import gaze_token
    token = gaze_token()
    assert gaze_token() == token  # read back, not regenerated
    assert (os.stat(tmp_path / "ddperc-gaze.token").st_mode & 0o777) == 0o600
    return token


def test_udp_gaze_sources(monkeypatch, tmp_path):
    import json, socket, time
    from ddperc.gaze import TobiifreeGaze

    k = _runtime(monkeypatch, tmp_path)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    now = lambda: int(time.monotonic() * 1000)
    send = lambda m: (tx.sendto(json.dumps(m).encode(), ("127.0.0.1", 47990)), time.sleep(0.05))

    tf = TobiifreeGaze(1000, 500, 47990)
    send({"x": 0.5, "y": 0.2, "valid": True})  # no token: another local process
    assert tf.sample(now()) is None
    send({"x": 0.5, "y": 0.2, "valid": True, "k": "nope"})
    assert tf.sample(now()) is None
    tx.sendto(b'{"x": NaN, "y": 0.2, "k": "%s"}' % k.encode(), ("127.0.0.1", 47990)); time.sleep(0.05)
    assert tf.sample(now()) is None
    send({"x": 0.5, "y": 0.2, "valid": True, "k": k})
    s = tf.sample(now()); assert s.valid and round(s.x) == 500 and round(s.y) == 100
    send({"x": -1, "y": -1, "valid": False, "k": k})
    assert not tf.sample(now()).valid
    send({"x": 0.0, "y": 0.0, "valid": True, "k": k})
    assert tf.sample(now()).valid  # a real corner look is allowed


def test_poly_correction_identity_and_turbo_fit():
    from ddperc.gaze import PolyCorrection, Rect

    ident = PolyCorrection(1084, 305, [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0])
    assert ident(0.3, 0.7) == (0.3, 0.7) or all(abs(a - b) < 1e-12 for a, b in zip(ident(0.3, 0.7), (0.3, 0.7)))
    fit = PolyCorrection(1084, 305, [1.8661, 1.0206, 0.0142, -0.0427, -0.0013, 0.0013],
                         [-2.8155, 0.0217, 1.0, -0.0023, -0.078, -0.0002])
    x, y = fit(0.5, 0.5)  # centre: only the constant terms
    assert abs(x - (0.5 + 1.8661 / 1084)) < 1e-9 and abs(y - (0.5 - 2.8155 / 305)) < 1e-9
    # right edge (+499 mm): the cubic term pulls the outward overshoot back in
    xe, _ = fit(0.5 + 499 / 1084, 0.5)
    assert xe < 0.5 + 499 / 1084 * 1.0206

    z = Rect(100, 100, 96, 96).grown_to(240)
    assert (z.w, z.h) == (240, 240) and z.x + z.w // 2 == 148 and z.y + z.h // 2 == 148


def test_udp_gaze_applies_correction(monkeypatch, tmp_path):
    import json, socket, time
    from ddperc.gaze import PolyCorrection, TobiifreeGaze

    k = _runtime(monkeypatch, tmp_path)
    shift = PolyCorrection(1000, 500, [100, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0])  # +100 mm in x = +0.1
    g = TobiifreeGaze(1001, 501, 47992, shift)
    socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(json.dumps({"x": 0.5, "y": 0.5, "valid": True, "k": k}).encode(), ("127.0.0.1", 47992))
    time.sleep(0.05)
    s = g.sample(int(time.monotonic() * 1000))
    assert round(s.x) == 600 and round(s.y) == 250


def test_dwell_blink_after_fire_does_not_refire():
    """TURBO corner test: one look fired twice when a >120 ms eye loss re-armed it."""
    d = DwellTarget("c", Rect(0, 0, 100, 100), dwell_ms=400)
    fires = []
    for t in range(0, 4000, 11):  # ~90 Hz
        blink = 1300 <= t < 1600 or 2600 <= t < 2800
        _, f = d.push(GazeSample(t, 50, 50, valid=not blink))
        if f:
            fires.append(t)
    assert len(fires) == 1


def test_dwell_rearms_after_valid_exit():
    d = DwellTarget("c", Rect(0, 0, 100, 100), dwell_ms=400, rearm_ms=300)
    fires, t = [], 0
    def look(x, ms, valid=True):
        nonlocal t
        for _ in range(ms // 11):
            _, f = d.push(GazeSample(t, x, 50, valid))
            if f:
                fires.append(t)
            t += 11
    look(50, 600)          # fire 1
    look(500, 200)         # brief look away: too short to re-arm
    look(50, 600)          # no fire
    look(500, 1000, False) # eyes lost outside: never counts as leaving
    look(50, 600)          # no fire
    look(500, 400)         # real exit >= 300 ms
    look(50, 600)          # fire 2
    assert len(fires) == 2


def test_dwell_blink_mid_dwell_does_not_cancel():
    d = DwellTarget("c", Rect(0, 0, 100, 100), dwell_ms=400)
    fires = []
    for t in range(0, 700, 11):
        _, f = d.push(GazeSample(t, 50, 50, valid=not (150 <= t < 300)))
        if f:
            fires.append(t)
    assert len(fires) == 1 and fires[0] < 450



def test_head_turn_arm_is_discarded_at_verify():
    """TURBO false opens: a head turn arms and moves the mouth a little while a
    podcast plays, but jawOpen stays ~0.02. Audio must be dropped, never released."""
    g = MicGate()
    evs, tf, ta = [], 0, 0
    while min(tf, ta) <= 4000:
        if tf <= ta:
            wiggle = 0.12 if (tf // 33) % 2 else 0.0  # lips/stretch moving, jaw not
            b = {"jawOpen": 0.02, "mouthClose": 0.0, "mouthFunnel": 0.8, "mouthStretchLeft": 0.3 + wiggle}
            ev = g.on_face(FaceSignals(tf, b, 0.0, 0.0, True)); tf += 33
        else:
            ev = g.on_vad(ta, True); ta += 30
        if ev:
            evs.append((ev.state, ev.prev, ev.reason))
    states = [s for s, _, _ in evs]
    assert Gate.VERIFY in states, evs
    assert Gate.OPEN not in states, evs
    assert any(s == Gate.CLOSED and p == Gate.VERIFY for s, p, _ in evs)


def test_verify_can_be_disabled():
    g = MicGate(IntentConfig(verify_ms=0))
    evs = simulate(g, 4000, talking(1000, 2500), lambda t: 1100 <= t < 2500)
    assert [s for _, s, _ in evs][:2] == [Gate.ARMED, Gate.OPEN]


def test_dictate_waits_for_speech_then_closes_on_silence():
    g = MicGate()
    ev = g.dictate(0)
    assert ev.state == Gate.OPEN and ev.reason == "dictate"
    # 2 s of silence before you start: stays open; then you talk until 3.5 s
    evs = simulate(g, 6000, talking(2000, 3500), lambda t: 2000 <= t < 3500)
    states = [(s, r) for _, s, r in evs]
    assert (Gate.HOLD, "silence") in states and states[-1] == (Gate.CLOSED, "hold_elapsed")
    assert all(t > 3500 for t, _, _ in evs)


def test_dictate_times_out_without_speech():
    g = MicGate()
    g.dictate(0)
    evs = simulate(g, 7000, lambda t: 0.0, lambda t: False)
    assert evs[-1][1:] == (Gate.CLOSED, "dictate_timeout")


def test_dictate_closes_on_other_voices_after_first_speech():
    g = MicGate()
    g.dictate(0)
    # podcast audible the whole time, your face visible and still: it neither
    # closes the dictation early nor keeps it open past the wait
    evs = simulate(g, 20000, lambda t: 0.0, lambda t: True)
    assert [(s, r) for _, s, r in evs] == [(Gate.CLOSED, "dictate_timeout")], evs
    assert 5000 <= evs[0][0] <= 5100


def test_dictate_podcast_then_you_speak():
    g = MicGate()
    g.dictate(0)
    # podcast from the start, you start at 2 s and stop at 4 s; the podcast goes on
    evs = simulate(g, 20000, talking(2000, 4000), lambda t: True)
    closed = [t for t, s, _ in evs if s == Gate.CLOSED]
    assert all(t >= 4000 for t, _, _ in evs), evs
    assert closed and closed[0] < 6000, evs


def test_dictate_you_talk_then_podcast_continues():
    g = MicGate()
    g.dictate(0)
    evs = simulate(g, 20000, talking(500, 3000), lambda t: t >= 500)
    closed = [t for t, s, _ in evs if s == Gate.CLOSED]
    assert closed and 3000 < closed[0] < 5000, evs


def test_dictate_hard_cap():
    g = MicGate()
    g.dictate(0)
    evs = simulate(g, 40000, talking(500, 40000), lambda t: t >= 500)
    assert (Gate.CLOSED, "dictate_cap") in [(s, r) for _, s, r in evs]
    assert [t for t, s, _ in evs if s == Gate.CLOSED][0] <= 30100


def test_dictate_with_face_out_of_view_still_works():
    from ddperc.intent import FaceSignals
    g = MicGate()
    g.dictate(0)
    evs = []
    for t in range(0, 6000, 30):
        if t % 90 == 0:
            ev = g.on_face(FaceSignals(t, {}, 0.0, 0.0, False))
            if ev:
                evs.append((t, ev.state, ev.reason))
        ev = g.on_vad(t, 500 <= t < 3000)
        if ev:
            evs.append((t, ev.state, ev.reason))
    assert all(t >= 3000 for t, _, _ in evs), evs
    assert evs[-1][1] == Gate.CLOSED


def _menu(screen=(5120, 1440)):
    from ddperc.menu import MenuConfig, RadialMenu
    anchor = Rect(4952, 1232, 240, 240).grown_to(240)
    return RadialMenu(MenuConfig(), anchor, screen)


def test_menu_petals_fan_into_screen_and_stay_on_it():
    from ddperc.menu import MenuConfig, layout
    anchor = Rect(4880, 1200, 240, 240)
    petals = layout(MenuConfig(), anchor, (5120, 1440))
    assert len(petals) == 5
    for _, r, _ in petals:
        assert 0 <= r.x and r.x + r.w <= 5120 and 0 <= r.y and r.y + r.h <= 1440
        assert r.x + r.w / 2 < anchor.x + anchor.w / 2 or r.y + r.h / 2 < anchor.y + anchor.h / 2
    # petals don't overlap each other
    rs = [r for _, r, _ in petals]
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            a, b = rs[i], rs[j]
            assert a.x + a.w <= b.x or b.x + b.w <= a.x or a.y + a.h <= b.y or b.y + b.h <= a.y


def test_menu_selects_by_petal_dwell_and_closes():
    m = _menu()
    ev = m.open(0)
    p = ev.fields["petals"][2]
    cx, cy = p["rect"][0] + 95, p["rect"][1] + 95
    events = []
    for t in range(0, 1500, 11):
        events += m.push(GazeSample(t, cx, cy, valid=not (200 <= t < 330)))  # a blink mid-dwell
    types = [e.type for e in events]
    assert "menu_select" in types and types[-1] == "menu_close"
    sel = next(e for e in events if e.type == "menu_select")
    assert sel.fields["id"] == p["id"] and not m.is_open


def test_menu_closes_on_look_away_but_not_on_lost_eyes():
    m = _menu()
    m.open(0)
    # eyes lost for 2 s: no close
    assert all(e.type != "menu_close" for t in range(0, 2000, 11) for e in m.push(GazeSample(t, 0, 0, valid=False)))
    assert m.is_open
    evs = [e for t in range(2000, 3000, 11) for e in m.push(GazeSample(t, 100, 100))]
    assert evs[-1].type == "menu_close" and evs[-1].fields["reason"] == "look_away"


def test_menu_times_out():
    m = _menu()
    m.open(0)
    p = m.petals[0].rect
    # hover between petals near the anchor without settling anywhere
    evs = [e for t in range(0, 16000, 50) for e in m.push(GazeSample(t, m.anchor.x + 10, m.anchor.y + 10))]
    assert evs[-1].fields.get("reason") == "timeout"


def test_reading_any_label_never_picks_or_closes():
    m = _menu()
    for page in ("main", "settings", "timing"):
        for x, y, w, h in [p["label_rect"] for p in m._show(page, 0).fields["petals"]]:
            for dx in (-57, w // 2, w + 57):  # tracker error of ~12 mm to either side
                m._show(page, 0)
                evs = [e for t in range(0, 5000, 11) for e in m.push(GazeSample(t, x + dx, y + h / 2))]
                assert not [e for e in evs if e.type in ("menu_select", "menu_hover", "menu_open")]
                if dx == w // 2:
                    assert m.is_open


def _look(m, pid, t, ms):
    r = next(p.rect for p in m.petals if p.item.id == pid)
    return [e for k in range(t, t + ms, 11) for e in m.push(GazeSample(k, r.x + r.w / 2, r.y + r.h / 2))], t + ms


def _rest(m, t, ms=400):
    for k in range(t, t + ms, 11):
        m.push(GazeSample(k, m.anchor.x + 120, m.anchor.y + 120))
    return t + ms


def _settings_menu(tmp_path, **kw):
    from ddperc.menu import MenuConfig, RadialMenu, Settings
    s = Settings(path=tmp_path / "cfg" / "settings.json")
    m = RadialMenu(MenuConfig(), Rect(4928, 1208, 240, 240), (5120, 1440), s, **kw)
    m.open(0)
    _, t = _look(m, "settings", 0, 3000)  # staying there after it opens picks nothing more
    assert m.page == "settings"
    return m, s, _rest(m, t)


def test_timing_needs_a_yes_to_stay(tmp_path):
    from ddperc.menu import Settings
    for yes in (True, False):
        m, s, t = _settings_menu(tmp_path)
        _, t = _look(m, "timing", t, 1300)
        _, t = _look(m, "pick_slower", _rest(m, t), 3000)  # one step per look, however long
        assert s.pick_ms == 1100 and "1.1 s" in m.petals[2].item.label and not s.path.exists()
        evs, t = _look(m, "back", _rest(m, t), 1400)
        assert m.asking and "1.1 s" in evs[-1].fields["title"]
        evs = m.answer(yes, "nod" if yes else "shake")
        assert [e.type for e in evs] == ["menu_answer", "menu_close"] and evs[0].fields["yes"] is yes
        again = Settings(path=s.path)
        again.restore()
        assert s.pick_ms == again.pick_ms == (1100 if yes else 900)
        s.path.unlink(missing_ok=True)


def test_timing_left_by_looking_away_asks_and_no_answer_means_no(tmp_path):
    m, s, t = _settings_menu(tmp_path)
    _, t = _look(m, "timing", t, 1300)
    for _ in range(6):
        _, t = _look(m, "open_faster", _rest(m, t), 1300)
    assert s.open_ms == s.MIN_MS
    evs = [e for k in range(t, t + 20000, 11) for e in m.push(GazeSample(k, 100, 100))]
    assert [e.type for e in evs if e.type != "menu_hover"] == ["menu_open", "menu_answer", "menu_close"]
    assert evs[-2].fields["by"] == "timeout" and s.open_ms == 900 and not s.path.exists()


def test_mic_page_lists_scrolls_and_switches_after_a_yes(tmp_path):
    mics = [(f"src{i}", f"Mic {i}") for i in range(6)]
    used = []
    m, s, t = _settings_menu(tmp_path, mics=lambda: mics, on_mic=used.append)
    s.mic = "src0"
    _, t = _look(m, "mic", t, 1300)
    assert [p.item.label for p in m.petals] == ["Mic 0 (in use)", "Mic 1", "Mic 2", "Mic 3", "More", "Back"]
    assert m.scroll(-1, t) == []
    assert m.scroll(1, t) and [p.item.label for p in m.petals] == ["Mic 4", "Mic 5", "More", "Back"]
    _, t = _look(m, "mic:src5", _rest(m, t), 1400)
    assert m.asking and not used
    evs, t = _look(m, "yes", _rest(m, t), 1400)
    assert used == ["src5"] and not m.is_open


def test_damaged_settings_change_nothing(tmp_path):
    from ddperc.menu import Settings
    p = tmp_path / "s.json"
    for text in ("broken", "[]", '{"open_ms": "x"}'):
        p.write_text(text)
        s = Settings(path=p)
        s.restore()
        assert (s.open_ms, s.pick_ms, s.mic) == (900, 900, None)


def test_question_layout_is_clear_on_small_screens():
    from ddperc.menu import MenuConfig, RadialMenu, _gap
    for screen in ((5120, 1440), (2560, 1440), (1920, 1080)):
        m = RadialMenu(MenuConfig(), Rect(screen[0] - 192, screen[1] - 232, 240, 240), screen)
        for page in ("main", "settings", "timing", "question"):
            m._show(page, 0)
            assert min(_gap(a.label_rect, b.rect) for a in m.petals for b in m.petals) >= 73, (screen, page)


def test_event_bus_replays_sticky_events_to_late_clients(tmp_path):
    import json, socket, time
    from ddperc.events import EventBus

    bus = EventBus(tmp_path / "s.sock")
    bus.start()
    bus.emit("companion", sticky="companion", sprite=[1, 2, 3, 4], zone=[0, 0, 9, 9], screen=[10, 10])
    bus.emit("gate", sticky="gate", state="armed")
    bus.emit("gate", sticky="gate", state="open")
    bus.emit("face", present=True)  # not sticky
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    c.connect(str(tmp_path / "s.sock"))
    c.settimeout(1)
    time.sleep(0.1)
    lines = [json.loads(l) for l in c.recv(65536).decode().splitlines()]
    assert [l["type"] for l in lines] == ["companion", "gate"] and lines[1]["state"] == "open"
    bus.close()


def test_overlay_state_follows_events():
    from ddperc.overlay_draw import OverlayState

    st = OverlayState()
    st.apply({"type": "companion", "sprite": [1, 2, 3, 4], "zone": [0, 0, 9, 9], "screen": [10, 10]})
    st.apply({"type": "menu_open", "petals": [{"id": "a", "label": "A", "rect": [0, 0, 5, 5]}]})
    st.apply({"type": "menu_hover", "id": "a", "p": 0.5})
    assert st.petals[0]["p"] == 0.5
    assert not st.apply({"type": "gaze", "x": 1, "y": 1})  # gaze ignored unless --show-gaze
    st.apply({"type": "menu_close", "reason": "selected"})
    assert st.petals == [] and st.sprite == (1, 2, 3, 4)


def _fixture(name):
    import json, pathlib
    return json.loads((pathlib.Path(__file__).parent / "fixtures" / name).read_text())


def test_hyprland_window_at_prefers_floating_and_visible_workspace():
    from ddperc.windows import parse_hyprland, window_at
    wins = parse_hyprland(_fixture("hypr_clients.json"), _fixture("hypr_monitors.json"))
    assert {w.app for w in wins} == {"firefox", "kitty", "pavucontrol"}  # slack is on a hidden workspace
    assert window_at(wins, 500, 500).app == "pavucontrol"  # floating above firefox
    assert window_at(wins, 1500, 1200).app == "firefox"
    k = window_at(wins, 4000, 100)
    assert k.app == "kitty" and k.focused


def test_niri_window_geometry_from_layout():
    from ddperc.windows import parse_niri, window_at
    f = _fixture("niri.json")
    wins = parse_niri(f["windows"], f["workspaces"], f["outputs"])
    assert [w.app for w in wins] == ["firefox", "kitty"]  # off-view and inactive workspace dropped
    k = window_at(wins, 3000, 700)
    assert k.app == "kitty" and (k.x, k.y, k.w, k.h) == (2564, 4, 2552, 1432)
    assert window_at(wins, 2, 2) is None  # inside the border, outside the window


def test_window_event_shape():
    from ddperc.windows import WindowInfo
    ev = WindowInfo("1", "kitty", "zsh", 1, 2, 3, 4, focused=True).to_event()
    assert ev == {"id": "1", "app": "kitty", "title": "zsh", "rect": [1, 2, 3, 4], "focused": True, "floating": False}


def test_dictate_small_mouth_motion_is_not_your_speech():
    import math
    g = MicGate()
    g.dictate(0)
    # podcast audible, your mouth twitches (motion above threshold) but the jaw stays < 0.08
    evs = simulate(g, 8000, lambda t: 0.03 + 0.03 * abs(math.sin(t / 60)), lambda t: True)
    assert [(s, r) for _, s, r in evs] == [(Gate.CLOSED, "dictate_timeout")], evs


def test_talking_recently_needs_an_open_jaw():
    import math
    g = MicGate()
    simulate(g, 3000, lambda t: 0.03 + 0.03 * abs(math.sin(t / 60)), lambda t: False)
    assert not g.talking_recently(3000)
    simulate(g, 6000, talking(3000, 4000), lambda t: False)
    assert g.talking_recently(5000)
    assert not g.talking_recently(6000)


def test_dictate_brief_face_loss_does_not_count_as_you():
    from ddperc.intent import FaceSignals
    g = MicGate()
    g.dictate(0)
    evs = []
    for t in range(0, 8000, 30):
        if t % 90 == 0:
            present = not (2000 <= t < 2600)  # 0.6 s dropout
            ev = g.on_face(FaceSignals(t, {"jawOpen": 0.0, "mouthClose": 1.0} if present else {}, 0.0, 0.0, present))
            if ev:
                evs.append((t, ev.state, ev.reason))
        ev = g.on_vad(t, True)  # podcast throughout
        if ev:
            evs.append((t, ev.state, ev.reason))
    assert [(s, r) for _, s, r in evs] == [(Gate.CLOSED, "dictate_timeout")], evs


def test_dictate_off_camera_podcast_then_face_returns_keeps_waiting():
    from ddperc.intent import FaceSignals
    g = MicGate()
    g.dictate(0)
    evs = []
    for t in range(0, 9000, 30):
        if t % 90 == 0:
            present = not (1000 <= t < 3500)  # off camera 1-3.5 s, podcast throughout
            ev = g.on_face(FaceSignals(t, {"jawOpen": 0.0, "mouthClose": 1.0} if present else {}, 0.0, 0.0, present))
            if ev:
                evs.append((t, ev.state, ev.reason))
        ev = g.on_vad(t, True)
        if ev:
            evs.append((t, ev.state, ev.reason))
    closes = [(t, r) for t, s, r in evs if s == Gate.CLOSED]
    assert closes and closes[0][1] == "dictate_timeout" and 5000 <= closes[0][0] <= 5200, evs


def test_menu_is_usable_wherever_the_dot_is_dragged():
    from ddperc.menu import MenuConfig, RadialMenu, _gap
    for screen in ((5120, 1440), (2560, 1440)):
        for fx in (0, 0.25, 0.5, 0.75, 1):
            for fy in (0, 0.5, 1):
                dot = Rect(int(fx * (screen[0] - 96)), int(fy * (screen[1] - 96)), 96, 96)
                m = RadialMenu(MenuConfig(), Rect(0, 0, 240, 240), screen)
                m.move_to(dot.grown_to(240))
                for page in ("main", "settings", "timing", "question"):
                    m._show(page, 0)
                    at = (screen, dot, page)
                    rects = [r for p in m.petals for r in (p.rect, p.label_rect)]
                    assert all(r == r.kept_inside(*screen) for r in rects), at
                    assert all(_gap(a, b) >= 0 for i, a in enumerate(rects) for b in rects[i + 1:]), at
                    assert all(_gap(p.rect, dot) >= 40 for p in m.petals), at
                    assert min(_gap(a.label_rect, b.rect) for a in m.petals for b in m.petals) >= 60, at


def test_dropped_dot_needs_a_look_away_before_it_opens_the_menu():
    t = DwellTarget("companion", Rect(0, 0, 240, 240), dwell_ms=400)
    t.move_to(Rect(1000, 500, 240, 240))
    assert not any(t.push(GazeSample(ms, 1100, 600))[1] for ms in range(0, 2000, 20))
    for ms in range(2000, 2500, 20):
        t.push(GazeSample(ms, 100, 100))
    assert any(t.push(GazeSample(ms, 1100, 600))[1] for ms in range(2500, 3100, 20))


def test_dot_place_survives_a_restart(tmp_path):
    from ddperc.menu import Settings
    p = tmp_path / "s.json"
    Settings(path=p, dot=(40, 50), mic="m").save()
    s = Settings(path=p)
    s.restore()
    assert s.dot == (40, 50) and s.mic == "m"
    p.write_text('{"open_ms": 900, "pick_ms": 900, "mic": "m"}')
    s.restore()
    assert s.dot is None and s.mic == "m"


def test_overlay_dot_follows_the_mouse_and_stays_on_screen():
    from ddperc.overlay_draw import OverlayState
    st = OverlayState()
    st.apply({"type": "companion", "sprite": [100, 100, 96, 96], "zone": [0, 0, 9, 9], "screen": [1000, 800]})
    assert st.grab_rect() == (120, 120, 56, 56)
    st.drag = (48, 48)
    st.drag_to(500, 400)
    assert st.sprite == (452, 352, 96, 96)
    st.drag_to(5000, -50)
    assert st.sprite == (904, 0, 96, 96)
    st.apply({"type": "menu_open", "petals": [{"id": "a", "rect": [0, 0, 1, 1]}]})
    assert st.grab_rect() is None


def test_event_bus_hands_over_what_clients_send(tmp_path):
    import socket, time
    from ddperc.events import EventBus
    bus = EventBus(tmp_path / "s.sock")
    bus.start()
    c = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    c.connect(str(bus.path))
    c.sendall(b'{"type":"companion_move","x":1}\nnot json\n[1]\n{"type":')
    c.sendall(b'"b"}\n')
    got, end = [], time.time() + 2
    while len(got) < 2 and time.time() < end:
        got += bus.received()
    assert got == [{"type": "companion_move", "x": 1}, {"type": "b"}]
    bus.close()


def test_offset_is_learned_from_picks_and_stays_local():
    from ddperc.gaze import LearnedOffset
    o = LearnedOffset()
    dot = Rect(5000, 1280, 96, 96)  # centre 5048, 1328; the tracker reads 90 px too high there
    for n in range(4):
        for ms in range(0, 500, 10):
            o(GazeSample(n * 1000 + ms, 5058, 1238))
        o.learn(dot)
    near, far = o(GazeSample(9000, 5058, 1238)), o(GazeSample(9010, 1000, 700))
    assert abs(near.y - 1328) < 25 and abs(far.y - 700) < 1
    for _ in range(9):  # something wildly off can't drag gaze away by more than the cap
        o(GazeSample(9100, 3000, 200))
        o.learn(dot)
    assert abs(o(GazeSample(9200, 5048, 1328)).x - 5048) <= 150
    assert not o(GazeSample(9300, 0, 0, valid=False)).valid


def test_runtime_dir_refuses_shared_dirs(monkeypatch, tmp_path):
    import pytest
    from ddperc.events import runtime_dir

    tmp_path.chmod(0o777)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    with pytest.raises(SystemExit):
        runtime_dir()
    tmp_path.chmod(0o700)
    assert runtime_dir() == tmp_path


def test_dropped_speech_hint_only_for_a_moving_jaw_and_not_too_often():
    from ddperc import main as m
    m._hinted[0] = -1e9
    assert not m.dropped_hint("jaw_unconfirmed=0.02", 100.0)  # a still face: not you
    assert not m.dropped_hint("foreign_speech", 100.0)
    assert m.dropped_hint("jaw_unconfirmed=0.06", 100.0)
    assert not m.dropped_hint("jaw_unconfirmed=0.07", 105.0)
    assert m.dropped_hint("jaw_unconfirmed=0.07", 111.0)


def test_choice_page_offers_options_at_the_gaze_point_and_sends_the_pick_back():
    from ddperc.menu import MenuConfig, RadialMenu
    from ddperc.gaze import GazeSample, Rect
    m = RadialMenu(MenuConfig(), Rect(20, 20, 56, 56), (5120, 1440))
    ev = m.choose("Which file?", ["notes.txt", "todo.txt"], (2560, 700), 0)
    assert ev.fields["page"] == "choice" and ev.fields["title"] == "Which file?" and ev.fields["ring"]
    assert [p["id"] for p in ev.fields["petals"]] == ["choice:0", "choice:1", "choice:never"]
    assert ev.fields["anchor"][:2] == [2548, 688]  # centred on where you looked, not on the dot
    assert all(p["rect"][2] == 110 for p in ev.fields["petals"])  # compact
    # it came up while you looked elsewhere: looking away doesn't close it until you've found it
    assert m.push(GazeSample(5000, 100, 1400, True)) == [] and m.is_open
    assert m.push(GazeSample(6000, 100, 1400, True)) == [] and m.is_open
    picked = m.click("choice:1", 7000)
    assert picked[0].type == "menu_select" and picked[0].fields["command"] == "todo.txt" and not m.is_open


def test_never_mind_closes_a_choice_page_and_nothing_is_sent():
    from ddperc.menu import MenuConfig, RadialMenu
    from ddperc.gaze import Rect
    m = RadialMenu(MenuConfig(), Rect(20, 20, 56, 56), (5120, 1440))
    m.choose("Close it?", ["Save first", "Close without saving"], None, 0)
    assert m.choice_anchor == m.anchor  # no gaze known: around the dot
    out = m.click("choice:never", 10)
    assert [e.type for e in out] == ["menu_close"] and not m.is_open


def test_reading_mode_scrolls_when_you_linger_low_in_a_window_once_switched_on():
    from ddperc.reading import Reader
    from ddperc.windows import WindowInfo
    w = WindowInfo("0x1", "app", "t", 0, 0, 1000, 1000, focused=False)
    r = Reader()
    low = [(0, 300, 900), (300, 700, 910), (600, 200, 920)]  # wide hops, as in a table
    assert not any(r.fixation(t, x, y, w) for t, x, y in low)  # mode is off
    r.switch(True, 1000)
    got = [r.fixation(1000 + t, x, y, w) for t, x, y in low]
    assert got[:2] == [None, None] and got[2][0] == "scroll"
    assert r.fixation(1700, 300, 300, w) is None  # looked up: starts over
    assert r.fixation(1900, 300, 900, w) is None
    assert r.fixation(2100, 300, 900, None) is None  # the dot, or no window


def test_the_session_log_window_reads_the_trace():
    from ddperc.panel import from_deskdive, from_events
    d = lambda s: from_deskdive("00:16:57  INFO deskdive::control::owner::dialogue: " + s)
    assert d('Heard "Scroll the page.", accepted true, while Listening, turn 1') == ("00:16:57", "you", "Scroll the page.")
    assert d('Heard "uh", accepted false, while Running, turn 1')[1] == "detail"
    assert d('Heard 16 chars, accepted true, while Listening, turn 1')[2].startswith("(text not kept")
    assert d('Command CommittedSpeech, "Scroll the page.", while Listening, turn 1') is None
    assert d('Command Cli, "open the \\"notes\\" file", while Ready, turn 2') == ("00:16:57", "typed", 'open the "notes" file')
    assert d('Shown at the dot: "Scrolled down."') == ("00:16:57", "it", "Scrolled down.")
    assert d('Offering choices: "Which one?" ["Mousepad", "Terminal"]')[1] == "offer"
    assert from_deskdive(" WARN deskdive::x: Reading scroll failed")[1:] == ("detail", "! Reading scroll failed")
    assert from_deskdive("thread panicked") is None
    assert from_events('00:17:01 {"t":1,"type":"say","text":"Hi"}') == ("00:17:01", "it", "Hi")
    assert "loudness 300" in from_events('00:17:01 {"t":1,"type":"utterance","path":"x","ms":900,"loud":300,"loud_frames":0}')[2]
    assert from_events('00:17:01 {"t":1,"type":"gaze_window"}') is None
