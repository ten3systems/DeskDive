import math

from ddperc.gestures import HandConfig, HandGestures, HandSample, HeadGestures, palm_sample


def head_run(fn, seconds=6, hz=30, suppressed=False):
    g = HeadGestures()
    out = []
    for i in range(int(seconds * hz)):
        t = int(i * 1000 / hz)
        yaw, pitch = fn(t / 1000)
        ev = g.push(t, yaw, pitch, True, suppressed)
        if ev:
            out.append((round(t / 1000, 2), ev.gesture))
    return out


def burst(t0, dur, amp, freq):
    return lambda s: amp * math.sin(2 * math.pi * freq * (s - t0)) if t0 <= s < t0 + dur else 0.0


def test_nod_and_shake():
    nod = burst(1, 1.2, 8, 2.0)
    shake = burst(4, 1.2, 12, 2.0)
    evs = head_run(lambda s: (2 + shake(s), -3 + nod(s)))
    assert [g for _, g in evs] == ["nod", "shake"], evs
    assert 1 < evs[0][0] < 2.3 and 4 < evs[1][0] < 5.3


def test_single_glance_and_single_nod_do_not_fire():
    glance = lambda s: 30.0 if 1 <= s < 2 else 0.0
    one_nod = burst(3, 0.5, 8, 1.0)  # down and back once
    assert head_run(lambda s: (glance(s), one_nod(s))) == []


def test_slow_drift_and_jitter_do_not_fire():
    import random
    r = random.Random(1)
    assert head_run(lambda s: (10 * math.sin(s / 2) + r.gauss(0, 1), 5 * math.sin(s / 3) + r.gauss(0, 1)), seconds=60) == []


def test_diagonal_head_roll_is_neither():
    b = burst(1, 1.2, 10, 2.0)
    assert head_run(lambda s: (b(s), b(s))) == []


def test_suppressed_while_talking():
    nod = burst(1, 1.2, 8, 2.0)
    assert head_run(lambda s: (0.0, nod(s)), suppressed=True) == []


def hand_run(path, hz=15, cfg=None, open_=True, gesture=""):
    g = HandGestures(cfg)
    out = []
    for i in range(int(4 * hz)):
        t = int(i * 1000 / hz)
        p = path(t / 1000)
        s = None if p is None else HandSample(t, p[0], p[1], open_, gesture, 0.9)
        ev = g.push(t, s)
        if ev:
            out.append((round(t / 1000, 2), ev.gesture))
    return out


def test_swipes_and_return_stroke_ignored():
    def path(s):
        if s < 0.5:
            return None
        if s < 1.0:
            return (0.3 + 0.8 * (s - 0.5), 0.5)  # image-right fast = your left
        if s < 1.5:
            return (0.7 - 0.8 * (s - 1.0), 0.5)  # coming back
        return None
    evs = hand_run(path)
    assert [g for _, g in evs] == ["swipe_left"], evs
    mirrored = hand_run(path, cfg=HandConfig(mirrored=True))
    assert [g for _, g in mirrored] == ["swipe_right"]


def test_flicks():
    # hand raised and still from 0.5 s, then flicks up at 1 s
    up = hand_run(lambda s: None if s < 0.5 else (0.5, 0.7) if s < 1 else (0.5, 0.7 - 1.0 * min(s - 1, 1.6 - s)) if s < 1.6 else (0.5, 0.7))
    assert [g for _, g in up] == ["flick_up"]
    # raised to hold a pose: stays up
    assert hand_run(lambda s: None if s < 1 else (0.5, 0.9 - 0.8 * min(s - 1, 0.4))) == []


def test_rising_swipe_is_a_swipe_but_talking_hands_are_not():
    # as Dave does it: up from rest and to his left, then back down
    def swipe(s):
        k = max(0.0, min((s - 1) / 0.5, (2 - s) / 0.5))
        return (0.66 + 0.14 * k, 0.88 - 0.18 * k)
    assert [g for _, g in hand_run(swipe)] == ["swipe_left"]
    waving = hand_run(lambda s: (0.5 + 0.12 * math.sin(6 * s), 0.6 + 0.08 * math.sin(9 * s)))
    assert len(waving) <= 1  # only the first stroke can look like one


def test_hand_entering_or_leaving_is_not_a_flick():
    # appears at the top and drops straight in
    enter = hand_run(lambda s: (0.5, 0.1 + 1.0 * (s - 1)) if 1 <= s < 1.4 else None)
    assert enter == []
    # raised for a while, then drops out of the bottom of the frame
    leave = hand_run(lambda s: None if s < 0.5 else (0.5, 0.6) if s < 1.5 else (0.5, 0.6 + 1.2 * (s - 1.5)) if s < 1.85 else None)
    assert leave == []


def test_slow_or_closed_hand_moves_are_not_swipes():
    slow = hand_run(lambda s: (0.2 + 0.15 * s, 0.5))
    assert slow == []
    fist = hand_run(lambda s: (0.3 + 0.8 * (s - 0.5), 0.5) if 0.5 <= s < 1.0 else None, open_=False)
    assert fist == []


def test_held_thumb_up():
    evs = hand_run(lambda s: (0.5, 0.5), gesture="Thumb_Up")
    assert [g for _, g in evs] == ["thumb_up"]


def test_palm_sample_open_vs_fist():
    # wrist at bottom, MCPs above it, tips further up (open) or curled near MCPs (fist)
    lm = [(0.5, 0.9)] + [(0.5, 0.9)] * 20
    for mcp in (5, 9, 13, 17):
        lm[mcp] = (0.4 + 0.05 * (mcp // 4), 0.7)
    open_ = list(lm)
    fist = list(lm)
    for tip, mcp in ((8, 5), (12, 9), (16, 13), (20, 17)):
        open_[tip] = (lm[mcp][0], 0.45)
        fist[tip] = (lm[mcp][0], 0.75)
    assert palm_sample(0, open_).open is True
    assert palm_sample(0, fist).open is False


def test_hand_gestures_suppressed_while_talking():
    g = HandGestures()
    out = []
    for i in range(60):
        t = i * 66
        s = t / 1000
        p = (0.3 + 0.8 * (s - 0.5), 0.5) if 0.5 <= s < 1.0 else None
        ev = g.push(t, None if p is None else HandSample(t, p[0], p[1], True), suppressed=True)
        if ev:
            out.append(ev.gesture)
    assert out == []


def test_answer_gesture_reads_one_small_nod_or_shake():
    from ddperc.gestures import AnswerGesture

    def run(yaw, pitch, ms=500):
        g, out = AnswerGesture(), []
        for t in range(0, 3000, 33):
            k = math.sin(math.pi * (t - 1000) / ms) if 1000 <= t < 1000 + ms else 0.0
            r = g.push(t, -8 + yaw * k, 5 + pitch * k)
            out += [r] if r else []
        return out

    assert run(0.5, 5) == ["nod"] and run(8, 1) == ["shake"] and run(-6, 2) == ["shake"]
    assert run(1, 1.5) == []
    assert run(0, 8, ms=2500) == []  # slowly looking down and up is not a nod
