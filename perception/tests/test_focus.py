import random

import numpy as np

from ddperc.focus import ClickTrigger, FaceTriggers

ALL = {"wink", "blink", "brows"}


def face(left=0.2, right=0.2, down=0.3):
    return {"eyeBlinkLeft": left, "eyeBlinkRight": right, "browDownLeft": down, "browDownRight": down}


def run(steps, on=ALL, trig=None):
    """steps: (ms, blend, pitch, gaze). Starts with 3 s of a resting face; times are from then."""
    g, t, out = trig or FaceTriggers(), 0, []
    for ms, blend, pitch, gaze in [(3000, face(), 4, True), *steps, (500, face(), 4, True)]:
        for _ in range(ms // 33):
            t += 33
            got = g.push(t, blend, pitch, True, gaze, on)
            if got:
                out.append((got[0], got[1] - 3000))
    return out


def test_wink():
    wink = face(left=0.75, right=0.3)
    assert [n for n, _ in run([(400, wink, 4, True)])] == ["wink"]
    assert abs(run([(400, wink, 4, True)])[0][1]) < 80  # says when the eye began to close
    assert run([(400, wink, 4, True)], on={"brows"}) == []
    assert run([(100, wink, 4, True)]) == []  # one lid merely late in a blink
    assert run([(2000, wink, 4, True)]) == []
    assert run([(400, wink, 22, True)]) == []  # looking down at the keyboard
    assert run([(400, wink, 4, False)]) == []  # the tracker lost both eyes
    assert run([(150, face(0.8, 0.8), 4, False)]) == []


def test_double_blink():
    shut, gap = (200, face(0.8, 0.7), 4, False), (200, face(), 4, True)
    assert [n for n, _ in run([shut, gap, shut])] == ["blink"]
    assert run([shut]) == []
    assert run([(90, *shut[1:]), gap, (90, *shut[1:])]) == []  # natural ones are quicker
    assert run([shut, (900, *gap[1:]), shut]) == []
    assert len(run([shut, gap, shut, gap, shut, gap, shut])) == 1


def test_brows_are_read_against_the_resting_face():
    up = face(down=0.12)
    assert [n for n, _ in run([(1500, up, 4, True)])] == ["brows"]  # once, however long
    assert run([(500, up, 4, True)]) == []


def tsk(rate=16000, amp=3000):
    n = 900
    s = np.random.default_rng(3).normal(size=n)
    spec = np.fft.rfft(s) * np.exp(-((np.fft.rfftfreq(n, 1 / rate) - 3200) / 900) ** 2)
    s = np.fft.irfft(spec, n)
    return amp * s / np.abs(s).max() * np.exp(-np.arange(n) / rate / 0.01)


def listen(starts_ms, idle=10**6, talking=False, seconds=3, length=1):
    x = np.random.default_rng(1).normal(size=16000 * seconds) * 15
    for ms in starts_ms:
        s = np.tile(tsk(), length)
        x[ms * 16 : ms * 16 + len(s)] += s
    b, c, out = x.astype(np.int16).tobytes(), ClickTrigger(lambda: idle), []
    for i in range(0, len(b) - 959, 960):
        got = c.push(i // 32 + 30, b[i : i + 960], talking)
        if got:
            out.append(got[1])
    return out


def test_tsk_tsk():
    got = listen([1200, 1480])
    assert len(got) == 1 and abs(got[0] - 1200) < 20
    assert listen([1200]) == []
    assert listen([1200, 2200]) == []
    assert listen([1200, 1480], idle=100) == []  # it was the keyboard or the mouse
    assert listen([1200, 1480], talking=True) == []
    assert listen([900, 1200, 1480, 1760]) in ([], [900])  # a row of taps is not a tsk tsk
    assert listen([1000, 1700], length=8) == []  # long noises
