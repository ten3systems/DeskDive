"""How it sounded (prosody.py) and whether a question was read (confidence.py)."""
import json

import numpy as np

from ddperc.confidence import QuestionWatch
from ddperc.menu import MORE, Settings
from ddperc.prosody import MIN_HEARD, Voice, measure

R = 16000
RNG = np.random.default_rng(0)


def quiet(secs):
    return RNG.normal(0, 0.0008, int(R * secs))


def say(f0s, secs, amp=0.1):
    """A buzzing voice following the pitches `f0s`, with four syllables a second."""
    t = np.arange(int(R * secs)) / R
    ph = 2 * np.pi * np.cumsum(np.interp(t, np.linspace(0, secs, len(f0s)), f0s)) / R
    return amp * sum(np.sin(k * ph) / k for k in range(1, 8)) * (0.55 + 0.45 * np.sin(2 * np.pi * 4 * t - np.pi / 2))


def pcm(*parts):
    return (np.concatenate(parts) * 32767).clip(-32768, 32767).astype(np.int16).tobytes()


def usual(i=0):
    return pcm(quiet(0.5), say([125 + i % 3, 120, 112], 1.5), quiet(0.5))


def test_measures():
    m = measure(usual())
    assert abs(m["pitch"] - 12 * np.log2(120 / 100)) < 1 and m["pauses"] == 0 and m["rise"] < 0
    assert measure(pcm(quiet(0.4), say([120, 120, 120, 170], 1.5), quiet(0.4)))["rise"] > 3
    assert measure(pcm(quiet(0.4), say([120, 110], 0.6), quiet(0.5), say([120, 110], 0.6), quiet(0.5), say([115, 105], 0.6), quiet(0.4)))["pauses"] == 2
    assert measure(pcm(RNG.normal(0, 0.05, R))) is None and measure(b"") is None and measure(pcm(quiet(2))) is None


def test_nothing_is_said_until_your_usual_voice_is_known(tmp_path):
    odd = pcm(quiet(0.5), say([120, 120, 170], 0.7, 0.3), quiet(0.5), say([120, 190], 0.6, 0.3), quiet(0.5), say([120, 120, 200], 0.6, 0.3), quiet(0.5))
    v = Voice(tmp_path / "v.json")
    assert v.hear(odd)["cues"] == []
    v = Voice(tmp_path / "w.json")
    for i in range(MIN_HEARD + 2):
        assert v.hear(usual(i))["cues"] == []
    again = Voice(tmp_path / "w.json")  # the averages survive a restart
    got = again.hear(odd)
    assert {"rising end", "2 pauses", "louder than usual"} <= set(got["cues"]) and got["unsure"] >= 0.6
    assert set(json.loads((tmp_path / "w.json").read_text())) == {"n", "mean", "var"}


def watch():
    return QuestionWatch((1000, 200, 800, 64), [(900, 500, 190, 190), (1500, 500, 190, 190)], 8, 0)


def test_a_question_read_through_needs_nothing():
    w = watch()
    for k, x in enumerate((1050, 1250, 1450, 1700)):
        w.fixation(300 + 250 * k, x, 230)
    w.fixation(1500, 1000, 600)
    assert w.coverage == 1.0 and w.state(2000)[0] == 1.0 and w.wants_more(4200) == ""


def test_going_back_and_forth_gets_more_words():
    w = watch()
    t = 300
    for x, y in [(1050, 230), (1300, 230), (1000, 600), (1300, 230), (1600, 600), (1000, 600), (1200, 230), (1000, 600)]:
        w.fixation(t, x, y)
        t += 400
    assert w.wants_more(3000) == ""  # still time to read it
    assert w.wants_more(6500) != "" and w.state(6500)[0] < 0.65


def test_an_unread_question_scores_low():
    w = watch()
    w.fixation(500, 1000, 600)
    score, why = w.state(1000)
    assert score <= 0.4 and why == "not read"


def test_cues_are_off_until_switched_on(tmp_path):
    s = Settings(path=tmp_path / "s.json")
    assert s.cues is False
    s.cues = True
    s.save()
    t = Settings(path=tmp_path / "s.json")
    t.restore()
    assert t.cues is True and set(MORE) >= {"reading", "timing", "mode:standard", "recalibrate", "mic"}
