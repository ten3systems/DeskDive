import numpy as np

from ddperc.expression import ExpressionTracker
from ddperc.intent import FaceSignals
from ddperc.reactions import GROUPS

NAMES = sorted({m for g in GROUPS.values() for m in g} | {"jawOpen"})


def run(seconds, events=(), hz=30, seed=3, absent=()):
    rng = np.random.default_rng(seed)
    tr = ExpressionTracker()
    out = []
    for i in range(int(seconds * hz)):
        t = int(i * 1000 / hz)
        ts = t / 1000
        if any(a <= ts < b for a, b in absent):
            ev = tr.push(FaceSignals(t, {}, 0.0, 0.0, False))
        else:
            b = {n: float(np.clip(0.06 + rng.normal(0, 0.012), 0, 1)) for n in NAMES}
            yaw = 3 + rng.normal(0, 1.0)
            for t0, dur, amp in events:
                if t0 <= ts < t0 + dur:
                    for k, v in amp.items():
                        if k == "yaw":
                            yaw += v
                        else:
                            b[k] = min(1.0, b[k] + v)
            ev = tr.push(FaceSignals(t, b, yaw, 0.0, True))
        if ev:
            out.append((round(ev.t_ms / 1000, 1), ev.state, ev.reading))
    return out


SMILE = {"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5, "cheekSquintLeft": 0.2, "cheekSquintRight": 0.2}
FOCUS = {"browDownLeft": 0.4, "browDownRight": 0.4}
SURPRISE = {"browInnerUp": 0.4, "browOuterUpLeft": 0.4, "browOuterUpRight": 0.4, "eyeWideLeft": 0.4, "eyeWideRight": 0.4}


def test_neutral_minute_reports_nothing():
    assert run(70) == []


def test_named_expressions_then_back_to_neutral():
    evs = run(60, [(15, 2, SMILE), (25, 3, FOCUS), (35, 1.5, SURPRISE), (45, 2, {"yaw": 35})])
    states = [s for _, s, _ in evs]
    assert states == ["smiling", "neutral", "brows down", "neutral", "brows raised", "neutral", "looking away", "neutral"], evs
    readings = {s: r for _, s, r in evs}
    assert readings["smiling"] == "amused" and readings["brows down"] == "concentrating"
    assert readings["brows raised"] == "surprised" and readings["looking away"] == "thinking"
    # shown within ~0.5 s of onset, cleared within ~1 s of the end
    first = evs[0][0]
    assert 15.2 <= first <= 15.6
    assert evs[1][0] <= 17.0 + 1.0


def test_nothing_during_warmup_and_blips_ignored():
    assert run(20, [(3, 2, SMILE), (12, 0.15, SMILE)]) == []


def test_long_smile_is_not_absorbed_into_baseline():
    evs = run(60, [(15, 30, SMILE)])
    assert [s for _, s, _ in evs] == ["smiling", "neutral"]
    assert evs[1][0] >= 45


def test_face_lost_then_back():
    evs = run(30, absent=[(15, 18)])
    assert [s for _, s, _ in evs] == ["no face", "neutral"], evs


ASYM = {"browOuterUpLeft": 0.5}


def test_one_brow_ignored_while_talking_or_turned():
    # same asymmetric brow, once with a head turn, once still and frontal
    evs = run(60, [(20, 2, dict(ASYM, yaw=25)), (40, 2, ASYM)])
    assert any(s == "one brow raised" and 40 <= t < 43 for t, s, _ in evs), evs
    assert not any(s == "one brow raised" and 20 <= t < 23 for t, s, _ in evs), evs
