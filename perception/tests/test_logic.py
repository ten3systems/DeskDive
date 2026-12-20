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


def test_gate_arms_opens_on_vad_and_closes_after_hold():
    g = MicGate()
    t = 0
    for jaw in (0.0, 0.1, 0.2, 0.3, 0.35):
        t += 33
        g.on_face(face(t, jaw=jaw, close=0.0))
    assert g.state == Gate.ARMED
    ev = g.on_vad(t + 30, True)
    assert ev and ev.state == Gate.OPEN
    for i in range(1, 20):
        g.on_vad(t + 30 + 30 * i, True)
    end = t + 30 + 30 * 19
    g.on_vad(end + 200, False)
    assert g.state == Gate.HOLD
    g.on_vad(end + 200 + IntentConfig().hold_ms + 10, False)
    assert g.state == Gate.CLOSED


def test_false_arm_times_out_without_speech():
    g = MicGate()
    for i, jaw in enumerate((0.0, 0.2, 0.4, 0.5)):
        g.on_face(face(33 * i, jaw=jaw, close=0.0))
    assert g.state == Gate.ARMED
    g.on_vad(33 * 4 + IntentConfig().armed_timeout_ms + 50, False)
    assert g.state == Gate.CLOSED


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
    for t in range(200, 300, 10):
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
