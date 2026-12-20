import json
import shutil
import subprocess
import json
import math
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from ddperc import reactions as R
from ddperc.reactions_cli import make_handler

NAMES = sorted({m for g in R.GROUPS.values() for m in g} | {"jawOpen"})


def synth(events, minutes=4, hz=10, seed=1, gaps=()):
    """events: list of (t_s, dur_s, {blendshape: amplitude})."""
    rng = np.random.default_rng(seed)
    lines = []
    for i in range(int(minutes * 60 * hz)):
        t = i / hz
        if any(a <= t < b for a, b in gaps):
            lines.append(json.dumps({"kind": "face", "t": int(t * 1000), "present": False}))
            continue
        b = {n: float(np.clip(0.05 + rng.normal(0, 0.01), 0, 1)) for n in NAMES}
        yaw = 5 + rng.normal(0, 1)
        for t0, dur, amp in events:
            if t0 <= t < t0 + dur:
                for k, v in amp.items():
                    if k == "yaw":
                        yaw += v
                    else:
                        b[k] = min(1.0, b[k] + v)
        lines.append(json.dumps({"kind": "face", "t": int(t * 1000), "present": True, "yaw": yaw, "pitch": 0, "blend": b}))
    return lines


SMILE = {"mouthSmileLeft": 0.5, "mouthSmileRight": 0.5, "cheekSquintLeft": 0.2, "cheekSquintRight": 0.2}
SURPRISE = {"browInnerUp": 0.4, "browOuterUpLeft": 0.4, "browOuterUpRight": 0.4, "eyeWideLeft": 0.4, "eyeWideRight": 0.4}
FOCUS = {"browDownLeft": 0.4, "browDownRight": 0.4}


def test_segment_finds_events_with_proposals():
    ev = [(30, 1.0, SMILE), (90, 0.8, SURPRISE), (150, 1.5, FOCUS), (200, 1.2, {"yaw": 35})]
    tr = R.load_track(synth(ev))
    ms = [m for m in R.segment(tr) if m.kind == "reaction"]
    got = {round(m.peak_ms / 1000 / 10) * 10: m.proposal for m in ms}
    assert got.get(30) == "amused"
    assert got.get(90) == "surprised"
    assert got.get(150) == "concentrating"
    assert got.get(200) == "thinking"
    assert len(ms) == 4  # noise alone produces nothing


def test_too_short_blip_ignored():
    tr = R.load_track(synth([(60, 0.1, SMILE)]))
    assert [m for m in R.segment(tr) if m.kind == "reaction"] == []


def test_no_face_gaps_are_not_events():
    tr = R.load_track(synth([(30, 1.0, SMILE)], gaps=[(100, 130)]))
    ms = [m for m in R.segment(tr) if m.kind == "reaction"]
    assert len(ms) == 1 and ms[0].proposal == "amused"


def test_neutral_samples_are_calm_and_spaced():
    ev = [(t, 1.0, SMILE) for t in range(20, 230, 20)]
    ms = R.segment(R.load_track(synth(ev)))
    neutral = [m for m in ms if m.kind == "neutral"]
    reactions = [m for m in ms if m.kind == "reaction"]
    assert len(reactions) == len(ev)
    assert len(neutral) == math.ceil(len(ev) * 0.15)
    for n in neutral:
        assert all(abs(n.peak_ms - r.peak_ms) >= 3000 for r in reactions)
    assert [m.id for m in ms] == [f"m{i + 1:03d}" for i in range(len(ms))]
    assert all(m.clip_start_ms <= m.start_ms <= m.peak_ms <= m.end_ms <= m.clip_end_ms for m in ms)


def test_max_moments_keeps_strongest():
    ev = [(t, 1.0, {k: v * (0.4 + t / 400) for k, v in SMILE.items()}) for t in range(20, 230, 20)]
    ms = [m for m in R.segment(R.load_track(synth(ev)), R.SegmentConfig(max_moments=3)) if m.kind == "reaction"]
    assert sorted(round(m.peak_ms / 1000, -1) for m in ms) == [180, 200, 220]


def test_talking_lowers_confidence():
    a = R.propose({"smile": 6.0}, talking=False)
    b = R.propose({"smile": 6.0}, talking=True)
    assert a[0] == b[0] == "amused" and b[1] < a[1]


def test_empty_track():
    assert R.segment(R.load_track([])) == []


def test_label_validation_and_final():
    ids = {"m001"}
    assert R.validate_label({"id": "m001", "verdict": "relabel", "label": " Amused "}, ids)["label"] == "amused"
    assert R.validate_label({"id": "m001", "verdict": "approve", "label": "x"}, ids)["label"] is None
    for bad in ({"id": "m002", "verdict": "approve"}, {"id": "m001", "verdict": "maybe"},
                {"id": "m001", "verdict": "relabel", "label": ""}, {"id": "m001", "verdict": "relabel", "label": "x" * 41}):
        with pytest.raises(ValueError):
            R.validate_label(bad, ids)
    m = {"proposal": "amused"}
    assert R.final_label(m, {"verdict": "approve"}) == "amused"
    assert R.final_label(m, {"verdict": "relabel", "label": "agreeing"}) == "agreeing"
    assert R.final_label(m, {"verdict": "not_me"}) is None
    assert R.final_label(m, None) is None


@pytest.fixture
def server(tmp_path):
    d = tmp_path / "rec"
    (d / "clips").mkdir(parents=True)
    (d / "clips" / "m001.mp4").write_bytes(b"\x00mp4")
    (tmp_path / "secret.mp4").write_bytes(b"secret")
    (d / "moments.json").write_text(json.dumps({"labels": list(R.LABELS), "moments": [{"id": "m001", "proposal": "amused"}]}))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(d))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield d, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def req(url, body=None, headers=None):
    r = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers=headers or {})
    if body is not None:
        r.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(r) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_server_labels_roundtrip(server):
    d, base = server
    code, body = req(base + "/api/label", {"id": "m001", "verdict": "approve"})
    assert code == 200
    code, body = req(base + "/api/label", {"id": "m001", "verdict": "relabel", "label": "agreeing"})
    assert json.loads(body)["verdicts"]["m001"]["label"] == "agreeing"
    assert len((d / "labels.jsonl").read_text().splitlines()) == 2
    code, body = req(base + "/api/moments")
    assert json.loads(body)["verdicts"]["m001"]["verdict"] == "relabel"
    code, body = req(base + "/")
    assert code == 200 and b"Reaction labels" in body


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_context_clip_spans_the_moment_with_sound(tmp_path):
    from ddperc.reactions_cli import context_clip
    rec = tmp_path / "rec.mp4"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=s=64x36:r=10:d=20", "-f", "lavfi", "-i", "sine=d=20",
                    "-c:v", "libx264", "-c:a", "aac", str(rec)], check=True)
    for peak, want in ((10000, 10), (2000, 7)):
        out = context_clip(tmp_path, rec, {"id": "m001", "peak_ms": peak})
        info = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type:format=duration", "-of", "csv=p=0", str(out)],
                              capture_output=True, text=True, check=True).stdout.split()
        assert info[:2] == ["video", "audio"] and abs(float(info[2]) - want) < 0.3


def test_server_refuses_bad_requests(server):
    d, base = server
    assert req(base + "/api/label", {"id": "nope", "verdict": "approve"})[0] == 400
    assert req(base + "/api/label", {"id": "m001", "verdict": "approve"}, {"Origin": "http://evil.example"})[0] == 403
    assert req(base + "/api/moments", headers={"Host": "evil.example"})[0] == 403
    assert req(base + "/clips/m001.mp4")[0] == 200
    assert req(base + "/context/m001.mp4")[0] == 404  # no --recording given
    assert req(base + "/clips/..%2Fsecret.mp4")[0] == 404
    assert req(base + "/clips/../../secret.mp4")[0] == 404
    assert not (d / "labels.jsonl").exists()


def test_moments_near_cuts_are_dropped():
    ev = [(30, 1.0, SMILE), (90, 1.0, SMILE), (150, 1.0, SMILE)]
    lines = synth(ev) + [json.dumps({"kind": "cut", "t": 90_500})]
    tr = R.load_track(lines)
    cuts = R.load_cuts(lines)
    assert cuts == [90_500]
    peaks = sorted(round(m.peak_ms / 1000) for m in R.segment(tr, cuts=cuts) if m.kind == "reaction")
    assert peaks == [30, 150]
    assert all(not R.near_cut(m.start_ms, m.end_ms, cuts, 1000) for m in R.segment(tr, cuts=cuts))


def test_layout_spans():
    spans = R.load_layout([{"from_ms": 0, "to_ms": 1000, "crop": None},
                           {"from_ms": 1000, "to_ms": 5000, "crop": [1, 2, 3, 4]}])
    assert R.crop_at(spans, 500) == (True, None)
    assert R.crop_at(spans, 1000) == (True, (1, 2, 3, 4))
    assert R.crop_at(spans, 6000, "dflt") == (False, "dflt")
    with pytest.raises(ValueError):
        R.load_layout([{"from_ms": 0, "to_ms": 1000, "crop": None}, {"from_ms": 500, "to_ms": 900, "crop": None}])
