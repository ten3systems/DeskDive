"""Reaction moments: find candidate facial reactions in a face-feature track and propose readings.

Input is the same per-frame record ddperc writes with --feature-log
({"kind":"face","t":ms,"present":bool,"yaw","pitch","blend":{...}}), so a track can come
from a live webcam log or from `ddperc-reactions extract` run over a meeting recording.

Everything here is suggest-only: a proposal is a guess for Dave to approve, reject or
relabel in the labelling page. Nothing acts on it.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

# Blendshape groups. Each group's signal is the mean of its members per frame.
GROUPS: dict[str, tuple[str, ...]] = {
    "smile": ("mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft", "cheekSquintRight"),
    "brow_raise": ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    "brow_down": ("browDownLeft", "browDownRight"),
    "eye_wide": ("eyeWideLeft", "eyeWideRight"),
    "squint": ("eyeSquintLeft", "eyeSquintRight"),
    "lip_press": ("mouthPressLeft", "mouthPressRight", "mouthRollLower", "mouthRollUpper"),
    "frown": ("mouthFrownLeft", "mouthFrownRight"),
    "sneer": ("noseSneerLeft", "noseSneerRight"),
}
# Derived signals that aren't a plain mean.
DERIVED = ("brow_asym", "look_away")
SIGNALS = tuple(GROUPS) + DERIVED

LABELS = (
    "amused", "interested", "surprised", "concentrating", "confused",
    "skeptical", "doubtful", "displeased", "thinking", "agreeing", "neutral", "other",
)


@dataclass
class Track:
    t_ms: np.ndarray          # (n,) int
    sig: dict[str, np.ndarray]  # name -> (n,) float, NaN where no face
    jaw: np.ndarray           # (n,) jawOpen, NaN where no face (talking context)

    @property
    def n(self) -> int:
        return len(self.t_ms)


def load_track(lines: Iterable[str]) -> Track:
    ts, rows, yaws, jaws = [], [], [], []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("kind", "face") != "face":
            continue
        ts.append(int(r["t"]))
        if r.get("present") and r.get("blend"):
            b = r["blend"]
            rows.append(b)
            yaws.append(float(r.get("yaw", 0.0)))
            jaws.append(float(b.get("jawOpen", 0.0)))
        else:
            rows.append(None)
            yaws.append(math.nan)
            jaws.append(math.nan)
    return track_from_rows(np.asarray(ts, dtype=np.int64), rows, np.asarray(yaws, float), np.asarray(jaws, float))


def track_from_rows(t_ms: np.ndarray, rows: list, yaw: np.ndarray, jaw: np.ndarray) -> Track:
    n = len(t_ms)
    sig: dict[str, np.ndarray] = {}
    for g, members in GROUPS.items():
        a = np.full(n, math.nan)
        for i, b in enumerate(rows):
            if b is not None:
                a[i] = sum(float(b.get(m, 0.0)) for m in members) / len(members)
        sig[g] = a
    asym = np.full(n, math.nan)
    for i, b in enumerate(rows):
        if b is not None:
            asym[i] = abs(float(b.get("browOuterUpLeft", 0.0)) - float(b.get("browOuterUpRight", 0.0)))
    sig["brow_asym"] = asym
    # Look-away: absolute yaw relative to the track's median yaw (camera may be off-axis).
    med = np.nanmedian(yaw) if np.any(~np.isnan(yaw)) else 0.0
    sig["look_away"] = np.abs(yaw - med) / 90.0  # scaled so ~20 deg ~ 0.22
    return Track(t_ms, sig, jaw)


@dataclass
class SegmentConfig:
    baseline_s: float = 60.0     # rolling baseline window (centred)
    step_s: float = 1.0          # baseline grid step
    z: float = 3.0               # robust z to count as active
    min_delta: float = 0.08      # and at least this far above baseline (raw units)
    min_ms: int = 200            # active this long to count
    merge_ms: int = 800          # spans closer than this merge into one moment
    min_gap_ms: int = 3000       # spacing between kept moments
    max_moments: int = 60
    neutral_frac: float = 0.15   # extra calm samples, so "neutral" gets labels too
    pad_ms: int = 1200           # clip padding each side of the active span
    cut_guard_ms: int = 1000     # drop moments this close to a layout/speaker cut (face jumps, not expressions)
    seed: int = 7


def load_cuts(lines: Iterable[str]) -> list[int]:
    """Cut times (ms) recorded by `extract` as {"kind":"cut","t":...} lines."""
    out = []
    for line in lines:
        if '"cut"' in line:
            r = json.loads(line)
            if r.get("kind") == "cut":
                out.append(int(r["t"]))
    return sorted(out)


def near_cut(start_ms: int, end_ms: int, cuts: list[int], guard_ms: int) -> bool:
    import bisect
    i = bisect.bisect_left(cuts, start_ms - guard_ms)
    return i < len(cuts) and cuts[i] <= end_ms + guard_ms


def robust_baseline(t_ms: np.ndarray, x: np.ndarray, cfg: SegmentConfig) -> tuple[np.ndarray, np.ndarray]:
    """Rolling median and MAD on a coarse grid, interpolated back to every frame."""
    ok = ~np.isnan(x)
    if not ok.any():
        return np.zeros_like(x), np.full_like(x, 1.0)
    t0, t1 = t_ms[0], t_ms[-1]
    step = int(cfg.step_s * 1000)
    half = int(cfg.baseline_s * 500)
    grid = np.arange(t0, t1 + 1, step) if t1 > t0 else np.array([t0])
    med = np.empty(len(grid))
    mad = np.empty(len(grid))
    tv, xv = t_ms[ok], x[ok]
    for k, g in enumerate(grid):
        lo, hi = np.searchsorted(tv, g - half), np.searchsorted(tv, g + half, side="right")
        w = xv[lo:hi] if hi > lo else xv
        m = float(np.median(w))
        med[k] = m
        mad[k] = float(np.median(np.abs(w - m)))
    return np.interp(t_ms, grid, med), np.interp(t_ms, grid, mad)


def zscores(track: Track, cfg: SegmentConfig) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """name -> (z, delta). NaN frames get z=0."""
    out = {}
    for name, x in track.sig.items():
        base, mad = robust_baseline(track.t_ms, x, cfg)
        delta = x - base
        z = delta / (1.4826 * mad + 0.02)
        z = np.where(np.isnan(z), 0.0, z)
        delta = np.where(np.isnan(delta), 0.0, delta)
        out[name] = (z, delta)
    return out


@dataclass
class Moment:
    id: str
    start_ms: int
    end_ms: int
    peak_ms: int
    score: float                         # max peak z over its groups
    groups: dict[str, float]             # group -> peak z
    talking: bool                        # jaw active during the span (mouth groups less reliable)
    proposal: str
    confidence: float
    alternatives: list[str] = field(default_factory=list)
    clip_start_ms: int = 0
    clip_end_ms: int = 0
    kind: str = "reaction"               # reaction | neutral

    def to_json(self) -> dict:
        return asdict(self)


def _spans(active: np.ndarray, t_ms: np.ndarray, min_ms: int) -> list[tuple[int, int]]:
    """Index spans [i, j] where active is true for at least min_ms."""
    spans = []
    i, n = 0, len(active)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and active[j + 1]:
            j += 1
        if t_ms[j] - t_ms[i] >= min_ms:
            spans.append((i, j))
        i = j + 1
    return spans


def propose(groups: dict[str, float], talking: bool) -> tuple[str, float, list[str]]:
    """Rule-based first guess from which groups fired. Returns (label, confidence, alternatives)."""
    g = {k: v for k, v in groups.items() if not (talking and k in ("lip_press", "frown", "smile") and v < 5)}
    if not g:
        g = groups
    def has(*names):
        return all(n in g for n in names)
    top = max(g, key=g.get)
    if has("smile"):
        label, alts = "amused", ["agreeing", "interested"]
    elif has("brow_raise", "eye_wide"):
        label, alts = "surprised", ["interested"]
    elif "brow_asym" in g and top in ("brow_asym", "brow_raise"):
        label, alts = "skeptical", ["confused", "interested"]
    elif has("brow_down") and ("brow_raise" in g or "squint" in g):
        label, alts = "confused", ["concentrating", "skeptical"]
    elif has("brow_down"):
        label, alts = "concentrating", ["confused", "doubtful"]
    elif has("brow_raise"):
        label, alts = "interested", ["surprised", "agreeing"]
    elif has("sneer"):
        label, alts = "displeased", ["doubtful"]
    elif "lip_press" in g or "frown" in g:
        label, alts = "doubtful", ["concentrating", "displeased"]
    elif "look_away" in g:
        label, alts = "thinking", ["concentrating", "other"]
    else:
        label, alts = "other", ["neutral"]
    conf = min(0.95, 1.0 / (1.0 + math.exp(-(g[top] - 4.0))))  # rules can't be sure
    if talking:
        conf *= 0.8
    return label, round(conf, 2), alts


def segment(track: Track, cfg: SegmentConfig | None = None, cuts: list[int] | None = None) -> list[Moment]:
    cfg = cfg or SegmentConfig()
    cuts = cuts or []
    if track.n == 0:
        return []
    zs = zscores(track, cfg)
    t = track.t_ms
    # Per-group active spans.
    raw: list[tuple[int, int, str, float, int]] = []  # (start_ms, end_ms, group, peak_z, peak_ms)
    any_active = np.zeros(track.n, bool)
    for name, (z, delta) in zs.items():
        thr_delta = cfg.min_delta if name != "look_away" else 0.2  # ~18 deg
        active = (z >= cfg.z) & (delta >= thr_delta)
        any_active |= (z >= 1.5) & (delta >= thr_delta / 2)
        for i, j in _spans(active, t, cfg.min_ms):
            k = i + int(np.argmax(z[i:j + 1]))
            raw.append((int(t[i]), int(t[j]), name, float(z[k]), int(t[k])))
    raw.sort()
    # Merge overlapping / nearby spans into moments.
    merged: list[dict] = []
    for s, e, name, pz, pt in raw:
        if merged and s <= merged[-1]["end"] + cfg.merge_ms:
            m = merged[-1]
            m["end"] = max(m["end"], e)
            if pz > m["groups"].get(name, -1):
                m["groups"][name] = pz
            if pz > m["score"]:
                m["score"], m["peak"] = pz, pt
        else:
            merged.append({"start": s, "end": e, "groups": {name: pz}, "score": pz, "peak": pt})
    # Keep the strongest, spaced apart.
    merged = [m for m in merged if not near_cut(m["start"], m["end"], cuts, cfg.cut_guard_ms)]
    merged.sort(key=lambda m: -m["score"])
    kept: list[dict] = []
    for m in merged:
        if len(kept) >= cfg.max_moments:
            break
        if all(abs(m["peak"] - k["peak"]) >= cfg.min_gap_ms for k in kept):
            kept.append(m)
    moments = []
    t_end = int(t[-1])
    for m in kept:
        lo, hi = np.searchsorted(t, m["start"]), np.searchsorted(t, m["end"], side="right")
        jw = track.jaw[lo:hi]
        talking = bool(np.nanmax(jw) >= 0.15) if np.any(~np.isnan(jw)) else False
        groups = {k: round(v, 2) for k, v in sorted(m["groups"].items(), key=lambda kv: -kv[1])}
        label, conf, alts = propose(groups, talking)
        moments.append(Moment(
            id="", start_ms=m["start"], end_ms=m["end"], peak_ms=m["peak"], score=round(m["score"], 2),
            groups=groups, talking=talking, proposal=label, confidence=conf, alternatives=alts,
            clip_start_ms=max(0, m["start"] - cfg.pad_ms), clip_end_ms=min(t_end, m["end"] + cfg.pad_ms),
        ))
    moments.extend(m for m in _neutral_samples(track, any_active, moments, cfg)
                   if not near_cut(m.start_ms, m.end_ms, cuts, cfg.cut_guard_ms))
    moments.sort(key=lambda m: m.peak_ms)
    for i, m in enumerate(moments):
        m.id = f"m{i + 1:03d}"
    return moments


def _neutral_samples(track: Track, any_active: np.ndarray, taken: list[Moment], cfg: SegmentConfig) -> list[Moment]:
    want = int(math.ceil(len(taken) * cfg.neutral_frac))
    if want <= 0:
        return []
    t = track.t_ms
    present = ~np.isnan(track.sig["smile"])
    calm = present & ~any_active
    rng = random.Random(cfg.seed)
    idx = [i for i in np.flatnonzero(calm)]
    rng.shuffle(idx)
    out: list[Moment] = []
    span = 1500
    for i in idx:
        if len(out) >= want:
            break
        c = int(t[i])
        lo, hi = np.searchsorted(t, c - span // 2), np.searchsorted(t, c + span // 2, side="right")
        if hi - lo < 3 or not calm[lo:hi].all():
            continue
        if any(abs(c - m.peak_ms) < cfg.min_gap_ms for m in taken + out):
            continue
        jw = track.jaw[lo:hi]
        out.append(Moment(
            id="", start_ms=c - span // 2, end_ms=c + span // 2, peak_ms=c, score=0.0, groups={},
            talking=bool(np.nanmax(jw) >= 0.15), proposal="neutral", confidence=0.5, alternatives=[],
            clip_start_ms=max(0, c - span // 2 - cfg.pad_ms), clip_end_ms=min(int(t[-1]), c + span // 2 + cfg.pad_ms),
            kind="neutral",
        ))
    return out


# ---- layout ------------------------------------------------------------------------------

def load_layout(data) -> list[tuple[int, int, tuple[int, int, int, int] | None]]:
    """[{"from_ms":0,"to_ms":780000,"crop":[x,y,w,h] or null}, ...] -> sorted spans.
    null means you aren't on screen then; those frames count as no face."""
    spans = []
    for r in data:
        crop = r.get("crop")
        spans.append((int(r["from_ms"]), int(r["to_ms"]), tuple(int(v) for v in crop) if crop else None))
    spans.sort()
    for (a0, a1, _), (b0, _, _) in zip(spans, spans[1:]):
        if b0 < a1:
            raise ValueError(f"layout spans overlap at {b0} ms")
    return spans


def crop_at(spans, t_ms: int, default=None):
    """(found, crop) for time t: found is False outside every span."""
    for a, b, crop in spans:
        if a <= t_ms < b:
            return True, crop
    return False, default


# ---- label store -------------------------------------------------------------------------

VERDICTS = ("approve", "reject", "relabel", "not_me", "skip")


def validate_label(rec: dict, moment_ids: set[str]) -> dict:
    if rec.get("id") not in moment_ids:
        raise ValueError("unknown moment id")
    v = rec.get("verdict")
    if v not in VERDICTS:
        raise ValueError("bad verdict")
    label = rec.get("label")
    if v == "relabel":
        if not isinstance(label, str) or not label.strip() or len(label) > 40:
            raise ValueError("relabel needs a label")
        label = label.strip().lower()
    else:
        label = None
    note = rec.get("note") or ""
    if not isinstance(note, str):
        raise ValueError("bad note")
    return {"id": rec["id"], "verdict": v, "label": label, "note": note[:500]}


def latest_labels(path: Path) -> dict[str, dict]:
    """Labels are an append-only log; the last record per moment wins."""
    out: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[r["id"]] = r
    return out


def final_label(moment: dict, rec: dict | None) -> str | None:
    """The label a training set would use, or None if the moment is excluded."""
    if rec is None:
        return None
    v = rec["verdict"]
    if v == "approve":
        return moment["proposal"]
    if v == "relabel":
        return rec["label"]
    return None
