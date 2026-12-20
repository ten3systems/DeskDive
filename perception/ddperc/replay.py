"""Replay a --feature-log through the mic gate offline.

  ddperc-replay feats.jsonl [--arm 0.45] [--motion 0.06] [--idle-close 900]

Prints every gate transition and how much of the run was released, so
thresholds can be tuned against real sessions without re-recording.
Face lines without a "kind" field (older logs) are treated as face frames;
logs without VAD lines replay the arming logic only.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path

from .intent import FaceSignals, Gate, IntentConfig, MicGate


def load(path: Path):
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            kind = m.get("kind", "face")
            if kind == "face":
                rows.append((m["t"], 0, FaceSignals(m["t"], m.get("blend", {}), m.get("yaw", 0.0), m.get("pitch", 0.0), m.get("present", True))))
            elif kind == "vad":
                rows.append((m["t"], 1, bool(m["speech"])))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows


def replay(rows, cfg: IntentConfig):
    g = MicGate(cfg)
    events = []
    released_ms = 0
    last_t = rows[0][0] if rows else 0
    for t, kind, payload in rows:
        if g.releasing:
            released_ms += t - last_t
        last_t = t
        ev = g.on_face(payload) if kind == 0 else g.on_vad(t, payload)
        if ev:
            events.append(ev)
    total = (rows[-1][0] - rows[0][0]) if rows else 0
    return events, released_ms, total


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="ddperc-replay")
    ap.add_argument("log", type=Path)
    ap.add_argument("--arm", type=float)
    ap.add_argument("--motion", type=float)
    ap.add_argument("--idle-close", type=int)
    ap.add_argument("--recent", type=int)
    ap.add_argument("--verify-jaw", type=float)
    ap.add_argument("--verify-ms", type=int)
    a = ap.parse_args(argv)
    cfg = IntentConfig()
    for flag, name in (("arm", "arm_threshold"), ("motion", "mouth_motion_threshold"), ("idle_close", "mouth_idle_close_ms"), ("recent", "mouth_recent_ms"),
                       ("verify_jaw", "verify_jaw"), ("verify_ms", "verify_ms")):
        v = getattr(a, flag)
        if v is not None:
            setattr(cfg, name, v)
    rows = load(a.log)
    if not any(k == 1 for _, k, _ in rows):
        print("note: no VAD lines in this log (recorded before VAD logging); only arming is meaningful")
    events, rel, total = replay(rows, cfg)
    t0 = rows[0][0] if rows else 0
    for ev in events:
        print(f"{(ev.t_ms - t0) / 1000:8.2f}s  {ev.prev.value:>6} -> {ev.state.value:<6} {ev.reason}")
    opens = sum(1 for e in events if e.state == Gate.OPEN and e.prev in (Gate.ARMED, Gate.CLOSED, Gate.VERIFY))
    discarded = sum(1 for e in events if e.state == Gate.CLOSED and e.prev == Gate.VERIFY)
    print(f"\n{total / 1000:.1f}s replayed, {opens} openings, {discarded} discarded at verify, released {rel / 1000:.1f}s ({100 * rel / max(1, total):.0f}%)")
    print("config:", {f.name: getattr(cfg, f.name) for f in fields(cfg)})


if __name__ == "__main__":
    main()
