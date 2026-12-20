"""ddperc-reactions: meeting recording -> face track -> candidate moments -> clips -> labelling page.

    ddperc-reactions frames  REC.mp4 --out DIR            # stills with a pixel grid, to pick --crop
    ddperc-reactions extract REC.mp4 --crop X,Y,W,H --out DIR
    ddperc-reactions segment --out DIR [--features LOG.jsonl]
    ddperc-reactions clips   REC.mp4 --crop X,Y,W,H --out DIR
    ddperc-reactions run     REC.mp4 --crop X,Y,W,H --out DIR   # extract + segment + clips
    ddperc-reactions label   --out DIR [--recording REC.mp4]   # local labelling page

DIR defaults under ~/.cache/ddperc/reactions/<recording stem>. It holds face crops of
whoever is in the crop, so it stays on this machine: the label server binds 127.0.0.1 only
and nothing here uploads anything.
"""
from __future__ import annotations

import argparse
import os
import json
import shutil
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import reactions as R

CACHE = Path.home() / ".cache" / "ddperc"


def parse_crop(s: str | None) -> tuple[int, int, int, int] | None:
    if not s:
        return None
    x, y, w, h = (int(v) for v in s.split(","))
    if w <= 0 or h <= 0 or x < 0 or y < 0:
        raise argparse.ArgumentTypeError("crop must be X,Y,W,H with positive size")
    return x, y, w, h


def crops_for(a):
    """A function t_ms -> (on_screen, crop or None for whole frame), plus the layout spans.
    --layout overrides --crop where its spans apply."""
    crop = parse_crop(getattr(a, "crop", None))
    spans = R.load_layout(json.loads(a.layout.read_text())) if getattr(a, "layout", None) else []

    def at(t_ms: int):
        found, c = R.crop_at(spans, t_ms, crop)
        if found and c is None:
            return False, None
        return True, c
    return at, spans


CUT_DIFF = 28.0  # mean abs diff of a 64x36 grey thumbnail between samples (0-255)


def out_dir(a) -> Path:
    if a.out:
        d = a.out
    elif getattr(a, "video", None):
        d = CACHE / "reactions" / Path(a.video).stem
    else:
        sys.exit("--out is required here")
    d.mkdir(parents=True, exist_ok=True)
    return d


# ---- frames ------------------------------------------------------------------------------

def cmd_frames(a) -> None:
    import cv2
    d = out_dir(a)
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    for k in range(a.count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 0.5) / a.count))
        ok, img = cap.read()
        if not ok:
            continue
        for x in range(0, w, 100):
            cv2.line(img, (x, 0), (x, h), (0, 255, 255) if x % 500 == 0 else (90, 90, 90), 1)
            if x % 500 == 0:
                cv2.putText(img, str(x), (x + 3, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        for y in range(0, h, 100):
            cv2.line(img, (0, y), (w, y), (0, 255, 255) if y % 500 == 0 else (90, 90, 90), 1)
            cv2.putText(img, str(y), (3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        p = d / f"frame-{k:02d}.jpg"
        cv2.imwrite(str(p), img)
        print(p)
    print(f"{w}x{h}, {n} frames. Pick the tile you're in and pass --crop X,Y,W,H.")


# ---- extract -----------------------------------------------------------------------------

def cmd_extract(a) -> Path:
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    from .face import ensure_model, head_angles

    d = out_dir(a)
    crop_at, spans = crops_for(a)
    layout_edges = sorted(({b for _, b, _ in spans} | {a0 for a0, _, _ in spans}) - {0})
    model = ensure_model(CACHE)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    ))
    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / a.fps))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    feats = d / "features.jsonl"
    seen = present = cuts = 0
    t_wall = time.monotonic()
    last_t = -1
    prev_thumb = None
    edge_i = 0
    with feats.open("w") as f:
        i = 0
        while True:
            if i % stride:
                if not cap.grab():
                    break
                i += 1
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            t_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            if t_ms <= last_t:
                t_ms = last_t + 1
            last_t = t_ms
            i += 1
            # Speaker/layout cuts make the face jump; record them so segment can skip them.
            thumb = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA).astype(np.int16)
            cut = prev_thumb is not None and float(np.abs(thumb - prev_thumb).mean()) > CUT_DIFF
            prev_thumb = thumb
            while edge_i < len(layout_edges) and layout_edges[edge_i] <= t_ms:
                cut, edge_i = True, edge_i + 1
            if cut:
                cuts += 1
                f.write(json.dumps({"kind": "cut", "t": t_ms}) + "\n")
            on_screen, crop = crop_at(t_ms)
            if not on_screen:
                seen += 1
                f.write(json.dumps({"kind": "face", "t": t_ms, "present": False, "absent": "layout"}) + "\n")
                continue
            if crop:
                x, y, w, h = crop
                bgr = bgr[y:y + h, x:x + w]
            if bgr.size == 0:
                sys.exit("crop is outside the frame")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), t_ms)
            seen += 1
            if res.face_blendshapes:
                present += 1
                blend = {c.category_name: round(float(c.score), 4) for c in res.face_blendshapes[0]}
                yaw, pitch = head_angles(np.asarray(res.facial_transformation_matrixes[0]))
                rec = {"kind": "face", "t": t_ms, "present": True, "yaw": round(yaw, 2), "pitch": round(pitch, 2), "blend": blend}
            else:
                rec = {"kind": "face", "t": t_ms, "present": False}
            f.write(json.dumps(rec) + "\n")
            if seen % 500 == 0:
                rate = seen / max(1e-3, time.monotonic() - t_wall)
                print(f"  {t_ms / 60000:5.1f} min, {present}/{seen} with a face, {rate:.0f} frames/s"
                      + (f", ~{(total / stride - seen) / rate / 60:.0f} min left" if total else ""), flush=True)
    lm.close()
    cap.release()
    print(f"{feats}: {seen} samples at ~{src_fps / stride:.1f} Hz, face in {present} ({100 * present / max(1, seen):.0f}%), {cuts} cuts")
    meta = {"video": str(Path(a.video).resolve()), "crop": parse_crop(a.crop),
            "layout": str(a.layout.resolve()) if a.layout else None, "fps": src_fps / stride}
    (d / "source.json").write_text(json.dumps(meta, indent=2))
    return feats


# ---- segment -----------------------------------------------------------------------------

def cmd_segment(a) -> Path:
    d = out_dir(a)
    feats = a.features or d / "features.jsonl"
    lines = feats.read_text().splitlines()
    track = R.load_track(lines)
    cuts = R.load_cuts(lines)
    cfg = R.SegmentConfig(z=a.z, max_moments=a.max_moments)
    moments = R.segment(track, cfg, cuts)
    p = d / "moments.json"
    p.write_text(json.dumps({"labels": list(R.LABELS), "moments": [m.to_json() for m in moments]}, indent=1))
    by: dict[str, int] = {}
    for m in moments:
        by[m.proposal] = by.get(m.proposal, 0) + 1
    print(f"{p}: {len(moments)} moments from {track.n} samples ({len(cuts)} cuts guarded); proposals {by}")
    return p


# ---- clips -------------------------------------------------------------------------------

def cmd_clips(a) -> None:
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found")
    d = out_dir(a)
    crop_at, _ = crops_for(a)
    clips = d / "clips"
    clips.mkdir(exist_ok=True)
    data = json.loads((d / "moments.json").read_text())
    for m in data["moments"]:
        vf = []
        _, crop = crop_at(m["peak_ms"])
        if crop:
            x, y, w, h = crop
            vf.append(f"crop={w}:{h}:{x}:{y}")
        vf.append("scale=-2:360")
        s = m["clip_start_ms"] / 1000
        dur = (m["clip_end_ms"] - m["clip_start_ms"]) / 1000
        out = clips / f"{m['id']}.mp4"
        if out.exists() and not a.force:
            continue
        # -an: the recording's audio carries other people's voices; the labeller only needs the face.
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{s:.3f}", "-i", str(a.video), "-t", f"{dur:.3f}",
                        "-vf", ",".join(vf), "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], check=True)
        print(out, flush=True)


# ---- label server ------------------------------------------------------------------------

LABEL_HTML = Path(__file__).with_name("labeller.html")


CONTEXT_S = 5  # either side of the peak; the page marks the moment assuming the same


def context_clip(d: Path, recording: Path, m: dict) -> Path:
    """The recording around one moment, whole picture and sound. Made when first asked for."""
    out = d / "context" / f"{m['id']}-{m['peak_ms']}.mp4"
    if not out.exists():
        out.parent.mkdir(exist_ok=True)
        start = max(0.0, m["peak_ms"] / 1000 - CONTEXT_S)
        tmp = out.with_name(f"{out.stem}.{time.monotonic_ns()}.tmp.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-ss", f"{start:.3f}", "-i", str(recording),
                        "-t", f"{m['peak_ms'] / 1000 + CONTEXT_S - start:.3f}", "-vf", "scale=-2:540", "-c:v", "libx264", "-preset", "veryfast",
                        "-crf", "24", "-pix_fmt", "yuv420p", "-c:a", "aac", "-movflags", "+faststart", str(tmp)], check=True)
        tmp.replace(out)
    return out


def make_handler(d: Path, recording: Path | None = None):
    moments_path = d / "moments.json"
    labels_path = d / "labels.jsonl"
    clips = (d / "clips").resolve()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *args):  # quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=HTTPStatus.OK):
            self._send(code, json.dumps(obj).encode(), "application/json")

        def _host_ok(self) -> bool:
            # Refuse DNS-rebinding requests that reach 127.0.0.1 under another name,
            # and requests other sites make the browser send (<video src>, forms).
            host = self.headers.get("Host", "").rsplit(":", 1)[0]
            cross = self.headers.get("Sec-Fetch-Site", "") == "cross-site"
            if host in ("127.0.0.1", "localhost") and not cross:
                return True
            self._send(HTTPStatus.FORBIDDEN, b"", "text/plain")
            return False

        def do_GET(self):
            if not self._host_ok():
                return
            path = self.path.split("?", 1)[0]
            if path == "/":
                self._send(HTTPStatus.OK, LABEL_HTML.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/moments":
                data = json.loads(moments_path.read_text())
                data["source"] = d.name
                data["context"] = recording is not None
                data["verdicts"] = R.latest_labels(labels_path)
                self._json(data)
            elif path.startswith("/clips/"):
                p = (clips / path[len("/clips/"):]).resolve()
                if p.parent != clips or p.suffix != ".mp4" or not p.exists():
                    self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
                    return
                self._send(HTTPStatus.OK, p.read_bytes(), "video/mp4")
            elif path.startswith("/context/") and recording:
                moments = json.loads(moments_path.read_text())["moments"]
                m = next((m for m in moments if path == f"/context/{m['id']}.mp4"), None)
                if m is None:
                    self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
                    return
                self._send(HTTPStatus.OK, context_clip(d, recording, m).read_bytes(), "video/mp4")
            else:
                self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")

        def do_POST(self):
            if not self._host_ok():
                return
            if self.path != "/api/label":
                self._send(HTTPStatus.NOT_FOUND, b"", "text/plain")
                return
            # Same-origin only: refuse writes from other pages in the browser.
            origin = self.headers.get("Origin")
            host = self.headers.get("Host", "")
            if origin and origin not in (f"http://{host}",):
                self._json({"error": "cross-origin"}, HTTPStatus.FORBIDDEN)
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
                if not 0 < n <= 10000:
                    raise ValueError("body must be 1-10000 bytes")
                rec = json.loads(self.rfile.read(n))
                ids = {m["id"] for m in json.loads(moments_path.read_text())["moments"]}
                rec = R.validate_label(rec, ids)
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
                return
            rec["at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            with labels_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            self._json({"ok": True, "verdicts": R.latest_labels(labels_path)})

    return H


def cmd_label(a) -> None:
    d = out_dir(a)
    if not (d / "moments.json").exists():
        sys.exit(f"no moments.json in {d}; run segment first")
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(d, a.recording))
    print(f"labelling {d} at http://127.0.0.1:{a.port}/  (Ctrl-C to stop; labels -> {d / 'labels.jsonl'})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        _summary(d)


def _summary(d: Path) -> None:
    data = json.loads((d / "moments.json").read_text())
    labels = R.latest_labels(d / "labels.jsonl")
    counts: dict[str, int] = {}
    for v in labels.values():
        counts[v["verdict"]] = counts.get(v["verdict"], 0) + 1
    done = sum(1 for v in labels.values() if v["verdict"] != "skip")
    print(f"labelled {done}/{len(data['moments'])}: {counts}")


def cmd_summary(a) -> None:
    _summary(out_dir(a))


def main(argv=None) -> None:
    # Face tracks, clips and labels are personal data: private by default.
    os.umask(0o077)
    ap = argparse.ArgumentParser(prog="ddperc-reactions", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, video=True, crop=False):
        if video:
            p.add_argument("video", type=Path)
        if crop:
            p.add_argument("--crop", help="X,Y,W,H of your tile in the recording (see `frames`)")
            p.add_argument("--layout", type=Path, help='JSON spans [{"from_ms","to_ms","crop":[x,y,w,h]|null}] when your tile moves')
        p.add_argument("--out", type=Path, help="working dir (default ~/.cache/ddperc/reactions/<stem>)")

    p = sub.add_parser("frames"); common(p); p.add_argument("--count", type=int, default=6)
    p = sub.add_parser("extract"); common(p, crop=True); p.add_argument("--fps", type=float, default=10.0)
    p = sub.add_parser("segment"); common(p, video=False)
    p.add_argument("--features", type=Path, help="features jsonl (default DIR/features.jsonl; a ddperc --feature-log works too)")
    p = sub.add_parser("clips"); common(p, crop=True); p.add_argument("--force", action="store_true")
    p = sub.add_parser("run"); common(p, crop=True); p.add_argument("--fps", type=float, default=10.0); p.add_argument("--force", action="store_true")
    p = sub.add_parser("label"); common(p, video=False); p.add_argument("--port", type=int, default=8765); p.add_argument("--recording", type=Path, help="the original recording: adds a button that plays 5 s either side of a moment, with sound")
    p = sub.add_parser("summary"); common(p, video=False)
    for name in ("segment", "run"):
        sp = sub.choices[name]
        sp.add_argument("--z", type=float, default=3.0, help="robust z-score to count a group as active")
        sp.add_argument("--max-moments", type=int, default=60)
    sub.choices["run"].set_defaults(features=None)

    a = ap.parse_args(argv)
    if a.cmd == "frames":
        cmd_frames(a)
    elif a.cmd == "extract":
        cmd_extract(a)
    elif a.cmd == "segment":
        cmd_segment(a)
    elif a.cmd == "clips":
        cmd_clips(a)
    elif a.cmd == "run":
        cmd_extract(a)
        cmd_segment(a)
        cmd_clips(a)
        print(f"next: ddperc-reactions label --out {out_dir(a)}")
    elif a.cmd == "label":
        cmd_label(a)
    elif a.cmd == "summary":
        cmd_summary(a)


if __name__ == "__main__":
    main()
