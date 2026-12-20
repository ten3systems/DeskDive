"""Gaze sources, smoothing, fixation detection and dwell targets.

Display-server agnostic by design: the primary dev source is head pose from the
webcam ("head pointer"), which works the same on X11 and any Wayland
compositor. The X11 mouse source is only a convenience fallback. The Tobii
adapter slots in behind the same GazeSource protocol.
"""
from __future__ import annotations

import math
import os
from collections import deque
from dataclasses import dataclass, field
from statistics import median
from typing import Optional, Protocol


@dataclass
class GazeSample:
    t_ms: int
    x: float  # screen px
    y: float
    valid: bool = True


class GazeSource(Protocol):
    name: str

    def sample(self, t_ms: int) -> Optional[GazeSample]: ...


class OneEuro:
    """1-euro filter (Casiez et al. 2012) for one scalar."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x: Optional[float] = None
        self._dx = 0.0
        self._t: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t_s: float) -> float:
        if self._x is None or self._t is None or t_s <= self._t:
            self._x, self._t = x, t_s
            return x
        dt = t_s - self._t
        dx = (x - self._x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self._dx = a_d * dx + (1 - a_d) * self._dx
        cutoff = self.min_cutoff + self.beta * abs(self._dx)
        a = self._alpha(cutoff, dt)
        self._x = a * x + (1 - a) * self._x
        self._t = t_s
        return self._x


class Smoother:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01):
        self.fx = OneEuro(min_cutoff, beta)
        self.fy = OneEuro(min_cutoff, beta)

    def __call__(self, s: GazeSample) -> GazeSample:
        t = s.t_ms / 1000.0
        return GazeSample(s.t_ms, self.fx(s.x, t), self.fy(s.y, t), s.valid)


class HeadPointer:
    """Maps head yaw/pitch (degrees) to screen coordinates.

    Calibrate by looking at screen centre and pressing 'c' in the preview, or
    pass --head-range. Coarse but compositor-independent.
    """

    name = "head"

    def __init__(self, screen_w: int, screen_h: int, yaw_range: float = 18.0, pitch_range: float = 11.0):
        self.w, self.h = screen_w, screen_h
        self.yaw_range, self.pitch_range = yaw_range, pitch_range
        self.yaw0 = 0.0
        self.pitch0 = 0.0
        self._latest: Optional[tuple[int, float, float]] = None

    def update(self, t_ms: int, yaw: float, pitch: float) -> None:
        self._latest = (t_ms, yaw, pitch)

    def calibrate_centre(self) -> None:
        if self._latest:
            _, self.yaw0, self.pitch0 = self._latest

    def sample(self, t_ms: int) -> Optional[GazeSample]:
        if not self._latest:
            return None
        ts, yaw, pitch = self._latest
        nx = 0.5 + (yaw - self.yaw0) / (2 * self.yaw_range)
        ny = 0.5 - (pitch - self.pitch0) / (2 * self.pitch_range)
        x = min(max(nx, 0.0), 1.0) * (self.w - 1)
        y = min(max(ny, 0.0), 1.0) * (self.h - 1)
        return GazeSample(ts, x, y, valid=t_ms - ts < 250)


class X11Mouse:
    """Dev fallback: pointer position as gaze. X11 (or XWayland-visible) only."""

    name = "mouse-x11"

    def __init__(self):
        from Xlib import display  # type: ignore

        self._d = display.Display()
        self._root = self._d.screen().root

    def sample(self, t_ms: int) -> Optional[GazeSample]:
        p = self._root.query_pointer()
        return GazeSample(t_ms, float(p.root_x), float(p.root_y))


class PolyCorrection:
    """Software gaze correction fitted on a target test.

    Works in mm about the display-area centre: X=(x-0.5)*w_mm, Y=(y-0.5)*h_mm,
    terms [1, X, Y, X^3/1e5, X^2*Y/1e5, X*Y/1e2]; X' and Y' are dot products
    with the fitted coefficients, then mapped back to 0..1.
    Loaded from a local JSON file: {"w_mm":1084,"h_mm":305,"x":[6 floats],"y":[6 floats]}.
    """

    def __init__(self, w_mm: float, h_mm: float, cx: list[float], cy: list[float]):
        if len(cx) != 6 or len(cy) != 6:
            raise ValueError("correction needs 6 coefficients for x and for y")
        self.w, self.h, self.cx, self.cy = w_mm, h_mm, cx, cy

    @classmethod
    def load(cls, path: str) -> "PolyCorrection":
        import json

        with open(path) as fh:
            m = json.load(fh)
        return cls(float(m["w_mm"]), float(m["h_mm"]), [float(v) for v in m["x"]], [float(v) for v in m["y"]])

    def __call__(self, nx: float, ny: float) -> tuple[float, float]:
        X, Y = (nx - 0.5) * self.w, (ny - 0.5) * self.h
        terms = (1.0, X, Y, X**3 / 1e5, X * X * Y / 1e5, X * Y / 1e2)
        Xc = sum(c * t for c, t in zip(self.cx, terms))
        Yc = sum(c * t for c, t in zip(self.cy, terms))
        return Xc / self.w + 0.5, Yc / self.h + 0.5


GAZE_TOKEN_FILE = "ddperc-gaze.token"


def gaze_token(runtime_dir: Optional[str] = None) -> str:
    """Shared secret for the UDP gaze relay, read or created (0600) in the
    runtime dir. Any local process can send to 127.0.0.1, and gaze drives menu
    picks, so datagrams without this token are dropped. The bridge reads or
    creates the same file, whichever starts first."""
    import os
    import secrets
    from pathlib import Path

    from .events import runtime_dir as _runtime_dir

    path = Path(runtime_dir or _runtime_dir()) / GAZE_TOKEN_FILE
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        st = os.lstat(path)
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise SystemExit(f"{path} must be owned by you and mode 0600")
        return path.read_text().strip()
    token = secrets.token_hex(16)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    return token


class UdpGaze:
    """Gaze relayed over local UDP by a separate tracker process.

    Each datagram is JSON {"x": 0..1, "y": 0..1, "valid"?: bool} in normalised
    screen coordinates; we keep only the newest. The relay is
    perception/bridges/tobiifree (GPL-3.0, own process), which sends explicit
    valid=false when no eye is found. Datagrams must carry the shared token
    from `gaze_token()` as "k"; others are dropped.
    """

    def __init__(self, screen_w: int, screen_h: int, port: int = 47811, name: str = "udp",
                 correction: Optional[PolyCorrection] = None, token: Optional[str] = None):
        import hmac
        import json
        import math
        import socket
        import threading
        import time

        self.name = name
        self.w, self.h = screen_w, screen_h
        self.correction = correction
        self._latest: Optional[tuple[int, float, float, bool]] = None
        self._raw: deque[tuple[int, float, float, bool]] = deque(maxlen=400)  # uncorrected, for recalibrating
        self.peer = None  # where the bridge sends from, to send it commands
        self.replies: list[dict] = []  # its answers to them
        self._key = key = (token if token is not None else gaze_token()).encode()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", port))

        def rx() -> None:
            while True:
                try:
                    data, peer = self._sock.recvfrom(512)
                    m = json.loads(data)
                    if not isinstance(m, dict) or not hmac.compare_digest(str(m.get("k", "")).encode(), key):
                        continue
                    self.peer = peer
                    if "cal" in m:
                        self.replies.append(m)
                        continue
                    valid = bool(m.get("valid", True))
                    x, y = float(m.get("x", -1)), float(m.get("y", -1))
                    if not (math.isfinite(x) and math.isfinite(y)):
                        continue
                    self._latest = (int(time.monotonic() * 1000), x, y, valid)
                    self._raw.append(self._latest)
                except (OSError, ValueError, TypeError):
                    if self._sock.fileno() < 0:
                        return

        threading.Thread(target=rx, name=f"ddperc-{name}", daemon=True).start()

    def send(self, cmd: dict) -> None:
        """A command for the bridge (calibration), with the shared token."""
        import json

        if self.peer:
            self._sock.sendto(json.dumps({**cmd, "k": self._key.decode()}).encode(), self.peer)

    def valid_share(self, t_ms: int, ms: int) -> float:
        r = [v for t, _, _, v in list(self._raw) if t > t_ms - ms]
        return sum(r) / len(r) if r else 0.0

    def raw_between(self, t0: int, t1: int) -> list[tuple[float, float]]:
        return [(x, y) for t, x, y, v in list(self._raw) if v and t0 <= t < t1]

    def sample(self, t_ms: int) -> Optional[GazeSample]:
        if not self._latest:
            return None
        ts, nx, ny, valid = self._latest
        if not valid:
            return GazeSample(ts, 0.0, 0.0, valid=False)
        if self.correction:
            nx, ny = self.correction(nx, ny)
        nx, ny = min(max(nx, 0.0), 1.0), min(max(ny, 0.0), 1.0)
        return GazeSample(ts, nx * (self.w - 1), ny * (self.h - 1), valid=t_ms - ts < 150)


def TobiifreeGaze(screen_w: int, screen_h: int, port: int = 47811, correction: Optional[PolyCorrection] = None) -> UdpGaze:
    return UdpGaze(screen_w, screen_h, port, name="tobiifree", correction=correction)


def x11_available() -> bool:
    return bool(os.environ.get("DISPLAY")) and os.environ.get("XDG_SESSION_TYPE", "x11") != "wayland"


@dataclass
class Fixation:
    start_ms: int
    end_ms: int
    x: float
    y: float

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


class FixationDetector:
    """Dispersion-threshold (I-DT) fixation detector, streaming."""

    def __init__(self, dispersion_px: float = 60.0, min_ms: int = 100):
        self.disp = dispersion_px
        self.min_ms = min_ms
        self._win: deque[GazeSample] = deque()
        self._active: Optional[Fixation] = None

    def _dispersion(self) -> float:
        xs = [s.x for s in self._win]
        ys = [s.y for s in self._win]
        return (max(xs) - min(xs)) + (max(ys) - min(ys))

    def push(self, s: GazeSample) -> tuple[Optional[Fixation], Optional[Fixation]]:
        """Returns (started, ended) fixations, either may be None."""
        if not s.valid:
            ended = self._active
            self._active = None
            self._win.clear()
            return None, ended
        self._win.append(s)
        started = ended = None
        if self._dispersion() > self.disp:
            if self._active:
                ended = self._active
                self._active = None
            # slide window: keep only the newest sample
            while len(self._win) > 1:
                self._win.popleft()
            return None, ended
        span = self._win[-1].t_ms - self._win[0].t_ms
        cx = sum(p.x for p in self._win) / len(self._win)
        cy = sum(p.y for p in self._win) / len(self._win)
        if self._active:
            self._active.end_ms, self._active.x, self._active.y = s.t_ms, cx, cy
        elif span >= self.min_ms:
            self._active = Fixation(self._win[0].t_ms, s.t_ms, cx, cy)
            started = self._active
        return started, ended


@dataclass
class Rect:
    x: int
    y: int
    w: int
    h: int

    def grown_to(self, size: int) -> "Rect":
        """Square of `size` px centred on this rect (never smaller than it)."""
        w, h = max(size, self.w), max(size, self.h)
        cx, cy = self.x + self.w // 2, self.y + self.h // 2
        return Rect(cx - w // 2, cy - h // 2, w, h)

    def kept_inside(self, screen_w: int, screen_h: int) -> "Rect":
        return Rect(min(max(self.x, 0), screen_w - self.w), min(max(self.y, 0), screen_h - self.h), self.w, self.h)

    def contains(self, px: float, py: float, pad: int = 0) -> bool:
        return self.x - pad <= px < self.x + self.w + pad and self.y - pad <= py < self.y + self.h + pad


class LearnedOffset:
    """Corrects the tracker's local offset from the things you pick by looking.

    You were looking at the dot or petal that just fired, so the distance between
    the gaze before it fired and its centre is the tracker's error there. The last
    few picks correct gaze near them, fading with distance. On Dave's recordings
    the median error fell from 60 to 39 px, and from 117 to 65 px in a short second
    session. Starts from nothing each run: the offset changes with how you sit.
    """

    def __init__(self, reach_px: float = 600.0, keep: int = 5, window_ms: int = 400, max_px: float = 150.0):
        self.reach, self.window_ms, self.max = reach_px, window_ms, max_px
        self._picks: deque[tuple[float, float, float, float]] = deque(maxlen=keep)  # target centre, gaze minus target
        self._recent: deque[GazeSample] = deque()

    def __call__(self, s: GazeSample) -> GazeSample:
        """Remember the raw sample and return it corrected."""
        if not s.valid:
            return s
        self._recent.append(s)
        while s.t_ms - self._recent[0].t_ms > self.window_ms:
            self._recent.popleft()
        w = [math.exp(-((s.x - x) ** 2 + (s.y - y) ** 2) / (2 * self.reach ** 2)) for x, y, _, _ in self._picks]
        dx, dy = (sum(wi * p[k] for wi, p in zip(w, self._picks)) / (sum(w) + 1) for k in (2, 3))
        return GazeSample(s.t_ms, s.x - dx, s.y - dy, True)

    def learn(self, target: Rect) -> None:
        """`target` was just picked by looking at it."""
        if not self._recent:
            return
        x, y = target.x + target.w / 2, target.y + target.h / 2
        dx, dy = median(s.x for s in self._recent) - x, median(s.y for s in self._recent) - y
        self._picks.append((x, y, *(min(max(d, -self.max), self.max) for d in (dx, dy))))


@dataclass
class DwellTarget:
    """Fires once when gaze stays inside the target for `dwell_ms`.

    - `grace_ms` tolerates valid gaze jittering out briefly while dwelling;
      `pad` adds a little hysteresis margin once inside.
    - Invalid samples (blink, lost eyes) carry no position: they never count as
      leaving. A dwell in progress is only abandoned after `lost_cancel_ms` of
      no valid gaze.
    - After firing, it re-arms only once *valid* gaze has stayed outside for
      `rearm_ms`, so a blink while still looking at the target can't fire twice.
    """

    name: str
    rect: Rect
    dwell_ms: int = 400
    grace_ms: int = 120
    pad: int = 12
    rearm_ms: int = 300
    lost_cancel_ms: int = 1000
    _enter_ms: Optional[int] = field(default=None, repr=False)
    _last_in_ms: Optional[int] = field(default=None, repr=False)
    _fired: bool = field(default=False, repr=False)
    _out_since_ms: Optional[int] = field(default=None, repr=False)

    def _reset(self) -> None:
        self._enter_ms = self._last_in_ms = self._out_since_ms = None
        self._fired = False

    def move_to(self, rect: Rect) -> None:
        """Change places. Gaze must leave the new place once before it can fire there."""
        self.rect = rect
        self._reset()
        self._fired = True

    def push(self, s: GazeSample) -> tuple[float, bool]:
        """Returns (progress 0..1, fired_now)."""
        if self._fired:
            if not s.valid:
                return 1.0, False
            if self.rect.contains(s.x, s.y, self.pad):
                self._out_since_ms = None
            elif self._out_since_ms is None:
                self._out_since_ms = s.t_ms
            elif s.t_ms - self._out_since_ms >= self.rearm_ms:
                self._reset()
                return 0.0, False
            return 1.0, False

        if not s.valid:
            if self._last_in_ms is not None and s.t_ms - self._last_in_ms > self.lost_cancel_ms:
                self._reset()
        elif self.rect.contains(s.x, s.y, self.pad if self._enter_ms is not None else 0):
            if self._enter_ms is None:
                self._enter_ms = s.t_ms
            self._last_in_ms = s.t_ms
        elif self._last_in_ms is not None and s.t_ms - self._last_in_ms > self.grace_ms:
            self._reset()

        if self._enter_ms is None:
            return 0.0, False
        progress = min(1.0, (s.t_ms - self._enter_ms) / self.dwell_ms)
        if progress >= 1.0:
            self._fired = True
            self._out_since_ms = None
            return 1.0, True
        return progress, False
