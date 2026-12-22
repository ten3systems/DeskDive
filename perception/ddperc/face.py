"""Webcam -> MediaPipe Face Landmarker -> FaceSignals (blendshapes + head pose)."""
from __future__ import annotations

import math
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

from .intent import FaceSignals

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
GESTURE_URL = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"


def ensure_model(cache: Path, url: str = MODEL_URL) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        print(f"downloading {url} -> {path}")
        urllib.request.urlretrieve(url, path)
    return path


def head_angles(m: np.ndarray) -> tuple[float, float]:
    """(yaw, pitch) in degrees from MediaPipe's 4x4 facial transformation matrix."""
    r = m[:3, :3]
    yaw = math.degrees(math.atan2(r[0, 2], r[2, 2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -r[1, 2]))))
    return yaw, pitch


SHARE_LABEL = "Hands-free camera"


def share_device(sysfs: Path = Path("/sys/class/video4linux")) -> Optional[str]:
    """The virtual camera (v4l2loopback, card_label "Hands-free camera") to pass
    our frames on to, so Meet or a browser can use the webcam while hands-free
    has it. None when it isn't set up."""
    try:
        for d in sorted(sysfs.iterdir()):
            if (d / "name").read_text().strip() == SHARE_LABEL:
                return f"/dev/{d.name}"
    except OSError:
        pass
    return None


class CameraShare:
    """Writes each camera frame to the virtual camera through ffmpeg. Stops
    quietly (sharing off, hands-free unaffected) if ffmpeg goes away."""

    def __init__(self, device: str, width: int, height: int, fps: int):
        import subprocess
        self._p = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
             "-f", "v4l2", "-pix_fmt", "yuv420p", device],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._size = (width, height)

    def write(self, bgr) -> None:
        if self._p is None:
            return
        try:
            if (bgr.shape[1], bgr.shape[0]) != self._size:
                import cv2
                bgr = cv2.resize(bgr, self._size)
            self._p.stdin.write(bgr.tobytes())
        except (BrokenPipeError, OSError, ValueError):
            self.close()

    def close(self) -> None:
        p, self._p = self._p, None
        if p is not None:
            try:
                p.stdin.close()
            except OSError:
                pass
            p.terminate()


class FaceTracker:
    """Runs capture + inference on its own thread; `latest` holds the newest frame's signals."""

    def __init__(self, model: Path, camera: int | str = 0, width: int = 640, height: int = 480, fps: int = 30,
                 gesture_model: Optional[Path] = None, hand_every: int = 2, share: Optional[str] = None):
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._cv2, self._mp = cv2, mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        # Optional hands: the Gesture Recognizer gives 21 landmarks plus canned
        # gestures (Thumb_Up, Open_Palm, ...). Every `hand_every`th frame to save CPU.
        self._gr = None
        self._hand_every = max(1, hand_every)
        if gesture_model:
            self._gr = vision.GestureRecognizer.create_from_options(vision.GestureRecognizerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(gesture_model)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
            ))
        self.latest_hand = None  # (t_ms, HandSample | None), newest hand result
        self._cap = cv2.VideoCapture(camera)
        self._size = (width, height)
        if share:
            # A call wants 720p; detection still gets the usual 4:3 view (see _detect_view).
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            width, height = 1280, 720
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {camera!r}")
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        # Pass the frames on to a virtual camera for video calls, when one is set up.
        self._share = CameraShare(share, w, h, fps) if share else None
        self.latest: Optional[FaceSignals] = None
        self.latest_bgr: Optional[np.ndarray] = None
        self.latest_landmarks = None
        self.fps = 0.0
        self.slow = False  # asleep: two frames a second, faces only
        self._stop = threading.Event()
        self._t0 = time.monotonic()

    def _detect_view(self, bgr):
        """The middle 4:3 of a wide frame at the usual size: the same view as the
        camera's own 640x480, so gestures and thresholds tuned on it still fit."""
        h, w = bgr.shape[:2]
        if w * 3 > h * 4:
            cw = h * 4 // 3
            bgr = bgr[:, (w - cw) // 2:(w - cw) // 2 + cw]
        if (bgr.shape[1], bgr.shape[0]) != self._size:
            bgr = self._cv2.resize(bgr, self._size, interpolation=self._cv2.INTER_AREA)
        return bgr

    def start(self) -> None:
        self._th = threading.Thread(target=self._run, name="ddperc-face", daemon=True)
        self._th.start()

    def stop(self) -> None:
        """Stop capture and release MediaPipe before interpreter shutdown.

        Letting the daemon thread die inside detect_for_video() at exit aborts
        with "FATAL: exception not rethrown"; closing the landmarker explicitly
        avoids a FaceLandmarker.__del__ traceback afterwards.
        """
        self._stop.set()
        th = getattr(self, "_th", None)
        if th is not None:
            th.join(2)
        if th is None or not th.is_alive():
            self._lm.close()
            if self._gr:
                self._gr.close()

    def _run(self) -> None:
        from .gestures import palm_sample

        cv2, mp = self._cv2, self._mp
        last = time.monotonic()
        n = 0
        while not self._stop.is_set():
            if self.slow and time.monotonic() - last < 0.5:
                if self._share:  # a call still needs every frame
                    ok, bgr = self._cap.read()
                    if ok:
                        self._share.write(bgr)
                    continue
                self._cap.grab()  # keeps the next frame fresh without decoding this one
                time.sleep(0.02)
                continue
            ok, bgr = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self._share:
                self._share.write(bgr)
                bgr = self._detect_view(bgr)
            t_ms = int(time.monotonic() * 1000)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._lm.detect_for_video(img, t_ms)
            n += 1
            if self._gr and not self.slow and n % self._hand_every == 0:
                hr = self._gr.recognize_for_video(img, t_ms)
                if hr.hand_landmarks:
                    g = hr.gestures[0][0] if hr.gestures and hr.gestures[0] else None
                    self.latest_hand = (t_ms, palm_sample(t_ms, hr.hand_landmarks[0], g.category_name if g else "", g.score if g else 0.0))
                else:
                    self.latest_hand = (t_ms, None)
            if res.face_blendshapes:
                blend = {c.category_name: float(c.score) for c in res.face_blendshapes[0]}
                yaw, pitch = head_angles(np.asarray(res.facial_transformation_matrixes[0]))
                self.latest = FaceSignals(t_ms, blend, yaw, pitch, True)
                self.latest_landmarks = res.face_landmarks[0]
            else:
                self.latest = FaceSignals(t_ms, {}, 0.0, 0.0, False)
                self.latest_landmarks = None
            self.latest_bgr = bgr
            now = time.monotonic()
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(1e-3, now - last))
            last = now
        self._cap.release()
        if self._share:
            self._share.close()
