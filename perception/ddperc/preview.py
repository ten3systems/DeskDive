"""Debug window: camera with landmarks, intent bar, gate state, and a screen minimap."""
from __future__ import annotations

import cv2
import numpy as np

from .intent import Gate

GATE_COLOURS = {Gate.CLOSED: (80, 80, 80), Gate.ARMED: (0, 200, 255), Gate.VERIFY: (0, 255, 200), Gate.OPEN: (0, 220, 0), Gate.HOLD: (0, 140, 0)}


def draw(face, gate, gaze, companion, screen, dwell_progress, activation=None) -> int:
    img = face.latest_bgr
    if img is None:
        return cv2.waitKey(1) & 0xFF
    img = img.copy()
    h, w = img.shape[:2]
    if face.latest_landmarks:
        for p in face.latest_landmarks[::4]:
            cv2.circle(img, (int(p.x * w), int(p.y * h)), 1, (200, 200, 200), -1)
    f = face.latest
    col = GATE_COLOURS[gate.state]
    cv2.rectangle(img, (10, 10), (10 + int(200 * gate.score), 26), col, -1)
    cv2.rectangle(img, (10, 10), (210, 26), (255, 255, 255), 1)
    cv2.putText(img, f"{gate.state.value.upper()}  intent {gate.score:.2f}", (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    if f and f.present:
        cv2.putText(img, f"yaw {f.yaw:+.0f} pitch {f.pitch:+.0f}  jaw {f.blend.get('jawOpen', 0):.2f}  {face.fps:.0f} fps",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    # minimap of the screen, bottom-right
    sw, sh = screen
    mw = 240
    mh = int(mw * sh / sw)
    mm = np.zeros((mh, mw, 3), np.uint8)
    k = mw / sw
    c = companion
    cv2.rectangle(mm, (int(c.x * k), int(c.y * k)), (int((c.x + c.w) * k), int((c.y + c.h) * k)), (255, 180, 0), 1)
    if activation is not None:
        z = activation
        cv2.rectangle(mm, (int(z.x * k), int(z.y * k)), (int((z.x + z.w) * k), int((z.y + z.h) * k)), (120, 90, 0), 1)
    if dwell_progress > 0:
        cx, cy = int((c.x + c.w / 2) * k), int((c.y + c.h / 2) * k)
        cv2.ellipse(mm, (cx, cy), (12, 12), -90, 0, 360 * dwell_progress, (255, 180, 0), 2)
    if gaze is not None:
        cv2.circle(mm, (int(gaze.x * k), int(gaze.y * k)), 4, (0, 255, 0) if gaze.valid else (0, 0, 255), -1)
    y0, x0 = h - mh - 10, w - mw - 10
    if y0 > 0 and x0 > 0:
        img[y0:y0 + mh, x0:x0 + mw] = mm
        cv2.rectangle(img, (x0, y0), (x0 + mw, y0 + mh), (255, 255, 255), 1)
    cv2.putText(img, "c=calibrate centre  space=force mic  q=quit", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.imshow("ddperc", img)
    return cv2.waitKey(1) & 0xFF
