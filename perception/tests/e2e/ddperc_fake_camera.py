"""The real ddperc main loop with no camera: a face that is present, and whose jaw moves while $TALKING exists."""
import math
import os
import sys
import threading
import time

import ddperc.face as face
from ddperc.intent import FaceSignals


class Face:
    fps, slow, latest_hand, latest_bgr, latest_landmarks = 30.0, False, None, None, None

    def __init__(self, *a, **k):
        self.latest, self.go = None, True

    def start(self):
        threading.Thread(target=self.run, daemon=True).start()

    def stop(self):
        self.go = False

    def run(self):
        while self.go:
            now = time.monotonic()
            jaw = 0.25 + 0.2 * math.sin(now * 25) if os.path.exists(os.environ["TALKING"]) else 0.01
            self.latest = FaceSignals(int(now * 1000), {"jawOpen": jaw, "mouthClose": 0.0}, 0.0, 0.0, True)
            time.sleep(0.033)


face.FaceTracker, face.ensure_model = Face, lambda *a, **k: "none"
from ddperc import main  # noqa: E402

sys.exit(main.main())
