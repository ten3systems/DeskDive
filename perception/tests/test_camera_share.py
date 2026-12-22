import time

import numpy as np

from ddperc.face import SHARE_LABEL, CameraShare, share_device


def test_the_virtual_camera_is_found_by_its_label(tmp_path):
    for name, label in [("video0", "MX Brio"), ("video10", SHARE_LABEL)]:
        (tmp_path / name).mkdir()
        (tmp_path / name / "name").write_text(label + "\n")
    assert share_device(tmp_path) == "/dev/video10"
    assert share_device(tmp_path / "missing") is None


def test_a_broken_share_switches_itself_off_without_raising(tmp_path):
    share = CameraShare(str(tmp_path / "not-a-camera"), 64, 48, 30)
    frame = np.zeros((48, 64, 3), np.uint8)
    for _ in range(200):
        share.write(frame)
        time.sleep(0.01)
        if share._p is None:
            break
    assert share._p is None


def test_detection_sees_the_middle_four_by_three_of_a_wide_call_frame():
    import cv2

    from ddperc.face import FaceTracker

    ft = FaceTracker.__new__(FaceTracker)
    ft._cv2, ft._size = cv2, (640, 480)
    wide = np.zeros((720, 1280, 3), np.uint8)
    wide[:, 160:1120] = 255  # the middle 960x720
    view = ft._detect_view(wide)
    assert view.shape == (480, 640, 3) and view.min() == 255
