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
