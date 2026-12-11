"""R25b: fs_source=yolop320 (async YOLOP drivable mask for freespace_guard, color fallback when stale), d_R adjacency log."""
import os
import time
import numpy as np
import cv2
import pytest
from road_vision import config as C
from carla_bridge import config as K
from road_vision.perception import freespace as FS, yolop as YP

D = os.path.join(os.path.dirname(__file__), "data", "r25")


def test_defaults_keep_color_source():
    assert C.OPTS_DEFAULT["fs_source"] == "color"
    assert K.CARLA_OPTS.get("fs_source", "color") == "color" and not K.CARLA_OPTS.get("freespace_guard", False)
    assert FS.FRAC_MIN == {"color": 0.30, "yolop": 0.80}


class _Slow:
    def __init__(self, dt):
        self.dt, self.calls = dt, 0

    def drivable(self, img):
        self.calls += 1
        time.sleep(self.dt)
        return np.ones(img.shape[:2], bool)


def test_async_mask_every_3_frames_valid_0p3s_never_blocks():
    am, img = YP.AsyncMask(_Slow(0.05)), np.zeros((360, 640, 3), np.uint8)
    t0 = time.perf_counter()
    assert am.step(img, 0.0) is None                       # starts a job, nothing ready yet
    assert time.perf_counter() - t0 < 0.03                 # the caller did not wait for the 50 ms model
    am.wait()
    assert am.step(img, 0.05) is not None and am.step(img, 0.10) is not None
    assert am.model.calls == 1                             # frames 1, 2 do not start jobs
    am.step(img, 0.15); am.wait()                          # frame 3 starts the second job
    assert am.model.calls == 2
    am.EVERY = 1000
    assert am.step(img, 0.15 + 0.3) is not None and am.step(img, 0.15 + 0.31) is None   # stale after 0.3 s


@pytest.mark.skipif(not os.path.exists(YP.default_path()), reason="YOLOP weights not present")
def test_yolop_flags_sidewalk_and_flowerbed_frames():
    y = YP.YOLOP()
    for f in ("b1_074.00.jpg", "v1_136.00.jpg"):
        m = y.drivable(cv2.imread(os.path.join(D, f)))
        assert m.shape == (360, 640) and FS.corridor(m, 0.0) < FS.FRAC_MIN["yolop"]
