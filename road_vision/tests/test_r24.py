"""R24: odometry steering slew (adopted), lat_odo_gate off in CARLA, UFLDv2 lane meter behind lane_model (rejected,
stays "fit"). Offline only (CARLA 미검증)."""
import os
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import config as K
from eval import odo_slew as S

DATA = os.path.join(os.path.dirname(__file__), "data")


def test_opts():
    assert not K.CARLA_OPTS["lat_odo_gate"] and not C.OPTS_DEFAULT["lat_odo_gate"]
    assert C.OPTS_DEFAULT["odo_steer_slew"] == 0.0 and C.OPTS_DEFAULT["lane_model"] == "fit"
    assert K.CARLA_OPTS["odo_steer_slew"] == pytest.approx(2.5 * S.STEER_RAD_PER_UNIT, abs=0.01)
    assert K.CARLA_OPTS.get("lane_model", "fit") == "fit"          # UFLDv2 failed the offline criteria


@pytest.mark.parametrize("name", ["e_ppt_odo.csv", "r23b_r9_odo.csv"])
def test_slew_cuts_worst_2s_heading_error_on_held_out_logs(name):
    """Logs outside Elon's 4-log fit (r23c e ppt, r23b r9): command-integrated 22.0 / 29.8 deg -> slew 2.5 4.6 / 7.3 deg."""
    a = S.load(os.path.join(DATA, "r24", name))
    base, slew = S.window_err(a, S.odo_yaw_deg(a)), S.window_err(a, S.odo_yaw_deg(a, 2.5))
    assert slew[0] < 0.5 * base[0] and slew[1] < base[1]


def test_planner_slew_matches_offline_model():
    """The planner's slew_step reproduces eval.odo_slew on a held-out log (same yaw within 1e-6 deg)."""
    import math
    from road_vision.control.planner import slew_step
    a = S.load(os.path.join(DATA, "r24", "e_ppt_odo.csv"))[:600]
    rate = 2.5 * S.STEER_RAD_PER_UNIT
    y, ap = 0.0, a[0, 2]
    for i in range(1, len(a)):
        dt = a[i, 0] - a[i - 1, 0]
        ap = slew_step(ap, a[i - 1, 2], rate, dt)
        y += S.GAIN * a[i - 1, 1] * math.tan(ap) / S.L * dt
    assert math.degrees(y) == pytest.approx(S.odo_yaw_deg(a, 2.5)[-1], abs=1e-6)
    assert slew_step(0.0, 0.5, 2.78, 0.05) == pytest.approx(0.139)


class _Fake:
    def __init__(self, fl, fr):
        self.out = [fl, fr]

    def fits(self, img):
        return self.out


def _ctl(fl, fr):
    from road_vision.control.planner import Controller
    p = Controller.__new__(Controller)
    p._ufld, p._ufld_n = _Fake(fl, fr), -1
    p.lane = type("L", (), {})()
    return p


def test_ufld_step_gates_and_falls_back():
    old = dict(C.OPTS)
    try:
        C.OPTS.update(ufld_every=1)
        fb = np.array([0.0, 0.0, 0.3])
        good = _ctl(np.array([0.0, 0.0, 1.8]), np.array([0.0, 0.0, -1.7]))
        c, conf = good._ufld_step(None, fb, 0.5)
        assert conf == 1.0 and np.polyval(c, 0.0) == pytest.approx(0.05)
        wide = _ctl(np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -3.0]))   # 8 m pair (UFLD picked the curb)
        assert wide._ufld_step(None, fb, 0.5)[0] is fb
        one = _ctl(np.array([0.0, 0.0, 1.8]), None)
        assert one._ufld_step(None, fb, 0.5)[0] is fb
    finally:
        C.OPTS.clear(); C.OPTS.update(old)


@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(DATA), "..", "models", "ufldv2_culane_res18_320x1600.onnx")),
                    reason="UFLDv2 weights not present (not in git)")
def test_ufld_culane_r20_t7375():
    import cv2
    from road_vision.perception import ufld as U
    m = U.UFLD(os.path.join(os.path.dirname(DATA), "..", "models", "ufldv2_culane_res18_320x1600.onnx"))
    fl, fr = m.fits(cv2.imread(os.path.join(DATA, "r20", "raw_073.75.jpg")))
    assert fl is not None and fr is not None
    assert abs(-np.polyval((fl + fr) / 2, 0.0) - (-0.268)) <= 0.5       # GT cam -0.268 (r20 frames.csv)


# ---- R24b: lane_model="fit_ufld_veto" -------------------------------------------------------------------------------
from road_vision.perception import ufld as U


class _Count(_Fake):
    def __init__(self, fl, fr):
        super().__init__(fl, fr); self.calls = 0

    def fits(self, img):
        self.calls += 1
        return self.out


def _c(est):
    return np.array([0.0, 0.0, -est])


GOOD = (np.array([0.0, 0.0, 1.75]), np.array([0.0, 0.0, -1.75]))   # UFLD pair, est 0.0


def test_veto_only_runs_on_suspect_fit_and_adopts_gated_ufld():
    """R25: UFLD runs on a background thread; the suspect frame itself keeps the fit, later suspect frames use it."""
    m = _Count(*GOOD); vt = U.Veto(m)
    c, conf = vt.step(None, _c(0.1), 1.0, 3.5, 0.0)
    assert m.calls == 0 and c[2] == pytest.approx(-0.1) and conf == 1.0       # healthy fit: no UFLD call
    c, conf = vt.step(None, _c(3.4), 1.0, 3.5, 0.05)                          # +3.3 m jump (R20 t73.75 kind)
    assert vt.n_run == 1                                                       # started; a fast job may already be done
    vt.wait()
    c, conf = vt.step(None, _c(3.4), 1.0, 3.5, 0.10)                          # still locked: held UFLD, no new start
    assert m.calls == 1 and np.polyval(c, 0.0) == pytest.approx(0.0) and conf == 1.0
    assert vt.n_trig == 2 and vt.n_used >= 1 and vt.n_agree == 0               # UFLD 0.0 vs fit 3.4: disagree
    for trig in ((_c(0.0), 0.3, 3.5), (_c(0.0), 1.0, 8.0)):                  # low conf / wide pair also trigger
        vt2 = U.Veto(_Count(*GOOD)); vt2.step(None, *trig, 0.0); vt2.wait()
        assert vt2.model.calls == 1 and vt2.n_agree == 1


def test_veto_hold_expires_and_bad_ufld_falls_back():
    m = _Count(*GOOD); vt = U.Veto(m)
    vt.step(None, _c(0.0), 1.0, 3.5, 0.0)
    vt.step(None, _c(3.4), 0.3, 3.5, 0.05); vt.wait()                         # call 1 on the t 0.05 image
    m.out = [np.array([0.0, 0.0, 5.0]), np.array([0.0, 0.0, -3.0])]          # UFLD now on the curb: 8 m pair -> rejected
    vt.step(None, _c(3.4), 0.3, 3.5, 0.40); vt.wait()                         # call 2 fails its gate
    c, conf = vt.step(None, _c(3.4), 0.3, 3.5, 0.50)                          # hold 0.45 s still ok
    assert m.calls == 2 and np.polyval(c, 0.0) == pytest.approx(0.0)
    c, conf = vt.step(None, _c(3.4), 0.3, 3.5, 0.60)                          # hold 0.55 s > 0.5 s, start throttled
    assert m.calls == 2 and c[2] == pytest.approx(-3.4) and conf == 0.3       # -> the fit


def test_veto_never_blocks_on_a_slow_model():
    import time

    class Slow(_Count):
        def fits(self, img):
            time.sleep(0.3)
            return super().fits(img)
    vt = U.Veto(Slow(*GOOD)); t0 = time.perf_counter()
    for k in range(10):
        vt.step(None, _c(3.4 if k % 2 else 0.0), 1.0, 3.5, 0.05 * k)          # every frame suspect
    assert time.perf_counter() - t0 < 0.1 and vt.n_run == 1                   # one job in flight, loop not held
    vt.wait()


@pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(DATA), "..", "models", "ufldv2_culane_res18_320x1600.onnx")),
                    reason="UFLDv2 weights not present (not in git)")
def test_veto_r20_logged_jump():
    """R20 ppt logged closed-loop est: t73.50 -0.351 (GT cam -0.225), t73.75 +3.412 (GT -0.268) -> veto within 0.5 m
    once the background UFLD (started on the t73.75 image) has finished."""
    import cv2
    vt = U.Veto(U.UFLD())                                                      # R25 default path = culane
    vt.step(cv2.imread(os.path.join(DATA, "r20", "raw_073.50.jpg")), _c(-0.351), 1.0, None, 73.50)
    vt.step(cv2.imread(os.path.join(DATA, "r20", "raw_073.75.jpg")), _c(3.412), 1.0, None, 73.75)
    vt.wait()
    c, _ = vt.step(None, _c(3.412), 1.0, None, 73.80)
    assert vt.n_run == 1 and abs(-np.polyval(c, 0.0) - (-0.268)) <= 0.5
