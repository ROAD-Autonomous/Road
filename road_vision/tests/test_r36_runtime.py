"""R36 item 3: tiny head by default (lat_head_arch), lat_head_every=1, and the lat_head_gate in the LatFilter."""
import os
import numpy as np
import pytest
from road_vision import config as C
from road_vision.perception import latfilter as LF
from road_vision.perception import lathead as LH

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_defaults():
    d = C.OPTS_DEFAULT
    assert d["lat_head"] == "off" and d["lat_head_arch"] == "tiny" and d["lat_head_every"] == 1
    assert d["lat_head_gate"] == 0.0                                  # A/B switch, off
    assert LH.model_for() == os.path.join(ROOT, "models", "lathead_tiny.onnx")
    assert LH.model_for("r18").endswith("lathead_r18.onnx")
    with pytest.raises(ValueError):
        LH.model_for("r50")


def test_planner_loads_tiny_by_default_and_r18_on_request(monkeypatch):
    from road_vision.control import planner as P
    seen = []

    class Fake:
        def __init__(self, path=None, threads=1):
            seen.append(path); self.ms = 1.0
        def __call__(self, img):
            return dict(e=0.0, psi=0.0, W=3.0, sd_e=0.2, sd_psi=0.02, sd_W=0.3)
    monkeypatch.setattr(LH, "LatHead", Fake)
    for arch, model, want in (("tiny", None, "lathead_tiny.onnx"), ("r18", None, "lathead_r18.onnx"),
                              ("tiny", "/x/my.onnx", "/x/my.onnx")):
        monkeypatch.setitem(C.OPTS, "lat_head_arch", arch); monkeypatch.setitem(C.OPTS, "lat_head_model", model)
        monkeypatch.setitem(C.OPTS, "lat_head_every", 1)
        ctl = object.__new__(P.Controller); ctl.dbg_r25 = {}
        assert ctl._lat_head(np.zeros((8, 8, 3), np.uint8)) is not None and ctl._lat_head(np.zeros((8, 8, 3), np.uint8)) is not None
        assert seen[-1].endswith(want)                                # every=1: a measurement on every frame


def _run(r31, gate, est, head, n=60):
    f = LF.LatFilter(r31=r31); f.lh_gate = gate
    for _ in range(80):                                              # converged on the fit first
        f.step(5.0, 0.0, 0.05, "LANE", est, 1.0, None, None)
    out = None
    for _ in range(n):
        out = f.step(5.0, 0.0, 0.05, "LANE", est, 1.0, None, None, cnn=dict(e=head, sd_e=0.3, psi=0.0, sd_psi=0.01))
    return f, out


@pytest.mark.parametrize("r31", [False, True])
def test_gate_lets_the_head_win_a_disagreement_over_1m(r31):
    # lane fit locked 1.6 m off (the R32/R35 bus-stop lane-lock), head says 0.0
    f0, o0 = _run(r31, 0.0, 1.6, 0.0)
    f1, o1 = _run(r31, 1.0, 1.6, 0.0)
    assert o0[0] > 0.5                                                # R35: the confident fit outvotes the head
    assert abs(o1[0]) < 0.2 and f1.lhg == 1 and o1[4] & 8 and not o1[4] & 1
    # agreement inside the gate: both used, nothing gated
    f2, o2 = _run(r31, 1.0, 0.6, 0.0)
    assert f2.lhg == 0 and o2[4] & 1 and o2[4] & 8


@pytest.mark.parametrize("r31", [False, True])
def test_gate_forces_the_head_past_the_nis_gate(r31):
    # filter converged on the fit at 2.0 m; then the head appears at -0.5 m (NIS far above GATE)
    f = LF.LatFilter(r31=r31); f.lh_gate = 1.0
    for _ in range(80):
        f.step(5.0, 0.0, 0.05, "LANE", 2.0, 1.0, None, None)
    e, *_ = f.step(5.0, 0.0, 0.05, "LANE", 2.0, 1.0, None, None, cnn=dict(e=-0.5, sd_e=0.1, psi=0.0, sd_psi=0.01))
    assert e < 0.5 and f.lhg == 1
    g = LF.LatFilter(r31=r31)                                          # gate off: the head is NIS-rejected
    for _ in range(80):
        g.step(5.0, 0.0, 0.05, "LANE", 2.0, 1.0, None, None)
    e2, *_, acc = g.step(5.0, 0.0, 0.05, "LANE", 2.0, 1.0, None, None, cnn=dict(e=-0.5, sd_e=0.1, psi=0.0, sd_psi=0.01))
    assert e2 > 1.5 and not acc & 8


def test_gate_off_without_head_and_in_turn():
    f = LF.LatFilter(r31=True); f.lh_gate = 1.0
    f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)
    e, *_ = f.step(5.0, 0.0, 0.05, "LANE", 0.3, 1.0, None, None)
    assert f.lhg == 0 and e is not None
    out = f.step(5.0, 0.0, 0.05, "TURN", 2.0, 1.0, None, None, cnn=dict(e=0.0, sd_e=0.1, psi=0.0, sd_psi=0.01))
    assert out[0] is None and f.lhg == 0


def test_after_turn_reinit_from_head_when_fit_disagrees():
    f = LF.LatFilter(r31=True); f.lh_gate = 1.0
    f.step(5.0, 0.0, 0.05, "LANE", 0.0, 1.0, None, None)
    f.step(5.0, 0.0, 0.05, "TURN", None, 0.0, None, None)
    e, *_ = f.step(5.0, 0.0, 0.05, "LANE", 3.0, 0.9, None, None, cnn=dict(e=0.2, sd_e=0.1, psi=0.0, sd_psi=0.01))
    assert abs(e - 0.2) < 0.2


def test_dump_has_the_gate_field():
    from eval import carla_dump as D
    assert "lf_lhg" in D.R25_FIELDS
