"""R33-D offline regression gate: run before any CARLA run. Replays the lateral pipeline on tests/replay_set (R28-R31
logged cues + GT lateral labels, open loop) and fails when any window's median |e - gt_cam| or wrong-lane share
(> 1.5 m) gets worse than tests/replay_set/baseline.json by more than the tolerance. After an intended improvement,
rebuild the baseline: python -m eval.build_replay_set (needs reports/carla_laptop/r28-r31/data)."""
import json, os
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SET = os.path.join(HERE, "replay_set", "lateral.csv.gz")
BASE = os.path.join(HERE, "replay_set", "baseline.json")
TOL_MED, TOL_WRONG = 0.05, 0.03


@pytest.mark.skipif(not (os.path.exists(SET) and os.path.exists(BASE)), reason="tests/replay_set not present")
def test_lateral_replay_gate():
    from tests.replay_gate import metrics
    base = json.load(open(BASE))
    now = metrics(SET)
    worse = []
    for k, b in sorted(base.items()):
        n = now.get(k)
        if n is None:
            worse.append(f"{k}: window disappeared")
            continue
        if n["med"] > b["med"] + TOL_MED or n["wrong"] > b["wrong"] + TOL_WRONG:
            worse.append(f"{k}: median {b['med']} -> {n['med']}, >1.5 m {b['wrong']} -> {n['wrong']}")
    assert not worse, "lateral regression (offline gate):\n" + "\n".join(worse)
    assert any("|busstop|" in k for k in base) and len(base) >= 40


def test_gate_catches_a_broken_filter(monkeypatch):
    """The gate is not vacuous: a 1 m bias on the fit est (e.g. a camera-offset bug) fails it."""
    if not (os.path.exists(SET) and os.path.exists(BASE)):
        pytest.skip("tests/replay_set not present")
    from road_vision.perception import latfilter as LF
    from tests.replay_gate import metrics
    real = LF.LatFilter.step
    monkeypatch.setattr(LF.LatFilter, "step", lambda self, v, dpsi, dt, js, est, *a, **k: real(self, v, dpsi, dt, js, None if est is None else est + 1.0, *a, **k))
    base, now = json.load(open(BASE)), metrics(SET)
    bad = [k for k, b in base.items() if k.endswith("|filter") and (k not in now or
           now[k]["med"] > b["med"] + TOL_MED or now[k]["wrong"] > b["wrong"] + TOL_WRONG)]
    assert len(bad) >= 5
