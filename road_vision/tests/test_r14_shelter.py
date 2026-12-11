"""R14-3: OpenCV shelter detector + scoring harness, on SYNTHETIC images only (no real CARLA stop frames yet).
CARLA 미검증; the detector stays OFF by default."""
import csv, json, os
import numpy as np
import cv2
import pytest
from road_vision.perception import shelter as S
from eval import carla_route as CR
from eval import shelter_score as SS


@pytest.mark.parametrize("z", [10.0, 15.0, 20.0, 25.0, 30.0, 40.0])
def test_detects_synthetic_shelter_distance(z):
    r = S.CvShelterDetector().detect(S.synth(dict(z=z), seed=int(z)))
    assert r is not None and r["dist_m"] == pytest.approx(z, abs=max(1.0, 0.05 * z))
    assert r["feat"]["top_runs"] == 0 and 1.8 <= r["feat"]["h_m"] <= 4.5 and r["feat"]["lat_m"] > 1.5


def test_rejects_road_pole_building_and_wrong_side():
    d = S.CvShelterDetector()
    assert d.detect(S.synth()) is None                                      # empty road
    assert d.detect(S.synth(pole=dict(z=15.0))) is None                     # sign pole: no roof, one edge pair
    assert d.detect(S.synth(building=dict(z=10.0, lat=8.0))) is None        # facade runs off the image top
    assert S.CvShelterDetector(side=-1).detect(S.synth(dict(z=20.0))) is None   # shelter on the other side


def test_shelter_found_next_to_clutter():
    r = S.CvShelterDetector().detect(S.synth(dict(z=20.0), pole=dict(z=12.0, lat=3.0), building=dict(z=30.0, lat=9.0)))
    assert r is not None and r["dist_m"] == pytest.approx(20.0, abs=1.0)


def test_unknown_param_rejected():
    with pytest.raises(ValueError):
        S.CvShelterDetector(edge_threshold=3)


def _stop_dir(tmp_path, off=2.5):
    """A synthetic stops_<row> dump: shelter near end = stop point - off; frames beyond 50 m have no shelter."""
    d = tmp_path / "stops_synth"; d.mkdir()
    rows = []
    for k, gt in enumerate([50.0, 40.0, 32.0, 26.0, 20.0, 16.0, 12.0, 60.0]):
        fn = f"stop2_{k:03d}.png"
        z = gt - off
        cv2.imwrite(str(d / fn), S.synth(dict(z=z) if gt <= 50 else None, seed=k))
        rows.append(dict(file=fn, t=k, stop_id="stop2", hint_m=gt + 1.0, gt_dist_m=gt, v=4.0, state="APPROACH"))
    with open(d / "stops_frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return str(d)


def test_harness_fits_offset_and_scores(tmp_path):
    d = _stop_dir(tmp_path)
    out = str(tmp_path / "score")
    res = SS.run([d], out, grid=dict(edge_thr=[40.0], score_min=[0.55, 0.99]))
    best = res[0]
    assert best["params"]["score_min"] == 0.55 and best["offset_m"] == pytest.approx(2.5, abs=0.6)
    assert best["recall"] >= 0.8 and best["false_rate"] == 0.0 and best["mae_m"] < 1.0
    assert res[1]["recall"] == 0.0                                           # score_min 0.99: nothing accepted
    bp = json.load(open(out + "_best_params.json", encoding="utf-8"))
    assert bp["offset_m"] == best["offset_m"] and S.CvShelterDetector.from_file(out + "_best_params.json").p["offset_m"] == bp["offset_m"]
    assert S.CvShelterDetector.from_file(str(tmp_path / "missing.json")).p == S.DEFAULT
    j = json.load(open(out + ".json", encoding="utf-8"))
    assert len(j["sets"]) == 2
    per = list(csv.DictReader(open(out + "_frames.csv", encoding="utf-8")))
    assert len(per) == 8 and "f_roof" in per[0] and per[-1]["dist_m"] == ""   # the 60 m frame: no shelter, no detection


def test_detector_is_off_by_default_and_opt_in_on_fake_carla(monkeypatch, tmp_path):
    from eval import carla_run as R
    from tests import fake_carla
    assert isinstance(CR.StopManager([("a", 10.0)], 0.0, 1.0).det, CR.ShelterDetector)   # stub: never detects
    xs = np.arange(100.0, 600.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    for det, name in ((None, CR.ShelterDetector.name), ("cv", S.CvShelterDetector.name)):
        sc = R.route9(); sc["max_t"] = 15.0
        client = fake_carla.Client(); world = client.get_world()
        r = R.run_row(client, world, fake_carla, sc, dump_root=str(tmp_path), stop_det=det)
        assert r["stop_detector"] == name
