"""R36 item 1: trainer label cleaning (|e| > 5 m and |psi| > 0.8 rad frames dropped, W out of range masked)."""
import json, os
import numpy as np
from train.lathead import dataset as D


def _run(root, name, labels):
    d = os.path.join(root, name); os.makedirs(os.path.join(d, "rgb"), exist_ok=True)
    import cv2
    with open(os.path.join(d, "labels.jsonl"), "w") as fh:
        for n, (e, psi, W) in enumerate(labels):
            cv2.imwrite(os.path.join(d, "rgb", f"{n:06d}.jpg"), np.full((36, 64, 3), 100, np.uint8))
            fh.write(json.dumps(dict(n=n, t=n * 0.1, e_cam_m=e, psi_rad=psi, W_m=W, route_s=float(n))) + "\n")
    return d


def test_clean_counts(tmp_path):
    _run(str(tmp_path), "route_gen_20261130_000003", [(0.1, 0.0, 3.5), (-76.6, 0.1, 3.5), (70.8, 1.2, 3.0), (0.3, 1.0, 3.0),
                                                     (4.9, -0.7, 30.0), (None, 0.0, 3.5)])
    _run(str(tmp_path), "route9_20261130_000001", [(0.0, 0.0, 3.4)] * 3)
    st = {}
    frames, sp = D.load([str(tmp_path)], stats=st, val=0.0, test=0.0)
    assert st["before"] == 8 and st["after"] == 5 and st["dropped"] == 3       # None-e frames never load
    assert st["drop_e"] == 2 and st["drop_psi"] == 2 and st["w_masked"] == 1
    assert list(st["per_run"]) == ["route_gen_20261130_000003"]
    g = frames["route_gen_20261130_000003"]
    assert [f["y"][0] for f in g] == [0.1, 4.9] and g[1]["y"][2] is None
    assert all(abs(f["y"][0]) <= D.E_MAX for v in frames.values() for f in v)
    raw = {}
    D.load([str(tmp_path)], clean_labels=False, stats=raw)
    assert raw["before"] == 0 and sum(len(v) for v in D.load([str(tmp_path)], clean_labels=False)[0].values()) == 8
    assert "dropped 3" in D.stats_line(st)
