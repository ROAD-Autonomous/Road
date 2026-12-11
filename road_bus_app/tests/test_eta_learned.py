"""Tests for learned route-segment + low-variance stabilized ETA in core.py and bridge.py."""
import ast
import csv
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import EtaPredictor, Route, estimate, validate_config
from tools.train_eta_model import _load_anchors, _map_s


def test_learned_eta_loads_and_reduces_error_and_jitter():
    model_path = ROOT / "eta_model.json"
    assert model_path.is_file(), "eta_model.json must be trained and present"

    c = validate_config(json.loads((ROOT / "config.json").read_text(encoding="utf-8-sig")))
    route = Route(c["route"]["points"], c["stops"], "Town10HD_Opt")
    L = route.length
    pred = EtaPredictor.from_file(model_path)
    assert pred.model is not None

    q0 = {"s": 10.0, "distance": 0.0, "tangent": [1.0, 0.0]}
    out0 = pred.estimate(route, q0, c["stops"], c["eta"], speed_kmh=0.0, sim_time=1.0)
    assert len(out0) == len(c["stops"]) == 9
    assert all(item["speed_basis"] == "learned_stable" for item in out0)

    # Check stationary red-light stability: stopping for 15 s must NOT cause wild ETA jumps
    prev = out0
    max_jump = 0
    for sec in range(2, 17):
        cur = pred.estimate(route, q0, c["stops"], c["eta"], speed_kmh=0.0, sim_time=float(sec))
        for a, b in zip(prev, cur):
            max_jump = max(max_jump, abs(b["seconds"] - a["seconds"]))
        prev = cur
    assert max_jump <= 2, f"stationary jump too large: {max_jump}s"

    # Full-lap replay check against real CARLA ground truth
    csv_path = Path(r"C:\Users\lsy\Downloads\road_vision_r9\road_vision\reports\carla\dump_route9_20261203_083102\frames.csv")
    bench_path = Path(r"C:\Users\lsy\Downloads\road_vision_r9\road_vision\reports\carla\bench_r2h_full_lap.json")
    if csv_path.is_file() and bench_path.is_file():
        anchors, stop_recs = _load_anchors(bench_path, route.stop_s)
        stop_times = {r["id"]: float(r["t_stop"]) for r in stop_recs}
        pred2 = EtaPredictor.from_file(model_path)
        base1, pred1, base3, pred3, base_j, pred_j = [], [], [], [], [], []
        pb, pp, pt = None, None, None
        last_t = -10.0
        with csv_path.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                t = float(row["t"])
                if t - last_t < 0.999:
                    continue
                last_t = t
                s_app = _map_s(float(row["route_s"]), anchors, L) % L
                v_kmh = float(row["v"]) * 3.6
                q = {"s": s_app, "distance": 0.0, "tangent": [1.0, 0.0]}
                bo = estimate(route, q, c["stops"], c["eta"], v_kmh)
                po = pred2.estimate(route, q, c["stops"], c["eta"], v_kmh, sim_time=t)
                up = sorted(
                    ((route.stop_s[i] - s_app) % L, i)
                    for i in range(len(c["stops"]))
                    if c["stops"][i]["id"] in stop_times
                    and stop_times[c["stops"][i]["id"]] > t
                    and not (i == 0 and t > 400.0 and s_app < 100.0)
                )[:3]
                for pos, (_, idx) in enumerate(up):
                    gt = stop_times[c["stops"][idx]["id"]] - t
                    be = abs(bo[idx]["seconds"] - gt)
                    pe = abs(po[idx]["seconds"] - gt)
                    base3.append(be); pred3.append(pe)
                    if pos == 0:
                        base1.append(be); pred1.append(pe)
                if pb is not None and up:
                    idx0 = up[0][1]
                    if pb[idx0]["distance_m"] > bo[idx0]["distance_m"] and bo[idx0]["distance_m"] > 8:
                        dt = t - pt
                        base_j.append(abs((bo[idx0]["seconds"] - pb[idx0]["seconds"]) + dt) / dt)
                        pred_j.append(abs((po[idx0]["seconds"] - pp[idx0]["seconds"]) + dt) / dt)
                pb, pp, pt = bo, po, t

        mae1_b, mae1_p = sum(base1) / len(base1), sum(pred1) / len(pred1)
        mae3_b, mae3_p = sum(base3) / len(base3), sum(pred3) / len(pred3)
        jit_b, jit_p = sum(base_j) / len(base_j), sum(pred_j) / len(pred_j)
        assert mae1_p <= 13.0 and mae1_p < mae1_b
        assert mae3_p < 15.0 and mae3_p < 0.5 * mae3_b
        assert jit_p < 0.30 and jit_p < 0.10 * jit_b


def test_bridge_read_only_guard_preserved():
    forbidden = {
        "tick", "apply_settings", "load_world", "reload_world", "spawn_actor", "try_spawn_actor",
        "destroy", "apply_control", "set_autopilot", "apply_batch", "apply_batch_sync",
        "set_transform", "set_location", "set_target_velocity", "set_simulate_physics",
    }
    tree = ast.parse((ROOT / "bridge.py").read_text(encoding="utf-8"))
    calls = {n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)}
    assert not (calls & forbidden)
