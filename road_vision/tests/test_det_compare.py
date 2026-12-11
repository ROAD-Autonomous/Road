"""R8-27 item 2 smoke test (CARLA 미검증): synthetic sim frames written in the collect_autolabel format, then both
backends evaluated against the same GT. Checks the plumbing only, not detector quality."""
import json, math, os
import cv2
from road_vision import config as C
from carla_bridge import det_compare as D

def _write_clip(tmp):
    from sim import scenarios as S, world as W
    sc = S.s8_hard_brake(False)
    road, car = sc["road"], sc["cars"][0]
    os.makedirs(tmp / "images"); os.makedirs(tmp / "labels")
    rend = W.Renderer(road, None, sc["seed"], False, [car], [])
    x, y, p = road.pose(sc["start_s"], W.EGO_D)
    bus = W.Bus(x, y, p, sc["v0"])
    meta = open(tmp / "meta.jsonl", "w")
    for k in range(12):
        cx, cy, _ = bus.camera(); s_front = road.project(cx, cy)[0]
        img = rend.render(bus, s_front, k * C.DT)
        Z = car.s - s_front
        u0, u1 = C.CX - C.F * (0.9) / Z, C.CX + C.F * 0.9 / Z           # car centred in the ego lane, 1.8 m wide
        v1, v0 = C.CY + C.F * C.CAM_H / Z, C.CY + C.F * (C.CAM_H - car.Hh) / Z
        name = f"{k:06d}"
        cv2.imwrite(str(tmp / "images" / (name + ".png")), img)
        (tmp / "labels" / (name + ".txt")).write_text("")
        meta.write(json.dumps(dict(img=name, frame=100 + k, ego_speed=bus.v,
                                   objects=[dict(id=1, type="vehicle.x", cls=2, box=[u0, v0, u1, v1], z_cam_m=Z)])) + "\n")
        bus.step(0.0, 0.0, C.DT); car.step(k * C.DT, C.DT)
    meta.close()

def test_det_compare_smoke(tmp_path):
    _write_clip(tmp_path)
    assert len(D.load(str(tmp_path))) == 1
    res = D.evaluate(str(tmp_path), ("blob", "yolo"))
    for be in ("blob", "yolo"):
        r = res[be]
        assert r["frames"] == 12 and len(r["rows"]) == 6
        veh = [x for x in r["rows"] if x["cls"] == "vehicle"]
        assert sum(x["tp"] + x["fn"] for x in veh) == 12                 # every GT car counted once per frame
    jp, mp = D.write(res, str(tmp_path / "out"), str(tmp_path))
    assert os.path.exists(jp) and "blob" in open(mp).read()

def test_match_and_iou():
    g = [dict(cls="person", box=(0, 0, 10, 20), Z=8.0)]
    d = [dict(cls="person", box=(1, 1, 11, 21), Z=8.4), dict(cls="vehicle", box=(0, 0, 10, 20), Z=8.0)]
    mp, ug, ud = D.match(g, d)
    assert len(mp) == 1 and not ug and len(ud) == 1 and D.band(8.0) == 0 and D.band(50.0) is None

def test_det_plots_from_smoke_json(tmp_path):
    """R8-31: confusion matrix + PR figures from a real det_compare JSON (synthetic smoke frames)."""
    from carla_bridge import det_plots
    _write_clip(tmp_path / "clip")
    res = D.evaluate(str(tmp_path / "clip"), ("blob", "yolo"))
    for be in ("blob", "yolo"):
        m = res[be]["confusion"]["m"]
        assert len(m) == 3 and sum(m[1][1]) + sum(m[1][0]) + sum(m[1][2]) == res[be]["n_gt"]["vehicle"][1] == 12
    assert res["blob"]["confusion"]["m"][1][1][1] == 12              # blob: 12/12 vehicles matched in 15-30 m
    jp, _ = D.write(res, str(tmp_path / "out"), str(tmp_path / "clip"))
    for p in det_plots.plot(jp):
        assert os.path.getsize(p) > 10000

def test_pr_curve_math():
    from carla_bridge.det_plots import pr_curve
    recs = [["person", 0, 0.9, 1], ["person", 0, 0.8, 0], ["person", 0, 0.7, 1], ["vehicle", 0, 0.9, 1]]
    rc, pc, kind = pr_curve(recs, "person", 4)
    assert kind == "curve" and rc == [0.25, 0.25, 0.5] and pc == [1.0, 0.5, 2 / 3]
    rc, pc, kind = pr_curve([["vehicle", 1, None, 1], ["vehicle", 1, None, 0]], "vehicle", 2, 1)
    assert kind == "point" and rc == [0.5] and pc == [0.5]
    assert pr_curve([], "vehicle", 3)[2] == "none"
