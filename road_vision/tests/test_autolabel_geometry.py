"""Behaviour tests for the CARLA ground-truth geometry in carla_bridge/collect_autolabel.py (runs without a server):
projection agrees with the road_vision pinhole (handedness, ground row), depth decoding, occlusion check, classes."""
import math, os, sys, types
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(__file__))
import fake_carla
sys.modules.setdefault("carla", fake_carla)
from carla_bridge import collect_autolabel as A
from road_vision import config as C

def cam_w2c(z=3.0):
    """World -> camera for a camera at (0, 0, z) looking along +x (CARLA left-handed: y right, z up)."""
    m = np.eye(4); m[2, 3] = -z
    return m

P = lambda x, y, z: types.SimpleNamespace(x=x, y=y, z=z)

def test_projection_matches_pipeline_pinhole_and_handedness():
    K = A.build_projection_matrix(A.W, A.H, A.FOV)
    assert K[0, 0] == pytest.approx(C.F) and (K[0, 2], K[1, 2]) == (C.CX, C.CY)
    (u, v), z = A.project(P(20.0, 0.0, 0.0), K, cam_w2c(C.CAM_H))
    assert z == pytest.approx(20.0) and u == pytest.approx(C.CX) and v == pytest.approx(C.CY + C.F * C.CAM_H / 20.0)
    (u, _), _ = A.project(P(20.0, 2.0, 0.0), K, cam_w2c(C.CAM_H))
    assert u == pytest.approx(C.CX + C.F * 2.0 / 20.0)                      # CARLA +y (right) -> image right
    assert A.project(P(-5.0, 0.0, 0.0), K, cam_w2c())[0] is None           # behind the camera

def test_box_2d_and_behind_camera():
    K = A.build_projection_matrix(A.W, A.H, A.FOV)
    def actor(x0):
        verts = [P(x0 + dx, dy, dz) for dx in (0, 4.5) for dy in (-0.9, 0.9) for dz in (0, 1.5)]
        return types.SimpleNamespace(bounding_box=types.SimpleNamespace(get_world_vertices=lambda tf: verts), get_transform=lambda: None)
    box, zr = A.box_2d(actor(20.0), K, cam_w2c(C.CAM_H))
    assert zr == pytest.approx((20.0, 24.5)) and box[2] - box[0] == pytest.approx(C.F * 1.8 / 20.0, rel=0.01)
    assert A.box_2d(actor(-2.0), K, cam_w2c(C.CAM_H)) == (None, None)

def test_depth_decoding_and_occlusion():
    Z = 10.0
    n = int(round(Z / 1000.0 * (256 ** 3 - 1)))
    r, g, b = n % 256, (n // 256) % 256, n // 65536
    img = np.zeros((A.H, A.W, 4), np.uint8); img[..., 2], img[..., 1], img[..., 0] = r, g, b
    d = A.depth_to_m(types.SimpleNamespace(raw_data=img.tobytes()))
    assert d[0, 0] == pytest.approx(Z, abs=1e-3)
    box = (100, 100, 140, 130)
    assert A.visible(d, box, (9.0, 11.0))                                  # depth inside the actor's own range
    assert not A.visible(d, box, (20.0, 24.0))                             # something nearer (10 m) hides it

def test_vehicle_class():
    mk = lambda **a: types.SimpleNamespace(attributes=a)
    assert A.vehicle_class(mk(base_type="bus")) == 5 and A.vehicle_class(mk(base_type="truck")) == 7
    assert A.vehicle_class(mk(number_of_wheels="2")) == 3 and A.vehicle_class(mk()) == 2
