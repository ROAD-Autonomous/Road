"""Behaviour tests for perception/tracker.py (vehicle Track/Tracker, PedTracker) with synthetic detections; defaults unchanged."""
import math
import pytest
from road_vision import config as C
from road_vision.perception.tracker import Tracker, PedTracker

DT = C.DT

@pytest.fixture(autouse=True)
def defaults():
    saved = dict(C.OPTS); C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    yield
    C.OPTS.clear(); C.OPTS.update(saved)

def car_det(Z, W=1.8, H=1.5, u=C.CX, ground=True):
    w, h = C.F * W / Z, C.F * H / Z
    yb = C.CY + C.F * C.CAM_H / Z
    return dict(box=(u - w / 2, yb - h, w, h), Z_ground=Z if ground else None, mc_up=True)

def test_vehicle_track_confirms_and_estimates_closing_speed():
    tk = Tracker(); Z = 30.0
    for _ in range(40):
        tk.update([car_det(Z)], DT, v_ego=5.0); Z -= 5.0 * DT        # closing at 5 m/s
    lead = tk.lead()
    assert lead is not None and lead.confirmed
    assert lead.dZ == pytest.approx(-5.0, abs=1.0)
    assert lead.ttc_range() == pytest.approx(lead.Z / 5.0, rel=0.25)

def test_vehicle_size_ranging_when_bottom_edge_leaves_image():
    tk = Tracker()
    for _ in range(10):
        tk.update([car_det(12.0)], DT)
    t = tk.tracks[0]
    d = car_det(12.0, ground=False)
    assert Tracker.measure_Z(d) is None
    assert Tracker.measure_Z(d, t) == pytest.approx(12.0, rel=0.05)   # learned width W_m keeps the range

def test_vehicle_track_dropped_by_flat_evidence_and_by_misses():
    tk = Tracker()
    for _ in range(6):
        tk.update([car_det(25.0)], DT)
    box = tk.tracks[0].box
    for _ in range(3):
        tk.update([car_det(25.0)], DT, flat=[dict(box=box)])
    assert len(tk.tracks) == 1 and tk.tracks[0].hits == 1             # old track deleted on the 3rd flat frame, det re-seeds
    tk = Tracker()
    for _ in range(6):
        tk.update([car_det(25.0)], DT)
    for _ in range(11):                                                  # far track: > 10 misses -> forgotten
        tk.update([], DT)
    assert tk.tracks == []

def ped_det(Z, Y):
    return dict(box=(0, 0, 10, 30), Z=Z, Y=Y, Ycam=Y)

def test_ped_tracker_lateral_velocity_and_ego_compensation():
    pt = PedTracker(); Z, Y, v = 20.0, -4.0, 8.0
    for _ in range(30):
        pt.update([ped_det(Z, Y)], DT, v_ego=v); Z -= v * DT; Y += 1.0 * DT   # standing in range, walking left 1 m/s
    t = pt.confirmed()[0]
    assert t.dY == pytest.approx(1.0, abs=0.3)
    assert abs(float(t.kf.statePost[2, 0])) < 1.0                         # own range speed ~0 after ego compensation

def test_ped_tracker_coasting_rules():
    pt = PedTracker()
    pt.update([ped_det(30.0, 5.0)], DT)                                  # single unconfirmed far detection
    for _ in range(7):
        pt.update([], DT)
    assert pt.tracks == []                                               # > 6 misses -> dropped
    pt = PedTracker()
    for _ in range(10):
        pt.update([ped_det(8.0, 0.5)], DT)                               # confirmed, near, inside the corridor
    for _ in range(60):
        pt.update([], DT)
    assert len(pt.tracks) == 1                                           # R5 blind hold: kept up to 120 misses
    for _ in range(61):
        pt.update([], DT)
    assert pt.tracks == []

def test_ped_tracker_flat_removal():
    pt = PedTracker()
    for _ in range(5):
        pt.update([ped_det(15.0, 2.0)], DT)
    for _ in range(3):
        pt.update([ped_det(15.0, 2.0)], DT, flat=[dict(Z=15.0, Y=2.0)])
    assert len(pt.tracks) == 1 and not pt.tracks[0].confirmed           # confirmed track removed, det re-seeds a new one
