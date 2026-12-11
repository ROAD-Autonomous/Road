"""Evaluator hole (R6): a bus that only brakes must FAIL (route_complete=False), the real controller must not."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.world import Road
from eval.evaluator import run
from eval.run_all import verdict
from road_vision.control.planner import Controller

class AlwaysBrake(Controller):
    def step(self, img, v, dt=0.05):
        steer, _ = super().step(img, v, dt)
        return steer, -5.0

def _sc():
    road = Road([(70, 0)])
    return dict(name="lane_keep_short", road=road, stop_s=None, v0=8.0, cruise=10.0, start_s=5.0, end_s=50.0,
                commands=[], seed=1, noise=False, cars=[], max_t=12)

def test_always_brake_fails():
    r = run(_sc(), controller_cls=AlwaysBrake)
    assert r["route_complete"] is False and r["time_ratio"] is None
    assert not verdict(r)

def test_real_controller_completes_route():
    r = run(_sc())
    assert r["route_complete"] is True and r["time_ratio"] is not None
