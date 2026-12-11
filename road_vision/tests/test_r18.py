"""R18: CARLA R18 laptop results on d6cacdf - static_contact decel only without brake and with commanded accel >= 0.
Tested without CARLA (CARLA 미검증)."""
import os
from tests.test_r17 import _events

R18 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "carla_laptop", "r18")


def test_static_contact_r18_only_real_contacts():
    ppt = _events(os.path.join(R18, "ppt", "frames.csv"))
    assert [t for t, k in ppt if k == "decel"] == [75.55]                 # Elon: real contact t 75.6 (v 7.6 -> 0.04, brake 0)
    assert [t for t, k in ppt if k == "blocked"] == [77.95, 85.35]
    r9 = _events(os.path.join(R18, "r9", "frames.csv"))
    assert [t for t, k in r9 if k == "decel"] == [117.2]                  # Elon: real contact t 117.25 (v 3.5 -> 0.017)
    assert [t for t, k in r9 if k == "blocked"] == [119.45]
