"""R19: gt_yaw_deg frames.csv column (scoring only, never fed to the planner). Tested without CARLA (CARLA 미검증)."""
import csv
import os
from types import SimpleNamespace
from eval import carla_dump as CD


def test_gt_yaw_column_unwrapped_left_positive(tmp_path):
    d = CD.Dumper(str(tmp_path), 10 ** 9); d.k = 1                       # no png on these frames
    ctl = SimpleNamespace(dbg=dict(conf=1.0), lane=None, tracker=None)
    for i, yaw in enumerate((170.0, 179.0, -179.0, -170.0)):           # CARLA yaw clockwise +, crossing +-180
        d.frame(i * 0.05, None, ctl, 0.0, 0.0, 5.0, 0.0, 0.0, 0.3, 0.0, 0.0, gt_yaw=yaw)
        d.k = 1
    d.f.close()
    rows = list(csv.DictReader(open(os.path.join(str(tmp_path), "frames.csv"), encoding="utf-8")))
    assert [float(r["gt_yaw_deg"]) for r in rows] == [-170.0, -179.0, -181.0, -190.0]


def test_planner_never_reads_gt_yaw():
    src = open(os.path.join(os.path.dirname(CD.__file__), "..", "road_vision", "control", "planner.py"), encoding="utf-8").read()
    assert "gt_yaw" not in src
