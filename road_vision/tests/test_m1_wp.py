"""M1: camera-detector command labels (train/wp/cmd_labels.py) with no s_in/s_out dependency, GT scoring kept apart
(train/wp/label_score.py), stop-state input of the waypoint head."""
import ast, math, os
import numpy as np
import pytest
from train.wp import cmd_labels as CL, traj as TJ

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABEL_BUILDER = ("train/wp/cmd_labels.py", "train/wp/traj.py", "train/wp/data.py", "train/wp/detector_cues.py")


def _names(path):
    tree = ast.parse(open(os.path.join(ROOT, path), encoding="utf-8").read())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(n.value)
        elif isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {a.name for a in n.names} | ({n.module} if getattr(n, "module", None) else set())
    return out


@pytest.mark.parametrize("path", LABEL_BUILDER)
def test_label_builder_never_reads_junction_distances_or_gt(path):
    """SeongYeol rule: labels use only stop order / positions, turn order and the camera detector."""
    names = _names(path)
    src = open(os.path.join(ROOT, path), encoding="utf-8").read()
    for bad in ("s_in_m", "s_out_m", "s_in", "s_out", "label_score", "in_junction_stretch", "junction_ahead_m"):
        assert bad not in names, (path, bad)
    code = "\n".join(l.split("#")[0] for l in src.splitlines())
    assert "s_in_m" not in code and "s_out_m" not in code
    if path == "train/wp/cmd_labels.py":                       # the builder does not touch the recorder GT junction keys
        for bad in ("in_junction", "ctl_junction", "cmd", "jt_opts"):
            assert f'"{bad}"' not in code and f"'{bad}'" not in code, bad


LEGS = [dict(to="stop2", stop_s=100.0, cmds=["S", "L"]), dict(to="stop3", stop_s=200.0, cmds=[]),
        dict(to="stop1", stop_s=300.0, cmds=["R"])]


def test_episodes_and_queue_full_lap():
    s = np.arange(0.0, 300.0, 1.0)
    on = np.zeros(len(s), bool); on[30:40] = True; on[60:70] = True; on[150:155] = True; on[250:260] = True
    assert CL.episodes(on) == [(30, 40), (60, 70), (150, 155), (250, 260)]
    cmd, ev = CL.label_run(s, on, LEGS, full_lap=True)
    C = lambda i: TJ.CMDS[cmd[i]]
    assert [C(i) for i in (0, 39, 40, 69, 70, 99)] == ["S", "S", "L", "L", "R", "R"]   # switch at the detector exit
    assert C(120) == "R" and C(160) == "R" and C(259) == "R"                               # empty leg -> next entry
    assert [e["kind"] for e in ev] == ["take", "take", "surplus", "take"] and ev[1]["cmd"] == "L"


def test_segment_back_alignment_and_unlabelled():
    s = np.arange(50.0, 150.0, 1.0)                           # starts mid leg 0, reaches leg 1 at s 100
    on = np.zeros(len(s), bool); on[10:20] = True              # one episode before the stop -> it was the last entry (L)
    cmd, _ = CL.label_run(s, on, LEGS, full_lap=False)
    assert TJ.CMDS[cmd[0]] == "L" and TJ.CMDS[cmd[25]] == "R"
    cmd2, _ = CL.label_run(np.arange(20.0, 90.0, 1.0), on[:70], LEGS, full_lap=False)
    assert all(c is None for c in cmd2)                         # never reaches a stop: queue state unknown -> no label


def test_detector_on_steps_twice_per_frame():
    rows = [dict(v=5.0, d10_yolop=7.5, d10_color=None, conf=1.0)] * 12 + [dict(v=5.0, d10_yolop=None, d10_color=3.0, conf=1.0)] * 30
    on = CL.detector_on(rows)
    assert not on[8] and on[10] and on[11]                     # N = 20 steps = 10 frames at 10 Hz
    assert on[12 + 18] and not on[12 + 21]                     # N_END = 40 quiet steps = 20 frames
    stopped = CL.detector_on([dict(v=0.0, d10_yolop=7.5, d10_color=None, conf=0.0)] * 30)
    assert not stopped.any()                                   # no update below V_MIN


def test_switch_table_cmd():
    legs = LEGS
    tab = CL.switch_table(legs, [[dict(kind="take", leg=0, entry=0, s_exit=40.0)], [dict(kind="take", leg=0, entry=0, s_exit=44.0)]])
    assert tab == {(0, 0): 42.0}
    assert TJ.CMDS[CL.cmd_from_table(legs, tab, 30.0)] == "S" and TJ.CMDS[CL.cmd_from_table(legs, tab, 50.0)] == "L"


def test_label_score_gt_reference():
    from train.wp import label_score as LS
    st = LS.stretches([50, 55, 60, 70, 80, 90, 112, 130, 150, 155, 157, 159], [1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0])
    assert st == [(50, 60), (112, 150)]
    ent = [(0, 0, "S", 100.0, 150.0), (0, 1, "L", 160.0, 210.0)]
    ex = LS.gt_exits(ent, st)
    assert ex == [150, None] and TJ.CMDS[LS.gt_cmd(ent, ex, 120.0)] == "S" and TJ.CMDS[LS.gt_cmd(ent, ex, 151.0)] == "L"


def test_stop_time():
    t = np.arange(0.0, 5.0, 1.0); v = np.array([3.0, 0.1, 0.0, 0.0, 2.0])
    assert TJ.stop_time(t, v).tolist() == [0.0, 0.0, 1.0, 2.0, 0.0]
