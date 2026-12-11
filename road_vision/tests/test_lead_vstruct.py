"""R8-6c lead_vstruct: only a flat-latched track (>= 20 frames of median score < 0.12) is dropped as lead, and never
inside VS_ZMIN + v^2/(2 VS_A). An unlatched low score keeps the track (s6 ON s500: a real car scored 0.0 at 24-34 m)."""
import os, sys
from collections import deque
from types import SimpleNamespace
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from road_vision import config as C
from road_vision.perception import tracker as T

def _lead(Z, n_calls, v=7.5, score=0.0):
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, lead_vstruct=True)
    tk = T.Tracker(); tk.v_ego = v
    t = SimpleNamespace(confirmed=True, Hs=deque(), Z=Z, Vs=deque([score] * 10, maxlen=10))
    tk.tracks = [t]
    out = None
    for _ in range(n_calls):
        out = tk.lead()
    return out is t

def test_unlatched_flat_score_keeps_lead():
    assert _lead(30.0, T.VS_FLAT_LATCH - 1)

def test_latched_flat_far_track_dropped():
    assert not _lead(35.0, T.VS_FLAT_LATCH)

def test_latched_flat_track_kept_inside_stopping_range():
    z_keep = T.VS_ZMIN + 7.5 ** 2 / (2 * T.VS_A)
    assert _lead(z_keep - 0.5, T.VS_FLAT_LATCH + 5)

def test_upright_score_never_dropped():
    assert _lead(35.0, 40, score=0.5)
