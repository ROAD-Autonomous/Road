"""Camera track sequences, independent of simulator actors and model files."""
from types import SimpleNamespace
from road_vision import config as C
from road_vision.control.planner import Controller

OPTIONS = {**C.OPTS_DEFAULT, **C.PRESETS["hybrid_c_active"]}


def track(z, dz, key=1, misses=0):
    return SimpleNamespace(Z=z, dZ=dz, id=key, misses=misses)


def step(ctl, front=None, side=None, v=8., enabled=True):
    return ctl._traffic_acc(front, side, v, .05, dict(OPTIONS, traffic_preview=enabled))


def test_s8_sustained_brake_and_clear():
    ctl = Controller()
    for i in range(8):
        out = step(ctl, track(24., -.25*i))
    assert out[2] == "lead_brake" and out[0] < step(Controller(), track(24., -1.75))[0]
    assert step(ctl) == (None, None, None, False)
    assert step(ctl, track(22., 4.))[0] > 0


def test_relative_speed_from_ego_acceleration_is_not_lead_braking():
    ctl = Controller()
    for i in range(9):
        assert step(ctl, track(25., -.25*i), v=8.+.25*i)[2] == "follow"


def test_identity_change_or_miss_resets_trend():
    for next_track in [track(22., -3., 2), track(22., -3., misses=1)]:
        ctl = Controller()
        for i in range(5):
            step(ctl, track(22., -.3*i))
        assert step(ctl, next_track)[2] == "follow"


def test_s9_yield_then_release():
    ctl = Controller()
    side = track(20., -2.)
    a, target, reason, urgent = step(ctl, side=side)
    assert target is side and reason == "cut_in" and not urgent
    assert a < step(ctl, side=side, enabled=False)[0]
    assert step(ctl)[0] is None


def test_faster_merge_does_not_mask_hard_braking_front():
    front, side = track(13., -9.), track(11., 5., 2)
    a, target, reason, urgent = step(Controller(), front, side, 11.)
    assert target is front and urgent and a <= -5. and reason == "lead_brake"
    assert step(Controller(), front, side, 11., False)[1] is side


def test_no_false_emergency_for_opening_gap():
    assert step(Controller(), track(12., 4.))[3] is False
