"""R14: junction driving on a nav turn hint, lane-line band / ridge checks, speed fixes, stuck abort.
Kinematic replay + fake_carla only (CARLA 미검증)."""
import math
import numpy as np
import cv2
import pytest
from road_vision import config as C
from road_vision.control import pure_pursuit, junction as J
from road_vision.perception import lane as LN
from road_vision.perception import distance as D
from eval import kin_replay as KR
from eval import carla_route as CR
from carla_bridge import adapter as A
from carla_bridge import config as K
from tests import fake_carla


def test_route_ppt_turn_hints_are_the_two_left_junction_turns():
    pts, _, _ = CR.load_ppt()
    rp, n_lead = CR.loop_points(pts, 1, 53.0)
    turns = CR.route_turns(A.RouteFrame(rp))
    assert [k for *_, k, _ in turns] == ["left", "left"]
    assert [round(a - n_lead) for a, *_ in turns] == pytest.approx([127, 553], abs=3)   # R13 run: first junction = left
    h = CR.TurnHints(turns, 0.0)
    assert h.step(0.0, 0.05) is None                                # > 60 m ahead: no hint yet
    h.s_est = turns[0][0] - 30.0
    q = h.step(0.0, 0.05)
    assert q["kind"] == "left" and q["d_m"] == pytest.approx(30.0)
    h.s_est = turns[0][1] + 10.0
    assert h.step(0.0, 0.05) is None or h.k == 1                    # past the first turn: the next one


def drive_junction(use_j, R, kind="left", turn=82.0, v=4.0, odo_err=1.03, curb=-4.0, tau=0.3, dt=0.05):
    """Straight 60 m, junction turn (R, turn deg), straight 80 m. From 30 m before the turn start to 12 m after its
    end the lane fit is the R13 curb lock (true fit shifted `curb` m, conf 1.0). Returns (max |e| in the junction,
    max |e| from 30 m after the turn)."""
    L, sg = C.WHEELBASE, (1 if kind == "left" else -1)
    l0, arc = 60.0, math.radians(turn) * R
    P = KR.path_from_kappa(np.array([0, l0, l0 + 1e-3, l0 + arc, l0 + arc + 1e-3, l0 + arc + 80]),
                           np.array([0, 0, sg / R, sg / R, 0, 0]))
    x = y = psi = delta = odo = jpsi = st_prev = 0.0; i = 0; jn = J.Junction(); out = []
    while True:
        e, i = KR.lateral(P, x, y, i)
        cx, cy = x + C.CAM_FWD * math.cos(psi), y + C.CAM_FWD * math.sin(psi)
        _, ic = KR.lateral(P, cx, cy, i)
        if ic >= len(P) - 350:
            break
        s_front = i * 0.1 + C.CAM_FWD
        fit = KR.camera_fit(P, cx, cy, psi, ic)
        if fit is not None and l0 - 30 <= s_front <= l0 + arc + 12:
            fit = fit + np.array([0, 0, curb])
        d = l0 - (odo * odo_err + C.CAM_FWD)
        hint = dict(kind=kind, d_m=d) if -arc - 5 < d <= 60 else None
        kap = None
        if use_j:
            jpsi += v * math.tan(st_prev) / L * dt
            kap, _ = jn.update(hint, fit, 1.0, jpsi, odo)
        cmd = math.atan(L * kap) if kap is not None else (pure_pursuit.steer(fit, v) if fit is not None else 0.0)
        delta += (cmd - delta) * (1 - math.exp(-dt / tau)) if tau > 0 else cmd - delta
        st_prev = cmd
        out.append((i * 0.1, e))
        x += v * math.cos(psi) * dt; y += v * math.sin(psi) * dt; psi += v * math.tan(delta) / L * dt; odo += v * dt
    a = np.array(out)
    return (float(np.abs(a[(a[:, 0] > l0 - 30) & (a[:, 0] <= l0 + arc + 30), 1]).max()),
            float(np.abs(a[a[:, 0] > l0 + arc + 30, 1]).max()))


@pytest.mark.parametrize("kind,R", [("left", 15.0), ("left", 18.0), ("right", 12.0), ("right", 14.0)])
def test_junction_mode_beats_curb_lock(kind, R):
    base = drive_junction(False, R, kind)
    jn = drive_junction(True, R, kind)
    assert base[0] > 3.5                                            # curb lock pulls the bus ~4 m off (R13 t 28-40 s)
    assert jn[0] < base[0] - 1.0 and jn[1] < 0.8                    # junction mode: smaller excursion, back on the lane


def test_junction_states_and_brief_glitch_returns_to_lane():
    jn = J.Junction(); good = np.array([0.0, 0.0, 0.1]); bad = np.array([0.0, 0.0, -4.0])
    assert jn.update(None, bad, 1.0, 0.0, 0.0) == (None, None)       # no hint: lane fit as before (sim behaviour)
    k, vcap = jn.update(dict(kind="left", d_m=35.0), bad, 1.0, 0.0, 1.0)
    assert jn.state == "HOLD" and k == pytest.approx(0.0) and vcap == pytest.approx(J.v_turn("left"))
    for n in range(J.REACQ_N):
        jn.update(dict(kind="left", d_m=34.0 - n), good, 1.0, 0.0, 2.0 + n)
    assert jn.state == "LANE"                                       # a brief bad fit 30 m before the junction
    jn.update(dict(kind="right", d_m=-C.CAM_FWD - 0.1), bad, 1.0, 0.0, 10.0)
    k, _ = jn.update(dict(kind="right", d_m=-C.CAM_FWD - 0.2), bad, 1.0, 0.0, 10.1)
    assert jn.state == "TURN" and k == pytest.approx(-1.0 / J.R_TURN["right"])


def test_lane_band_rejects_curb_fits():
    assert LN.band_ok(np.array([0.0, 0.0, 1.8]), 0) and LN.band_ok(np.array([0.0, 0.0, -1.7]), 1)
    assert not LN.band_ok(np.array([0.0, 0.0, -1.7]), 0)            # left band line on the right side
    assert not LN.band_ok(np.array([0.0, 0.0, -7.5]), 1)            # sidewalk border 7.5 m right
    assert not LN.band_ok(np.array([0.0, 0.6, -3.0]), 1)            # diagonal across the junction
    assert not LN.band_ok(np.array([0.08, 0.0, 1.8]), 0)            # curled corner arc (R 6 m)


def test_ridge_keeps_paint_rejects_curb_step():
    img = np.full((C.IMG_H, C.IMG_W, 3), 90, np.uint8)
    pl = np.array([D.ground_to_pixel(X, 1.75) for X in (6.0, 30.0)])
    pr = np.array([D.ground_to_pixel(X, w) for X in (6.0, 30.0) for w in (-1.75,)])
    for X0, X1 in ((6.0, 8.0), (10.0, 13.0), (16.0, 20.0), (24.0, 29.0)):   # dashed white line 0.15 m wide, LEFT
        poly = [D.ground_to_pixel(X, Y) for X, Y in ((X0, 1.675), (X1, 1.675), (X1, 1.825), (X0, 1.825))]
        cv2.fillPoly(img, [np.int32(poly)], (230, 230, 230))
    curb = [D.ground_to_pixel(X, Y) for X, Y in ((6.0, -1.75), (30.0, -1.75), (30.0, -6.0), (6.0, -6.0))]
    cv2.fillPoly(img, [np.int32(curb)], (200, 200, 200))           # bright sidewalk from 1.75 m right: a step edge
    LN._mm[0] = None
    r = LN.ridge_bev(img)
    cl, _ = D.metres_to_bev(0, 1.75); cr, _ = D.metres_to_bev(0, -1.75); row = int(D.metres_to_bev(7.0, 0)[1])
    assert r[row, int(cl) - 2: int(cl) + 3].any()                   # paint line kept
    assert not r[:, int(cr) - 3: int(cr) + 4].any()                 # curb step rejected along its whole length


def test_carla_opts_r14():
    assert K.CARLA_OPTS["junction"] and K.CARLA_OPTS["lane_band"] and K.CARLA_OPTS["lane_ridge"] and K.CARLA_OPTS["occ_ff_skip"]
    assert not any(C.OPTS_DEFAULT[k] for k in ("junction", "lane_band", "lane_ridge", "occ_ff_skip"))   # sim defaults OFF
    assert C.OPTS_DEFAULT["ped_young_wait"] is True


def test_stop_manager_is_idle_at_the_start_stop():
    """R13 CARLA speed issue (2): the bus starts AT BusStop5 (stop1 = lap end), the first stop is stop2 ~200 m on."""
    pts, stops, dwell = CR.load_ppt()
    rp, n_lead = CR.loop_points(pts, 1, 53.0)
    r = A.RouteFrame(rp)
    sm = CR.StopManager(CR.stop_route_s(r, stops, 1, n_lead), r.s[n_lead] + 6.0, dwell)
    assert sm.stops[0][0] == "stop2" and sm.hint() > 150.0
    assert all(sm.step(None, 8.0, 0.05, k * 0.05) is None for k in range(200))   # 80 m of driving: no cap
    assert sm.state == "DRIVE"


def test_occ_ff_skip_does_not_cap_accel_far_from_occluder(monkeypatch):
    """R13 CARLA t 5.5-14 s: accel exactly 0.0 at 2.4-2.9 m/s while an occluder was held (gated feed-forward 0.0)."""
    from road_vision.control.planner import Controller
    import road_vision.control.planner as PL
    for skip in (False, True):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, occ_ff_skip=skip)
        ctl = Controller(10.0)
        ctl.occ_d = 30.0                                             # held occluder far ahead: profile not reached
        monkeypatch.setattr(PL, "detect_peds_occluders", lambda *a, **k: ([], []))
        img = np.full((C.IMG_H, C.IMG_W, 3), 90, np.uint8)
        _, accel = ctl.step(img, 2.6)
        if skip:
            assert accel > 0.1
        else:
            assert accel <= 0.0
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)


def test_stuck_abort_on_fake_carla(monkeypatch):
    from eval import carla_run as R
    monkeypatch.setattr(fake_carla, "FAKE_THR_A", 0.0)               # throttle does nothing: the bus stands still
    monkeypatch.setattr(R, "PRE_T_MAX", 1.0)
    sc = R.lane_only(); sc["max_t"] = 40.0
    client = fake_carla.Client(); world = client.get_world()
    r = R.run_row(client, world, fake_carla, sc)
    assert r["aborted"] and r["aborted"].startswith("stuck") and not r["route_complete"]
    assert 9.9 <= r["sim_time_s"] < 11.0


def test_planner_junction_steers_on_the_hint():
    from road_vision.control.planner import Controller
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, junction=True)
    ctl = Controller(10.0)
    img = np.full((C.IMG_H, C.IMG_W, 3), 90, np.uint8)              # no lane lines at all
    ctl.nav_turn = dict(kind="left", d_m=-C.CAM_FWD - 1.0)
    steer = [ctl.step(img, 4.0)[0] for _ in range(3)][-1]
    assert ctl.dbg["junction"] == "TURN" and steer == pytest.approx(math.atan(C.WHEELBASE / J.R_TURN["left"]))
    assert ctl.dbg["v_src"] in ("junction", "lane_lost", "curve")
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)


def test_lane_mem_ld_min_reverted_but_settable():
    """R14-6: Ld_min 10.5 reverted on CARLA rows (a04d932 route_ppt worse); the option still works for a later A/B."""
    from carla_bridge import config as K
    from road_vision.control.planner import Controller
    assert "lane_mem_ld_min" not in K.CARLA_OPTS and "lane_mem_ld_min" not in C.OPTS_DEFAULT
    img = np.full((C.IMG_H, C.IMG_W, 3), 90, np.uint8)
    for extra, want in ((dict(), 11.0), (dict(lane_mem_ld_min=10.5), 10.5)):
        C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, **extra, lane_mem=True)
        ctl = Controller(10.0); ctl.step(img, 4.0)
        assert ctl.lmem.ld_min == want
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
