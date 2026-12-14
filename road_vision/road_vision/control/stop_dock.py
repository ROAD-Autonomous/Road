"""Pure-vision Bus-Stop Approach, Docking, DWELL, Departure, and Side-Vision Integration.

100% R1 Pure-Vision compliant (zero CARLA/sim/eval/GT imports).
Handles:
  - Imminent bus-stop docking range tracking (for stop_dock_tl_prio coordination with tl_fsm)
  - R7 stop-line gating (nav distance window, 3-frame ground consistency, jump gate)
  - S6 blocked-stop alternate target (box occupancy IPM)
  - S5 mirror + M2 StopGo + 3-camera DwellSideMonitor boarding & left-lane passing-vehicle safe departure
  - Polymorphic `side` input unpacking (None | legacy mirror np.ndarray | multi-cam dict)
"""
import numpy as np

from .. import config as C
from . import junction
from .stopgo import StopGo, path_blocked
from ..perception import mirror
from ..perception import side_vision
from ..perception.distance import ground_to_pixel
from ..perception.stop_box import box_occupancy, OCC_THR
from ..perception.stop_marker import detect_sign, detect_stop_line


NAV_TOL_REL, NAV_TOL_ABS = 0.18, 7.0    # R7 nav window: +-15% error + rounding + odometry margin
JUMP_TOL_ABS, JUMP_TOL_REL = 2.0, 0.10  # m, R7 planner jump gate
CONS_TOL = 0.6                          # m, R7 3-frame consistency
A_STOP = 1.0                            # m/s^2 bus-stop comfort decel, v = sqrt(2 a d)
D0_STOP = C.BLIND_Z + 1.0               # m, standstill gap behind S6 blocking car
DWELL_MIN_S, DEPART_CLEAR_S, VEH_CLEAR_S = 3.0, 1.0, 2.0  # S5 min dwell & clear windows


def parse_side_input(side):
    """Unpack Controller.step(..., side=...) cleanly without changing the R1-whitelisted signature.

    Accepts:
      - None -> (None, None, None)
      - np.ndarray -> legacy S5 mirror image: (side, None, None)
      - dict -> multi-camera dict with optional keys 'mirror', 'left', 'right'/'door':
                (mirror_bgr, left_bgr, door_bgr)
    """
    if side is None:
        return None, None, None
    if isinstance(side, dict):
        mir = side.get("mirror")
        left = side.get("left")
        if left is None:
            left = side.get("left_bgr")
        door = side.get("door")
        if door is None:
            door = side.get("right")
        if door is None:
            door = side.get("right_bgr")
        return mir, left, door
    return side, None, None


def create_dwell_monitor(every=4, clear_s=1.25, max_extra_s=2.5, size="192x320"):
    """Create a pure-vision DwellSideMonitor (3-cam unified right-wide + left-side)."""
    return side_vision.DwellSideMonitor(every=every, clear_s=clear_s, max_extra_s=max_extra_s, size=size)


def update_stop_dock_state(ctl, prev_sf, prev_sr, v, dt):
    """Pure-vision imminent bus-stop docking distance tracker (front/right shelter det or internal APPROACH).
    Suppressed for 10 m immediately after DWELL completion so departure applies downstream TL / RTOR rules."""
    if (ctl.odo - float(getattr(ctl, "_stop_dwell_odo", -1e9))) < 10.0:
        ctl._stop_dock_d = None
        ctl._stop_dock_age = 0.0
        return None
    cands = []
    if isinstance(prev_sr, dict) and prev_sr.get("dist_m") is not None:
        dr = float(prev_sr["dist_m"])
        if 0.0 <= dr <= 12.0:
            cands.append(dr)
    if isinstance(prev_sf, dict) and prev_sf.get("dist_m") is not None:
        df = float(prev_sf["dist_m"])
        if 0.0 <= df <= 15.0:
            cands.append(df)
    if ctl.state == "APPROACH" and ctl.stop_d is not None and 0.0 <= float(ctl.stop_d) <= 15.0:
        cands.append(float(ctl.stop_d))
    if cands:
        ctl._stop_dock_d = min(cands)
        ctl._stop_dock_age = 0.0
    elif getattr(ctl, "_stop_dock_d", None) is not None:
        ctl._stop_dock_d -= float(v) * float(dt)
        ctl._stop_dock_age = float(getattr(ctl, "_stop_dock_age", 0.0)) + float(dt)
        if ctl._stop_dock_age > 0.60 or ctl._stop_dock_d < -1.0 or ctl._stop_dock_d > 15.5:
            ctl._stop_dock_d = None
            ctl._stop_dock_age = 0.0
    return getattr(ctl, "_stop_dock_d", None)


def stop_lane_ok(ctl, yel_n_thr=3):
    """R16: the bus may stop at a route bus stop only in a validated lane."""
    if C.OPTS.get("wp_head") == "active":
        wp_last = getattr(ctl, "_wp_last", None)
        return wp_last is not None and abs(wp_last["steer"]) < 0.28
    if not junction.lane_valid(ctl.lane.center, ctl.lane.conf):
        return False
    if hasattr(ctl, "jn") and ctl.jn.state != "LANE":
        return False
    return getattr(ctl, "yel_n", 0) < yel_n_thr


def nav_expect(ctl):
    """R7: (expected distance to the stop = D_cmd - odometry since command, window half-width) or None."""
    if not C.OPTS.get("stop_nav_gate") or "stop_at_next_bus_stop" not in ctl.nav_dist:
        return None
    d_cmd = ctl.nav_dist["stop_at_next_bus_stop"]
    return d_cmd - (ctl.odo - ctl.nav_odo0), NAV_TOL_REL * d_cmd + NAV_TOL_ABS


def gate_line(ctl, line):
    """R7 gates on a stop-line candidate (y_b, Z): turn-by-turn distance window, 3-frame ground consistency."""
    o = C.OPTS
    exp = nav_expect(ctl)
    if line is not None and exp is not None and abs(line[1] - exp[0]) > exp[1]:
        line = None
    if o.get("stop_consist"):
        if line is None:
            ctl.line_hist.clear()
            return None
        ctl.line_hist.append((ctl.odo, line[1]))
        if len(ctl.line_hist) < 3:
            return None
        g = [od + z for od, z in ctl.line_hist]
        tol = CONS_TOL + line[1] ** 2 / (C.F * C.CAM_H)
        if max(g) - min(g) > tol:
            return None
    return line


def blend_line(ctl, z):
    """Blend a stop-line range into stop_d with optional R7 jump gate."""
    if ctl.stop_d is None:
        ctl.stop_d = z
        return
    if C.OPTS.get("stop_jump_gate") and abs(z - ctl.stop_d) > JUMP_TOL_ABS + JUMP_TOL_REL * ctl.stop_d:
        ctl.jump_hist.append((ctl.odo, z))
        g = [od + zz for od, zz in ctl.jump_hist]
        if len(g) == 3 and max(g) - min(g) <= CONS_TOL + z ** 2 / (C.F * C.CAM_H):
            ctl.stop_d = z
            ctl.jump_hist.clear()
        return
    ctl.jump_hist.clear()
    ctl.stop_d = 0.5 * ctl.stop_d + 0.5 * z


def stop_logic(ctl, img, v, dt, center, y_h, *, detect_sign_fn=detect_sign, detect_stop_line_fn=detect_stop_line):
    """Bus-stop approach state machine (sign, stop-line, S6 box occupancy, S-curve comfort feed-forward)."""
    sign = detect_sign_fn(img)
    line = a_ff = None
    if sign is not None and ctl.state == "CRUISE":
        ctl.state = "APPROACH"
    if ctl.state != "APPROACH":
        return sign, line, a_ff
    lc = (lambda Z: ground_to_pixel(Z, np.polyval(center, Z))[0]) if center is not None else None
    line = detect_stop_line_fn(img, lc, y_h)
    line = gate_line(ctl, line)
    if ctl.stop_d is not None:
        ctl.stop_d -= v * dt
    if C.OPTS["s6_alt"]:
        ob = ctl.box = box_occupancy(img, center)
        ok = ob is not None and ob["occ"] is not None and 6.5 < ob["Zs"] < 17.5
        if ok:
            ctl.box_hist.append(ob["occ"] > OCC_THR)
            ctl.box_occ = (min(ctl.box_occ[0], ob["occ"]), max(ctl.box_occ[1], ob["occ"]), ctl.box_occ[2] + 1)
            if not ctl.alt and sum(ctl.box_hist) >= 3:
                ctl.alt = True
            if ctl.alt and ob["Zo"] is not None:
                meas = ob["Zo"] - D0_STOP
                if ctl.stop_d is None or not getattr(ctl, "alt_meas", False):
                    ctl.stop_d, ctl.alt_meas = meas, True
                    ctl.alt_g = [meas + ctl.odo]
                elif abs(ctl.stop_d - meas) < 1.5:
                    if C.OPTS["alt_avg"]:
                        ctl.alt_g.append(meas + ctl.odo)
                        ctl.stop_d = float(np.mean(ctl.alt_g)) - ctl.odo
                    else:
                        ctl.stop_d = 0.5 * ctl.stop_d + 0.5 * meas
    if ctl.alt:
        line = None
    elif line is not None and line[1] > 5.5:
        blend_line(ctl, line[1])
    elif ctl.stop_d is None and sign is not None:
        ctl.stop_d = sign[1]
        exp = nav_expect(ctl)
        if exp is not None and abs(sign[1] - exp[0]) > exp[1]:
            ctl.stop_d = exp[0]
    if ctl.stop_d is not None:
        if ctl.stop_d <= v * v / (2.0 * A_STOP) + 0.5:
            a_ff = -v * v / (2.0 * max(ctl.stop_d, 0.05))
        if (ctl.stop_d < 0.05 or v < 0.05) and ctl.stop_d < 1.0:
            ctl.state = "STOPPED"
    return sign, line, a_ff


def stopgo_depart(ctl, dt, side=None):
    """M2 OPTS stopgo departure gated by front path + mirror + optional 3-cam DwellSideMonitor."""
    mir_bgr, left_bgr, door_bgr = parse_side_input(side)
    if getattr(ctl, "stopgo", None) is None:
        ctl.stopgo = StopGo()
        ctl.stopgo.step(0.0, 0.0, True, False)
    lead = ctl.tracker.lead()
    veh = [dict(Z=lead.Z)] if lead is not None else []
    peds = [dict(Z=t.Z, Y=t.Y) for t in ctl.peds.confirmed()]
    if C.OPTS.get("stopgo_yolo"):
        yv, yp = ctl._yolo_now()
        veh += yv
        peds += yp
    blocked, ctl.stopgo_why = path_blocked(veh, peds)
    if mir_bgr is not None:
        pax, veh_m = mirror.detect(mir_bgr)
        if pax or veh_m:
            blocked = True
            ctl.stopgo_why = ctl.stopgo_why + [("mirror", (len(pax), len(veh_m)))]
    if door_bgr is not None or left_bgr is not None:
        dmon = getattr(ctl, "_dwell_side_mon", None)
        if dmon is None:
            dmon = ctl._dwell_side_mon = create_dwell_monitor()
        veto, sinfo = dmon.step(door_bgr, left_bgr, dt, ctl.t_stopped, DWELL_MIN_S)
        ctl.dbg["side_vision"] = sinfo
        if veto:
            blocked = True
            ctl.stopgo_why = ctl.stopgo_why + [("side_vision", sinfo.get("veto_reason"))]
    if ctl.stopgo.step(dt, 0.0, True, blocked) == "GO":
        if getattr(ctl, "_dwell_side_mon", None) is not None:
            ctl._dwell_side_mon.reset()
        ctl.state, ctl.departed, ctl.stop_d, ctl.stopgo = "CRUISE", True, None, None
        ctl.commands = [c for c in ctl.commands if c not in ("stop_at_next_bus_stop", "depart_when_boarded")]


def depart_logic(ctl, side, dt):
    """S5 / M2 bus-stop departure state machine."""
    ctl.t_stopped += dt
    if C.OPTS.get("stopgo"):
        stopgo_depart(ctl, dt, side)
        return
    mir_bgr, left_bgr, door_bgr = parse_side_input(side)
    if (mir_bgr is None and left_bgr is None and door_bgr is None) or "depart_when_boarded" not in ctl.commands:
        return
    pax_n = veh_n = 0
    if mir_bgr is not None:
        pax, veh = mirror.detect(mir_bgr)
        pax_n += len(pax)
        veh_n += len(veh)
    if door_bgr is not None:
        p_on, p_boxes = side_vision.detect_door_passengers(door_bgr)
        if p_on:
            pax_n += len(p_boxes)
    if left_bgr is not None:
        l_on, l_boxes = side_vision.detect_left_passing_vehicles(left_bgr, mode="dwell")
        if l_on:
            veh_n += len(l_boxes)
    ctl.s5 = (pax_n, veh_n)
    ctl.clear_n = ctl.clear_n + 1 if (pax_n == 0 and veh_n == 0) else 0
    if veh_n > 0:
        ctl.veh_seen = True
    need = VEH_CLEAR_S if getattr(ctl, "veh_seen", False) else DEPART_CLEAR_S
    if ctl.t_stopped >= DWELL_MIN_S and ctl.clear_n * dt >= need:
        ctl.state, ctl.departed, ctl.stop_d = "CRUISE", True, None
        ctl.commands = [c for c in ctl.commands if c not in ("stop_at_next_bus_stop", "depart_when_boarded")]
