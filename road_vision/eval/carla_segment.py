"""R33 segment runner helpers for eval/carla_run.py (--start_s / --end_s / --reps / --jitter LAT,YAW).
Pure functions (no carla import) so they are unit-tested on the box: route window for a segment, spawn jitter, per-rep
pass/fail rows and the segment list derived from the route definitions. The raw frame recorder (--record) is
carla_bridge/recorder.py.
Route s here is always the FULL-LAP runtime route s of the normal route_ppt / route9 row (the s of stop_route_s and of
the frames.csv analyses): full lap = loop rotated to begin LEAD_FULL m before route point 0 (stop1)."""
import csv, math, os
import numpy as np

LEAD_FULL = 8.0 * 8.0 / 2.0 + 15.0 + 6.0     # preroll_m(v0 8) + ego_tmp_ext: route s of route point 0 in a full-lap row
BACK_M = 15.0                                # route kept behind the spawn (rear axle and the projection stay on it)
MARGIN_M = 30.0                              # route beyond end_s (so the projection never runs off the window)
LAT_FAIL = 1.75                              # m, max |gt_lat| (rear axle) above half a lane = fail (LANE state)
# R35: per-state gate (controller junction state). Passing CARLA full runs reach 2.3-2.8 m |gt_lat| inside turns
# (route s on the bus's own path differs from the lane centre line there; R32 ELON_ANALYSIS), so a turn is scored
# against a wider gate than lane following. A state missing here uses LAT_FAIL.
LAT_GATE = {"LANE": LAT_FAIL, "REACQ": 2.5, "HOLD": 3.0, "TURN": 3.0}
STATES = ("LANE", "HOLD", "TURN", "REACQ")
FIELDS = ["rep", "start_s", "end_s", "jit_lat_m", "jit_yaw_deg", "result", "reason", "t_s", "s_reached", "max_abs_gt_lat_m",
          "contact", "contact_detail", "stops_done"] + [f"max_lat_{k}" for k in STATES] + ["contact_ignored", "dump"]
T_LAUNCH = 2.5                               # s, R35: static events before this are launch artefacts (adapter.StaticContact)


def _closed(p):
    p = np.asarray(p, float)
    return p[:-1] if np.hypot(*(p[0] - p[-1])) < 0.5 else p


def segment_window(pts_xy, sgn, start_s, end_s, lead_full=LEAD_FULL, margin=MARGIN_M, back=0.0):
    """CARLA-frame (x, y, yaw_deg) points of a closed loop that begin at full-lap route s = start_s - back and run
    end_s - start_s + back + margin metres (wrapping the loop). Returns (pts, s0) with s0 = full-lap s of window point 0
    (<= start_s - back by less than one point spacing)."""
    start_s = start_s - back; end_s = end_s
    p = _closed(np.c_[np.asarray(pts_xy, float)[:, 0], sgn * np.asarray(pts_xy, float)[:, 1]])
    seg = np.hypot(*np.diff(np.r_[p, p[:1]], axis=0).T)
    cum = np.r_[0.0, np.cumsum(seg)]                     # cum[i] = loop s of point i, cum[-1] = lap length
    lap = float(cum[-1])
    sj = (start_s - lead_full) % lap
    i0 = int(np.searchsorted(cum, sj, side="right") - 1) % len(p)
    need = end_s - start_s + margin
    idx, acc, i = [i0], 0.0, i0
    while acc < need:
        acc += seg[i]; i = (i + 1) % len(p); idx.append(i)
    q = p[idx]
    dq = np.diff(q, axis=0); dq = np.r_[dq, dq[-1:]]
    yaw = np.degrees(np.arctan2(dq[:, 1], dq[:, 0]))
    s0 = start_s - (sj - cum[i0])
    return [(float(a), float(b), float(c)) for (a, b), c in zip(q, yaw)], float(s0)


def spawn_index(pts, s_rel):
    """Index of the window point at window distance s_rel (first point at or past it)."""
    q = np.array([p[:2] for p in pts]); c = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    return int(min(np.searchsorted(c, s_rel - 1e-6), len(q) - 1))


def jitter(rng, lat_m=0.5, yaw_deg=3.0):
    """Uniform spawn jitter (lateral m, + = left; yaw deg, + = left)."""
    return float(rng.uniform(-lat_m, lat_m)), float(rng.uniform(-yaw_deg, yaw_deg))


def parse_jitter(spec):
    """'0.5,3' -> (0.5, 3.0) (lateral m, yaw deg)."""
    lat, yaw = (float(x) for x in str(spec).split(","))
    if lat < 0 or yaw < 0:
        raise ValueError("jitter amplitudes must be >= 0")
    return lat, yaw


def jittered_pose(x, y, yaw_deg, dlat, dyaw):
    """CARLA is left-handed (y right, yaw clockwise from +x): left unit vector = (sin yaw, -cos yaw); a LEFT yaw
    change decreases the CARLA yaw."""
    a = math.radians(yaw_deg)
    return x + dlat * math.sin(a), y - dlat * math.cos(a), yaw_deg - dyaw


def lat_gate_fail(max_lat, by_state=None):
    """First state whose max |gt_lat| exceeds its LAT_GATE, as a reason string, or ''. by_state None (runs before R35):
    the single LAT_FAIL gate on max_lat."""
    if not by_state:
        return f"max |gt_lat| {max_lat:.2f} > {LAT_FAIL}" if max_lat > LAT_FAIL else ""
    for k, m in sorted(by_state.items(), key=lambda kv: -kv[1]):
        g = LAT_GATE.get(k, LAT_FAIL)
        if m > g:
            return f"max |gt_lat| {k} {m:.2f} > {g}"
    return ""


def static_counted(events, t_launch=T_LAUNCH):
    """(counted, ignored) static-contact events. Events flagged 'ignored' by the R35 scorer, and (for R32 logs, which
    have no flag) events at t < t_launch, are launch artefacts."""
    cnt, ign = [], []
    for e in events or []:
        (ign if e.get("ignored") or float(e["t"]) < t_launch else cnt).append(e)
    return cnt, ign


def rep_row(rep, start_s, end_s, jit, r, max_lat, reached_end, s_reached, by_state=None, dump=None):
    """Per-rep pass/fail row. Fail reasons in priority: contact, stuck/abort, timeout (end not reached), lateral.
    R35: contact = actor collision or a counted static event (launch artefacts left out, listed in contact_ignored);
    lateral = per-state gate (lat_gate_fail)."""
    cnt, ign = static_counted(r.get("static_contact"))
    actors = r.get("collision_actors") or []
    if r.get("static_contact") is None:                       # scorer off: trust the run's collision flag
        contact = bool(r.get("collision"))
    else:                                                     # (geometric contact is not split out: keep it if no
        contact = bool(actors) or bool(cnt) or (bool(r.get("collision")) and not actors and not cnt and not ign)
    detail = ";".join(actors) + (";static:" + ",".join(f"{e['kind']}@{e['t']}" for e in cnt) if cnt else "")
    lat_why = lat_gate_fail(max_lat, by_state)
    if contact:
        res, why = "fail", "contact"
    elif r.get("aborted"):
        res, why = "fail", str(r["aborted"]).split(":")[0]
    elif not reached_end:
        res, why = "fail", "timeout"
    elif lat_why:
        res, why = "fail", lat_why
    else:
        res, why = "pass", ""
    bs = by_state or {}
    return dict(rep=rep, start_s=start_s, end_s=end_s, jit_lat_m=round(jit[0], 3), jit_yaw_deg=round(jit[1], 2),
                result=res, reason=why, t_s=r.get("sim_time_s"), s_reached=round(s_reached, 1),
                max_abs_gt_lat_m=round(max_lat, 3), contact=int(contact), contact_detail=detail.strip(";"),
                stops_done=r.get("stops_done", 0), **{f"max_lat_{k}": bs.get(k, "") for k in STATES},
                contact_ignored=",".join(f"{e['kind']}@{e['t']}" for e in ign), dump=dump or "")


def rescore(r, start_s=None, end_s=None, rep=0):
    """R35: re-score one run_row result dict (a carla_*.json result or a per-rep JSON line of a chain log)."""
    sg = r.get("segment") or {}
    return rep_row(rep, sg.get("start_s", start_s), sg.get("end_s", end_s), tuple(sg.get("jit") or (0.0, 0.0)), r,
                   sg.get("max_abs_gt_lat_m") or 0.0, sg.get("reached_end", False), sg.get("s_reached") or 0.0,
                   by_state=sg.get("max_lat_by_state"), dump=r.get("dump"))


def write_rows(path, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)


def first_segments(route_turns_rt, bus_stop_zone=None, pre=60.0, post=40.0):
    """Segments (name, start_s, end_s) in full-lap route s: the bus-stop zone, then each turn from `pre` m before its
    start to `post` m after its end. route_turns_rt: [(s_start, s_end, kind, deg)] in full-lap route s."""
    out = [("busstop", *bus_stop_zone)] if bus_stop_zone else []
    for k, (a, b, kind, deg) in enumerate(route_turns_rt, 1):
        out.append((f"turn{k}_{kind[0].upper()}", round(max(0.0, a - pre), 1), round(b + post, 1)))
    return out


def route_segments(route_file, sgn=1):
    """Full-lap route turns and first segments of a route file (same polyline + lead as the run_row full lap)."""
    from carla_bridge import adapter as A
    from eval import carla_route as CR
    pts_xy = CR.load_ppt(route_file)[0]
    pts, _ = CR.loop_points(pts_xy, sgn, LEAD_FULL)
    turns = CR.route_turns(A.RouteFrame(pts))
    zone = (330.0, 420.0) if route_file.endswith("route_ppt.json") else None
    return turns, first_segments(turns, zone)


if __name__ == "__main__":
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "carla_bridge")
    for name in ("route_ppt", "route9"):
        turns, segs = route_segments(os.path.join(here, name + ".json"))
        print(name, "turns", [(round(a, 1), round(b, 1), k, d) for a, b, k, d in turns])
        print(name, "segments", segs)
