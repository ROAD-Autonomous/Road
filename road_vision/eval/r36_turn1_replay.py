"""R36 item 4 evidence + offline check: the R35 g2 turn1_L reps (route_ppt s 119-245, 10 x F31+NH+nh_label_floor then
10 x F31+NH; per-rep dump_*_frames.csv) replayed open loop through road_vision/perception/junction_detect.py and
road_vision/nav/commands.py on the logged columns (fs_dr10 of the previous frame, lane_conf, v, nh_s odometry s,
lane_change, nav_lc, jpsi_deg, jn_state). Per rep: the logged L take, the R35 replay (must equal the log), the manoeuvre at
the take (heading and lateral change since the bus's own lane-change start, d_R(10) before / at the take), and the
nh_lc_comp replay (lane-frame cue, D_TURN_COMP) with the implied turn start vs the route turn start.
Open loop: after an early take the logged trajectory is the early-HOLD one, so later comp takes in those reps are on frames
the comp run would not have produced. Offline / CARLA 미검증.
  python -m eval.r36_turn1_replay reports/carla_laptop/r35/data/g2 [--json out.json]"""
import argparse, csv, glob, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from road_vision.perception import junction_detect as JD
from road_vision.nav import commands as NQ, route_label as RL
from eval.nav_r33_eval import f, lc_comp_series

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def route_turn_starts():
    """GT route turn starts in label s (route s - LEAD_FULL), route_ppt (scoring only)."""
    from carla_bridge import adapter as A
    from eval import carla_route as CR
    from eval.carla_segment import LEAD_FULL
    rf = os.path.join(ROOT, "carla_bridge", "route_ppt.json")
    pts_xy, _, _ = CR.load_ppt(rf)
    pts, n = CR.loop_points(pts_xy, 1, LEAD_FULL); r = A.RouteFrame(pts); s0 = float(r.s[n])
    return [(round(a - s0, 1), k) for a, _, k, _ in CR.route_turns(r)]


def replay(R, lab, comp, floor):
    s = np.array([f(r["nh_s"]) if f(r["nh_s"]) is not None else np.nan for r in R])
    ok = ~np.isnan(s); R = [r for r, k in zip(R, ok) if k]; s = s[ok]
    jd, q = JD.JunctionDetector(), NQ.CommandQueue(lab)
    q.label_floor = floor
    if comp:
        q.d_turn = NQ.D_TURN_COMP
    q.anchor(s[0], 0.0, leg=sum(1 for st in lab["stops"] if st["s_m"] < s[0] - 5))
    C = lc_comp_series(R, s) if comp else None
    ev = []
    for i, r in enumerate(R):
        d10 = f(R[i - 1].get("fs_dr10")) if i else None
        on, rise = jd.step(f(r.get("v")) or 0.0, d10, f(r.get("lane_conf")) or 0.0, None if C is None else C[i])
        n = len(q.taken)
        q.step(s[i] - s[0], rise, on)
        if len(q.taken) > n:
            c = q.cmds[q.taken[-1][0]]
            ev.append(dict(cmd=c["cmd"], s=round(float(s[i]), 1), d0=round(q.active["d0"], 1),
                           turn_start=round(float(s[i]) + q.active["d0"], 1), i=i))
    return ev


def manoeuvre(R, take_i):
    """Heading / lateral change since the bus's own lane-change start up to the take frame (GT, evidence only)."""
    sh = next((i for i in range(take_i, 0, -1) if R[i].get("lane_change") == "SHIFT" and R[i - 1].get("lane_change") != "SHIFT"), None)
    if sh is None or R[take_i].get("lane_change") == "IDLE":
        return dict(during_own_lane_change=False)
    g = lambda i, k: f(R[i].get(k))
    v0 = g(sh, "v") or 0.0
    return dict(during_own_lane_change=True, shift_start_s=g(sh, "nh_s"), v_shift=round(v0, 2),
                Ls=round(float(np.clip(v0 * 3.5, 12, 30)), 1), jn_at_shift=R[sh].get("jn_state"),
                dyaw_deg=round(g(take_i, "gt_yaw_deg") - g(sh, "gt_yaw_deg"), 1),
                dlat_m=round(g(take_i, "gt_lat_m") - g(sh, "gt_lat_m"), 2),
                d10_shift=g(sh - 1, "fs_dr10"), d10_take=g(take_i - 1, "fs_dr10"),
                x_tan_dyaw=round(10.0 * math.tan(math.radians(g(take_i, "gt_yaw_deg") - g(sh, "gt_yaw_deg"))), 2))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("dir"); ap.add_argument("--json")
    a = ap.parse_args(argv)
    lab = RL.load(os.path.join(ROOT, "routes", "route_ppt.yaml"))
    tl = next(c for g in lab["legs"] for c in g["junctions"] if c["cmd"] == "L")
    ts = min((t for t, k in route_turn_starts() if k == "left" and tl["s_in_m"] - 5 <= t <= tl["s_out_m"] + 5),
             key=lambda t: abs(t - tl["s_in_m"]))
    files = sorted(glob.glob(os.path.join(a.dir, "dump_*_frames.csv")))
    out = dict(L_s_in=tl["s_in_m"], route_turn_start=ts, reps=[])
    for k, p in enumerate(files):
        R = [r for r in csv.DictReader(open(p, encoding="utf-8")) if f(r.get("nh_s")) is not None]
        floor = k < 10                                          # g2: first 10 dumps F31+NH+floor, last 10 F31+NH
        logged = [(r["nh_ev"], f(r["nh_s"])) for r in R if r.get("nh_ev") in ("take", "take_lvl")]
        L_log = logged[1] if len(logged) > 1 else None
        r35 = [e for e in replay(R, lab, False, floor) if e["cmd"] == "L"]
        r36 = [e for e in replay(R, lab, True, True) if e["cmd"] == "L"]
        rep = dict(rep=("F" if floor else "P") + str(k % 10 + 1), file=os.path.basename(p), logged_L=L_log,
                   r35_replay_L=r35[0] if r35 else None, r36_comp_floor_L=r36[0] if r36 else None)
        if r35 and r35[0]["s"] < tl["s_in_m"]:
            rep["at_r35_take"] = manoeuvre(R, r35[0]["i"])
        for key in ("r35_replay_L", "r36_comp_floor_L"):
            if rep[key]:
                rep[key]["turn_start_err"] = round(rep[key]["turn_start"] - ts, 1); rep[key].pop("i", None)
        out["reps"].append(rep)
    early = [r for r in out["reps"] if r["r35_replay_L"] and r["r35_replay_L"]["s"] < tl["s_in_m"] - 8]
    out["summary"] = dict(
        r35_early_takes=len(early),
        r35_early_during_own_lane_change=sum(1 for r in early if r.get("at_r35_take", {}).get("during_own_lane_change")),
        r35_early_dyaw_deg=[min(r["at_r35_take"]["dyaw_deg"] for r in early), max(r["at_r35_take"]["dyaw_deg"] for r in early)] if early else None,
        r35_early_dlat_m=[min(r["at_r35_take"]["dlat_m"] for r in early), max(r["at_r35_take"]["dlat_m"] for r in early)] if early else None,
        r36_takes_before_s_in_minus_8=sum(1 for r in out["reps"] if r["r36_comp_floor_L"] and r["r36_comp_floor_L"]["s"] < tl["s_in_m"] - 8),
        r36_no_take=sum(1 for r in out["reps"] if not r["r36_comp_floor_L"]),
        r36_take_s=[min(r["r36_comp_floor_L"]["s"] for r in out["reps"] if r["r36_comp_floor_L"]),
                    max(r["r36_comp_floor_L"]["s"] for r in out["reps"] if r["r36_comp_floor_L"])],
        r36_turn_start_err=[min(r["r36_comp_floor_L"]["turn_start_err"] for r in out["reps"] if r["r36_comp_floor_L"]),
                            max(r["r36_comp_floor_L"]["turn_start_err"] for r in out["reps"] if r["r36_comp_floor_L"])],
        replay_matches_log=all((r["logged_L"] is None) == (r["r35_replay_L"] is None) or r["logged_L"][0] == "take_lvl"
                               for r in out["reps"]))
    print("| rep | logged L | R35 replay L (turn start err) | at R35 take: dyaw / dlat since own shift start, d_R(10) | R36 comp L (turn start err) |")
    print("|---|---|---|---|---|")
    for r in out["reps"]:
        m = r.get("at_r35_take") or {}
        mm = (f"{m['dyaw_deg']:+.1f} deg / {m['dlat_m']:+.2f} m, {m['d10_shift']} -> {m['d10_take']} m"
              if m.get("during_own_lane_change") else "-")
        e5, e6 = r["r35_replay_L"], r["r36_comp_floor_L"]
        print(f"| {r['rep']} | {r['logged_L']} | {'-' if not e5 else str(e5['s']) + ' (' + format(e5['turn_start_err'], '+.1f') + ')'} | "
              f"{mm} | {'-' if not e6 else str(e6['s']) + ' (' + format(e6['turn_start_err'], '+.1f') + ')'} |")
    print(json.dumps(out["summary"], indent=1), f"\nL s_in {tl['s_in_m']}, route turn start (label s) {ts}")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return out


if __name__ == "__main__":
    main()
