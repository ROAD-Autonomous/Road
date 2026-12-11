"""R33 offline (open loop): the vision intersection detector (road_vision/perception/junction_detect.py) and the route
label command queue (road_vision/nav/commands.py) replayed on logged CARLA frames (R27-R31 *_frames.csv).
GT for scoring only: intersection passes from Town10HD.xodr (carla_bridge/make_route_labels.junction_passes, unrounded),
turn starts from eval.carla_route.route_turns. Frame route s = odometry (sum v dt) anchored once at stop2's t_stop:
s(t_stop) = label-frame s of stop2 - d_left (R32's nav_r32_eval anchored route9 runs 85 m off; fixed here).
The logged runs were driven by the OLD hint controller, so this is detection on real frames, not a closed-loop result.
  python -m eval.nav_r33_eval [--xodr PATH]"""
import argparse, ast, csv, glob, json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATS = ("r27/data/*route9*", "r28/data/*", "r29/data/*", "r30/data/*", "r31/data/*")
LEAD, LAG = 25.0, 0.0          # a detection matches a pass when s_in - 25 <= s_det <= s_out


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def gt(name, xodr):
    from carla_bridge import adapter as A, make_route_labels as M
    from eval import carla_route as CR
    from eval.carla_segment import LEAD_FULL
    rf = os.path.join(ROOT, "carla_bridge", name + ".json")
    d = json.load(open(rf, encoding="utf-8"))
    P = np.asarray(d["points"], float); s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    jp = M.junction_passes(P, s, M.junction_roads(xodr))
    pts_xy, stops_cfg, _ = CR.load_ppt(rf)
    pts, n = CR.loop_points(pts_xy, 1, LEAD_FULL); r = A.RouteFrame(pts); s0 = float(r.s[n])
    stop_s = {k: v - s0 for k, v in CR.stop_route_s(r, stops_cfg, 1, n, CR.stop_order(rf))}
    turn_start = [(a - s0, k) for a, _, k, _ in CR.route_turns(r)]
    return jp, stop_s, turn_start


def load(fn, stop2_s):
    R = list(csv.DictReader(open(fn)))
    js = json.load(open(fn.replace("_frames.csv", ".json")))["results"][0]
    stops = js["stops"] if isinstance(js["stops"], list) else ast.literal_eval(js["stops"])
    st = [x for x in stops if x["id"] == "stop2" and x.get("t_stop") is not None]
    if not st:
        return None
    t = np.array([float(r["t"]) for r in R]); v = np.array([f(r["v"]) or 0.0 for r in R])
    s = np.r_[0.0, np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t))]
    s += (stop2_s - (st[0].get("d_left_m") or 0.0)) - np.interp(st[0]["t_stop"], t, s)
    return R, t, v, s


def lc_comp_series(R, s):
    """R36: LcComp inputs rebuilt from the logged columns: lane_change state, the LaneChange cosine ramp (Ls from v at the
    shift start, side from nav_lc), jpsi_deg (odometry yaw), junction state."""
    import math
    from road_vision.perception.junction_detect import LcComp
    from road_vision.control import lane_change as LCm
    from road_vision import config as Cfg
    c, out, s0, ls, sg, prev = LcComp(), [], 0.0, LCm.LS_MIN, 1.0, "IDLE"
    for i, r in enumerate(R):
        lc = r.get("lane_change") or "IDLE"
        if lc == "SHIFT" and prev != "SHIFT":
            s0 = s[i]; ls = float(np.clip((f(r.get("v")) or 0.0) * LCm.LC_T, LCm.LS_MIN, LCm.LS_MAX))
            sg = -1.0 if (r.get("nav_lc") or "").startswith("right") else 1.0
        prev = lc
        off = (sg * Cfg.LANE_W * 0.5 * (1.0 - math.cos(math.pi * min((s[i] - s0) / ls, 1.0))) if lc == "SHIFT"
               else sg * Cfg.LANE_W if lc == "SETTLE" else 0.0)
        jp = f(r.get("jpsi_deg"))
        out.append(c.step(lc, off, None if jp is None else math.radians(jp), r.get("jn_state") or r.get("junction")))
    return out


def detections(R, v, lc_mask=False, s=None):
    """lc_mask: R35 offline what-if, not a runtime opt: no detector update while the logged lane_change state is SHIFT /
    SETTLE. Dropped: turn start - route turn start median +3.8 -> +16.2 m (the rise before most turns is the lane change).
    s (R36): odometry route s per frame -> the nh_lc_comp lane-frame cue (junction_detect.LcComp)."""
    from road_vision.perception.junction_detect import JunctionDetector
    det, rise, on = JunctionDetector(), [], []
    C = None if s is None else lc_comp_series(R, s)
    for i, r in enumerate(R):
        d10 = next((f(r.get(k)) for k in ("fs_dr10", "lr_d10", "fs_dr10c") if r.get(k) not in (None, "")), None)
        vm = 0.0 if lc_mask and r.get("lane_change") in ("SHIFT", "SETTLE") else v[i]
        o, ri = det.step(vm, d10, f(r.get("lane_conf")) or 0.0, None if C is None else C[i])
        rise.append(ri); on.append(o)
    return np.array(rise), np.array(on)


def turn_start_err(L, s, rise, on, tstart, floor, d_turn=None):
    """R35: hinted turn start (take s + d0) - GT route turn start, per taken L/R command, label floor off / on.
    d_turn (R36): the queue's detection -> turn start distance (None = commands.D_TURN)."""
    from road_vision.nav import commands as NQ
    q = NQ.CommandQueue(L); q.label_floor = floor
    if d_turn is not None:
        q.d_turn = d_turn
    q.anchor(s[0], 0.0, leg=sum(1 for st in L["stops"] if st["s_m"] < s[0] - 5))
    out = []
    for i in range(len(s)):
        n = len(q.taken)
        q.step(s[i] - s[0], bool(rise[i]), bool(on[i]))
        if len(q.taken) > n:
            c = q.cmds[q.taken[-1][0]]
            ts = min((a for a, _ in tstart if c["s_in"] - 5 <= a <= c["s_out"] + 5), default=None, key=lambda a: abs(a - c["s_in"]))
            if c["cmd"] != "S" and ts is not None:
                out.append(s[i] + q.active["d0"] - ts)
    return out


def run(xodr):
    from road_vision.nav import route_label as RL, commands as NQ
    G = {n: gt(n, xodr) for n in ("route_ppt", "route9")}
    L = {n: RL.load(os.path.join(ROOT, "routes", n + ".yaml")) for n in G}
    tot = dict(passes=0, tp=0, fp=0, turns=0, right=0, wrong=0, missed=0, ign=0, runs=0, km=0.0)
    lead, dturn, per = [], [], []
    terr = {(fl, m): [] for fl in (False, True) for m in (False, True)}
    comp = dict(lead=[], dturn=[], tp=0, fp=0, terr={False: [], True: []})   # R36 nh_lc_comp (+ D_TURN_COMP)
    for pat in PATS:
        for fn in sorted(glob.glob(os.path.join(ROOT, "reports", "carla_laptop", pat + "_frames.csv"))):
            name = "route9" if "route9" in fn else "route_ppt"
            jp, stop_s, tstart = G[name]
            x = load(fn, stop_s["stop2"])
            if x is None:
                continue
            R, t, v, s = x
            rise, on = detections(R, v)
            rm, om = detections(R, v, lc_mask=True)          # R35: lane-change mask tried and dropped (offline only)
            for fl, m in terr:
                terr[(fl, m)] += turn_start_err(L[name], s, *((rm, om) if m else (rise, on)), tstart, fl)
            rc, oc = detections(R, v, s=s)                   # R36: lane-frame cue during the bus's own lane change
            for fl in (False, True):
                comp["terr"][fl] += turn_start_err(L[name], s, rc, oc, tstart, fl, NQ.D_TURN_COMP)
            evc, usedc = s[rc], set()
            for p in [p for p in jp if p["s_out"] <= s[-1] and p["s_in"] >= s[0]]:
                m = [e for e in evc if p["s_in"] - LEAD <= e <= p["s_out"] + LAG]
                if m:
                    comp["tp"] += 1; usedc.update(m); comp["lead"].append(m[0] - p["s_in"])
                    ts = min((a for a, _ in tstart if p["s_in"] - 5 <= a <= p["s_out"] + 5), default=None,
                             key=lambda a: abs(a - p["s_in"])) if p["cmd"] != "S" else None
                    if ts is not None:
                        comp["dturn"].append(ts - m[0])
            comp["fp"] += len([e for e in evc if e not in usedc])
            ev = s[rise]; send = s[-1]
            tot["runs"] += 1; tot["km"] += (s[-1] - s[0]) / 1000.0
            ps = [p for p in jp if p["s_out"] <= send and p["s_in"] >= s[0]]
            used = set()
            for p in ps:
                m = [e for e in ev if p["s_in"] - LEAD <= e <= p["s_out"] + LAG]
                tot["passes"] += 1
                if m:
                    tot["tp"] += 1; used.update(m); lead.append(m[0] - p["s_in"])
                    if p["cmd"] != "S":
                        ts = min((a for a, _ in tstart if p["s_in"] - 5 <= a <= p["s_out"] + 5), default=None,
                                 key=lambda a: abs(a - p["s_in"]))
                        if ts is not None:
                            dturn.append(ts - m[0])
            tot["fp"] += len([e for e in ev if e not in used])
            # command queue replay: anchor once at the first frame (like the harness handover), odometry = s
            q = NQ.CommandQueue(L[name]); q.anchor(s[0], 0.0, leg=sum(1 for st in L[name]["stops"] if st["s_m"] < s[0] - 5))
            for i in range(len(s)):
                q.step(s[i] - s[0], bool(rise[i]))
            tl = [(q.cmds[k], sd) for k, sd in q.taken]
            for p in ps:
                tot["turns"] += p["cmd"] != "S"
                hit = [c for c, sd in tl if p["s_in"] - LEAD <= sd <= p["s_out"] + LAG]
                ok = bool(hit) and hit[0]["cmd"] == p["cmd"] and abs(hit[0]["s_in"] - p["s_in"]) <= 5.0
                tot["right"] += ok; tot["wrong"] += bool(hit) and not ok
            tot["missed"] += len([k for k in q.missed if q.cmds[k]["s_out"] <= send]); tot["ign"] += q.ignored
            per.append((os.path.relpath(fn, ROOT), len(ps), sum(1 for p in ps if any(p["s_in"] - LEAD <= e <= p["s_out"] for e in ev)),
                        len(ev)))
    run.terr, run.comp = terr, comp
    return tot, lead, dturn, per


def q(a):
    return (f"median {np.median(a):+.1f} m (p10 {np.percentile(a, 10):+.1f}, p90 {np.percentile(a, 90):+.1f}, n {len(a)})"
            if len(a) else "-")


if __name__ == "__main__":
    from carla_bridge.make_route_labels import XODR
    ap = argparse.ArgumentParser(); ap.add_argument("--xodr", default=XODR)
    a = ap.parse_args()
    from road_vision.nav import commands as NQ
    tot, lead, dturn, per = run(a.xodr)
    print("| run | passes | detected | rises |\n|---|---|---|---|")
    for r in per:
        print(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} |")
    P, T = tot["passes"], tot["tp"]
    print(f"runs {tot['runs']}, {tot['km']:.2f} km driven; intersection passes {P}: recall {T}/{P} = {100 * T / max(P, 1):.0f}%; "
          f"rises {T + tot['fp']}: precision {100 * T / max(T + tot['fp'], 1):.0f}% (false {tot['fp']}, "
          f"{tot['fp'] / max(tot['km'], 1e-6):.1f} per km)")
    print(f"detection - intersection entry {q(lead)}; turn start - detection {q(dturn)}")
    for (fl, m), e in run.terr.items():
        e = np.array(e)
        print(f"R35 nh_label_floor={fl} lc_mask(what-if)={m}: hinted turn start - route turn start {q(e)}; |err| > 5 m {int((abs(e) > 5).sum())}/{len(e)}, "
              f"> 5 m early {int((e < -5).sum())}")
    c = run.comp
    print(f"R36 nh_lc_comp: recall {c['tp']}/{P}, false rises {c['fp']}; detection - intersection entry {q(c['lead'])}; "
          f"turn start - detection {q(c['dturn'])}")
    for fl, e in c["terr"].items():
        e = np.array(e)
        print(f"R36 nh_lc_comp + D_TURN_COMP {NQ.D_TURN_COMP:g} m, nh_label_floor={fl}: hinted turn start - route turn start "
              f"{q(e)}; |err| > 5 m {int((abs(e) > 5).sum())}/{len(e)}, > 5 m early {int((e < -5).sum())}")
    print(f"command queue (label windows): pass got its own command {tot['right']}/{P} = {100 * tot['right'] / max(P, 1):.0f}%, "
          f"wrong command at a pass {tot['wrong']}, commands dropped as missed {tot['missed']}, detections ignored (outside "
          f"every window) {tot['ign']}")
