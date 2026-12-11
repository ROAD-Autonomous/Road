"""M2 offline check of control/stopgo.py on the recorded expert stops (rec_r34; offline, CARLA 미검증).
For every recorded stop at a stop position (stopgo.at_stop on route_s and the route's stop positions, v < STOP_V):
  arrival t_a       = first stopped frame inside the stop window,
  expert departure  = end of the last stopped frame inside the window (the bus then leaves it),
  rule departure    = the time StopGo turns GO when stepped on the recorded frames with the vision veto computed on
                      each frame's camera image (YOLO11n ego-lane vehicles / persons in the corridor via
                      perception/dl_detector.detect_all on the LaneDetector centre, or a straight centre when the lane is
                      lost; YOLOP drivable-area rows of the corridor).
Stops whose run ends before the bus departs are censored (counted, not timed). Never touches the waypoint head.
  python -m train.wp.stopgo_offline data/rec_r34 --out runs/m2_waypoint/stopgo --procs 6"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np

WARM_S = 3.0      # s of frames before arrival fed to the (stateful) lane detector


def stop_events(L, stops, sg):
    """L: labels sorted by t. -> [(i_arrive, i_last_stopped, censored)] per stop window visit with a stopped frame."""
    ins = [sg.at_stop(x.get("route_s"), stops) for x in L]
    out, i = [], 0
    while i < len(L):
        if ins[i]:
            j = i
            while j + 1 < len(L) and ins[j + 1]:
                j += 1
            st = [k for k in range(i, j + 1) if float(L[k]["v"]) < sg.STOP_V]
            if st:
                out.append((st[0], st[-1], st[-1] == len(L) - 1 or j == len(L) - 1))
            i = j + 1
        else:
            i += 1
    return out


def veto_frame(img, lane, yo):
    from road_vision import config as C
    from road_vision.control import stopgo as SG
    from road_vision.perception.dl_detector import detect_all
    center, conf, _ = lane.detect(img, [])
    c = np.asarray(center, float) if center is not None else np.zeros(3)
    vd, peds, _ = detect_all(img, c, C.CY, None)
    pp = [dict(Z=p["Z"], Y=p["Y"] - float(np.polyval(c, p["Z"]))) for p in peds]
    blocked, why = SG.path_blocked(vd, pp, yo.drivable(img))
    return blocked, why, center is not None


def run_one(d):
    import cv2
    from train.wp import traj as TJ
    from road_vision.control import stopgo as SG
    from road_vision.perception.lane import LaneDetector
    from road_vision.perception.yolop import YOLOP
    row = TJ.run_row(d); name = os.path.basename(os.path.normpath(d))
    stops = [g["stop_s"] for g in TJ.route_legs(row)]
    L = sorted(TJ.load_labels(d), key=lambda x: x["t"])
    t = np.array([x["t"] for x in L], float)
    res, yo = [], None
    for ia, il, cens in stop_events(L, stops, SG):
        yo = yo or YOLOP(threads=1)
        lane = LaneDetector()
        for k in range(int(np.searchsorted(t, t[ia] - WARM_S)), ia):
            img = cv2.imread(os.path.join(d, "rgb", f"{int(L[k]['n']):06d}.jpg"))
            if img is not None:
                lane.detect(img, [])
        sg, t_go, frames, last = SG.StopGo(), None, [], None
        k = ia
        end = il if cens else min(len(L) - 1, il + 1)
        while k <= end or (t_go is None and k < len(L) and SG.at_stop(L[k].get("route_s"), stops)):
            img = cv2.imread(os.path.join(d, "rgb", f"{int(L[k]['n']):06d}.jpg"))
            blocked, why, lane_ok = veto_frame(img, lane, yo) if img is not None else (False, [("no_image", None)], False)
            dt = 0.0 if last is None else t[k] - last; last = t[k]
            state = sg.step(dt, float(L[k]["v"]) if k == ia else 0.0, True, blocked)
            frames.append(dict(n=int(L[k]["n"]), t=round(t[k], 2), v=round(float(L[k]["v"]), 2), blocked=blocked, why=why, lane_ok=lane_ok, state=state))
            if state == "GO" and t_go is None:
                t_go = t[k]
            k += 1
        s_a = L[ia]["route_s"]; k_stop = int(np.argmin([abs(s_a - x) for x in stops]))
        res.append(dict(run=name, row=row, stop=TJ.route_legs(row)[k_stop]["to"], s_arrive=round(s_a, 1),
                        ds_to_stop=round(s_a - stops[k_stop], 1), t_arrive=round(t[ia], 2), t_expert_depart=None if cens else round(t[il], 2),
                        expert_dwell=None if cens else round(t[il] - t[ia], 2), censored=bool(cens),
                        t_rule_depart=None if t_go is None else round(t_go, 2),
                        rule_minus_expert=None if (cens or t_go is None) else round(t_go - t[il], 2),
                        frames_checked=len(frames), frames_vetoed=sum(f["blocked"] for f in frames),
                        veto_kinds=sorted({w[0] for f in frames for w in f["why"]}), lane_lost=sum(not f["lane_ok"] for f in frames),
                        frames=frames))
    return name, res


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("rec_root"); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--rows", default="route9,route_ppt")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True); os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("DET_THREADS", "1")
    pre = tuple(r + "_" for r in a.rows.split(","))
    runs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.rec_root, "*", "labels.jsonl"))
                  if os.path.basename(os.path.dirname(p)).startswith(pre))
    t0, ev = time.time(), []
    with Pool(a.procs) as pool:
        for name, res in pool.imap_unordered(run_one, runs):
            ev += res; print(name, len(res), f"{time.time() - t0:.0f} s", flush=True)
    ev.sort(key=lambda e: (e["run"], e["t_arrive"]))
    timed = [e["rule_minus_expert"] for e in ev if e["rule_minus_expert"] is not None]
    st = lambda x: dict(n=len(x), median=round(float(np.median(x)), 2) if x else None, p90=round(float(np.percentile(x, 90)), 2) if x else None,
                        abs_median=round(float(np.median(np.abs(x))), 2) if x else None, abs_p90=round(float(np.percentile(np.abs(x), 90)), 2) if x else None)
    dw = [e["expert_dwell"] for e in ev if e["expert_dwell"] is not None]
    summ = dict(runs=len(runs), stops=len(ev), censored=sum(e["censored"] for e in ev),
                rule_departed=sum(e["t_rule_depart"] is not None for e in ev), rule_minus_expert_s=st(timed),
                within_1s=sum(abs(x) <= 1.0 for x in timed), expert_dwell_s=st(dw),
                frames_checked=sum(e["frames_checked"] for e in ev), frames_vetoed=sum(e["frames_vetoed"] for e in ev),
                stops_with_a_veto=sum(e["frames_vetoed"] > 0 for e in ev),
                veto_frames_by_kind={k: sum(1 for e in ev for f in e["frames"] if any(w[0] == k for w in f["why"]))
                                     for k in ("vehicle", "person", "drivable", "no_image")},
                lane_lost_frames=sum(e["lane_lost"] for e in ev),
                rule=dict(dwell_s=__import__("road_vision.control.stopgo", fromlist=["x"]).DWELL_S))
    num = lambda o: o.item() if hasattr(o, "item") else str(o)
    json.dump(dict(summary=summ, events=ev), open(os.path.join(a.out, "stopgo_offline.json"), "w"), default=num)
    print(json.dumps(summ, indent=1, default=num))
    for e in ev:
        print(json.dumps({k: v for k, v in e.items() if k != "frames"}, default=num))
    return 0


if __name__ == "__main__":
    sys.exit(main())
