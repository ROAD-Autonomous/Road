"""M0 reconstruction checks on expert recorder runs (offline):
 (1) speed consistency: |camera-point displacement| / dt vs label v (pose from route_s + e + psi);
 (2) turn sign: heading change over each paired GT junction stretch vs its turn-order cmd (L must turn left);
 (3) holdout method check: the Frenet track (train/wp/traj.frenet_track, used for the r14z holdout frames) run on the
     same expert labels (v, e_rear, e_cam only, s at t0) vs the label poses: s drift and 2 s waypoint error.
  python -m train.wp.check data/rec_r34 --json runs/m0_waypoint/recon_check.json"""
import argparse, glob, json, math, os, sys
import numpy as np
from train.wp import traj as TJ
from train.wp import label_score as LS      # GT reference (scoring tool, may read s_in/s_out)


def q(a):
    a = np.asarray([x for x in a if np.isfinite(x)])
    return None if not len(a) else dict(n=int(len(a)), median=round(float(np.median(a)), 3), p90=round(float(np.percentile(a, 90)), 3),
                                        max=round(float(a.max()), 3))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("rec_root"); ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)
    res = dict(speed={}, turn_sign={}, frenet={})
    for row in TJ.ROUTES:
        rf, _ = TJ.route_frame(row); order = [(c, a_, b_) for _, _, c, a_, b_ in LS.gt_entries(row)]
        ds = sorted(d for d in (os.path.dirname(p) for p in glob.glob(os.path.join(a.rec_root, row + "_2*", "labels.jsonl"))))
        sp_err, signs, fr_ds, fr_wp = [], [], [], []
        for d in ds:
            L = sorted(TJ.load_labels(d), key=lambda x: x["t"])
            t = np.array([x["t"] for x in L]); v = np.array([x["v"] for x in L])
            ok = np.array([TJ.ok_label(x) for x in L])
            P = np.array([TJ.cam_pose(rf, x["route_s"], x["e_cam_m"], x["psi_rad"]) if o else (np.nan,) * 3 for x, o in zip(L, ok)])
            for i in range(len(L) - 1):
                if ok[i] and ok[i + 1] and 0 < t[i + 1] - t[i] < 0.15 and v[i] > 2.0:
                    sp_err.append(abs(math.hypot(*(P[i + 1, :2] - P[i, :2])) / (t[i + 1] - t[i]) - 0.5 * (v[i] + v[i + 1])))
            st = LS.stretches([x.get("route_s") for x in L], [x.get("in_junction") for x in L])
            s_arr = np.array([x["route_s"] for x in L])
            for c, s_in, s_out in order:
                for a_, b_ in st:
                    if a_ <= s_out + LS.PAIR_M and b_ >= s_in - LS.PAIR_M:
                        i0, i1 = int(np.argmin(np.abs(s_arr - a_))), int(np.argmin(np.abs(s_arr - b_)))
                        if ok[i0] and ok[i1]:
                            dh = -math.degrees(TJ.wrap(P[i1, 2] - P[i0, 2]))      # LEFT + (CARLA yaw clockwise)
                            signs.append(dict(cmd=c, dh_deg=round(dh, 1), run=os.path.basename(d)))
            if TJ.run_row(d) == row and json.load(open(os.path.join(d, "meta.json"))).get("segment") is None and ok.all():
                er = np.array([x["e_rear_m"] for x in L]); ec = np.array([x["e_cam_m"] for x in L])
                S, X, Y, H = TJ.frenet_track(rf, t, v, er, ec, L[0]["route_s"])
                fr_ds.append(dict(run=os.path.basename(d), s_end_err=round(float(S[-1] - s_arr[-1]), 2),
                                  s_max_abs=round(float(np.max(np.abs(S - s_arr))), 2), t_end=float(t[-1])))
                wl = TJ.future_wps(t, P[:, 0], P[:, 1], P[:, 2], ok)
                wf = TJ.future_wps(t, X, Y, H, np.ones(len(t), bool))
                fr_wp += list(np.hypot(*(wl[:, 3] - wf[:, 3]).T))
        res["speed"][row] = q(sp_err)
        res["turn_sign"][row] = dict(
            agree=sum((s["cmd"] == "L" and s["dh_deg"] > 30) or (s["cmd"] == "R" and s["dh_deg"] < -30) or (s["cmd"] == "S" and abs(s["dh_deg"]) < 30) for s in signs),
            n=len(signs), by_cmd={c: q([s["dh_deg"] for s in signs if s["cmd"] == c]) for c in TJ.CMDS})
        res["frenet"][row] = dict(runs=fr_ds, wp2s_err_m=q(fr_wp))
    json.dump(res, open(a.json, "w"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
