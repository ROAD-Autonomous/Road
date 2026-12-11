"""M0/M1 data: rec_r34 recorder runs -> waypoint frames (train/wp/traj.py) with camera-detector command labels
(train/wp/cmd_labels.py, cues from train/wp/detector_cues.py), holdout_r36 junction frames -> GT 2 s futures from the
source frames.csv (vision-driver runs; no route_s in their labels). Offline, CARLA 미검증.
  python -m train.wp.data data/rec_r34 --cues runs/m1_waypoint/cues --holdout data/holdout_r36/rec_from_index \
      --src data/holdout_r36_src --out runs/m1_waypoint/index.json --labels runs/m1_waypoint/labels.json"""
import argparse, glob, json, os, sys
import numpy as np
from train.wp import traj as TJ

# Holdout runs with HOLD/TURN frames (the 77-frame set): source frames.csv (20 Hz) and how to get the GT track.
#  r14z dumps: route_ppt full laps of the R14 vision driver; no world yaw in frames.csv -> Frenet track from GT lateral
#    (rear axle + camera) and speed, camera s at t=0 = S0_FULL_LAP (full-lap rows start the recorder there; rec_r34
#    full laps: route_s[0] 52.6-52.9).
#  r28 w28_r1: route9 R28 run (after stop3, PROGRESS r28) -> dead reckoning on GT world yaw + speed.
S0_FULL_LAP = 52.9
HOLD_SRC = {
    "r14z-dump_noridge": dict(csv="r14z/dump_noridge/frames.csv", row="route_ppt", mode="frenet", s_cam0=S0_FULL_LAP),
    "r14z-dump_route_ppt": dict(csv="r14z/dump_route_ppt/frames.csv", row="route_ppt", mode="frenet", s_cam0=S0_FULL_LAP),
    "r28-win-w28_r1": dict(csv="r28/win/w28_r1/frames.csv", row="route9", mode="yaw", after_stop="stop3"),
}
JUNCTION_CTL = ("HOLD", "TURN")


def rec_runs(root):
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "*", "labels.jsonl")))


def build_rec(root, cue_dir, repo=TJ.REPO):
    from train.wp import cmd_labels as CL
    runs = rec_runs(root)
    by_row, skipped = {}, {}
    for d in runs:
        row = TJ.run_row(d)
        if row not in TJ.ROUTES:
            skipped[os.path.basename(d)] = f"row {row}: no route geometry file pairing (route_gen seeds 51-53; only gen_s1 json on the Spark, run->seed not in meta)"
            continue
        by_row.setdefault(row, []).append(d)
    frames, info, dump = [], dict(skipped=skipped, rows={}), {}
    for row, ds in by_row.items():
        rf, s_pt0 = TJ.route_frame(row, repo); legs = TJ.route_legs(row, repo)
        n0, n_unl, evs = len(frames), 0, []
        for d in ds:
            L = sorted(TJ.load_labels(d), key=lambda x: x["t"])
            full = json.load(open(os.path.join(d, "meta.json"))).get("segment") is None
            cmd_of, ev, _ = CL.run_labels(d, cue_dir, legs, L, full)
            evs.append(ev); n_unl += sum(1 for c in cmd_of.values() if c is None)
            dump[os.path.basename(d)] = dict(cmd={str(k): v for k, v in cmd_of.items()}, events=ev, full_lap=full)
            frames += TJ.reconstruct_run(d, rf, cmd_of)
        tab = CL.switch_table(legs, evs)
        info["rows"][row] = dict(runs=len(ds), frames=len(frames) - n0, frames_no_cmd_label=n_unl, s_pt0=round(s_pt0, 2),
                                 legs=[(g["to"], round(g["stop_s"], 1), g["cmds"]) for g in legs],
                                 switch_table={f"{k[0]}.{k[1]}": round(v, 1) for k, v in sorted(tab.items())})
    return frames, info, dump


def leg_first_cmd(row, after_stop, repo=TJ.REPO):
    """Turn order + stop order only: first junction command of the leg that starts at after_stop."""
    from road_vision.nav import route_label as RL
    lab = RL.load(os.path.join(repo, TJ.ROUTES[row][1]))
    legs = lab["legs"]; ids = [l["to"] for l in legs]
    k = (ids.index(after_stop) + 1) % len(legs)
    for q in range(len(legs)):
        js = legs[(k + q) % len(legs)]["junctions"]
        if js:
            return TJ.CMDS.index(js[0]["cmd"])
    raise ValueError("no junction in the turn order")


def build_holdout(hold_root, src_root, repo=TJ.REPO, rec_info=None):
    from train.wp import cmd_labels as CL
    out, info = [], {}
    for d in sorted(glob.glob(os.path.join(hold_root, "*", "labels.jsonl"))):
        d = os.path.dirname(d); name = os.path.basename(d)
        key = next((k for k in HOLD_SRC if name.startswith(k)), None)
        labs = TJ.load_labels(d)
        J = [L for L in labs if L.get("ctl_junction") in JUNCTION_CTL and L.get("e_cam_m") is not None
             and abs(L["e_cam_m"]) <= TJ.E_MAX and abs(L.get("psi_rad") or 0.0) <= TJ.PSI_MAX]
        if not J:
            continue
        if key is None:
            raise SystemExit(f"holdout run {name} has junction frames but no HOLD_SRC entry")
        cfg = HOLD_SRC[key]; F = TJ.read_frames_csv(os.path.join(src_root, cfg["csv"]))
        t = F["t"]
        if cfg["mode"] == "frenet":
            rf, _ = TJ.route_frame(cfg["row"], repo)
            S, X, Y, H = TJ.frenet_track(rf, t, F["v"], F["gt_lat_m"], F["gt_lat_cam_m"], cfg["s_cam0"])
            legs = TJ.route_legs(cfg["row"], repo)               # detector switch table of the expert runs of this route
            tab = {tuple(int(x) for x in k.split(".")): v
                   for k, v in (rec_info or {}).get("rows", {}).get(cfg["row"], {}).get("switch_table", {}).items()}
        else:
            X, Y, H = TJ.dead_reckon(t, F["v"], F["gt_yaw_deg"]); S = None
            c_leg = leg_first_cmd(cfg["row"], cfg["after_stop"], repo)
        n_ok = 0
        ts = TJ.stop_time(t, F["v"])
        for L in J:
            wp = TJ.wp_at(t, X, Y, H, L["t"])
            i = int(np.argmin(np.abs(t - L["t"])))
            cmd = CL.cmd_from_table(legs, tab, S[i]) if S is not None else c_leg
            out.append(dict(path=os.path.join(d, "rgb", f"{int(L['n']):06d}.jpg"), run=name, row=cfg["row"], t=L["t"],
                            v=float(L["v"]), t_stop=round(float(ts[i]), 2), e=L["e_cam_m"], psi=L["psi_rad"], s=None if S is None else round(float(S[i]), 2),
                            ctl=L["ctl_junction"], cmd=cmd, wp=wp.tolist(), src_mode=cfg["mode"]))
            n_ok += bool(np.isfinite(wp[3]).all())
        info[name] = dict(junction_frames=len(J), with_2s_future=n_ok, mode=cfg["mode"], csv=cfg["csv"])
    return out, info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("rec_root"); ap.add_argument("--cues", required=True)
    ap.add_argument("--holdout", required=True); ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--labels", required=True)
    a = ap.parse_args(argv)
    fr, info, dump = build_rec(a.rec_root, a.cues)
    json.dump(dict(runs=dump), open(a.labels, "w"))
    ho, hinfo = build_holdout(a.holdout, a.src, rec_info=info)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(rec=fr, holdout=ho, info=dict(rec=info, holdout=hinfo)), open(a.out, "w"))
    wp = np.array([f["wp"] for f in fr], float)
    print(json.dumps(dict(rec_frames=len(fr), rec_frames_2s=int(np.isfinite(wp[:, 3]).all(-1).sum()),
                          cmd_counts={c: sum(f["cmd"] == i for f in fr) for i, c in enumerate(TJ.CMDS)},
                          holdout_frames=len(ho), info=dict(rec=info, holdout=hinfo)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
