"""M2 diagnosis: per-frame 2 s error of a trained waypoint head vs constant velocity on the split's test runs, and the
frames above a percentile of one subset grouped into contiguous events (run, time span, s span, speed, stop time, command,
GT / head / cv 2 s point). Uses GT in_junction only to pick the subset (scoring). Offline, CARLA 미검증.
  python -m train.wp.diag_errors runs/m1_waypoint/E_speed_stop_s0 --subset non_junction --pct 90 --json out.json"""
import argparse, json, os, sys
import numpy as np
import torch
from train.wp import model as M, traj as TJ
from train.wp.dataset import WPFrames
from train.wp.train import predict

SUBSETS = {"all": lambda f: True, "junction": lambda f: f["in_junction"], "non_junction": lambda f: not f["in_junction"],
           "moving": lambda f: f["v"] > 0.5, "non_junction_moving": lambda f: (not f["in_junction"]) and f["v"] > 0.5,
           "junction_moving": lambda f: f["in_junction"] and f["v"] > 0.5}


def events(rows, gap_s=0.5):
    """Contiguous (same run, t gap <= gap_s) runs of rows -> summary dicts."""
    out, cur = [], []
    for r in sorted(rows, key=lambda r: (r["run"], r["t"])):
        if cur and (r["run"] != cur[-1]["run"] or r["t"] - cur[-1]["t"] > gap_s):
            out.append(cur); cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    summ = []
    for ev in out:
        w = max(ev, key=lambda r: r["err_head"])
        summ.append(dict(run=ev[0]["run"], n=len(ev), t0=ev[0]["t"], t1=ev[-1]["t"], s0=ev[0]["s"], s1=ev[-1]["s"],
                         v_min=min(r["v"] for r in ev), v_max=max(r["v"] for r in ev),
                         t_stop_max=max(r["t_stop"] for r in ev), cmds=sorted({r["cmd"] for r in ev}),
                         err_head_max=w["err_head"], err_cv_at_worst=w["err_cv"], worst=w))
    return summ


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--json", required=True)
    ap.add_argument("--subset", default="non_junction", choices=sorted(SUBSETS)); ap.add_argument("--pct", type=float, default=90.0)
    ap.add_argument("--device", default="auto"); ap.add_argument("--bs", type=int, default=64)
    a = ap.parse_args(argv)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    sp = json.load(open(os.path.join(a.run, "split.json"))); idx = json.load(open(sp["index"]))
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location="cpu")
    net = M.WPHead(ck["spec"]["input_hw"], False, stop_input=ck.get("stop_input", False),
                   cv_residual=ck.get("cv_residual", False), speed_head=ck.get("speed_head", False))
    net.load_state_dict(ck["state"], strict=False); net.to(dev)
    te_runs = set(sp["test"]); te = [f for f in idx["rec"] if f["run"] in te_runs and np.isfinite(f["wp"][3]).all()]
    mu = predict(net, torch.utils.data.DataLoader(WPFrames(te, ck["spec"]), a.bs, num_workers=2), dev, dev.type == "cuda")[0]
    rows = []
    for f, m in zip(te, mu):
        g = np.asarray(f["wp"][3], float); cv = np.array([f["v"] * 2.0, 0.0])
        rows.append(dict(run=f["run"], t=f["t"], s=f["s"], v=round(f["v"], 2), t_stop=f.get("t_stop"), cmd=TJ.CMDS[f["cmd"]],
                         in_junction=f["in_junction"], ctl=f["ctl"], e=f["e"], psi=f["psi"], path=f["path"],
                         gt2=[round(float(x), 2) for x in g], head2=[round(float(x), 2) for x in m[3]], cv2=[round(float(x), 2) for x in cv],
                         gt_wp=[[round(float(x), 2) for x in p] for p in f["wp"]],
                         err_head=round(float(np.hypot(*(m[3] - g))), 3), err_cv=round(float(np.hypot(*(cv - g))), 3)))
    sub = [r for r, f in zip(rows, te) if SUBSETS[a.subset](f)]
    thr = float(np.percentile([r["err_head"] for r in sub], a.pct))
    hi = [r for r in sub if r["err_head"] >= thr]
    ev = sorted(events(hi), key=lambda e: -e["n"])
    out = dict(run=a.run, subset=a.subset, n=len(sub), pct=a.pct, threshold_m=round(thr, 3), n_above=len(hi),
               above_by_run={r: sum(1 for x in hi if x["run"] == r) for r in sorted({x["run"] for x in hi})},
               above_moving=sum(1 for x in hi if x["v"] > 0.5), above_stopped=sum(1 for x in hi if x["v"] <= 0.5),
               events=ev, frames=rows)
    json.dump(out, open(a.json, "w"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("frames",)} | dict(events=[{k: v for k, v in e.items() if k != "worst"} | dict(worst={k: e["worst"][k] for k in ("t", "s", "v", "t_stop", "cmd", "gt2", "head2", "cv2", "path")}) for e in ev[:25]]), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
