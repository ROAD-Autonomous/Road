"""M0 evaluation: 2 s-ahead position error (FDE@2s; also @1 s / @3 s) of the waypoint head vs constant-velocity
straight extrapolation, on (a) the holdout_r36 HOLD/TURN junction frames (vision-driver runs, GT future from the source
frames.csv: train/wp/data.py) and (b) the whole held-out test runs of the split (expert, route_ppt), split by GT
in_junction and |e| > 1 m. PASS (NEXT_ARCH 5.4): median junction FDE@2s of the head <= 50 % of constant velocity.
Offline, CARLA 미검증.
  python -m train.wp.evaluate runs/m0_waypoint/r18 --json runs/m0_waypoint/r18/eval.json"""
import argparse, json, os, sys
import numpy as np
import torch
from train.wp import model as M, traj as TJ
from train.wp.dataset import WPFrames
from train.wp.train import predict

KS = {"1s": 1, "2s": 3, "3s": 5}


def stat(e):
    e = np.asarray(e, float)
    return dict(n=int(len(e)), median=None if not len(e) else round(float(np.median(e)), 3),
                p90=None if not len(e) else round(float(np.percentile(e, 90)), 3))


def score(fr, mu):
    y = np.array([f["wp"] for f in fr], float); v = np.array([f["v"] for f in fr], float)
    cv = np.stack([TJ.cv_straight(x) for x in v]) if len(v) else np.zeros((0, TJ.K, 2))
    out = {}
    for name, k in KS.items():
        m = np.isfinite(y[:, k]).all(-1)
        out[name] = dict(head=stat(np.hypot(*(mu[m, k] - y[m, k]).T)), cv=stat(np.hypot(*(cv[m, k] - y[m, k]).T)))
    m = np.isfinite(y[:, 3]).all(-1)                     # 2 s error split: along (forward) / across (LEFT) the bus axis
    out["2s_split"] = {nm: dict(lon=stat(np.abs(p[m, 3, 0] - y[m, 3, 0])), lat=stat(np.abs(p[m, 3, 1] - y[m, 3, 1])))
                       for nm, p in (("head", mu), ("cv", cv))}
    return out


def verdict(s):
    h, c = s["2s"]["head"]["median"], s["2s"]["cv"]["median"]
    if h is None or c is None:
        return dict(pass_=None, ratio=None)
    r = h / c if c > 0 else float("inf")
    return dict(pass_=bool(h <= 0.5 * c), ratio=round(r, 3))


@torch.no_grad()
def seg_iou(net, fr, ck, dev, amp, bs):
    """HYBRID: agreement of the aux heads (sigmoid > 0.5) with the YOLOP targets: pooled IoU over all frames (sum of
    intersections / sum of unions) and per-frame IoU median / p10 (frames where target or prediction is non-empty)."""
    L = torch.utils.data.DataLoader(WPFrames(fr, ck["spec"], aux_dir=ck["aux_dir"]), bs, num_workers=2)
    net.eval(); I = np.zeros(2); U = np.zeros(2); per = [[], []]; n_ok = 0
    for x, v, c, _, ts, da, ll, ok in L:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            net(x.to(dev), v.to(dev), M.onehot(c.to(dev)), ts.to(dev))
        p = (net.seg_logits.float() > 0).cpu().numpy()
        t = np.stack([da.numpy(), ll.numpy()], 1).astype(bool); okk = ok.numpy().astype(bool); n_ok += int(okk.sum())
        for k in range(2):
            i = (p[okk, k] & t[okk, k]).reshape(int(okk.sum()), -1).sum(1); u = (p[okk, k] | t[okk, k]).reshape(int(okk.sum()), -1).sum(1)
            I[k] += i.sum(); U[k] += u.sum(); per[k] += [a / b for a, b in zip(i, u) if b > 0]
    out = dict(frames=n_ok)
    for k, nm in enumerate(("drivable", "lane_line")):
        out[nm] = dict(iou_pooled=round(float(I[k] / max(U[k], 1)), 4),
                       iou_frame_median=round(float(np.median(per[k])), 4) if per[k] else None,
                       iou_frame_p10=round(float(np.percentile(per[k], 10)), 4) if per[k] else None, n=len(per[k]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--json", required=True)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    amp = dev.type == "cuda"
    sp = json.load(open(os.path.join(a.run, "split.json"))); idx = json.load(open(sp["index"]))
    ck = torch.load(os.path.join(a.run, "best.pt"), map_location="cpu")
    net = M.WPHead(ck["spec"]["input_hw"], False, stop_input=ck.get("stop_input", False),
                   cv_residual=ck.get("cv_residual", False), speed_head=ck.get("speed_head", False),
                   aux_seg=ck.get("aux_seg", False)); net.load_state_dict(ck["state"]); net.to(dev)
    run = lambda fr: predict(net, torch.utils.data.DataLoader(WPFrames(fr, ck["spec"]), a.bs, num_workers=2), dev, amp)[0]
    res = dict(epoch=ck["epoch"], val=ck["val"])
    ho = idx["holdout"]; mu_h = run(ho)
    moving = np.array([f["v"] > 0.5 for f in ho])
    res["holdout_junction"] = dict(all=score(ho, mu_h), moving_v_gt_0p5=score([f for f, m in zip(ho, moving) if m], mu_h[moving]),
                                   stopped=score([f for f, m in zip(ho, moving) if not m], mu_h[~moving]),
                                   cmd_counts={c: sum(f["cmd"] == i for f in ho) for i, c in enumerate(TJ.CMDS)},
                                   frames=len(ho))
    res["holdout_junction"]["verdict"] = verdict(res["holdout_junction"]["all"])
    te_runs = set(sp["test"]); te = [f for f in idx["rec"] if f["run"] in te_runs]
    mu_t = run(te)
    J = np.array([f["in_junction"] for f in te], bool); E = np.array([abs(f["e"]) > 1.0 for f in te], bool)
    MV = np.array([f["v"] > 0.5 for f in te], bool)
    sub = lambda m: score([f for f, k in zip(te, m) if k], mu_t[m])
    res["test_runs"] = dict(runs=sorted(te_runs), frames=len(te), all=score(te, mu_t), junction=sub(J), non_junction=sub(~J),
                            e_gt_1m=sub(E), junction_moving=sub(J & MV), junction_stopped=sub(J & ~MV),
                            non_junction_moving=sub(~J & MV), non_junction_stopped=sub(~J & ~MV), moving=sub(MV))
    grp = lambda r: r.split("_")[-1] if r.split("_")[-1].startswith("s") else "full"
    res["test_runs"]["by_group_moving"] = {g: dict(junction_moving=sub(np.array([grp(f["run"]) == g for f in te]) & J & MV),
                                                   moving=sub(np.array([grp(f["run"]) == g for f in te]) & MV))
                                           for g in sorted({grp(r) for r in te_runs})}
    res["test_runs"]["moving_verdict"] = verdict(res["test_runs"]["moving"])
    res["test_runs"]["junction_verdict"] = verdict(res["test_runs"]["junction"])
    res["test_runs"]["junction_moving_verdict"] = verdict(res["test_runs"]["junction_moving"])
    res["test_runs"]["junction_stopped_verdict"] = verdict(res["test_runs"]["junction_stopped"])
    if ck.get("aux_seg"):
        res["test_runs"]["aux_iou"] = seg_iou(net, te, ck, dev, amp, a.bs)
    res["stop_input"] = bool(ck.get("stop_input", False)); res["cv_residual"] = bool(ck.get("cv_residual", False)); res["speed_head"] = bool(ck.get("speed_head", False)); res["seed"] = ck.get("seed")
    # per-frame holdout dump (t, ctl, v, GT / head / cv at 2 s)
    res["holdout_frames"] = [dict(run=f["run"][:24], t=f["t"], ctl=f["ctl"], v=round(f["v"], 2), cmd=TJ.CMDS[f["cmd"]],
                                  gt2=None if not np.isfinite(f["wp"][3]).all() else [round(x, 2) for x in f["wp"][3]],
                                  head2=[round(float(x), 2) for x in mu_h[i, 3]], cv2=[round(f["v"] * 2.0, 2), 0.0])
                             for i, f in enumerate(ho)]
    json.dump(res, open(a.json, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "holdout_frames"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
