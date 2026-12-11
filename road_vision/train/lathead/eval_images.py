"""R35 offline image-level gate for the learned lateral head (tests/replay_set cannot replay images): runs the exported
ONNX on recorder frames (onnxruntime CPU, the runtime path) and scores e / psi / W against the recorder labels on
held-out runs, per controller junction state, and on route windows (default route_ppt s 401-406 = the R32 bus-stop
widening where 8/20 reps lane-locked, and 330-420 = the whole bus-stop segment). Baselines: e = 0, psi = 0, W = the
training mean (spec w_train_mean). Offline / open-loop / CARLA 미검증.
  python -m train.lathead.eval_images runs/lathead_r18/lathead.onnx --split runs/lathead_r18/split.json --side test
  python -m train.lathead.eval_images models/lathead.onnx --runs data/rec_r34_holdout"""
import argparse, json, math, os, sys
import numpy as np
import cv2
from road_vision.perception.lathead import LatHead, preprocess
from train.lathead import dataset as D

WINDOWS = ("route_ppt:401:406", "route_ppt:330:420")
# R36: errors binned by the GT |e_cam| (the R35 test set was lane-centred: predict-0 median 0.10 m) and the off-centre subset
E_BINS = (0.0, 0.5, 1.0, 2.0, 4.0, 5.0)
E_OFF = 1.0


def predict(head, frames, bs=64):
    mu, sd = [], []
    for i in range(0, len(frames), bs):
        x = np.stack([preprocess(cv2.imread(f["path"]), head.spec) for f in frames[i:i + bs]])
        m, b = head.sess.run(["mu", "b"], {head.inp: x})
        mu.append(m); sd.append(np.sqrt(2.0) * b)
    return (np.concatenate(mu), np.concatenate(sd)) if mu else (np.zeros((0, 3)), np.zeros((0, 3)))


def spearman(a, b):
    if len(a) < 3:
        return None
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    c = np.corrcoef(ra, rb)[0, 1]
    return None if np.isnan(c) else round(float(c), 2)


def stats(err):
    a = np.abs(np.asarray(err, float))
    if not len(a):
        return None
    return dict(n=int(len(a)), med=round(float(np.median(a)), 3), p90=round(float(np.percentile(a, 90)), 3),
                gt05=round(float(np.mean(a > 0.5)), 3), gt10=round(float(np.mean(a > 1.0)), 3))


def score(frames, mu, sd, w_mean):
    Y = np.array([[np.nan if v is None else v for v in f["y"]] for f in frames], float).reshape(-1, 3)
    out = dict(n=len(frames))
    for k, name, conv in ((0, "e_m", 1.0), (1, "psi_deg", 180 / math.pi), (2, "W_m", 1.0)):
        m = ~np.isnan(Y[:, k])
        if not m.any():
            out[name] = None; continue
        err = (mu[m, k] - Y[m, k]) * conv
        base = (np.full(m.sum(), w_mean if k == 2 and w_mean is not None else 0.0) - Y[m, k]) * conv
        out[name] = dict(cnn=stats(err), baseline=stats(base), bias=round(float(np.median(err)), 3),
                         sigma_err_spearman=spearman(sd[m, k], np.abs(err)))
    return out


def run(model, frames, windows=WINDOWS):
    head = LatHead(model)
    mu, sd = predict(head, frames)
    w = head.spec.get("w_train_mean")
    res = dict(model=os.path.abspath(model), spec={k: head.spec.get(k) for k in ("model", "input_hw", "crop_top", "epoch", "commit")},
               runs=sorted({f["run"] for f in frames}), all=score(frames, mu, sd, w), by_state={}, windows={})
    for st in ("LANE", "HOLD", "TURN", "REACQ"):
        idx = [i for i, f in enumerate(frames) if f["junction"] == st]
        if idx:
            res["by_state"][st] = score([frames[i] for i in idx], mu[idx], sd[idx], w)
    ae = np.array([abs(f["y"][0]) for f in frames], float)
    for lo, hi in zip(E_BINS[:-1], E_BINS[1:]):
        idx = list(np.nonzero((ae >= lo) & (ae < hi) if hi < E_BINS[-1] else (ae >= lo) & (ae <= hi))[0])
        res.setdefault("e_bins", {})[f"{lo:g}-{hi:g}"] = score([frames[i] for i in idx], mu[idx], sd[idx], w) if idx else dict(n=0)
    idx = list(np.nonzero(ae > E_OFF)[0])
    res["off_centre"] = score([frames[i] for i in idx], mu[idx], sd[idx], w) if idx else dict(n=0)
    for spec in windows:
        row, lo, hi = spec.split(":")
        idx = [i for i, f in enumerate(frames) if D.in_window(f, row, float(lo), float(hi))]
        res["windows"][spec] = score([frames[i] for i in idx], mu[idx], sd[idx], w) if idx else dict(n=0)
    return res


def table(res):
    rows = [("all", res["all"])] + [(f"state {k}", v) for k, v in res["by_state"].items()] + \
           [(f"window {k}", v) for k, v in res["windows"].items()] + \
           [(f"|e| > {E_OFF:g} m (held-out off-centre)", res.get("off_centre"))] + \
           [(f"|e| bin {k} m", v) for k, v in res.get("e_bins", {}).items()]
    out = ["| subset | n | e med / p90 / >0.5 m (CNN) | e (e=0) | psi med deg (CNN / 0) | W med m (CNN / mean) | sigma~|err| e |",
           "|---|---|---|---|---|---|---|"]
    for name, r in rows:
        if not r or not r.get("n") or not r.get("e_m"):
            out.append(f"| {name} | 0 | - | - | - | - | - |"); continue
        e, p, W = r["e_m"], r.get("psi_deg"), r.get("W_m")
        f = lambda s: "-" if not s else f"{s['med']:.2f}"
        out.append(f"| {name} | {r['n']} | {e['cnn']['med']:.2f} / {e['cnn']['p90']:.2f} / {100 * e['cnn']['gt05']:.0f}% | "
                   f"{e['baseline']['med']:.2f} / {e['baseline']['p90']:.2f} / {100 * e['baseline']['gt05']:.0f}% | "
                   f"{f(p and p['cnn'])} / {f(p and p['baseline'])} | {f(W and W['cnn'])} / {f(W and W['baseline'])} | "
                   f"{e['sigma_err_spearman']} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--split", help="split.json from train.py")
    ap.add_argument("--side", default="test")
    ap.add_argument("--runs", nargs="*", default=[], help="recorder roots / run dirs (all frames)")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--window", action="append", default=None, help="row:s_lo:s_hi (repeatable)")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    dirs = []
    if a.split:
        sp = json.load(open(a.split))
        names = set(sp[a.side])
        dirs += [d for d in D.find_runs(sp["roots"]) if os.path.basename(os.path.normpath(d)) in names]
    dirs += D.find_runs(a.runs)
    frames = [f for d in dirs for i, f in enumerate(D.run_frames(d)) if i % a.every == 0]
    frames, st = D.clean(frames)                          # R36: same label cleaning as training
    print(D.stats_line(st))
    if not frames:
        raise SystemExit("no labelled frames")
    res = run(a.model, frames, tuple(a.window) if a.window else WINDOWS)
    print(table(res))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
