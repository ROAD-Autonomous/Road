"""R34-7 offline evaluation (open loop, logged CARLA frames, CARLA 미검증 as a runtime cue): camera intersection type
vs the xodr GT (build_set.py). Thresholds (delta, band, sfar) and the mask source are chosen on the training runs
only, leave-one-run-out; every frame is scored once, by a model that never saw its run.
  python research/junction_type/eval_jt.py   -> results_r34.json + printed tables"""
import csv, itertools, json, os, sys
from collections import Counter, defaultdict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import jt_gt as J
import jt_vision as V

GRID = [dict(delta=d, band=b, sfar=s) for d, b, s in itertools.product((3.0, 4.0, 5.0, 6.0, 8.0), (2.0, 3.0, 4.0, 6.0),
                                                                       (30.0, 40.0, 50.0, 60.0, 70.0, 80.0))]
BR = "LSR"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None; r = tp / (tp + fn) if tp + fn else None
    return p, r


def score(rows, preds):
    """branch-level counts {b: [tp, fp, fn, tn]} and type accuracy."""
    c = {b: [0, 0, 0, 0] for b in BR}
    for r, o in zip(rows, preds):
        for b in BR:
            g, h = b in r["opts"], b in o
            c[b][0 if g and h else 1 if h else 2 if g else 3] += 1
    acc = float(np.mean([J.type_of(set(o)) == r["jt"] for r, o in zip(rows, preds)])) if rows else 0.0
    return c, acc


def objective(rows, preds):
    c, acc = score(rows, preds)
    f1 = []
    for b in BR:
        tp, fp, fn, _ = c[b]
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1)) + acc


def vec(f):
    base_l, base_r = np.median(f["L"][:4]), np.median(f["R"][:4])
    return np.r_[f["L"] - base_l, f["R"] - base_r, f["straight"] / 10.0, 1.0]


def logreg_loro(rows, feats, runs, l2=1.0, it=300, group=lambda r: r["run"]):
    """Per-branch L2 logistic regression on the extent profiles, leave-one-group-out (default run) -> open P/R per
    branch, plus the pass-level command check with its predictions."""
    X = np.array([vec(f) for f in feats]); mu, sd = X.mean(0), X.std(0) + 1e-6; sd[-1] = 1.0; mu[-1] = 0.0
    X = (X - mu) / sd
    out = {}
    for b in BR:
        y = np.array([b in r["opts"] for r in rows], float); pred = np.zeros(len(rows), bool)
        for hold in sorted({group(r) for r in rows}):
            tr = np.array([group(r) != hold for r in rows]); te = ~tr
            if len(set(y[tr])) < 2:
                pred[te] = bool(y[tr][0]) if tr.any() else False; continue
            w = np.zeros(X.shape[1])
            for _ in range(it):
                pz = 1 / (1 + np.exp(-X[tr] @ w))
                w -= 0.1 * (X[tr].T @ (pz - y[tr]) / tr.sum() + l2 * w / tr.sum())
            pred[te] = (X[te] @ w) > 0
        tp = int((pred & (y > 0)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y > 0)).sum())
        tn = int((~pred & (y == 0)).sum())
        p, rc = prf(tp, fp, fn)
        out[b] = dict(tp=tp, fp=fp, fn=fn, tn=tn, open_precision=p, open_recall=rc)
        out.setdefault("_pred", {})[b] = pred
    preds = ["".join(b for b in BR if out["_pred"][b][i]) for i in range(len(rows))]
    del out["_pred"]
    out["cmd_accept"], out["wrong_cmd_reject"] = cmd_check(rows, preds)
    out["type_accuracy"] = round(score(rows, preds)[1], 3)
    return out


def cmd_check(rows, preds):
    """Pass level: the frames of one approach vote per branch (>= half). The route's real move must be accepted;
    every move the map says is absent there counts as a wrong command that must be rejected."""
    by_pass = defaultdict(list)
    for r, o in zip(rows, preds):
        if r["jt"] != "none":
            by_pass[(r["run"], r["jid"])].append((r, o))
    acc_ok = acc_n = rej_ok = rej_n = 0
    for fr in by_pass.values():
        r0 = fr[0][0]
        vote = {b: np.mean([b in o for _, o in fr]) >= 0.5 for b in BR}
        acc_n += 1; acc_ok += bool(vote[r0["cmd"]])
        for b in BR:
            if b not in r0["opts"]:
                rej_n += 1; rej_ok += not vote[b]
    return f"{acc_ok}/{acc_n}", f"{rej_ok}/{rej_n}"


def main():
    import cv2
    from road_vision.perception.yolop import YOLOP
    rows = list(csv.DictReader(open(os.path.join(HERE, "frames.csv"))))
    yo = YOLOP()
    feats = {src: [] for src in ("color", "yolop")}
    for r in rows:
        img = cv2.imread(r["path"])
        for src in feats:
            feats[src].append(V.features(V.mask(img, src, yo)))
    runs = sorted({r["run"] for r in rows})
    preds, chosen = [None] * len(rows), {}
    for hold in runs:
        tr = [i for i, r in enumerate(rows) if r["run"] != hold]
        te = [i for i, r in enumerate(rows) if r["run"] == hold]
        best = None
        for src in feats:
            for p in GRID:
                ob = objective([rows[i] for i in tr], [V.classify(feats[src][i], p) for i in tr])
                if best is None or ob > best[0]:
                    best = (ob, src, p)
        chosen[hold] = dict(src=best[1], **best[2])
        for i in te:
            preds[i] = V.classify(feats[best[1]][i], best[2])
    c, acc = score(rows, preds)
    types = J.TYPES
    conf = defaultdict(Counter)
    for r, o in zip(rows, preds):
        conf[r["jt"]][J.type_of(set(o))] += 1
    per_type = {}
    for t in types:
        tp = conf[t][t]; fp = sum(conf[g][t] for g in conf if g != t); fn = sum(conf[t].values()) - tp
        if tp + fp + fn:
            p, rc = prf(tp, fp, fn); per_type[t] = dict(n=sum(conf[t].values()), precision=p, recall=rc)
    per_branch = {}
    for b in BR:
        tp, fp, fn, tn = c[b]
        p, rc = prf(tp, fp, fn)
        p_abs, r_abs = prf(tn, fn, fp)                       # "branch absent" as the positive class
        per_branch[b] = dict(tp=tp, fp=fp, fn=fn, tn=tn, open_precision=p, open_recall=rc, absent_precision=p_abs,
                             absent_recall=r_abs)
    cmd_accept, wrong_reject = cmd_check(rows, preds)
    n_pass = len({(r["run"], r["jid"]) for r in rows if r["jt"] != "none"})
    bins = {}
    for lo, hi in ((5, 15), (15, 25), (25, 35.1)):
        sel = [(r, o) for r, o in zip(rows, preds) if r["jt"] != "none" and lo <= float(r["dist"]) < hi]
        cb, ab = score([x[0] for x in sel], [x[1] for x in sel])
        bins[f"{lo}-{int(hi)}m"] = dict(n=len(sel), type_acc=round(ab, 3), **{
            b: dict(zip(("open_P", "open_R"), [None if v is None else round(v, 3) for v in prf(cb[b][0], cb[b][1], cb[b][2])]))
            for b in BR})
    lr = logreg_loro(rows, feats["color"], runs)
    lr_j = logreg_loro(rows, feats["color"], runs, group=lambda r: ("j" + r["jid"]) if r["jid"] else r["run"])
    res = dict(note="offline, open loop, logged CARLA frames on the box (raw + window overlays); GT from Town10HD.xodr "
                    "lane graph (scoring only); leave-one-run-out threshold choice; CARLA 미검증 as a runtime cue",
               frames=len(rows), runs=len(runs), kinds=dict(Counter(r["kind"] for r in rows)),
               gt_types=dict(Counter(r["jt"] for r in rows)), type_accuracy=acc, per_type=per_type, per_branch=per_branch,
               confusion={g: dict(v) for g, v in conf.items()},
               passes=n_pass, cmd_accept=cmd_accept, wrong_cmd_reject=wrong_reject,
               by_distance=bins, logreg_branch=lr, logreg_branch_leave_junction_out=lr_j,
               junction_ids=sorted({r["jid"] for r in rows if r["jid"]}), chosen=chosen, junctions=sorted({(r["route"], r["jt"], r["opts"]) for r in rows if r["jt"] != "none"}))
    json.dump(res, open(os.path.join(HERE, "results_r34.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("chosen",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
