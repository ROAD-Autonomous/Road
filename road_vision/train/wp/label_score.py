"""M1 SCORING ONLY: GT reference for the detector command labels (train/wp/cmd_labels.py). This module may read the
route label's intersection s_in/s_out and the recorder's GT in_junction; the label builder must never import it.
GT reference command (the M0 definition): each turn-order entry is paired with the GT in_junction stretch(es) that overlap
[s_in - PAIR_M, s_out + PAIR_M]; the command switches at the end of that stretch.
  python -m train.wp.label_score runs/m1_waypoint/labels.json --rec data/rec_r34 --json runs/m1_waypoint/label_score.json"""
import argparse, json, os, sys
import numpy as np
from train.wp import traj as TJ

PAIR_M = 5.0


def stretches(s_list, inj_list, gap=2):
    """Contiguous in_junction frame runs -> [(s_first, s_last)] (gaps of <= gap frames are bridged)."""
    out, cur, miss = [], None, 0
    for s, j in zip(s_list, inj_list):
        if s is None:
            continue
        if j:
            cur = [s, s] if cur is None else [cur[0], s]; miss = 0
        elif cur is not None:
            miss += 1
            if miss > gap:
                out.append(tuple(cur)); cur, miss = None, 0
    if cur is not None:
        out.append(tuple(cur))
    return out



def gt_entries(row, repo=TJ.REPO):
    """[(leg, entry, cmd, s_in_full, s_out_full)] from the route label (scoring only)."""
    from road_vision.nav import route_label as RL
    lab = RL.load(os.path.join(repo, TJ.ROUTES[row][1]))
    s_pt0 = TJ.route_frame(row, repo)[1]
    return [(k, i, j["cmd"], float(j["s_in_m"]) + s_pt0, float(j["s_out_m"]) + s_pt0)
            for k, g in enumerate(lab["legs"]) for i, j in enumerate(g["junctions"])]


def gt_exits(entries, run_str):
    """GT exit s per entry for this run (None when the run has no paired stretch)."""
    out = []
    for _, _, _, s_in, s_out in entries:
        ends = [b for a, b in run_str if a <= s_out + PAIR_M and b >= s_in - PAIR_M]
        out.append(max(ends) if ends else None)
    return out


def gt_cmd(entries, ex, s, s_out_fallback=True):
    for (_, _, c, _, s_out), e in zip(entries, ex):
        e = s_out if e is None and s_out_fallback else e
        if e is not None and e > s:
            return TJ.CMDS.index(c)
    return TJ.CMDS.index(entries[0][2])


def score(rec_root, labels):
    """labels: data.py label dump {run: dict(cmd={n: c}, events=[...])}. -> dict of accuracy numbers."""
    res = dict(per_row={}, timing_m=[], frames=0, labelled=0, agree=0, junction_frames=0, junction_agree=0)
    take_ok = take_n = surplus = gt_passed = gt_hit = 0
    for run, lab in labels.items():
        d = os.path.join(rec_root, run); row = TJ.run_row(d)
        ent = gt_entries(row)
        L = sorted(TJ.load_labels(d), key=lambda x: x["t"])
        st = stretches([x.get("route_s") for x in L], [x.get("in_junction") for x in L])
        ex = gt_exits(ent, st)
        cm = {int(k): v for k, v in lab["cmd"].items()}
        for x in L:
            res["frames"] += 1
            c = cm.get(int(x["n"]))
            if c is None or x.get("route_s") is None:
                continue
            g = gt_cmd(ent, ex, x["route_s"])
            res["labelled"] += 1; res["agree"] += int(g == c)
            if x.get("in_junction"):
                res["junction_frames"] += 1; res["junction_agree"] += int(g == c)
        idx = {(k, i): q for q, (k, i, _, _, _) in enumerate(ent)}
        taken = set()
        for e in lab["events"]:
            if e["kind"] == "surplus":
                surplus += 1; continue
            take_n += 1
            q = idx[(e["leg"], e["entry"])]
            _, _, _, s_in, s_out = ent[q]
            hit = [(a, b) for a, b in st if a <= s_out + PAIR_M and b >= s_in - PAIR_M]
            ok = any(a <= e["s_exit"] and b >= e["s_first_on"] for a, b in hit)       # episode overlaps its GT junction
            take_ok += int(ok)
            if ok:
                taken.add(q)
                if ex[q] is not None:
                    res["timing_m"].append(e["s_exit"] - ex[q])
        s_lab = [x["route_s"] for x in L if cm.get(int(x["n"])) is not None and x.get("route_s") is not None]
        if s_lab:
            lo, hi = min(s_lab), max(s_lab)
            for q, e_ in enumerate(ex):
                if e_ is not None and lo <= e_ <= hi:                  # GT junction exited inside the labelled frames
                    gt_passed += 1; gt_hit += int(q in taken)
    t = np.array(res.pop("timing_m"))
    res.update(label_agreement=round(res["agree"] / max(res["labelled"], 1), 4),
               label_noise=round(1 - res["agree"] / max(res["labelled"], 1), 4),
               junction_label_noise=round(1 - res["junction_agree"] / max(res["junction_frames"], 1), 4),
               takes=take_n, takes_on_correct_junction=take_ok, pairing_precision=round(take_ok / max(take_n, 1), 4),
               surplus_episodes=surplus, gt_junctions_passed=gt_passed, gt_junctions_taken=gt_hit,
               pairing_recall=round(gt_hit / max(gt_passed, 1), 4),
               switch_minus_gt_exit_m=None if not len(t) else dict(n=int(len(t)), median=round(float(np.median(t)), 2),
                                                                    p10=round(float(np.percentile(t, 10)), 2),
                                                                    p90=round(float(np.percentile(t, 90)), 2)))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("labels"); ap.add_argument("--rec", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--runs", default=None, help="M2: score only these runs (comma list, or a split json: its 'test' list)")
    a = ap.parse_args(argv)
    lab = json.load(open(a.labels))["runs"]
    if a.runs:
        keep = json.load(open(a.runs))["test"] if a.runs.endswith(".json") else a.runs.split(",")
        lab = {r: v for r, v in lab.items() if r in keep}
    out = dict(all=score(a.rec, lab))
    for row in TJ.ROUTES:
        sub = {r: v for r, v in lab.items() if r.startswith(row + "_")}
        if sub:
            out[row] = score(a.rec, sub)
    json.dump(out, open(a.json, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
