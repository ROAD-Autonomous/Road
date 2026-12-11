"""M1 command labels from the camera junction detector (SeongYeol's rule: labels may use ONLY the stop order, the stop
positions, the turn order and the camera-detector output; never the label's intersection distances, never GT junctions).

Definition (per run, frames in time order):
- Detector: road_vision/perception/junction_detect.JunctionDetector unchanged (nav_hints=False logic, nh_lc_comp off), fed
  the train/wp/detector_cues.py cues: d10 = YOLOP d_R(10), else the colour d_R(10) (planner fallback order), conf = lane
  fit conf. The recorder is 10 Hz and the detector is tuned for 20 Hz (N = 20 frames = 1 s), so every frame is stepped
  STEPS_PER_FRAME = 2 times with the same cues. An episode = a run of frames with the detector ON; its exit = the first
  frame after it.
- Leg: from the stop positions only. Frame route s (odometry stand-in) vs the label's stop s: the leg is the first one
  whose end stop lies ahead. Entering a new leg resets the queue to that leg's first turn-order entry (like the runtime
  queue's stop re-anchor).
- Queue: the command of a frame is the leg's next unconsumed turn-order entry (a leg with no entry left -> the first entry
  of the next legs). An episode that ENDS in the same leg it started in consumes one entry, so the command switches at
  the detector exit ("held until the bus leaves the junction"). Extra episodes in a leg with no entry left do nothing.
- Start of a run: full laps start at the first stop (pointer 0). A segment run starts mid-leg, where the number of
  entries already passed is not known from the allowed inputs: if the run later reaches the next leg, the pointer is set
  back from the leg end (pointer0 = entries of the leg - episodes that end in this part of the leg, floored at 0);
  otherwise those frames get no label (None) and are not used.
Never reads route geometry, s_in/s_out or the recorder's in_junction / cmd / junction_ahead_m."""
import json, os
import numpy as np
from road_vision.perception.junction_detect import JunctionDetector
from train.wp.traj import CMDS

STEPS_PER_FRAME = 2


def detector_on(rows, steps=STEPS_PER_FRAME):
    """rows (time order) with v, d10_yolop, d10_color, conf -> bool array: detector ON after this frame's steps."""
    det, on = JunctionDetector(), []
    for r in rows:
        d10 = r.get("d10_yolop")
        d10 = r.get("d10_color") if d10 is None else d10
        o = False
        for _ in range(steps):
            o, _ = det.step(float(r["v"]), d10, float(r["conf"]))
        on.append(bool(o))
    return np.array(on, bool)


def episodes(on):
    """-> [(i_first_on, i_exit)] with i_exit = first OFF frame after the run (len(on) if still ON at the end)."""
    out, i0 = [], None
    for i, o in enumerate(on):
        if o and i0 is None:
            i0 = i
        elif not o and i0 is not None:
            out.append((i0, i)); i0 = None
    if i0 is not None:
        out.append((i0, len(on)))
    return out


def leg_of(s, legs):
    for k, g in enumerate(legs):
        if s < g["stop_s"]:
            return k
    return len(legs) - 1


def next_cmd(legs, k, ptr):
    """Command index of entry ptr of leg k, else the first entry of the following legs (wrapping)."""
    if ptr < len(legs[k]["cmds"]):
        return CMDS.index(legs[k]["cmds"][ptr])
    for q in range(1, len(legs) + 1):
        c = legs[(k + q) % len(legs)]["cmds"]
        if c:
            return CMDS.index(c[0])
    return None


def label_run(s, on, legs, full_lap):
    """s: route s per frame (time order), on: detector_on(). -> (cmd per frame (int or None), events) where events are
    dicts(leg, entry, cmd, i_first_on, i_exit, s_first_on, s_exit) for every consumed episode (entry = turn-order index
    within the leg) plus dict(kind='surplus' ...) for episodes that found no entry left."""
    n = len(s); leg = np.array([leg_of(x, legs) for x in s])
    eps = episodes(on)
    ends = {}                                              # exit frame -> episode
    for e in eps:
        ends.setdefault(e[1], []).append(e)
    first_change = next((i for i in range(1, n) if leg[i] != leg[0]), None)
    if full_lap:
        ptr = 0
    elif first_change is None:
        ptr = None
    else:
        n_ep = sum(1 for a, b in eps if b <= first_change and leg[a] == leg[0] and b < n)
        ptr = max(0, len(legs[leg[0]]["cmds"]) - n_ep)
    cmd, ev, k = [None] * n, [], leg[0]
    for i in range(n):
        if leg[i] != k:                                    # stop passed: new leg, queue re-anchored
            k, ptr = leg[i], 0
        for a, b in ends.get(i, []):                       # an episode exits at this frame
            if ptr is None or leg[a] != k:
                continue
            if ptr < len(legs[k]["cmds"]):
                ev.append(dict(kind="take", leg=int(k), entry=ptr, cmd=legs[k]["cmds"][ptr], i_first_on=a, i_exit=b,
                               s_first_on=float(s[a]), s_exit=float(s[b])))
                ptr += 1
            else:
                ev.append(dict(kind="surplus", leg=int(k), i_first_on=a, i_exit=b, s_first_on=float(s[a]), s_exit=float(s[b])))
        cmd[i] = None if ptr is None else next_cmd(legs, k, ptr)
    return cmd, ev


def load_cues(cue_dir, run):
    p = os.path.join(cue_dir, run + ".json")
    return json.load(open(p))["rows"] if os.path.exists(p) else None


def run_labels(d, cue_dir, legs, labels_sorted, full_lap):
    """-> (dict frame n -> command index or None, events, rows used) for one recorder run dir."""
    rows = load_cues(cue_dir, os.path.basename(os.path.normpath(d)))
    if rows is None:
        raise FileNotFoundError(f"no detector cues for {d} in {cue_dir}")
    s_by_n = {int(L["n"]): L.get("route_s") for L in labels_sorted}
    rows = [r for r in sorted(rows, key=lambda r: r["t"]) if s_by_n.get(int(r["n"])) is not None]
    s = np.array([s_by_n[int(r["n"])] for r in rows], float)
    cmd, ev = label_run(s, detector_on(rows), legs, full_lap)
    for e in ev:
        e["n_first_on"], e["n_exit"] = int(rows[e["i_first_on"]]["n"]), (int(rows[e["i_exit"]]["n"]) if e["i_exit"] < len(rows) else None)
    return {int(r["n"]): c for r, c in zip(rows, cmd)}, ev, rows


def switch_table(legs, events_by_run):
    """Median detector exit s per (leg, entry) over runs (for frames that have no queue state of their own, e.g. the
    holdout snapshots): camera-detector output + turn order only."""
    acc = {}
    for ev in events_by_run:
        for e in ev:
            if e["kind"] == "take":
                acc.setdefault((e["leg"], e["entry"]), []).append(e["s_exit"])
    return {k: float(np.median(v)) for k, v in acc.items()}


def cmd_from_table(legs, table, s):
    """Command at route s from a switch table: leg from the stop positions, entries whose detector exit lies behind s
    are consumed."""
    k = leg_of(s, legs); ptr = 0
    while ptr < len(legs[k]["cmds"]) and (k, ptr) in table and table[(k, ptr)] <= s:
        ptr += 1
    return next_cmd(legs, k, ptr)
