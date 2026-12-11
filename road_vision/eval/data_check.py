"""R34 item 6 (P0P1): data check for the raw recorder output (carla_bridge/recorder.py). Read-only on the data:
it never deletes or rewrites a frame (raw frames are training data); it only writes its own report folder.
  python -m eval.data_check REC_ROOT_OR_RUN_DIR [--overlays 50] [--out DIR] [--seed 0]
Per run: meta present, frame / label / semantic counts match, n = 0..N-1, every label has its JPEG (and PNG when the
run has semantics), timestamps strictly increasing at the recorded rate (gaps > 1.5 x the step), label ranges and
nulls per key, class balance (tl_state, lane marks, in_junction, ctl_junction, cmd, next stop, driver, expert noise
share), junction coverage (passes = in_junction rising edges, frames within 0-30 m of a junction, distinct junction
positions by 10 m of route_s). Across runs: weather buckets. Then N random overlay PNGs (image + label text) under
OUT/overlays. Exit 1 on a hard error (count mismatch, missing image, n or t out of order, unreadable meta/labels)."""
import argparse, glob, json, math, os, random, sys
from collections import Counter

RANGES = dict(v=(0.0, 30.0), e_cam_m=(-5.0, 5.0), e_rear_m=(-5.0, 5.0), psi_rad=(-0.8, 0.8), W_m=(0.0, 25.0),
              lane_w_m=(2.0, 6.0), junction_ahead_m=(0.0, 60.0), next_stop_m=(-50.0, 5000.0),
              expert_steer=(-1.0, 1.0), expert_steer_rad=(-1.0, 1.0), noise_steer=(-1.0, 1.0), expert_accel=(-5.0, 2.0))
CLASSES = ("tl_state", "mark_left", "mark_right", "in_junction", "ctl_junction", "cmd", "next_stop", "driver", "jt_opts")
GAP_X = 1.5


def run_dirs(root):
    if os.path.isfile(os.path.join(root, "labels.jsonl")):
        return [root]
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "*", "labels.jsonl")))


def weather_bucket(w):
    if not w:
        return "unknown"
    out = ["night" if w.get("sun_altitude_angle", 45) < 0 else ("low_sun" if w.get("sun_altitude_angle", 45) < 15 else "day")]
    if w.get("precipitation", 0) > 30:
        out.append("rain")
    elif w.get("wetness", 0) > 30:
        out.append("wet")
    if w.get("fog_density", 0) > 20:
        out.append("fog")
    if w.get("cloudiness", 0) > 60:
        out.append("cloudy")
    return "+".join(out)


def check_run(d, dt_tick=0.05):
    rep = dict(run=os.path.basename(d.rstrip("/\\")), errors=[], warnings=[])
    try:
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    except Exception as e:
        rep["errors"].append(f"meta.json unreadable: {e}"); meta = {}
    rep["meta"] = {k: meta.get(k) for k in ("map", "row", "segment", "driver", "expert_noise", "rec_hz", "every_n_ticks", "commit")}
    rep["weather"] = weather_bucket(meta.get("weather"))
    labs, bad = [], 0
    for i, line in enumerate(open(os.path.join(d, "labels.jsonl"), encoding="utf-8")):
        if not line.strip():
            continue
        try:
            labs.append(json.loads(line))
        except Exception:
            bad += 1
    if bad:
        rep["errors"].append(f"{bad} unreadable label lines")
    rgb = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(d, "rgb"))} if os.path.isdir(os.path.join(d, "rgb")) else set()
    seg = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(d, "seg"))} if os.path.isdir(os.path.join(d, "seg")) else set()
    N = len(labs)
    rep.update(frames=N, rgb=len(rgb), seg=len(seg))
    ns = [x.get("n") for x in labs]
    if ns != list(range(N)):
        rep["errors"].append(f"label n not 0..{N - 1} in order")
    names = {f"{n:06d}" for n in ns if isinstance(n, int)}
    miss_rgb = sorted(names - rgb)
    if miss_rgb:
        rep["errors"].append(f"{len(miss_rgb)} labels without rgb JPEG (first {miss_rgb[:3]})")
    if rgb - names:
        rep["errors"].append(f"{len(rgb - names)} rgb JPEGs without a label")
    inst_d = os.path.join(d, "inst")                            # HYBRID2 --rec_actors: instance PNGs + actors.jsonl
    if os.path.isdir(inst_d) or meta.get("rec_actors"):
        inst = {os.path.splitext(f)[0] for f in os.listdir(inst_d)} if os.path.isdir(inst_d) else set()
        rep["inst"] = len(inst)
        if meta.get("inst") and names - inst:
            rep["errors"].append(f"{len(names - inst)} labels without instance PNG")
        if inst - names:
            rep["errors"].append(f"{len(inst - names)} instance PNGs without a label")
    ap_ = os.path.join(d, "actors.jsonl")
    if os.path.isfile(ap_) or meta.get("rec_actors"):
        an, abad = [], 0
        if os.path.isfile(ap_):
            for line in open(ap_, encoding="utf-8"):
                if line.strip():
                    try:
                        an.append(json.loads(line).get("n"))
                    except Exception:
                        abad += 1
        rep["actors_frames"] = len(an)
        if abad:
            rep["errors"].append(f"{abad} unreadable actors.jsonl lines")
        if an != list(range(N)):
            rep["errors"].append(f"actors.jsonl n not 0..{N - 1} in order ({len(an)} lines)")
    if seg:
        if names - seg:
            rep["errors"].append(f"{len(names - seg)} labels without semantic PNG")
        if seg - names:
            rep["errors"].append(f"{len(seg - names)} semantic PNGs without a label")
    ts = [x.get("t") for x in labs]
    step = (meta.get("every_n_ticks") or 1) * dt_tick
    rep["step_s"] = round(step, 3)
    if N > 1 and all(isinstance(t, (int, float)) for t in ts):
        dts = [b - a for a, b in zip(ts, ts[1:])]
        if min(dts) <= 0:
            rep["errors"].append(f"{sum(1 for x in dts if x <= 0)} non-increasing timestamps")
        gaps = [i for i, x in enumerate(dts) if x > GAP_X * step + 1e-6]
        if gaps:
            rep["warnings"].append(f"{len(gaps)} time gaps > {GAP_X} x {step:.2f} s (first at n={gaps[0]})")
        srt = sorted(dts)
        rep["dt_median_s"] = round(srt[len(srt) // 2], 3)
        rep["duration_s"] = round(ts[-1] - ts[0], 2)
    elif N > 1:
        rep["errors"].append("missing timestamps")
    ranges = {}
    for k, (lo, hi) in RANGES.items():
        vals = [x.get(k) for x in labs if k in x]
        if not vals:
            continue
        nums = [v for v in vals if isinstance(v, (int, float))]
        out = [v for v in nums if not lo <= v <= hi]
        ranges[k] = dict(n=len(vals), null=len(vals) - len(nums), out=len(out),
                         min=round(min(nums), 3) if nums else None, max=round(max(nums), 3) if nums else None)
        if out:
            rep["warnings"].append(f"{k}: {len(out)} outside [{lo}, {hi}] (min {ranges[k]['min']}, max {ranges[k]['max']})")
    rep["ranges"] = ranges
    rep["classes"] = {k: dict(Counter(str(x.get(k)) for x in labs)) for k in CLASSES if any(k in x for x in labs)}
    if any("noise_steer" in x for x in labs):
        rep["noise_share"] = round(sum(1 for x in labs if x.get("noise_steer")) / max(N, 1), 3)
    inj = [bool(x.get("in_junction")) for x in labs]
    passes = sum(1 for a, b in zip([False] + inj, inj) if b and not a)
    near = sum(1 for x in labs if isinstance(x.get("junction_ahead_m"), (int, float)) and 0 <= x["junction_ahead_m"] <= 30)
    pos = sorted({int(10 * round(float(x["route_s"]) / 10)) for x, j in zip(labs, inj) if j and isinstance(x.get("route_s"), (int, float))})
    rep["junction"] = dict(passes=passes, frames_in=sum(inj), frames_within_30m=near, share_in=round(sum(inj) / max(N, 1), 3),
                           positions_route_s=pos)
    if N and passes == 0:
        rep["warnings"].append("no junction pass in this run")
    return rep, labs


def overlay(d, lab, out_png):
    import cv2
    img = cv2.imread(os.path.join(d, "rgb", f"{lab['n']:06d}.jpg"))
    if img is None:
        return False
    h, w = img.shape[:2]
    lines = [f"{os.path.basename(d)} n={lab['n']} t={lab.get('t')} s={lab.get('route_s')} v={lab.get('v')}",
             f"e_cam={lab.get('e_cam_m')} e_rear={lab.get('e_rear_m')} psi={lab.get('psi_rad')} W={lab.get('W_m')} lane_w={lab.get('lane_w_m')}",
             f"junction in={lab.get('in_junction')} ahead={lab.get('junction_ahead_m')} ctl={lab.get('ctl_junction')} cmd={lab.get('cmd')}",
             f"tl={lab.get('tl_state')} marks={lab.get('mark_left')}/{lab.get('mark_right')} next={lab.get('next_stop')}@{lab.get('next_stop_m')}"]
    if "expert_steer" in lab:
        lines.append(f"expert steer={lab['expert_steer']} accel={lab.get('expert_accel')} noise={lab.get('noise_steer')}")
    cv2.rectangle(img, (0, 0), (w, 22 * len(lines) + 8), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (6, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    e = lab.get("e_cam_m")
    if isinstance(e, (int, float)):                     # GT lateral offset bar: centre tick = lane centre, +left
        y = h - 20; cx = w // 2; px = int(cx - e * w / 8)
        cv2.line(img, (cx - w // 4, y), (cx + w // 4, y), (200, 200, 200), 1)
        cv2.line(img, (cx, y - 8), (cx, y + 8), (200, 200, 200), 1)
        cv2.circle(img, (px, y), 6, (0, 255, 255), -1)
    return bool(cv2.imwrite(out_png, img))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--overlays", type=int, default=50)
    ap.add_argument("--out", default=None, help="report folder (default <root>/_check)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    from carla_bridge import config as K
    runs = run_dirs(a.root)
    if not runs:
        print(f"no recorder runs (labels.jsonl) under {a.root}"); return 1
    out = a.out or os.path.join(a.root, "_check")
    os.makedirs(out, exist_ok=True)
    reps, pool = [], []
    for d in runs:
        r, labs = check_run(d, K.FIXED_DT)
        reps.append(r); pool += [(d, x) for x in labs if isinstance(x.get("n"), int)]
    tot = Counter()
    for r in reps:
        for k, c in r.get("classes", {}).items():
            for v, n in c.items():
                tot[(k, v)] += n
    summ = dict(runs=len(reps), frames=sum(r["frames"] for r in reps),
                errors=sum(len(r["errors"]) for r in reps), warnings=sum(len(r["warnings"]) for r in reps),
                weather=dict(Counter(r["weather"] for r in reps)),
                junction_passes=sum(r["junction"]["passes"] for r in reps),
                junction_frames=sum(r["junction"]["frames_in"] for r in reps))
    print(f"data_check {a.root}: {summ['runs']} runs, {summ['frames']} frames, {summ['errors']} errors, {summ['warnings']} warnings")
    for r in reps:
        flag = "FAIL" if r["errors"] else "ok"
        print(f"  [{flag}] {r['run']}: frames {r['frames']} rgb {r['rgb']} seg {r['seg']}"
              + (f" inst {r['inst']}" if "inst" in r else "") + (f" actors {r['actors_frames']}" if "actors_frames" in r else "")
              + f", step {r['step_s']} s "
              f"(median {r.get('dt_median_s')}), {r.get('duration_s')} s, weather {r['weather']}, driver {r['meta'].get('driver')}"
              + (f", noise share {r['noise_share']}" if "noise_share" in r else "")
              + f", junction passes {r['junction']['passes']} ({r['junction']['share_in']:.0%} of frames)")
        for e in r["errors"]:
            print(f"      ERROR {e}")
        for wn in r["warnings"]:
            print(f"      warn  {wn}")
    print("  weather:", summ["weather"])
    for k in CLASSES:
        c = {v: n for (kk, v), n in tot.items() if kk == k}
        if c:
            print(f"  {k}: " + ", ".join(f"{v} {n} ({n / max(summ['frames'], 1):.0%})" for v, n in sorted(c.items(), key=lambda z: -z[1])))
    rng = random.Random(a.seed)
    pick = rng.sample(pool, min(a.overlays, len(pool)))
    od = os.path.join(out, "overlays"); os.makedirs(od, exist_ok=True)
    made = sum(overlay(d, x, os.path.join(od, f"{os.path.basename(d)}_{x['n']:06d}.png")) for d, x in pick)
    summ["overlays"] = made
    json.dump(dict(summary=summ, runs=reps), open(os.path.join(out, "data_check.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    print(f"  overlays {made} -> {od}\n  report -> {os.path.join(out, 'data_check.json')}")
    return 1 if summ["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
