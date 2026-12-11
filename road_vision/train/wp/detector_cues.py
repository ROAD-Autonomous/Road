"""M1: the nav_hints=False camera junction-detector cues on recorder frames (offline, CPU). Per frame, the two cues
road_vision/perception/junction_detect.JunctionDetector takes at runtime (control/planner._vision_hint):
  d10  = right road edge d_R(10) from the YOLOP drivable mask (fs_dr10), and the colour road mask (fs_dr10c) as the
         planner's fallback when YOLOP has no fresh mask;
  conf = lane-fit confidence of perception/lane.LaneDetector (stateful, frames in time order, no occluder boxes,
         asphalt_ok left at its default True: there is no junction controller offline).
Cached per run as JSON (one row per labelled frame: n, t, v, d10_yolop, d10_color, conf). Never reads route geometry.
  python -m train.wp.detector_cues data/rec_r34 --out runs/m1_waypoint/cues --procs 6"""
import argparse, glob, json, os, sys, time
from multiprocessing import Pool


def run_cues(d, out_dir, yolop_path=None):
    import cv2
    from road_vision.perception import freespace as FS
    from road_vision.perception.lane import LaneDetector
    from road_vision.perception.yolop import YOLOP
    name = os.path.basename(os.path.normpath(d)); out = os.path.join(out_dir, name + ".json")
    if os.path.exists(out):
        return name, "cached"
    labs = sorted((json.loads(l) for l in open(os.path.join(d, "labels.jsonl"), encoding="utf-8") if l.strip()),
                  key=lambda L: L["t"])
    yo, lane = YOLOP(yolop_path, threads=1), LaneDetector()
    rows, t0 = [], time.time()
    for L in labs:
        p = os.path.join(d, "rgb", f"{int(L['n']):06d}.jpg")
        img = cv2.imread(p)
        if img is None:
            continue
        _, conf, _ = lane.detect(img, [])
        d10y = FS.d_right(yo.drivable(img), 0.0, X=10.0)
        d10c = FS.d_right(FS.road_mask(img), 0.0, X=10.0)
        rows.append(dict(n=int(L["n"]), t=L["t"], v=L["v"], d10_yolop=d10y, d10_color=d10c, conf=float(conf)))
    tmp = out + ".tmp"
    json.dump(dict(run=name, rows=rows, s=round(time.time() - t0, 1)), open(tmp, "w"))
    os.replace(tmp, out)
    return name, f"{len(rows)} frames {time.time() - t0:.0f} s"


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("rec_root"); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4); ap.add_argument("--yolop", default=None)
    ap.add_argument("--rows", default="route9,route_ppt", help="run-dir prefixes to process")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    pre = tuple(r + "_" for r in a.rows.split(","))
    runs = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(a.rec_root, "*", "labels.jsonl"))
                  if os.path.basename(os.path.dirname(p)).startswith(pre))
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with Pool(a.procs) as pool:
        for name, msg in pool.starmap(run_cues, [(d, a.out, a.yolop) for d in runs]):
            print(name, msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
