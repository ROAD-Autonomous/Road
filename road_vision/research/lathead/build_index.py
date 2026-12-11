"""R33-E: auto-label the raw camera frames from the laptop dumps (raw_<t>.png; copied to /workspace/lathead_data/raw
from reports/carla_laptop and r14_route_ppt/r14_pack.zip because the unpacked raw PNGs are not kept in git) with GT
from the run's frames.csv (nearest t): e = gt_lat_cam_m (camera point, LEFT +), psi = (gt_lat_cam_m - gt_lat_m) / L
(L = camera - rear axle 7.755 m, R10; small-angle, exact on straight lanes), plus the logged lane-fit est for the
comparison. W has no GT in these logs (carla_run --record writes W_m from now on). Index goes to
/workspace/lathead_data/index.csv (not in git; the images stay where they are)."""
import csv, glob, os, re
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = "/workspace/lathead_data"
SRC = os.path.join(OUT, "raw")         # copies of the raw frames + frames.csv (reports/carla_laptop raw PNGs and r14_pack.zip)
L_CAM = 7.755


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def frames_csv(d):
    """frames.csv in the folder or an ancestor, or <prefix>_frames.csv beside an ancestor named <prefix>_raw / _win."""
    cur = d
    for _ in range(4):
        p = os.path.join(cur, "frames.csv")
        if os.path.exists(p):
            return p
        base = os.path.basename(cur)
        m = re.match(r"(.+?)_(raw|win)$", base)
        if m:
            for cand in (m.group(1) + "_frames.csv", m.group(1).split("_")[-1] + "_frames.csv"):
                p = os.path.join(os.path.dirname(cur), cand)
                if os.path.exists(p):
                    return p
        cur = os.path.dirname(cur)
    return None


def run_id(fc):
    """One run = the folder of its frames.csv (r28/win/w28_a1, r14z/dump_noridge)."""
    return os.path.relpath(os.path.dirname(fc), SRC)


def main():
    os.makedirs(OUT, exist_ok=True)
    imgs = sorted(glob.glob(os.path.join(SRC, "**", "raw_*.png"), recursive=True))
    cache, rows, miss = {}, [], 0
    for im in imgs:
        fc = frames_csv(os.path.dirname(im))
        if fc is None:
            miss += 1; continue
        if fc not in cache:
            R = list(csv.DictReader(open(fc)))
            cache[fc] = (np.array([float(r["t"]) for r in R]), R)
        T, R = cache[fc]
        t = float(re.search(r"raw_([\d.]+)\.png", im).group(1))
        i = int(np.argmin(np.abs(T - t)))
        if abs(T[i] - t) > 0.03:
            miss += 1; continue
        r = R[i]
        gc, gr = f(r.get("gt_lat_cam_m")), f(r.get("gt_lat_m"))
        if gc is None or gr is None:
            miss += 1; continue
        est = f(r.get("est_fit")) if r.get("est_fit") not in (None, "") else f(r.get("est_lat_m"))
        rows.append(dict(path=im, run=run_id(fc), t=t, e=round(gc, 3), psi=round((gc - gr) / L_CAM, 4),
                         est="" if est is None else est, est_src="est_fit" if r.get("est_fit") not in (None, "") else "est_lat_m",
                         conf=r.get("lane_conf", ""), junction=r.get("junction", ""), v=r.get("v", "")))
    with open(os.path.join(OUT, "index.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    runs = sorted({r["run"] for r in rows})
    print(f"{len(rows)} labelled frames ({miss} without a GT row) from {len(runs)} runs -> {OUT}/index.csv")
    for k in runs:
        print(" ", k, sum(1 for r in rows if r["run"] == k))


if __name__ == "__main__":
    main()
