"""R29 offline: replay road_vision/perception/latfilter.LatFilter on logged R27/R28 frames (open loop: the bus path is
the logged one). Cues: est_lat_m + lane_conf, YOLOP lr_d10 (R28 only), left yellow (lr_yel in R28, yellow_y8 with
y8 >= -1 in R27). Prediction: logged v and d(jpsi_deg). GT (gt_lat_cam_m) only for scoring. Offline, CARLA 미검증."""
import csv, glob, math, sys, time
import numpy as np
from road_vision.perception import latfilter as LF

SETS = sorted(glob.glob("reports/carla_laptop/r28/data/*_frames.csv")) + \
    sorted(glob.glob("reports/carla_laptop/r27/data/fsl*_frames.csv"))


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def replay(fn, sign=1.0, **kw):
    R = list(csv.DictReader(open(fn)))
    lf = LF.LatFilter(**kw)
    out, prev, jp, ms = [], None, None, []
    for r in R:
        t, v = float(r["t"]), f(r["v"]) or 0.0
        dt = 0.05 if prev is None else t - prev; prev = t
        j = f(r["jpsi_deg"])
        dpsi = 0.0 if (j is None or jp is None) else math.radians(j - jp); jp = j if j is not None else jp
        y8 = f(r.get("lr_yel")) if "lr_yel" in r else f(r.get("yellow_y8"))
        if y8 is not None and y8 < -1.0:
            y8 = None
        est, conf = f(r["est_lat_m"]), f(r["lane_conf"]) or 0.0
        t0 = time.perf_counter()
        e, sd, psi, W, acc = lf.step(v, sign * dpsi, dt, r["junction"], est, conf, f(r.get("lr_d10")), y8)
        ms.append((time.perf_counter() - t0) * 1e3)
        out.append((t, r["junction"], f(r["gt_lat_cam_m"]), est, e, sd, W, acc))
    return out, ms


def stats(rows, k):
    a = np.array([abs(r[k] - r[2]) for r in rows if r[k] is not None and r[2] is not None])
    if not len(a):
        return "-"
    return f"{np.median(a):.2f} / {np.percentile(a, 90):.2f} / {100 * np.mean(a > 1.5):.0f}%"


if __name__ == "__main__":
    sign = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    print("| run | frames | est all (med / p90 / >1.5) | filter all | est drift (end-30..end-10 s) | filter drift | est end 10 s | filter end 10 s | sd end (med) | W end |")
    allr, allms, allr_d, allr_e = [], [], [], []
    for fn in SETS:
        rows, ms = replay(fn, sign)
        allr += rows; allms += ms
        tend = rows[-1][0]
        end = [r for r in rows if r[0] >= tend - 10]
        dr = [r for r in rows if tend - 30 <= r[0] < tend - 10]
        allr_d.extend(dr); allr_e.extend(end)
        sds = [r[5] for r in end if r[5] is not None]
        name = fn.split("/")[-3] + " " + fn.split("/")[-1][:-11]
        print(f"| {name} | {len(rows)} | {stats(rows, 3)} | {stats(rows, 4)} | {stats(dr, 3)} | {stats(dr, 4)} | {stats(end, 3)} | {stats(end, 4)} | "
              f"{np.median(sds) if sds else float('nan'):.2f} | {rows[-1][6] if rows[-1][6] is not None else float('nan'):.2f} |")
    print("| state | frames | est | filter |")
    for js in ("LANE", "HOLD", "TURN", "REACQ"):
        rr = [r for r in allr if r[1] == js]
        print(f"| {js} | {len(rr)} | {stats(rr, 3)} | {stats(rr, 4)} |")
    print(f"| all | {len(allr)} | {stats(allr, 3)} | {stats(allr, 4)} |")
    print(f"| drift windows | {len(allr_d)} | {stats(allr_d, 3)} | {stats(allr_d, 4)} |")
    print(f"| end windows | {len(allr_e)} | {stats(allr_e, 3)} | {stats(allr_e, 4)} |")
    bad = [r for r in allr if r[4] is not None and abs(r[4] - r[2]) > 1.5]
    good = [r for r in allr if r[4] is not None and abs(r[4] - r[2]) <= 0.5]
    for th in (0.7, 1.0, 1.5):
        print(f"sd > {th}: filter-wrong (>1.5 m) frames flagged {100 * np.mean([r[5] > th for r in bad]):.0f}%, "
              f"filter-right (<=0.5 m) frames flagged {100 * np.mean([r[5] > th for r in good]):.0f}%")
    print("per-frame ms: median %.3f p99 %.3f max %.3f" % (np.median(allms), np.percentile(allms, 99), np.max(allms)))
