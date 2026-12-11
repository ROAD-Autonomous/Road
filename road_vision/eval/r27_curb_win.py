"""R28 offline: R27 stop2-curve raw frames (reports/carla_laptop/r27/win, t 66-80): YOLOP and color d_R(10), e_curb,
yellow offset vs est and GT. Raw frames are 1-3 s apart, so this scores the measurement per frame, not the N-frame switch.
Offline, CARLA 미검증."""
import csv, glob, os
import cv2
import numpy as np
from road_vision.perception import freespace as FS, yolop as YP, centerline

B = "reports/carla_laptop/r27/win/"
W_Y, W_C, YOFF = 3.01, 2.34, 5.25   # YOLOP prior (CURVE_REF, GT-free); color: GT-fit on R25 straights (comparison only)

if __name__ == "__main__":
    y = YP.YOLOP()
    print("| run | t | gt cam | est | conf | e_curb YOLOP (err) | e_curb color (err) | yellow e (err) | |est-e_curb_Y| > 1.5 |")
    for run in sorted(glob.glob(B + "w27_*")):
        if os.path.basename(run) == "w27_n1":
            continue
        fr = {f"{float(r['t']):.2f}": r for r in csv.DictReader(open(run + "/frames.csv"))}
        for p in sorted(glob.glob(run + "/w*/raw_*.png")):
            t = float(os.path.basename(p)[4:-4])
            if not 66 <= t <= 80 or f"{t:.2f}" not in fr:
                continue
            r = fr[f"{t:.2f}"]; im = cv2.imread(p)
            gt, est, conf = float(r["gt_lat_cam_m"]), float(r["est_lat_m"] or "nan"), float(r["lane_conf"] or 0)
            dy, dc, yl = FS.d_right(y.drivable(im), 0.0, X=10.0), FS.d_right(FS.road_mask(im), 0.0, X=10.0), centerline.yellow_line(im)
            ey = None if dy is None else dy - W_Y
            ec = None if dc is None else dc - W_C
            el = None if yl is None else YOFF - yl["y8"]
            fmt = lambda e: "-" if e is None else f"{e:+.2f} ({e - gt:+.2f})"
            flag = "-" if ey is None else ("yes" if abs(est - ey) > 1.5 else "no")
            print(f"| {os.path.basename(run)} | {t:.1f} | {gt:+.2f} | {est:+.2f} | {conf:.2f} | {fmt(ey)} | {fmt(ec)} | {fmt(el)} | {flag} |")
