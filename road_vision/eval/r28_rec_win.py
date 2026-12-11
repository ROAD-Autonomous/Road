"""R28 offline: which fs_lane recovery mode would fire on the R27 stop2-curve raw frames (t 66-80), and where its arc
goes. mode 5 = curb arc (needs YOLOP d_R), 4 = best arc right of a left yellow line, 6 = best arc. y10 = arc lateral at
X 10 m (left +); lane centre at the camera is -gt (curve bend not included). Offline, CARLA 미검증."""
import csv, glob, os
import cv2
from road_vision.perception import freespace as FS, yolop as YP, centerline
from road_vision.control.planner import yellow_left

B, W = "reports/carla_laptop/r27/win/", 3.01

if __name__ == "__main__":
    y = YP.YOLOP()
    print("| run | t | gt cam | yellow raw y8 | yellow kept | mode | k | y10 | d_R(arc, 10) |")
    for run in sorted(glob.glob(B + "w27_*")):
        if os.path.basename(run) == "w27_n1":
            continue
        fr = {f"{float(r['t']):.2f}": r for r in csv.DictReader(open(run + "/frames.csv"))}
        for p in sorted(glob.glob(run + "/w*/raw_*.png")):
            t = float(os.path.basename(p)[4:-4])
            if not 66 <= t <= 80 or f"{t:.2f}" not in fr:
                continue
            r = fr[f"{t:.2f}"]; im = cv2.imread(p); gt = float(r["gt_lat_cam_m"])
            my, mc = y.drivable(im), FS.road_mask(im)
            yr = centerline.yellow_line(im); yl = yellow_left(yr)
            best, mode = None, None
            if FS.d_right(my, 0.0, X=10.0) is not None:
                best, mode = FS.curb_arcs(my, mc, 0.0, yl, W), 5
            if best is None:
                best, mode = FS.lane_arcs(mc, 0.0, yl, None), 4
            if best is None:
                best, mode = FS.best_arc(mc, 0.0), 6
            k = best[0]; dr = FS.d_right(my, k, X=10.0)
            f = lambda v: "-" if v is None else f"{v:+.2f}"
            print(f"| {os.path.basename(run)} | {t:.1f} | {gt:+.2f} | {f(None if yr is None else yr['y8'])} | "
                  f"{'yes' if yl else '-'} | {mode} | {k:+.3f} | {k * 50:+.2f} | {f(dr)} |")
