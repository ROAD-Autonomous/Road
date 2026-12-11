"""R10: run the current LaneDetector on saved CARLA frames (default: the laptop doctor frame) and save overlays.
python -m eval.carla_lane_diag [png ...] [--out reports/carla_laptop/r9a/diag] [--repeat 5]
--repeat: feed the same frame N times (the detector uses its previous fit as a prior, like a steady drive)."""
import argparse, os, sys
import numpy as np
import cv2
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from road_vision import config as C
from road_vision.perception.lane import LaneDetector, marking_masks
from road_vision.perception import lane_viz as V
from carla_bridge import textio as T

def diag(path, out, repeat=5):
    img = cv2.imread(path)
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT)
    lane = LaneDetector()
    rows = []
    for k in range(repeat):
        center, conf, bev = lane.detect(img)
        rows.append(dict(iter=k, conf=round(float(conf), 3), est_lat_m=None if center is None else round(V.est_lat(center), 3),
                         fit_left=None if lane.fits[0] is None else [round(float(x), 4) for x in lane.fits[0]],
                         fit_right=None if lane.fits[1] is None else [round(float(x), 4) for x in lane.fits[1]],
                         y_h=round(float(lane.y_h), 1), vp_raw=None if lane.vp_raw is None else round(float(lane.vp_raw), 1)))
    white, yellow, *_ = marking_masks(img)
    ov = V.lane_overlay(img, lane, center, [f"y_h {lane.y_h:.1f} (CY {C.CY:.0f}), iter {repeat}"])
    panel = np.hstack([ov, V.bev_panel(bev, lane, center)])
    stem = os.path.join(out, os.path.splitext(os.path.basename(path))[0])
    cv2.imwrite(stem + "_lane_overlay.png", panel)
    T.dump_json(dict(image=os.path.relpath(path, ROOT), iters=rows, white_px=int(white.sum()), yellow_px=int(yellow.sum()),
                     bev_px=int((bev > 0).sum())), stem + "_lane_diag.json")
    return stem + "_lane_overlay.png", rows[-1]

def main():
    T.utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("png", nargs="*", default=[os.path.join(ROOT, "reports", "carla_laptop", "r9a", "r8_baseline", "doctor_frame.png")])
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "carla_laptop", "r9a", "diag")); ap.add_argument("--repeat", type=int, default=5)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for p in a.png:
        print(*diag(p, a.out, a.repeat))

if __name__ == "__main__":
    main()
