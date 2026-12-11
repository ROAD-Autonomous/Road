"""S6 figure: camera + IPM with the box region and occupancy = obstacle px / box px.
python -m eval.s6_frames -> reports/frames/r6_s6_*.png"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from sim.scenarios import s6_stop_blocked, s6n_box_shadow
from sim.world import Bus, Renderer, EGO_D, CAM_FWD
from road_vision.perception.lane import LaneDetector
from road_vision.perception.stop_box import box_occupancy, box_px, BOX_L, BOX_HALF
from road_vision.perception.distance import metres_to_bev, BEV_W, BEV_H

FR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "frames")

def shot(fn, noise, s_front=176.0):
    sc = fn(noise); road = sc["road"]
    rend = Renderer(road, sc["stop_s"], sc["seed"], noise, sc["cars"], [], None)
    rend.shadows = list(rend.shadows) + list(sc.get("extra_shadows", []))
    ld = LaneDetector()
    for sf in np.arange(s_front - 6, s_front + 0.01, 0.5):      # a few frames so the lane fit settles
        x, y, p = road.pose(sf - CAM_FWD, EGO_D)
        img = rend.render(Bus(x, y, p, 8.0), sf, sf / 8.0)
        c, _, _ = ld.detect(img, [])
    o = box_occupancy(img, c)
    bev = o["bev"].copy()
    m = box_px(bev)
    bev[m] = (0.5 * bev[m] + 0.5 * np.array([255, 255, 0])).astype(np.uint8)       # box-coloured px: cyan tint
    Zs = o["Zs"]
    pts = []
    for X in (Zs, Zs + BOX_L):
        Yc = float(np.polyval(c, X))
        pts += [metres_to_bev(X, Yc + BOX_HALF), metres_to_bev(X, Yc - BOX_HALF)]
    (u0, v0), (u1, _), (_, v1) = pts[0], pts[1], pts[2]
    cv2.rectangle(bev, (int(u0), int(v1)), (int(u1), int(v0)), (0, 0, 255), 2)
    if o["Zo"] is not None:
        vo = int(metres_to_bev(o["Zo"], 0)[1]); cv2.line(bev, (int(u0), vo), (int(u1), vo), (0, 255, 255), 2)
    big = cv2.resize(bev, (BEV_W * 3 // 2, BEV_H * 3 // 4))
    h = max(img.shape[0], big.shape[0])
    canvas = np.zeros((h + 40, img.shape[1] + big.shape[1] + 10, 3), np.uint8)
    canvas[:img.shape[0], :img.shape[1]] = img
    canvas[:big.shape[0], img.shape[1] + 10:] = big
    occ = o["occ"]
    txt = (f"{sc['name']} noise={'ON' if noise else 'OFF'}  Zs={Zs:.1f} m  occupancy={occ:.2f} "
           f"(thr 0.50) -> {'ALT STOP' if occ > 0.5 else 'normal stop'}" + (f"  Zo={o['Zo']:.1f} m" if o["Zo"] else ""))
    cv2.putText(canvas, txt, (8, h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    out = os.path.join(FR, f"r6_s6_{sc['name']}_{'on' if noise else 'off'}.png")
    cv2.imwrite(out, canvas)
    print(out, "occupancy", round(occ, 3), Zs, o["Zo"], "GT box start", 188 - s_front)

if __name__ == "__main__":
    for fn in (s6_stop_blocked, s6n_box_shadow):
        for n in (False, True):
            shot(fn, n)
