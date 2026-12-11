"""Static pedestrian benchmark: recall / false positives by distance for HOG (Dalal-Triggs, 2x upscale) and the blob path.
-> reports/ped_bench.json"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sim.world import Road, Bus, Ped, Renderer, EGO_D
from road_vision import config as C
from road_vision.perception.lane import LaneDetector
from road_vision.perception.objects import free_space, detect_peds_occluders, detect_peds_hog
from road_vision.perception.tracker import iou
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import cv2
CVV = cv2.__version__

def gt_box(rend, cam, p):
    pts = []
    for dd in (p.d - 0.25, p.d + 0.25):
        x, y, _ = rend.road.pose(p.s, dd)
        pts += rend._proj(cam, [(x, y, 0.0), (x, y, p.h)])
    u = [q[0] for q in pts]; v = [q[1] for q in pts]
    return (min(u), min(v), max(u) - min(u), max(v) - min(v))

out = []
for noise in (False, True):
    for Z in (6, 8, 10, 15, 20, 25, 30, None):
        rng = np.random.default_rng(7)
        road = Road([(300, 0)])
        x, y, p = road.pose(20.0, EGO_D)
        bus = Bus(x, y, p, 0.0); s_front = 28.6
        peds = [] if Z is None else [Ped(s_front + Z, EGO_D - 1.0, rng, 0.0)]
        rend = Renderer(road, None, 3, noise, [], peds)
        lane = LaneDetector()
        n = h_hit = h_fp = b_hit = b_fp = 0; t_hog = []
        for f in range(25):
            for q in peds:
                q.walked += 0.1                                # walking animation
            img = rend.render(bus, s_front, f * 0.05)
            c, _, _ = lane.detect(img)
            if f < 5:
                continue
            n += 1
            gb = gt_box(rend, bus.camera(), peds[0]) if peds else None
            t0 = time.perf_counter(); rects = detect_peds_hog(img); t_hog.append(time.perf_counter() - t0)
            m = [r for r in rects if gb and iou(r, gb) > 0.3]
            h_hit += bool(m); h_fp += len(rects) - len(m[:1])
            pd, _ = detect_peds_occluders(img, c, C.CY, free_space(img, c, C.CY))
            mb = [d for d in pd if gb and iou(d["box"], gb) > 0.3]
            b_hit += bool(mb); b_fp += len(pd) - len(mb[:1])
        r = dict(opencv=CVV, noise=noise, Z_m=Z, frames=n, hog_recall=None if Z is None else round(h_hit / n, 2), hog_fp_per_frame=round(h_fp / n, 2),
                 blob_recall=None if Z is None else round(b_hit / n, 2), blob_fp_per_frame=round(b_fp / n, 2),
                 hog_ms_mean=round(1000 * float(np.mean(t_hog)), 1))
        out.append(r); print(r)
json.dump(out, open(os.path.join(ROOT, "reports", "ped_bench.json"), "w"), indent=1)
