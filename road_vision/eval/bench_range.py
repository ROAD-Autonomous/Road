"""Static range benchmark (noise ON, pitch +-0.5 deg): lead car at 10/20/30/50 m, widths 1.65/1.80/1.95 m.
Ground-plane Z vs inverse-variance fusion with the 1.8 m width prior. -> reports/range_fusion.json + frames/range_fusion.png"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sim.world import Road, Bus, Car, Renderer, EGO_D
from road_vision import config as C
from road_vision.perception.lane import LaneDetector
from road_vision.perception.objects import free_space, detect_vehicles, fuse_range
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

rows = []
for Z in (10, 20, 30, 50):
    eg, ef, n, hit = [], [], 0, 0
    for k, Wc in enumerate((1.65, 1.8, 1.95)):
        road = Road([(300, 0)])
        x, y, p = road.pose(20.0, EGO_D)
        bus = Bus(x, y, p, 0.0)
        s_front = 20.0 + 8.6
        car = Car(s_front + Z, EGO_D, 0.0, [(1, 0.0, 0.0)], width=Wc)
        rend = Renderer(road, None, 50 + k, True, [car])
        lane = LaneDetector()
        for f in range(45):
            img = rend.render(bus, s_front, f * 0.05)
            c, _, _ = lane.detect(img)
            if f < 5:
                continue
            n += 1
            dets = detect_vehicles(img, c, C.CY, free_space(img, c, C.CY), fuse=False)
            dets = [d for d in dets if d["Z_ground"] is not None]
            if not dets:
                continue
            d = min(dets, key=lambda d: abs(d["Z_ground"] - Z))
            if abs(d["Z_ground"] - Z) > 0.5 * Z:
                continue
            hit += 1
            eg.append(abs(d["Z_ground"] - Z)); ef.append(abs(fuse_range(d["Z_ground"], d["box"][2]) - Z))
    f = lambda e: (round(float(np.mean(e)), 2), round(float(np.percentile(e, 95)), 2)) if e else None
    rows.append(dict(Z_m=Z, frames=n, det_rate=round(hit / n, 3), ground_mean_p95=f(eg), fused_mean_p95=f(ef)))
    print(rows[-1])
json.dump(rows, open(os.path.join(ROOT, "reports", "range_fusion.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ok = [r for r in rows if r["ground_mean_p95"]]
x = np.arange(len(ok))
fig, ax = plt.subplots(figsize=(7, 4))
for j, (key, lab) in enumerate((("ground_mean_p95", "ground-plane Z"), ("fused_mean_p95", "fused (width prior 1.8 m)"))):
    ax.bar(x + (j - 0.5) * 0.35, [r[key][0] for r in ok], 0.35, label=lab + " mean")
    ax.scatter(x + (j - 0.5) * 0.35, [r[key][1] for r in ok], marker="_", s=300, color="k")
ax.set_xticks(x, [f"{r['Z_m']} m" for r in ok]); ax.set_ylabel("|Z error| [m] (bar=mean, dash=p95)")
ax.set_title("Lead range: ground vs fused, noise ON, car width 1.65-1.95 m (synthetic)"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "reports", "frames", "range_fusion.png"), dpi=110)
