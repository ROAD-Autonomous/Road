"""Per-frame lead-track trace (R7-2).  python -m eval.lead_trace OUT.csv SC_IDX NOISE SEED ['k=v,..']
For every frame: lead track id/Z/box/hits/lateral offset from the lane centre, plus GT (scoring only) of the nearest
object along the road (cars, pedestrians, riders) so a 'lead' brake without a GT lead hazard can be attributed."""
import csv, json, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sim.scenarios import ALL
from sim import world
from sim.world import EGO_D
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller
from road_vision import config as C

S = {}
DUMP = [x for x in os.environ.get("DUMP_T", "").split(",") if x]
DUMP_PFX = os.environ.get("DUMP_PFX", "reports/frames/r7_brake")
_orig_render = world.Renderer.render
def _render(self, bus, s_front, t):
    S["s_front"] = s_front
    return _orig_render(self, bus, s_front, t)
E.Renderer.render = _render

def main():
    out, i, noise, seed = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])), int(sys.argv[4])
    opts = sys.argv[5] if len(sys.argv) > 5 else ""
    sc = ALL[i](noise); sc["opts"] = _kv(opts); sc["frame_log"] = True; sc["seed"] = seed
    objs = [("car", c) for c in sc["cars"]] + [("ped", p) for p in sc.get("peds", [])] + [("rider", r) for r in sc.get("riders", [])]
    rows = []
    class LC(Controller):
        def step(self, img, v, side=None, **kw):
            r = super().step(img, v, side=side) if side is not None else super().step(img, v)
            ld = self.dbg["lead"]; c = self.dbg.get("center")
            rec = dict(lead_id=None)
            if ld is not None:
                x, y, w, h = ld.box
                Z = ld.Z
                Ylane = ((C.CX - (x + w / 2)) * Z / C.F - (np.polyval(c, Z) if c is not None else 0.0))
                rec = dict(lead_id=ld.id, lZ=round(Z, 2), lbox=f"{x},{y},{w},{h}", lYl=round(float(Ylane), 2),
                           lhits=ld.hits, lmiss=ld.misses, lW=round(ld.W_m, 2), lup=ld.up_n, lH=round(h * Z / C.F, 2))
            sf = S.get("s_front", 0.0)
            near = sorted(((o.s - sf, o.d - EGO_D, k) for k, o in objs if -2 < o.s - sf < 70), key=lambda q: q[0])
            rec["gt_near"] = ";".join(f"{k}:{ds:.1f}/{dd:.1f}" for ds, dd, k in near[:3])
            rec["ndet"] = len(self.dbg["dets"]); rec["dets"] = ";".join(f"{d['box']}/{d['Z_ground'] and round(d['Z_ground'],1)}" for d in self.dbg["dets"])
            rows.append(rec)
            tnow = round(len(rows) * C.DT - C.DT, 2)
            if any(abs(tnow - float(x)) < 0.026 for x in DUMP):
                import cv2
                im = E.overlay(img, self.dbg)
                if ld is not None:
                    x, y, w, h = ld.box
                    cv2.rectangle(im, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(im, f"LEAD id{ld.id} Z={ld.Z:.1f}m h*Z/f={rec['lH']}m hits={ld.hits}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                cv2.putText(im, f"t={tnow:.2f}s v={v:.2f} GT(s,d) {rec['gt_near'] or 'no object within 70 m'}", (8, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imwrite(f"{DUMP_PFX}_t{tnow:05.2f}.png", im)
            return r
    r = E.run(sc, controller_cls=LC)
    fr = r["_frames"]
    allk = list(fr[0]) + [k for k in ("lead_id", "lZ", "lbox", "lYl", "lhits", "lmiss", "lW", "lup", "lH", "gt_near", "ndet", "dets")]
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=allk); wr.writeheader()
        for a, b in zip(fr, rows):
            wr.writerow({**a, **b})
    bad = [dict(t=a["t"], v=a["v"], a=a["a"], **b) for a, b in zip(fr, rows) if a["bad"] and a["src"] == "lead"]
    starts = [x for k, x in enumerate(bad) if k == 0 or round(x["t"] - bad[k - 1]["t"], 2) > 0.051]
    print(json.dumps(dict(sc=sc["name"], noise=noise, seed=seed, opts=opts, unb=r["unnecessary_brakes"], by=r["unnecessary_by_src"],
                          collision=r["collision"], pass_=r.get("pass"), route=r.get("route_complete"), n_bad_lead_frames=len(bad))))
    for x in starts:
        print(json.dumps(x))

if __name__ == "__main__":
    main()
