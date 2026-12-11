"""R8-2 s7 stall decomposition.  python -m eval.occ_trace OUT.json SC NOISE SEED ['k=v,..']
Per frame: v, accel, brake_src, occ_d, whether the gated occlusion feed-forward clamps accel at 0 (v > v_edge and
a_occ > -A_OCC), and every occluder blob with box, Z, h*Z/f, w*Z/f, overlap with any confirmed vehicle track box."""
import json, sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control import planner as PL
from road_vision import config as C

def ovl(a, b, pad=0):
    ax, ay, aw, ah = a; bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw + pad) - max(ax, bx - pad)); iy = max(0, min(ay + ah, by + bh + pad) - max(ay, by - pad))
    return ix * iy / float(aw * ah)

def main():
    out, i, noise, seed = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])), int(sys.argv[4])
    opts = sys.argv[5] if len(sys.argv) > 5 else ""
    sc = ALL[i](noise); sc["opts"] = _kv(opts); sc["seed"] = seed
    rows = []
    v_edge = math.sqrt(2 * PL.A_OCC * PL.D_OCC_MIN)
    class TC(PL.Controller):
        def step(self, img, v, side=None, **kw):
            st, a = super().step(img, v, side=side) if side is not None else super().step(img, v)
            d = self.dbg; od = d["occ_d"]
            gated = bool(od is not None and C.OPTS["occ_hold"] and v > v_edge and
                         (v_edge ** 2 - v * v) / (2 * max(od, 0.5)) > -PL.A_OCC)
            vb = [t.box for t in self.tracker.tracks if t.confirmed]
            L = d["lead"]
            blobs = [dict(box=list(o["box"]), Z=o["Z"] and round(o["Z"], 1), H=o["Z"] and round(o["box"][3] * o["Z"] / C.F, 2),
                          W=o["Z"] and round(o["box"][2] * o["Z"] / C.F, 2), ov=round(max([ovl(o["box"], b, 4) for b in vb] or [0]), 2),
                          res=o.get("res") and round(o["res"], 2), par=o.get("par") and round(o["par"], 2))
                     for o in d["occ"]]
            rows.append(dict(t=round(len(rows) * C.DT, 2), v=round(v, 2), a=round(float(a), 2), src=d["brake_src"],
                             occ_d=od and round(od, 1), gated=gated, clamp=gated and abs(float(a)) < 1e-6,
                             lead=None if L is None else [round(L.Z, 1), round(L.dZ, 2), list(L.box)], blobs=blobs))
            return st, a
    r = E.run(sc, controller_cls=TC)
    json.dump(dict(sc=sc["name"], seed=seed, opts=opts, rc=r["route_complete"], unb=r["unnecessary_brakes"], by=r["unnecessary_by_src"],
                   gap=r.get("min_gap_m"), rows=rows), open(out, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    n = len(rows); cl = sum(x["clamp"] for x in rows); oc = sum(x["occ_d"] is not None for x in rows)
    print(json.dumps(dict(sc=sc["name"], seed=seed, rc=r["route_complete"], by=r["unnecessary_by_src"], gap=r.get("min_gap_m"),
                          frames=n, occ_frames=oc, clamp_frames=cl, nblobs=sum(len(x["blobs"]) for x in rows))))

if __name__ == "__main__":
    main()
