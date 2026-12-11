"""R8-1 brake trigger trace.  python -m eval.brake_trace OUT.json SC_IDX NOISE SEED ['k=v,..']
For every unnecessary-brake event (same 'bad' rule as evaluator.run) log the detection/track that set brake_src:
ped -> the hit pedestrian track (Z, Y, dY, box, h*Z/f, hits, misses, age, conflict branch, latch);
lead -> lead track (Z, dZ, box, h*Z/f, hits, W); occlusion -> occ_d + occluder blobs. Plus GT (scoring only)."""
import json, sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from sim import world
from sim.world import EGO_D
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller
from road_vision import config as C

S = {}
_orig = world.Renderer.render
def _render(self, bus, s_front, t):
    S["s_front"] = s_front
    return _orig(self, bus, s_front, t)
E.Renderer.render = _render

def main():
    out, i, noise, seed = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])), int(sys.argv[4])
    opts = sys.argv[5] if len(sys.argv) > 5 else ""
    sc = ALL[i](noise); sc["opts"] = _kv(opts); sc["frame_log"] = True; sc["seed"] = seed
    objs = [("car", c) for c in sc["cars"]] + [("ped", p) for p in sc.get("peds", [])]
    rows, age = [], {}
    class TC(Controller):
        def step(self, img, v, side=None, **kw):
            r = super().step(img, v, side=side) if side is not None else super().step(img, v)
            n = len(rows)
            for t in self.peds.tracks:
                age.setdefault(id(t), n)
            d = self.dbg; rec = dict(src=d["brake_src"])
            hits = [(t, te, ta) for t, h, te, ta in d["ped_info"] if h]
            if hits:
                t, te, ta = min(hits, key=lambda q: q[0].Z)
                x, y, w, h = t.box
                rec["ped"] = dict(tid=id(t) % 100000, Z=round(t.Z, 2), Y=round(t.Y, 2), dY=round(t.dY, 2), box=list(t.box),
                                  H=round(h * t.Z / C.F, 2), hits=int(sum(t.hist)), miss=t.misses, age=n - age[id(t)],
                                  branch="corridor" if abs(t.Y) < C.CORRIDOR_HALF else ("approach" if te < 1e8 and getattr(t, "last_hit", 0) == 0 else "latch"),
                                  t_enter=round(te, 2) if te < 1e8 else None, latch=getattr(t, "last_hit", None),
                                  n_pdet=len(d["pdets"]), n_raw=len(self.pdets_raw))
            ld = d["lead"]
            if ld is not None:
                x, y, w, h = ld.box
                rec["lead"] = dict(Z=round(ld.Z, 2), dZ=round(ld.dZ, 2), box=list(ld.box), H=round(h * ld.Z / C.F, 2),
                                   hits=ld.hits, miss=ld.misses, W=round(ld.W_m, 2), a_acc=round(d["a_acc"], 2) if d["a_acc"] is not None else None)
            if d["occ_d"] is not None:
                rec["occ"] = dict(occ_d=round(d["occ_d"], 2), blobs=[(list(o["box"]), o["Z"] and round(o["Z"], 1)) for o in d["occ"]],
                                  side=[(round(t.Z, 1), int(t.confirmed), int(bool(getattr(t, "moving", False))), getattr(t, "img_moving", None),
                                         round(float(np.median(t.Mh)), 2) if getattr(t, "Mh", None) else None, t.hits, getattr(t, "park_n", 0), round(getattr(t, "v_scale", -99.0), 2), len(getattr(t, "Sh", ())))
                                        for t in getattr(self, "side", None).tracks] if getattr(self, "side", None) is not None else None)
            if getattr(self, "cutin", None) is not None:
                ct = self.cutin
                rec["cutin"] = dict(Z=round(ct.Z, 1), dY=round(ct.dY, 2), Y=round(float(np.median([q[1] for q in list(ct.Yh)[-5:]])), 2) if ct.Yh else None,
                                    hits=ct.hits, miss=ct.misses, M=round(float(np.median(ct.Mh)), 2) if ct.Mh else None)
            sf = S.get("s_front", 0.0)
            rec["gt"] = [(k, round(o.s - sf, 1), round(o.d - EGO_D, 1)) for k, o in objs if -5 < o.s - sf < 70][:4]
            rows.append(rec)
            return r
    r = E.run(sc, controller_cls=TC)
    fr = r["_frames"]
    ev, prev = [], 0
    for k, (a, b) in enumerate(zip(fr, rows)):
        if a["bad"] and not prev:
            run = 1
            while k + run < len(fr) and fr[k + run]["bad"]:
                run += 1
            ev.append(dict(t=a["t"], v=a["v"], a=a["a"], dur_s=round(run * C.DT, 2), gt_ped_dx=a["gt_dx"], gt_ped_d=a["gt_d"],
                           pre=[rows[j].get("ped") for j in range(max(0, k - 10), k, 5)], **b))
        prev = a["bad"]
    res = dict(sc=sc["name"], noise=noise, seed=seed, opts=opts, unb=r["unnecessary_brakes"], by=r["unnecessary_by_src"],
               ped_min=r.get("ped_min_dist_m"), collision=r["collision"], events=ev)
    json.dump(res, open(out, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o), indent=1)
    print(json.dumps({k: res[k] for k in ("sc", "seed", "unb", "by", "ped_min")}))

if __name__ == "__main__":
    main()
