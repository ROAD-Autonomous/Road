"""R8-14: per-frame stop trace. python eval/stop_dbg.py SC NOISE SEED ['k=v']
Columns: t v state alt stop_d GT_remaining(target - s_front) err(stop_d - GT) box_meas(Zo - D0) lead(Z - D0) src accel"""
import sys
sys.path.insert(0, '/workspace/road_vision')
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
from road_vision.control.planner import Controller, D0
i, nz, sd = int(sys.argv[1]), bool(int(sys.argv[2])), int(sys.argv[3])
sc = ALL[i](nz); sc["opts"] = _kv(sys.argv[4] if len(sys.argv) > 4 else ""); sc["seed"] = sd; sc["frame_log"] = True
rows = []
class TC(Controller):
    def step(self, img, v, *a, **kw):
        r = super().step(img, v, *a, **kw)
        ob = self.box; ld = self.dbg.get("lead")
        rows.append((self.state, int(self.alt), self.stop_d, None if not ob or ob.get("Zo") is None else ob["Zo"] - D0,
                     None if ld is None else ld.Z - D0))
        return r
res = E.run(sc, controller_cls=TC)
fr = res["_frames"]; tgt = fr[-1]["s_front"] - res["stop_err_m"]
f = lambda x: None if x is None else round(float(x), 2)
for (st, alt, sd_, zo, ld), q in zip(rows, fr):
    if st != "CRUISE" and sd_ is not None and tgt - q["s_front"] < 40:
        g = tgt - q["s_front"]
        print(q["t"], f(q["v"]), st, alt, f(sd_), f(g), f(sd_ - g), f(zo), f(ld), q["src"], f(q["a"]))
print("stop_err", res.get("stop_err_m"), "min_gap", res.get("min_gap_m"), "frames", len(fr), len(rows))
