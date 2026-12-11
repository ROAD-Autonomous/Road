import sys
sys.path.insert(0, '/workspace/road_vision')
import numpy as np, cv2
from sim.scenarios import ALL
import eval.evaluator as E
from eval.sweep import _kv
import road_vision.control.planner as P
import sim.world as W
tag, opts, tt = sys.argv[1], sys.argv[2], float(sys.argv[3])
sc = ALL[6](True); sc["opts"] = _kv(opts); sc["seed"] = 502
st = {}
_r = W.Renderer.render
def render(self, bus, s_cam, t):
    st["th"] = self.pitch; return _r(self, bus, s_cam, t)
W.Renderer.render = render
class TC(P.Controller):
    def step(self, img, v, *a, **kw):
        r = super().step(img, v, *a, **kw)
        if abs(self.t_run - tt) < 0.025:
            fs = self.fs_dbg
            x0, x1, y0, y1 = 380, 420, 235, 300
            print(tag, 'pitch_deg', round(np.degrees(st["th"]), 3))
            for k in ("fg", "diff"):
                if k in fs and fs[k] is not None:
                    print(k, [int(c) for c in fs[k][y0:y1, x0:x1].sum(1)])
            cv2.imwrite(f'/tmp/r87/img_{tag}.png', img[y0 - 40:y1 + 10, x0 - 40:x1 + 40])
        return r
E.run(sc, controller_cls=TC)
