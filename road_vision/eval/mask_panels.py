"""R4 evidence images.  python -m eval.mask_panels
1) reports/frames/r4_rowfilter_before_after.png : S1 noise-on, GT pedestrian 8-15 m near a tree-shadow band.
   [image | R3 mask (row filter ON) | same mask, row filter OFF | R4: profile fg | R4: motion residual]
2) reports/frames/r4_s4_stopbox.png : S4 noise-off under the R3 config at the unnecessary occlusion brake:
   [image + occluder box | blue stop-box mask]"""
import os, sys
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from eval import evaluator as E
from road_vision import config as C
from road_vision.control import planner as P
from road_vision.perception import objects as O
import sim.world as W
FR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "frames")
g = lambda m: cv2.cvtColor(m.astype(np.uint8) * 255, cv2.COLOR_GRAY2BGR)
lab = lambda im, t: cv2.putText(im, t, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
gt, done = {}, {}
_ps = W.Ped.step
def pstep(self, s_front, dt):
    gt[id(self)] = (self.s - s_front, self.walking); return _ps(self, s_front, dt)
W.Ped.step = pstep
_step = P.Controller.step

def panel1(self, img, v, dt=0.05):
    out = _step(self, img, v, dt)
    if "p1" in done or not any(8 <= z <= 15 for z, w in gt.values()) or self.dbg["center"] is None:
        return out
    c = self.dbg["center"]; saved = dict(C.OPTS)
    roi3 = O.lane_roi(c, C.CY, img.shape, 5.5, 5.8, 45.0)
    C.OPTS.update(row_filter=True, stopbox_excl=False); a = O.free_space(img, c, C.CY)["diff"] & roi3
    C.OPTS.update(row_filter=False); b = O.free_space(img, c, C.CY)["diff"] & roi3
    C.OPTS.clear(); C.OPTS.update(saved)
    if (b & ~a).sum() < 150:                         # want a frame where the row filter actually erased something
        return out
    fs = O.free_space(img, c, C.CY)
    from road_vision.perception.background import BackgroundProfile, fg_mask
    O.add_profile_fg(fs, fg_mask(img, self.bgp.P if self.bgp.P is not None else self.bgp.update(img, c, C.CY), BackgroundProfile.band_image(c, C.CY)))
    res = self.dbg["res"] if self.dbg["res"] is not None else np.zeros(img.shape[:2], bool)
    ims = [lab(img.copy(), "noise on, GT ped 8-15 m"), lab(g(a), "R3 mask, row filter ON"), lab(g(b), "row filter OFF"),
           lab(g(fs["fg"]), "R4 profile fg + chroma"), lab(g(res), "R4 motion residual")]
    cv2.imwrite(f"{FR}/r4_rowfilter_before_after.png", np.vstack([np.hstack(ims[:3]), np.hstack(ims[3:] + [np.zeros_like(img)])]))
    done["p1"] = 1
    return out

def panel2(self, img, v, dt=0.05):
    out = _step(self, img, v, dt)
    if "p2" not in done and self.dbg["brake_src"] == "occlusion":
        a = img.copy()
        for q in self.dbg["occ"]:
            x, y, w, h = q["box"]; cv2.rectangle(a, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.imwrite(f"{FR}/r4_s4_stopbox.png", np.hstack([lab(a, "S4 R3-config occlusion brake"), lab(g(O.stopbox_mask(img)), "blue stop-box mask")]))
        print("s4 occluders at brake:", [(q["box"], q["Z"]) for q in self.dbg["occ"]], "stop_d", self.dbg["stop_d"])
        done["p2"] = 1
    return out

if __name__ == "__main__":
    P.Controller.step = panel1
    E.run(ALL[4](True))
    if 'p1' not in done:
        E.run(ALL[6](True))
    P.Controller.step = panel2
    sc = ALL[1](False)
    sc["opts"] = dict(mc=False, row_filter=True, lit=True, stopbox_excl=False, sidewalk_roi=False, cw_zone=False)
    E.run(sc)
    print(done)
