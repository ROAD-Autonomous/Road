"""R7: per-frame stop-line trace.  python -m eval.stop_trace OUT.csv SC_IDX NOISE SEED ['k=v,..']
Wraps detect_stop_line (no behaviour change) and records every white-row group (band) the detector saw:
image rows, range Z, band depth in metres, fill fraction; joins GT distance from the evaluator's stop log and the
GT shadow list (scoring/diagnosis only)."""
import csv, os, sys, tempfile
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from sim import world
from eval.evaluator import run
from eval.sweep import _kv
from road_vision import config as C
from road_vision.control import planner
from road_vision.perception import stop_marker
from road_vision.perception.distance import row_to_distance

REC = []
_orig = stop_marker.detect_stop_line

def bands(img, lane_center_px=None, y_h=C.CY):
    hls = cv2.cvtColor(img[int(C.CY) + 4:], cv2.COLOR_BGR2HLS)
    l = hls[..., 1].astype(np.float32)
    th = l - cv2.blur(l, (1, 31))
    white = (th > 30) & (hls[..., 2] < 70)
    rows = []
    for r in range(white.shape[0]):
        y = r + int(C.CY) + 4
        Z = row_to_distance(y, y_h)
        half_px = 0.5 * C.LANE_W * C.F / Z
        uc = C.CX if lane_center_px is None else lane_center_px(Z)
        u0, u1 = int(max(0, uc - 0.8 * half_px)), int(min(C.IMG_W, uc + 0.8 * half_px))
        if u1 - u0 > 4:
            fr = white[r, u0:u1].mean()
            if fr > 0.55:
                rows.append((y, fr, float(l[r, u0:u1].mean()), float(th[r, u0:u1].mean())))
    grp = []
    for y, fr, L, T in rows:
        if grp and y == grp[-1][-1][0] + 1:
            grp[-1].append((y, fr, L, T))
        else:
            grp.append([(y, fr, L, T)])
    out = []
    for g in grp:
        y0, y1 = g[0][0], g[-1][0]
        Zfar, Znear = row_to_distance(y0 - 0.5, y_h), row_to_distance(y1 + 0.5, y_h)
        out.append(dict(y0=y0, y1=y1, Z=row_to_distance(y1 + 0.5, y_h), depth_m=Zfar - Znear,
                        fill=np.mean([a[1] for a in g]), L=np.mean([a[2] for a in g]), tophat=np.mean([a[3] for a in g])))
    return out

def wrapped(img, lane_center_px=None, y_h=C.CY):
    res = _orig(img, lane_center_px, y_h)
    REC.append(dict(res=res, bands=bands(img, lane_center_px, y_h)))
    return res

if __name__ == "__main__":
    out, i, noise, seed = sys.argv[1], int(sys.argv[2]), bool(int(sys.argv[3])), sys.argv[4]
    sc = ALL[i](noise)
    if seed != "base":
        sc["seed"] = int(seed)
    sc["opts"] = _kv(sys.argv[5]) if len(sys.argv) > 5 else {}
    planner.detect_stop_line = wrapped
    steps = []
    orig_logic = planner.Controller._stop_logic
    def logic(self, img, v, dt, center, y_h):
        n = len(REC)
        r = orig_logic(self, img, v, dt, center, y_h)
        steps.append((n if len(REC) > n else None, self.stop_d, self.state, v))
        return r
    planner.Controller._stop_logic = logic
    shadows = []
    orig_init = world.Renderer.__init__
    def rinit(self, *a, **k):
        orig_init(self, *a, **k); shadows.extend(self.shadows)
    world.Renderer.__init__ = rinit
    d = tempfile.mkdtemp()
    r = run(sc, None, d)
    log = list(csv.DictReader(open(f"{d}/{sc['name']}_{'noise' if noise else 'clean'}_stop_log.csv")))
    print("result", {k: r.get(k) for k in ("stop_err_m", "route_complete", "unnecessary_brakes", "collision")})
    print("shadows(s,depth) near stop:", [(round(s, 1), round(dd, 1)) for s, dd in shadows if 100 < s < 400])
    # join: stop_logic is called on the same frames as stop_log only while APPROACH; map by time order of calls
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t", "gt_d", "est_d", "v", "state", "used_Z", "n_bands", "band_Z", "band_depth_m", "band_fill", "band_L", "band_tophat", "band_gt_s", "band_err_m"])
        # stop_logic call k corresponds to the stop_log frame where est_d updates; align by counting frames with calls
        k = 0
        call_frames = len(steps)
        start = 0
        for j, row in enumerate(log):
            if j < start or k >= len(steps):
                continue
            n, sd, st, v = steps[k]; k += 1
            rec = REC[n] if n is not None else None
            if rec is None:
                w.writerow([row["t"], row["gt_d"], row["est_d"], row["v"], st, "", 0] + [""] * 7); continue
            used = rec["res"][1] if rec["res"] else ""
            if not rec["bands"]:
                w.writerow([row["t"], row["gt_d"], row["est_d"], row["v"], st, used, 0] + [""] * 7)
            s_front = sc["stop_s"] - float(row["gt_d"])
            for b in rec["bands"]:
                gs = s_front + b["Z"]
                w.writerow([row["t"], row["gt_d"], row["est_d"], row["v"], st, used, len(rec["bands"]), round(b["Z"], 2), round(b["depth_m"], 2),
                            round(b["fill"], 2), round(b["L"], 1), round(b["tophat"], 1), round(gs, 1), round(b["Z"] - float(row["gt_d"]), 2)])
    print("wrote", out, "calls", len(steps), "log", len(log))
