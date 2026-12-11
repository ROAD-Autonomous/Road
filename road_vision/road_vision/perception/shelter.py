"""R14-3: classical (OpenCV) bus-shelter detector for the CARLA stop logic. OFF by default: StopManager uses the
untuned stub until this is tuned and validated on real CARLA stop frames (eval/shelter_score.py over the
stops_frames.csv a route_ppt / route9 run writes). Until then it is only tested on synthetic images. CARLA 미검증.

Shelter model (no map, no GT): on the kerb side of the road, a structure of near-vertical posts / panel edges
standing on the ground below the horizon, 1.8-4.5 m tall, with a horizontal roof edge across its top, that does NOT
run off the top of the image (buildings and trees do). Seen from the lane a shelter 3-5 m to the side is nearly
end-on beyond ~15 m (a 4 m long shelter at Z 20 m spans ~6 px), so the near END panel and the roof slab over it carry
most of the signal; the roof sits near the horizon row because it is about as high as the camera (3 m).
Distance: the lowest image row of the structure is its nearest ground contact, Z = f*H / (y_b - y_h) (pitch 0 or the
online horizon). dist_m = Z + offset_m; offset_m (shelter near edge -> stop point) is fitted by the scoring harness.

Candidate features per structure (all reported in det["feat"] so the harness can re-weight them):
  posts   number of distinct vertical edge runs (column-projection peaks of the vertical-edge mask)
  roof    fraction of the structure width covered by a LOCAL horizontal edge in its top band (an edge that runs far
          past the structure, e.g. the horizon or a building line, does not count)
  fill    vertical-edge pixels / box area (panel texture)
  h_m     physical height from the box height and Z
  lat_m   lateral offset of the box centre (kerb side +), from its centre column and Z
  top_runs  edge runs over the box that touch the image top (dropped before grouping: buildings, trees, tall poles)"""
import json, os
import numpy as np
import cv2
from .. import config as C

DEFAULT = dict(
    side=1,               # +1: kerb on the right of the image (right-hand traffic, CARLA Town10), -1 left
    edge_thr=40.0,        # |Sobel| threshold on the grey image
    v_len=12,             # px, minimum vertical run of a post / panel edge (2.6 m tall at 45 m = 18 px)
    h_len=6,              # px, minimum horizontal run of the roof edge
    group_m=2.5,          # m sideways at the structure's distance: edge runs closer than this are one structure
    group_dy=0.25,        # runs stand on the same ground row within this fraction of their dy below the horizon
    h_min_m=1.8, h_max_m=4.5,
    lat_min_m=1.5, lat_max_m=12.0,
    z_min_m=5.5, z_max_m=60.0,
    posts_min=1,          # an end-on shelter at > 15 m shows one edge pair; posts are a score term
    roof_wide=1.6,        # a roof edge wider than roof_wide * box width + 10 px is a horizon / kerb line, not a roof
    roof_band=0.25,       # top fraction of the box searched for the roof edge
    w_posts=0.4, w_roof=0.4, w_fill=0.2,
    score_min=0.55,
    offset_m=0.0,         # dist_m = Z_near + offset_m (fit on real frames)
)


def _peaks(col, min_sep):
    """Distinct column groups of a 1-D projection (runs of non-zero columns, merged if closer than min_sep)."""
    idx = np.flatnonzero(col > 0)
    if len(idx) == 0:
        return 0
    return 1 + int(np.sum(np.diff(idx) > min_sep))


class CvShelterDetector:
    """detect(bgr) -> None or dict(dist_m, conf, box=(x, y, w, h), feat=dict). Same interface as
    eval.carla_route.ShelterDetector."""
    name = "cv_shelter (R14, untuned: synthetic only)"

    def __init__(self, **p):
        unknown = set(p) - set(DEFAULT)
        if unknown:
            raise ValueError(f"unknown shelter params {sorted(unknown)}")
        self.p = {**DEFAULT, **p}

    @classmethod
    def from_file(cls, path):
        """Params JSON written by eval/shelter_score.py (<out>_best_params.json); a missing file -> defaults."""
        if path and os.path.exists(path):
            d = cls(**json.load(open(path, encoding="utf-8")))
            d.name = f"cv_shelter (params {os.path.basename(path)})"
            return d
        return cls()

    def masks(self, bgr):
        p = self.p
        g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
        gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)); gy = np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
        ex = ((gx > p["edge_thr"]) & (gx > 1.5 * gy)).astype(np.uint8)
        ey = ((gy > p["edge_thr"]) & (gy > 1.5 * gx)).astype(np.uint8)
        vert = cv2.morphologyEx(ex, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(p["v_len"]))))
        hor = cv2.morphologyEx(ey, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (int(p["h_len"]), 1)))
        return vert, hor

    def runs(self, vert, y_h):
        """Vertical edge runs (connected components of the vertical-edge mask) on the kerb side, standing on the
        ground (bottom below the horizon). Runs that touch the image top (buildings, trees, tall poles) are dropped
        and counted separately."""
        p = self.p
        n, lab, st, _ = cv2.connectedComponentsWithStats(vert, connectivity=8)
        keep, top = [], []
        for k in range(1, n):
            x, y, w, h, a = (int(v) for v in st[k])
            xc = x + w / 2.0
            if p["side"] * (xc - C.CX) <= 0:
                continue
            (top if y <= 1 else keep).append(dict(x0=x, x1=x + w, y0=y, y1=y + h, area=a, xc=xc))
        cont = lambda r: any(abs(t["y1"] - r["y0"]) <= 4 and t["x1"] > r["x0"] and t["x0"] < r["x1"] for t in top)
        low = [r for r in keep if cont(r)]                   # lower part of a tall edge split where its background
        return [r for r in keep if not cont(r)], top + low   # changes (sky -> road at the horizon row)

    def groups(self, runs, y_h):
        """Union runs that stand on about the same ground row (bottom dy within GROUP_DY) and are within GROUP_M
        metres of each other sideways at that distance."""
        p, n = self.p, len(runs)
        par = list(range(n))
        def f(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for i in range(n):
            for j in range(i + 1, n):
                a, b = runs[i], runs[j]
                dya, dyb = a["y1"] - 2.0 - y_h, b["y1"] - 2.0 - y_h
                if min(dya, dyb) <= 2.0 or abs(dya - dyb) > max(3.0, p["group_dy"] * max(dya, dyb)):
                    continue
                gap = max(a["x0"], b["x0"]) - min(a["x1"], b["x1"])
                if gap <= C.F * p["group_m"] * max(dya, dyb) / (C.F * C.CAM_H):     # px per group_m at that Z
                    par[f(i)] = f(j)
        out = {}
        for i in range(n):
            out.setdefault(f(i), []).append(runs[i])
        return list(out.values())

    def candidates(self, bgr, y_h=None):
        p = self.p
        y_h = C.CY if y_h is None else y_h
        vert, hor = self.masks(bgr)
        keep, top = self.runs(vert, y_h)
        nh, hl, hs, _ = cv2.connectedComponentsWithStats(hor, connectivity=8)
        out = []
        for g in self.groups(keep, y_h):
            x0, x1 = min(r["x0"] for r in g), max(r["x1"] for r in g)
            y0, y1 = min(r["y0"] for r in g), max(r["y1"] for r in g)
            bw, bh = x1 - x0, y1 - y0
            y_b = y1 - 2.0                                       # blur + 3x3 Sobel widen the edge run by ~1 px each end
            dy = y_b - y_h
            if dy <= 2.0:
                continue
            Z = C.F * C.CAM_H / dy
            cols = np.zeros(bw, bool)
            for r in g:
                cols[r["x0"] - x0: r["x1"] - x0] = True
            band = max(3, int(p["roof_band"] * bh))
            cov = np.zeros(bw, bool)
            for j in range(1, nh):                              # local roof edges in the top band
                hx, hy, hw, hh, _ = (int(v) for v in hs[j])
                if hy + hh < y0 - 4 or hy > y0 + band or hw > p["roof_wide"] * bw + 10:
                    continue
                a0, a1 = max(hx, x0), min(hx + hw, x1)
                if a1 > a0:
                    cov[a0 - x0: a1 - x0] = True
            feat = dict(posts=_peaks(cols.astype(np.uint8), 1), roof=float(cov.mean()),
                        fill=sum(r["area"] for r in g) / max(1.0, bw * bh), h_m=bh * Z / C.F,
                        lat_m=p["side"] * ((x0 + x1) / 2.0 - C.CX) * Z / C.F, z_m=Z,
                        top_runs=sum(1 for t in top if t["x1"] > x0 and t["x0"] < x1))
            score = (p["w_posts"] * min(feat["posts"] / 2.0, 1.0) + p["w_roof"] * feat["roof"]
                     + p["w_fill"] * min(feat["fill"] / 0.15, 1.0))
            ok = (feat["posts"] >= p["posts_min"] and p["h_min_m"] <= feat["h_m"] <= p["h_max_m"]
                  and p["lat_min_m"] <= feat["lat_m"] <= p["lat_max_m"] and p["z_min_m"] <= Z <= p["z_max_m"])
            out.append(dict(dist_m=Z + p["offset_m"], conf=float(score), box=(int(x0), int(y0), int(bw), int(bh)),
                            feat=feat, ok=bool(ok and score >= p["score_min"])))
        return out

    def detect(self, bgr, y_h=None):
        c = [d for d in self.candidates(bgr, y_h) if d["ok"]]
        if not c:
            return None
        best = max(c, key=lambda d: (d["conf"], -d["dist_m"]))
        return {k: best[k] for k in ("dist_m", "conf", "box", "feat")}


def project(Z, Y, h):
    """Camera-frame point (Z forward, Y kerb side +, h above ground) -> pixel (u, v), pitch 0. For synthetic tests."""
    return C.CX + C.F * Y / Z, C.CY + C.F * (C.CAM_H - h) / Z


def _poly(img, pts3, colour):
    q = np.array([project(z, y, h) for z, y, h in pts3], np.float32)
    cv2.fillConvexPoly(img, np.round(q).astype(np.int32), colour)


def synth(shelter=None, size=None, seed=0, pole=None, building=None):
    """Synthetic road frame (sky, grey road) with optional objects, drawn with the pinhole model at pitch 0:
    shelter  = dict(z=near end m, lat=road-side face offset m, length, depth, height m): dark glass side face, darker
               near end panel, light roof slab 0.2 m thick overhanging 0.2 m
    pole     = dict(z, lat, height): a 0.15 m sign pole (no roof)
    building = dict(z, lat): a facade running off the image top.
    Not a CARLA image: only for unit tests of the detector geometry and gates."""
    W, H = size or (C.IMG_W, C.IMG_H)
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    img[: int(C.CY)] = (200, 180, 160)
    img[int(C.CY):] = (95, 95, 95)
    if building:
        b = building
        _poly(img, [(b["z"], b["lat"], 0.0), (b["z"] + 60, b["lat"], 0.0), (b["z"] + 60, b["lat"], 40.0),
                    (b["z"], b["lat"], 40.0)], (120, 130, 150))
    if pole:
        q = {**dict(z=15.0, lat=3.5, height=3.0), **pole}
        _poly(img, [(q["z"], q["lat"], 0.0), (q["z"], q["lat"] + 0.15, 0.0), (q["z"], q["lat"] + 0.15, q["height"]),
                    (q["z"], q["lat"], q["height"])], (50, 50, 50))
    if shelter:
        s = {**dict(z=20.0, lat=4.0, length=4.0, depth=1.5, height=2.5), **shelter}
        z0, z1, y0, y1, h = s["z"], s["z"] + s["length"], s["lat"], s["lat"] + s["depth"], s["height"]
        _poly(img, [(z0, y0, 0.0), (z1, y0, 0.0), (z1, y0, h), (z0, y0, h)], (70, 75, 80))         # glass side face
        _poly(img, [(z0, y0, 0.0), (z0, y1, 0.0), (z0, y1, h), (z0, y0, h)], (45, 50, 55))         # near end panel
        _poly(img, [(z0 - 0.2, y0 - 0.2, h), (z0 - 0.2, y1 + 0.2, h), (z0 - 0.2, y1 + 0.2, h + 0.2),
                    (z0 - 0.2, y0 - 0.2, h + 0.2)], (210, 210, 205))                               # roof slab, near end
    return np.clip(img.astype(np.int16) + rng.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)
