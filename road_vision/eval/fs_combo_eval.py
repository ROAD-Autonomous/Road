"""R26 offline: color vs YOLOP vs combined freespace corridor masks on the R25 CARLA windows (reports/carla_laptop/r25/win).
Most frames are overlays: strongly saturated drawn pixels (lines, mask dots) are inpainted before both masks.
Corridor = R25 freespace.corridor along the logged steer arc. Per-frame flags (no EMA). Offline, CARLA 미검증."""
import csv, glob, os, re, sys, pickle, math
import numpy as np, cv2
from road_vision import config as C
from road_vision.perception import freespace as FS, yolop as YP

B = "reports/carla_laptop/r25/win/"


def clean(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    drawn = ((hsv[..., 1] > 170) & (hsv[..., 2] > 150)).astype(np.uint8)
    return cv2.inpaint(img, cv2.dilate(drawn, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)


def rows():
    y, out = YP.YOLOP(), []
    for run in sorted(glob.glob(B + "w25_*")):
        fr = {f"{float(r['t']):.2f}": r for r in csv.DictReader(open(run + "/frames.csv"))}
        for p in sorted(glob.glob(run + "/w*/*.png")):
            t = float(re.search(r"_(\d+\.\d+)\.png", p).group(1)); r = fr.get(f"{t:.2f}")
            if r is None:
                continue
            im = cv2.imread(p)
            im = clean(im) if "overlay" in p else im
            k = math.tan(float(r["steer_rad"])) / C.WHEELBASE
            mc, my = FS.road_mask(im), y.drivable(im)
            out.append(dict(run=os.path.basename(run), win=p.split("/")[-2], t=t, gc=float(r["gt_lat_cam_m"]), js=r["junction"],
                            fc=FS.corridor(mc, k), fy=FS.corridor(my, k),
                            ac=[FS.corridor(mc, a) for a in FS.ARCS], ay=[FS.corridor(my, a) for a in FS.ARCS], log_frac=r["fs_frac"], log_on=r["fs_on"], src=r.get("fs_src") or "0",
                            raw="raw" in os.path.basename(p)))
    return out


if __name__ == "__main__" and len(sys.argv) <= 2:
    R = rows()
    pickle.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/fs_combo.pkl", "wb"))
    print(len(R), "frames")


CANDS = {   # (color frac fc, YOLOP frac fy) -> trigger this frame
    "color": lambda c, y: c < 0.30,
    "yolop": lambda c, y: y < 0.80,
    "AND": lambda c, y: c < 0.30 and y < 0.80,
    "OR": lambda c, y: c < 0.30 or y < 0.80,
    "color+y|unc(0.30-0.60)": lambda c, y: c < 0.30 or (c < 0.60 and y < 0.80),
    "color+y|unc(0.30-0.45)": lambda c, y: c < 0.30 or (c < 0.45 and y < 0.80),
}


def trig_fracs(r):
    """(fc, fy) along the arc the guard judged. Guard off: logged steer is that arc. Guard on: the logged steer is the
    best arc, so take the arcs whose in-run source fraction matches the logged fs_frac (+-0.05) and the median of both."""
    if r["log_on"] in ("", "0.0", "0") or r["log_frac"] == "":
        return r["fc"], r["fy"]
    own = np.array(r["ay"] if r["src"] in ("1", "1.0") else r["ac"]); lf = float(r["log_frac"])
    sel = np.abs(own - lf) <= 0.05
    if not sel.any():
        sel = np.abs(own - lf) == np.abs(own - lf).min()
    return float(np.median(np.array(r["ac"])[sel])), float(np.median(np.array(r["ay"])[sel]))


def summary(R, R380c, R380y):
    sets = {}
    for r in R:
        c, y = trig_fracs(r)
        ppt = r["run"][4] in "fy"
        exact = r["log_on"] in ("", "0.0", "0")
        tag = []
        if r["run"] == "w25_r1" and r["t"] in (118.0, 126.0, 140.0, 141.0):
            tag.append("r9 planter (pos)")
        elif r["run"] == "w25_y2" and r["t"] >= 106:
            tag.append("fsy2 sidewalk (pos)")
        elif abs(r["gc"]) <= 1.5:
            tag.append("win normal |gc|<=1.5")
            if ppt and r["t"] >= 80:
                tag.append("ppt post-curve |gc|<=1.5")
        for k in tag:
            sets.setdefault(k, []).append((c, y))
            if exact:
                sets.setdefault(k + " exact", []).append((c, y))
    for a, b in zip(R380c, R380y):
        assert a[0] == b[0] and a[1] == b[1]
        if abs(a[2]) <= 1 and a[3] == "LANE":
            sets.setdefault("R25 normal LANE 44", []).append((a[4], b[4]))
        if a[2] <= -2:
            sets.setdefault("R25 off-right gt<=-2 (pos)", []).append((a[4], b[4]))
        if a[0] == "r20/ppt_raw/w72-77" and a[1] >= 75.5:
            sets.setdefault("r20 t75.5-77 timing", []).append((a[1], a[4], b[4]))
    return sets


if __name__ == "__main__" and len(sys.argv) > 2:
    R = pickle.load(open(sys.argv[1], "rb"))
    R380c, R380y = pickle.load(open(sys.argv[2], "rb")), pickle.load(open(sys.argv[3], "rb"))
    S = summary(R, R380c, R380y)
    keys = [k for k in S if "timing" not in k]
    print("| candidate | " + " | ".join(f"{k} (n={len(S[k])})" for k in keys) + " |")
    for name, f in CANDS.items():
        print(f"| {name} | " + " | ".join(f"{sum(f(c, y) for c, y in S[k])}/{len(S[k])}" for k in keys) + " |")
    for name, f in CANDS.items():
        print(name, "r20 first trigger t:", next((t for t, c, y in S["r20 t75.5-77 timing"] if f(c, y)), None))
