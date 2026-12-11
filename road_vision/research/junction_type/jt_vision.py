"""R34-7 camera-only intersection-type cue (offline research, not on the drive path): which branches open ahead.
Road surface mask -> ground plane (road_vision.perception.distance flat-ground model, the drive stack's camera) ->
per forward distance X (6-40 m) the lateral asphalt extent to the left and right of the bus axis (paint / stripe gaps
up to GAP_M bridged) and the asphalt fraction of a straight corridor far ahead.
  left open  : left extent exceeds the near-road extent by >= DELTA m over >= BAND m of X in 10-35 m (a side road)
  right open : same on the right
  straight   : the asphalt corridor |Y| < 1.5 m runs on to >= SFAR m (a T stem ends at the far kerb of the cross road)
Type from the flags as jt_gt.type_of. Masks: 'color' (freespace.road_mask, HSV asphalt) or 'yolop' (YOLOP-320
drivable head, models/yolop-320-320.onnx)."""
import numpy as np

XS = np.arange(6.0, 40.01, 1.0)
YMAX, STEP, GAP_M = 25.0, 0.25, 0.75
P0 = dict(delta=5.0, band=4.0, sfar=50.0)


def _sample(m, X, Y):
    from road_vision.perception import distance as D
    u, v = D.ground_to_pixel(X, Y)
    u, v = np.round(u).astype(int), np.round(v).astype(int)
    ok = (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
    out = np.zeros(np.shape(X), bool)
    out[ok] = m[v[ok], u[ok]]
    return out, ok


def extent(m, X, sign):
    """Lateral asphalt run from the bus axis at distance X towards sign (+1 left, -1 right), gaps <= GAP_M bridged."""
    ys = np.arange(0.0, YMAX, STEP)
    a, ok = _sample(m, np.full(ys.shape, X), sign * ys)
    a &= ok
    if not a[:int(1.5 / STEP)].any():
        return 0.0
    gap, last = 0, 0.0
    for i, s in enumerate(a):
        if s:
            gap, last = 0, i * STEP
        else:
            gap += 1
            if gap * STEP > GAP_M:
                break
    return last


def features(m):
    L = np.array([extent(m, x, +1) for x in XS]); R = np.array([extent(m, x, -1) for x in XS])
    return dict(L=L, R=R, straight=fwd_reach(m))


def fwd_reach(m, x_max=90.0):
    """Farthest X (m) the asphalt corridor |Y| < 1.5 m runs on from the bus (a < 0.3 stretch of >= 3 m ends it)."""
    xs = np.arange(6.0, x_max + 0.01, 1.0)
    Xg, Yg = np.meshgrid(xs, np.linspace(-1.5, 1.5, 7))
    a, ok = _sample(m, Xg, Yg)
    frac = np.where(ok.any(0), (a & ok).sum(0) / np.maximum(ok.sum(0), 1), 0.0)
    low = 0
    for x, fr in zip(xs, frac):
        low = low + 1 if fr < 0.3 else 0
        if low >= 3:
            return float(x - 3)
    return float(xs[-1])


def branch_open(ext, delta, band):
    base = float(np.median(ext[(XS >= 6) & (XS <= 9)]))
    w = (XS >= 10) & (XS <= 35)
    hit = ext[w] >= base + delta
    run = best = 0
    for h in hit:
        run = run + 1 if h else 0; best = max(best, run)
    return best * 1.0 >= band


def classify(feat, p=P0):
    o = ""
    if branch_open(feat["L"], p["delta"], p["band"]):
        o += "L"
    if feat["straight"] >= p["sfar"]:
        o += "S"
    if branch_open(feat["R"], p["delta"], p["band"]):
        o += "R"
    return o


def mask(img, src, yolop=None):
    if src == "color":
        from road_vision.perception.freespace import road_mask
        return road_mask(img)
    return yolop.drivable(img)
