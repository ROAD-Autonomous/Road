"""HYBRID: YOLOP distillation targets for the waypoint backbone's auxiliary heads (offline, CARLA 미검증).
Per labelled frame of index.json: YOLOP-320 drivable-area and lane-line masks (perception/yolop.YOLOP.both), cut to the
waypoint input crop (rows below crop_top, lathead preprocess) and pooled to AUX_HW: share of positive pixels per cell >=
DA_THR (drivable) / LL_THR (lane line, thin). Saved per run as npz (n, da, ll; uint8 0/1). Targets only: the runtime
does not run YOLOP when the aux heads replace it.
  python -m train.wp.yolop_targets runs/m2_waypoint/index.json --out runs/hybrid/yolop_t --procs 8"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np

AUX_HW = (36, 112)        # = waypoint input 72 x 224 / 2
DA_THR, LL_THR = 0.5, 0.2
CROP_TOP = 0.45           # = road_vision.perception.lathead.SPEC_DEFAULT crop_top


def pool_mask(m, thr, crop_top=CROP_TOP, hw=AUX_HW):
    import cv2
    y0 = int(round(m.shape[0] * crop_top))
    f = cv2.resize(m[y0:].astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
    return (f >= thr).astype(np.uint8)


def frame_n(path):
    return int(os.path.splitext(os.path.basename(path))[0])


def run_one(args):
    run, paths, out_dir = args
    import cv2
    from road_vision.perception.yolop import YOLOP
    out = os.path.join(out_dir, run + ".npz")
    if os.path.exists(out):
        return run, "cached"
    yo, t0 = YOLOP(threads=1), time.time()
    N, DA, LL = [], [], []
    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue
        da, ll = yo.both(img)
        N.append(frame_n(p)); DA.append(pool_mask(da, DA_THR)); LL.append(pool_mask(ll, LL_THR))
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, n=np.array(N, np.int32), da=np.array(DA, np.uint8), ll=np.array(LL, np.uint8))
    os.replace(tmp, out)
    return run, f"{len(N)} frames {time.time() - t0:.0f} s"


def load(aux_dir, run):
    z = np.load(os.path.join(aux_dir, run + ".npz"))
    return {int(n): i for i, n in enumerate(z["n"])}, z["da"], z["ll"]


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("index"); ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True); os.environ.setdefault("OMP_NUM_THREADS", "1")
    by = {}
    for f in json.load(open(a.index))["rec"]:
        by.setdefault(f["run"], []).append(f["path"])
    with Pool(a.procs) as pool:
        for run, msg in pool.imap_unordered(run_one, [(r, sorted(set(p)), a.out) for r, p in sorted(by.items())]):
            print(run, msg, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
