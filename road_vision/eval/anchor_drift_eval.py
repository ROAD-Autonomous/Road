"""R27 offline: drift of the fs_lane anchor (last good est carried by the logged slew odometry jpsi_deg and v) against
GT camera lateral offset gt_lat_cam_m, over horizons of 5-20 s with no TURN in between. Offline, CARLA 미검증."""
import csv, glob, math, sys
import numpy as np
from road_vision.perception.freespace import Anchor

B = "reports/carla_laptop/"
KCLIP = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--kclip=")), 0.0))   # arc anchor from k_fit
ONLY = next((a.split("=")[1] for a in sys.argv if a.startswith("--only=")), "")
EXCL = "--no-hold-lc" in sys.argv     # also skip windows with a junction HOLD or a lane change (planner keeps the anchor there)
RUNS = sorted(glob.glob(B + "r24/data/base_*_frames.csv")) + sorted(glob.glob(B + "r26/data/*_frames.csv"))


def run(f, H=(5.0, 10.0, 15.0, 20.0), step_s=1.0):
    R = list(csv.DictReader(open(f)))
    t = np.array([float(r["t"]) for r in R]); v = np.array([float(r["v"]) for r in R])
    psi = np.radians([float(r["jpsi_deg"] or 0) for r in R]); gc = np.array([float(r["gt_lat_cam_m"]) for r in R])
    js = [r["junction"] for r in R]
    x = np.zeros(len(R)); y = np.zeros(len(R))
    for i in range(1, len(R)):
        dt = t[i] - t[i - 1]
        x[i] = x[i - 1] + v[i - 1] * dt * math.cos(psi[i - 1]); y[i] = y[i - 1] + v[i - 1] * dt * math.sin(psi[i - 1])
    out, last = {h: [] for h in H}, -1e9
    for i, r in enumerate(R):
        if js[i] != "LANE" or float(r["lane_conf"] or 0) < 0.9 or r["est_lat_m"] == "" or t[i] - last < step_s:
            continue
        est = float(r["est_lat_m"])
        if abs(est) > 2.5 or abs(est - gc[i]) > 0.5:          # anchor must start from a correct est (scored separately)
            continue
        last = t[i]
        th = 0.0                                             # lane heading at X 0 from the logged fit (R25+ logs)
        if r.get("th_lane") and r.get("k_fit"):
            th = math.atan(math.tan(math.radians(float(r["th_lane"]))) - float(r["k_fit"]) * 10.0)
        kap = float(np.clip(float(r["k_fit"]), -KCLIP, KCLIP)) if (KCLIP > 0 and r.get("k_fit")) else 0.0
        a = Anchor(); a.set(x[i], y[i], psi[i], est, th, 0.0, kap)
        for h in H:
            j = int(np.searchsorted(t, t[i] + h))
            if j >= len(R) or any(s == "TURN" for s in js[i:j + 1]) or (EXCL and any(
                    js[q] == "HOLD" or R[q]["lane_change"] not in ("", "IDLE") for q in range(i, j + 1))):
                continue
            e, _ = a.offset(x[j], y[j], psi[j])
            gy = np.array([float(q["gt_yaw_deg"]) for q in R[i:j + 1]])
            curve = np.abs((gy - gy[0] + 180) % 360 - 180).max() > 10.0   # GT heading changed > 10 deg: road curve
            out[h].append((e - gc[j], (e - est) - (gc[j] - gc[i]), curve))
    return out


if __name__ == "__main__":
    tot = {}
    for f in [f for f in RUNS if ONLY in f]:
        for h, L in run(f).items():
            tot.setdefault(h, []).extend(L)
    print("| horizon | segment | n | abs err median | p90 | max | share <= 1.5 m |")
    for h, L in sorted(tot.items()):
        A = np.array(L, dtype=float)
        for name, sel in (("all", np.ones(len(A), bool)), ("straight (GT yaw change <= 10 deg)", A[:, 2] == 0),
                          ("curve (> 10 deg)", A[:, 2] == 1)):
            a = np.abs(A[sel, 0])
            if len(a):
                print(f"| {h:.0f} s | {name} | {len(a)} | {np.median(a):.2f} | {np.percentile(a, 90):.2f} | {a.max():.2f} | "
                      f"{(a <= 1.5).mean() * 100:.0f}% |")
