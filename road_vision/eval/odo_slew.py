"""R24: offline check of the odometry steering slew model against CARLA gt_yaw_deg (scoring only, never used to drive).
Odometry yaw = sum odo_yaw_gain * v * tan(delta) / WHEELBASE * dt with delta = the previous steering command (R14-R22)
or that command slew-limited to rate rad/s (R24 odo_steer_slew). Metric: |heading change error| over 2 s windows (v > 0.5).
Usage: python -m eval.odo_slew  (leave-one-out over the r20-r23c logs that have gt_yaw_deg)."""
import csv
import math
import os
import numpy as np

L, GAIN, WIN_S = 6.0, 0.946, 2.0
STEER_RAD_PER_UNIT = 1.112      # |steer_rad / carla_steer|, median 1.094-1.135 over 18 logs
RATES = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0)   # carla_steer units / s
B = os.path.join("reports", "carla_laptop")
IN_SAMPLE = ["r23/ppt_frames.csv", "r23/r9_frames.csv", "r22/r9_frames.csv", "r21/ppt_frames.csv"]   # Elon's 4-log fit
HELD_OUT = ["r20/ppt_frames.csv", "r20/r9_frames.csv", "r21/r9_frames.csv", "r22/ppt_frames.csv", "r22b/ppt_frames.csv",
            "r22b/r9_frames.csv", "r23b/ppt_frames.csv", "r23b/r9_frames.csv", "r23c/c_ppt_frames.csv",
            "r23c/c_r9_frames.csv", "r23c/d_ppt_frames.csv", "r23c/e_ppt_frames.csv", "r23c/f_ppt_frames.csv",
            "r23c/g_r9_frames.csv"]


def load(path):
    rows = [r for r in csv.DictReader(open(path)) if r.get("gt_yaw_deg", "") != ""]
    return np.array([[float(r["t"]), float(r["v"]), float(r["steer_rad"]), float(r["gt_yaw_deg"])] for r in rows])


def odo_yaw_deg(a, rate=None):
    """rate: slew limit in carla_steer units/s (None = command as is)."""
    t, v, st = a[:, 0], a[:, 1], a[:, 2]
    y, ap = np.zeros(len(a)), st[0]
    for i in range(1, len(a)):
        dt, d = t[i] - t[i - 1], st[i - 1]
        if rate is not None:
            lim = rate * STEER_RAD_PER_UNIT * dt
            ap = d = ap + float(np.clip(d - ap, -lim, lim))
        y[i] = y[i - 1] + GAIN * v[i - 1] * math.tan(d) / L * dt
    return np.degrees(y)


def window_err(a, y):
    """(worst, mean) |2 s heading-change error| in deg over windows starting at v > 0.5."""
    n = int(round(WIN_S / np.median(np.diff(a[:, 0]))))
    e = np.abs((y[n:] - y[:-n]) - (a[n:, 3] - a[:-n, 3]))[a[:-n, 1] > 0.5]
    return (float(e.max()), float(e.mean())) if len(e) else (float("nan"), float("nan"))


def main():
    logs = IN_SAMPLE + HELD_OUT
    data = {f: load(os.path.join(B, f)) for f in logs}
    res = {f: {r: window_err(a, odo_yaw_deg(a, r)) for r in (None,) + RATES} for f, a in data.items()}
    for name, fs in (("in-sample", IN_SAMPLE), ("held-out", HELD_OUT)):
        for r in (None,) + RATES:
            w = [res[f][r][0] for f in fs]
            print(f"{name:9s} rate {r}: worst {max(w):.1f} median-of-log-worst {np.median(w):.1f} mean {np.mean([res[f][r][1] for f in fs]):.2f} deg")
    loo = []
    for f in logs:
        best = min(RATES, key=lambda r: np.mean([res[g][r][0] for g in logs if g != f]))
        loo.append((f, best, res[f][None][0], res[f][best][0]))
        print(f"LOO {f}: rate {best} worst {res[f][None][0]:.1f} -> {res[f][best][0]:.1f}")
    print(f"LOO mean worst {np.mean([x[2] for x in loo]):.1f} -> {np.mean([x[3] for x in loo]):.1f}, improved {sum(x[3] < x[2] for x in loo)}/{len(loo)}")


if __name__ == "__main__":
    main()
