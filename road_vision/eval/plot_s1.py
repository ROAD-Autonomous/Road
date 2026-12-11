"""S1 noise-off side-by-side: speed, commanded accel, GT distance (reports/r5/s1/*.csv from eval.trace)."""
import csv, os, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = [("R3", "R3 config"), ("CUR", "R4 config (before fix)"), ("CUR2", "R5 (lane frame + blind hold)")]
fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
for name, lab in RUNS:
    rows = [r for r in csv.DictReader(open(f"{ROOT}/reports/r5/s1/{name}.csv")) if 9.5 <= float(r["t"]) <= 19.0]
    t = [float(r["t"]) for r in rows]
    ax[0].plot(t, [float(r["v"]) for r in rows], label=lab)
    ax[1].plot(t, [float(r["a"]) for r in rows], label=lab)
    ax[2].plot(t, [float(r["dist"]) if r["dist"] else float("nan") for r in rows], label=lab)
    c = next((float(r["t"]) for r in rows if r["conf_Z"] and r["gt_dx"]), None)
    h = next((float(r["t"]) for r in rows if r["hit"] == "True"), None)
    for a in ax:
        if c: a.axvline(c, ls=":", lw=0.8, color=a.lines[-1].get_color())
        if h: a.axvline(h, ls="--", lw=0.8, color=a.lines[-1].get_color())
ax[0].set_ylabel("bus speed [m/s]"); ax[1].set_ylabel("commanded accel [m/s²]"); ax[2].set_ylabel("GT ped–bus distance [m]")
ax[2].axhline(2.0, color="k", lw=0.8); ax[2].set_xlabel("t [s]  (dotted: first confirmed ped track, dashed: conflict = brake start)")
ax[0].set_title("S1 jaywalk, noise OFF, seed 11 (synthetic)"); ax[0].legend(fontsize=8)
for a in ax: a.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{ROOT}/reports/frames/r5_s1_bisect.png", dpi=110); print("ok")
