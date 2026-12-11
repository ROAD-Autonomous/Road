"""reports/results.json pitch_table -> reports/frames/pitch_compensation.png"""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pt = json.load(open(os.path.join(ROOT, "reports", "results.json")))["pitch_table"]["rows"]
Z = [r["Z_m"] for r in pt]; x = np.arange(len(Z))
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k, (key, lab) in enumerate([("fixed_mean_p95", "fixed y_h"), ("online_mean_p95", "online y_h (lane VP)"), ("oracle_mean_p95", "true y_h (reference)")]):
    for j, name in enumerate(("mean", "p95")):
        ax[j].bar(x + (k - 1) * 0.27, [r[key][j] for r in pt], 0.27, label=lab)
for j, name in enumerate(("mean", "p95")):
    ax[j].set_xticks(x, [f"{z} m" for z in Z]); ax[j].set_ylabel(f"|Z error| {name} [m]"); ax[j].set_title(f"{name} distance error, pitch +-0.5 deg (synthetic)")
ax[0].legend()
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "reports", "frames", "pitch_compensation.png"), dpi=110)
