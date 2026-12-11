"""R27 offline: freespace_guard firing rules replayed on logged per-frame color corridor fractions (frames.csv fs_frac_c,
or fs_frac for R25 color runs; the fraction is along the pre-guard arc, so it is a real input even after the guard acted).
Events: R26 ppt first-turn exit (must NOT fire before the run's real first firing), R25 stop2 curve t 60-80 (must fire),
R26 r9 HOLD planter t 118-126 (must fire), normal |gt cam| <= 1 frames (on-rate). Offline, CARLA 미검증."""
import csv, glob
import numpy as np

B = "reports/carla_laptop/"
RUNS = sorted(glob.glob(B + "r26/data/*route_ppt_*_frames.csv")) + [B + "r26/data/fsr_route9_1_frames.csv"] + \
    sorted(glob.glob(B + "r25/data/fs_route_ppt_*_frames.csv"))
STATES = ("LANE", "REACQ", "HOLD")


def load(f):
    out = []
    for r in csv.DictReader(open(f)):
        fc = r.get("fs_frac_c") or r.get("fs_frac")
        out.append((float(r["t"]), float(r["gt_lat_cam_m"]), r["junction"], None if fc in ("", None) else float(fc),
                    r["fs_on"] == "1.0"))
    return out


class EMA:
    def __init__(self, th=0.30, a=0.3, on=0.6, off=0.2):
        self.th, self.a, self.on_, self.off, self.e, self.on = th, a, on, off, 0.0, False

    def step(self, f):
        self.e += self.a * ((1.0 if f < self.th else 0.0) - self.e)
        self.on = True if self.e > self.on_ else (False if self.e < self.off else self.on)
        return self.on


class Consec:
    """on after N consecutive frames below th; off after N consecutive frames at/above th + 0.1."""
    def __init__(self, n, th):
        self.n, self.th, self.lo, self.hi, self.on = n, th, 0, 0, False

    def step(self, f):
        self.lo = self.lo + 1 if f < self.th else 0
        self.hi = self.hi + 1 if f >= self.th + 0.1 else 0
        if self.lo >= self.n:
            self.on = True
        elif self.hi >= self.n:
            self.on = False
        return self.on


RULES = {"EMA<0.30 (R26)": lambda: EMA(), "3x<0.30": lambda: Consec(3, 0.30), "3x<0.20": lambda: Consec(3, 0.20),
         "3x<0.15": lambda: Consec(3, 0.15), "5x<0.20": lambda: Consec(5, 0.20), "6x<0.15": lambda: Consec(6, 0.15),
         "10x<0.20": lambda: Consec(10, 0.20)}


def replay(rows, mk):
    g, out = mk(), []
    for t, gc, js, fc, _ in rows:
        on = g.step(fc) if js in STATES and fc is not None else False
        if js not in STATES:
            g = mk()
        out.append(on)
    return out


def first(rows, on, t0, t1):
    return next((rows[i][0] for i in range(len(rows)) if t0 <= rows[i][0] <= t1 and on[i]), None)


if __name__ == "__main__":
    data = {f.split("/")[-3] + "/" + f.split("/")[-1].replace("_frames.csv", ""): load(f) for f in RUNS}
    print("| rule | " + " | ".join(["R26 ppt corner exit: fires before real first firing (6)", "R25 fs stop2: first fire in t60-80 / t68-80 (gt cam) fs2 | fs3",
                                     "R26 r9 HOLD planter t118-126 first fire", "normal |gc|<=1 on-rate"]) + " |")
    for name, mk in RULES.items():
        corner, curve, plan, nn, non = [], [], None, 0, 0
        for k, rows in data.items():
            on = replay(rows, mk)
            if "r26" in k and "ppt" in k:
                t_real = next((r[0] for r in rows if r[0] > 30 and r[4]), 60.0)
                tt = first(rows, on, 30.0, t_real)
                corner.append("-" if tt is None else f"{tt:.2f}")
            if "r25" in k and k[-1] in "23":
                for a, b in ((60.0, 80.0), (68.0, 80.0)):
                    tt = first(rows, on, a, b)
                    gc = None if tt is None else next(r[1] for r in rows if r[0] == tt)
                    curve.append("-" if tt is None else f"{tt:.2f}({gc:+.2f})")
            if "route9" in k:
                plan = first(rows, on, 118.0, 126.0)
            for r, o in zip(rows, on):
                if abs(r[1]) <= 1.0 and r[2] in STATES and r[3] is not None:
                    nn += 1; non += o
        print(f"| {name} | {' '.join(corner)} | {' '.join(curve)} | {plan} | {non}/{nn} ({100*non/nn:.1f}%) |")
    for k, rows in data.items():
        if "r26" in k and "ppt" in k:
            t_real = next((r[0] for r in rows if r[0] > 30 and r[4]), None)
            seg = [r[3] for r in rows if 33 <= r[0] <= (t_real or 40) and r[3] is not None]
            print(k, "real first fire", t_real, "fc min/median in t33..fire", round(min(seg), 3), round(float(np.median(seg)), 3),
                  "longest run <0.20:", max((len(s) for s in "".join("x" if v < 0.20 else " " for v in seg).split()), default=0))
