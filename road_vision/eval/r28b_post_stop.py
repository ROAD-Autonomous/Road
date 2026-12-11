"""R28b offline: post_stop_cap (30 m of odometry after a >= 1 s stop) replayed with planner._post_stop on logged v of
R25 fsy and R27 fsl/fsly route_ppt 1-3. Is the stop2 cap still on at the est jump (first |est - gt| > 1.5, t 69-76)?
Logged v is uncapped (open loop), so with the cap the 30 m point comes later than listed. Offline, CARLA 미검증."""
import csv, glob
from road_vision.control.planner import Controller

FILES = sorted(glob.glob("reports/carla_laptop/r25/data/fsy_route_ppt_*_frames.csv")) + \
    sorted(glob.glob("reports/carla_laptop/r27/data/fsl_route_ppt_*_frames.csv")) + \
    sorted(glob.glob("reports/carla_laptop/r27/data/fsly_route_ppt_*_frames.csv"))

if __name__ == "__main__":
    print("| run | departure t | jump t | dist at jump (m) | v at jump | cap at jump | t at 30 m | margin (s / m) |")
    for f in FILES:
        R = list(csv.DictReader(open(f)))
        jump = next(float(r["t"]) for r in R if 69 <= float(r["t"]) <= 76 and r["est_lat_m"]
                    and abs(float(r["est_lat_m"]) - float(r["gt_lat_cam_m"])) > 1.5)
        p = Controller.__new__(Controller); p.dbg_r25 = {}
        prev, dep, was_on, at_jump, t30 = None, None, False, None, None
        for r in R:
            t, v = float(r["t"]), float(r["v"])
            dt = 0.05 if prev is None else t - prev; prev = t
            cap = p._post_stop(v, dt)
            if p._ps["on"] and v >= 0.3 and p._ps["dist"] <= v * dt + 1e-9 and t <= jump:
                dep, t30 = t, None                                    # first moving frame after the last stop before the jump
            if at_jump is None and t >= jump:
                at_jump = (p._ps["dist"], v, cap is not None)
            if was_on and not p._ps["on"] and dep is not None and t > dep and t30 is None:
                t30 = t
            was_on = p._ps["on"]
        d, vj, on = at_jump
        print(f"| {f.split('/')[-1][:-11]} | {dep:.2f} | {jump:.2f} | {d:.1f} | {vj:.1f} | {'on' if on else 'off'} | "
              f"{t30:.2f} | {t30 - jump:+.2f} / {30 - d:+.1f} |")
