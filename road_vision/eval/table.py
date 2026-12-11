"""Compact table of sweep json(s): python -m eval.table A.json [B.json ...]"""
import json, sys
for f in sys.argv[1:]:
    for r in json.load(open(f)):
        print(f'{r["config"]:14s} {r["scenario"][:14]:14s} {"ON " if r["noise"] else "OFF"} lat {r["mean_lat_err_m"]:.3f} dep {r["lane_departures"]:3d} '
              f'unb {r["unnecessary_brakes"]} {r["unnecessary_by_src"] or ""} coll {int(bool(r["collision"]))} gap {r.get("min_gap_m")} '
              f'ped {r.get("ped_min_dist_m")} stop {r.get("stop_err_m")} fps {r["ctl_fps_mean"]}')
