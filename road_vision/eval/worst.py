"""Worst case over seeds per (scenario, noise) from a sweep json: python -m eval.worst seeds.json"""
import json, sys
from collections import defaultdict
g = defaultdict(list)
_d = json.load(open(sys.argv[1]))
for r in (_d["results"] if isinstance(_d, dict) else _d):
    if "NO_OCC" in r["scenario"]:
        continue
    g[(r["scenario"], r["noise"])].append(r)
print("| scenario | noise | seeds | coll | min gap m | min ped m | unnec. brakes max (sum, src) | lane dep max | mean lat max m | stop err max m | route ok | time_ratio max | PASS |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for (sc, n), rs in g.items():
    coll = sum(bool(r["collision"]) or bool(r.get("ped_collision")) for r in rs)
    gap = min((r["min_gap_m"] for r in rs if r["min_gap_m"] is not None), default=None)
    ped = min((r["ped_min_dist_m"] for r in rs if r["ped_min_dist_m"] is not None), default=None)
    ub = [r["unnecessary_brakes"] for r in rs]; src = defaultdict(int)
    for r in rs:
        for k, v in (r["unnecessary_by_src"] or {}).items(): src[k] += v
    dep = max(r["lane_departures"] for r in rs); lat = max(r["mean_lat_err_m"] for r in rs)
    st = max((abs(r["stop_err_m"]) for r in rs if r["stop_err_m"] is not None), default=None)
    rc = sum(bool(r.get("route_complete")) for r in rs)
    trs = [r.get("time_ratio") for r in rs]
    tr = max((x for x in trs if x is not None), default=None)
    ok = rc == len(rs) and coll == 0 and max(ub) == 0 and dep == 0 and (gap is None or gap >= 2) and (ped is None or ped >= 2) \
         and all(r.get("alt_ok") is not False for r in rs) \
         and (not sc.startswith(("lane_keep", "s4", "s6")) or lat <= 0.3) and (not sc.startswith(("s4", "s6", "s5")) or (st is not None and st <= 0.5)) \
         and (not sc.startswith("s5") or (lat <= 0.3 and all(r.get("departed") and not r.get("depart_with_pax") and not r.get("depart_with_side_car") for r in rs)))
    worst_seed = [r["config"] for r in rs if r["unnecessary_brakes"] == max(ub)][0] if max(ub) else "-"
    print(f"| {sc} | {'ON' if n else 'OFF'} | {len(rs)} | {coll} | {gap} | {ped} | {max(ub)} ({sum(ub)}, {dict(src)}; worst {worst_seed}) | {dep} | {lat:.3f} | {st} | {rc}/{len(rs)} | {tr} | {'PASS' if ok else 'FAIL'} |")
