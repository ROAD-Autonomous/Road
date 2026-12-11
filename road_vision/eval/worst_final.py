"""R6 freeze table: worst over seeds per (scenario, noise) from reports/results.json, plus
S6 PASS under both stop-error thresholds (0.5 m = R6 strict, 2.0 m = MISSION_00 PPT criterion) and S5 departure metrics.
python -m eval.worst_final reports/results.json > reports/r6/worst_final.md"""
import json, sys
from collections import defaultdict
d = json.load(open(sys.argv[1]))
g = defaultdict(list)
R = d["results"] if isinstance(d, dict) else d
d = d if isinstance(d, dict) else {"results": R}
for r in R:
    if "NO_OCC" not in r["scenario"]:
        g[(r["scenario"], r["noise"])].append(r)

def ok(sc, rs, stop_thr):
    coll = sum(bool(r["collision"]) or bool(r.get("ped_collision")) for r in rs)
    gap = min((r["min_gap_m"] for r in rs if r.get("min_gap_m") is not None), default=None)
    ped = min((r["ped_min_dist_m"] for r in rs if r.get("ped_min_dist_m") is not None), default=None)
    lat = max(r["mean_lat_err_m"] for r in rs)
    st = [r["stop_err_m"] for r in rs]
    v = all(r.get("route_complete") for r in rs) and coll == 0 and max(r["unnecessary_brakes"] for r in rs) == 0 \
        and max(r["lane_departures"] for r in rs) == 0 and (gap is None or gap >= 2) and (ped is None or ped >= 2) \
        and all(r.get("alt_ok") is not False for r in rs)
    if sc.startswith(("lane_keep", "s4", "s5", "s6")):
        v = v and lat <= 0.3
    if sc.startswith(("s4", "s5", "s6")):
        v = v and all(x is not None and abs(x) <= stop_thr for x in st)
    if sc.startswith("s5"):
        v = v and all(r.get("departed") and not r.get("depart_with_pax") and not r.get("depart_with_side_car") for r in rs)
    return v

print("| scenario | noise | seeds | coll | min gap m | min ped m | unnec. brakes max (sum) | lane dep | stop err max m | route_complete | time_ratio max | PASS (stop ≤0.5 m) | PASS (stop ≤2.0 m) |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
n05 = n20 = 0
for (sc, n), rs in g.items():
    coll = sum(bool(r["collision"]) or bool(r.get("ped_collision")) for r in rs)
    gap = min((r["min_gap_m"] for r in rs if r.get("min_gap_m") is not None), default=None)
    ped = min((r["ped_min_dist_m"] for r in rs if r.get("ped_min_dist_m") is not None), default=None)
    ub = [r["unnecessary_brakes"] for r in rs]
    st = [r["stop_err_m"] for r in rs]
    nn = [abs(x) for x in st if x is not None]
    stm = ((str(max(nn)) if nn else "") + (f" (None x{st.count(None)})" if None in st else "")) if sc.startswith(("s4", "s5", "s6")) else "-"
    trs = [r.get("time_ratio") for r in rs]
    tr = max((x for x in trs if x is not None), default=None)
    a, b = ok(sc, rs, 0.5), ok(sc, rs, 2.0)
    n05 += a; n20 += b
    stop_col = sc.startswith(("s4", "s5", "s6"))
    print(f"| {sc} | {'ON' if n else 'OFF'} | {len(rs)} | {coll} | {gap if gap is not None else '-'} | {ped if ped is not None else '-'} | {max(ub)} ({sum(ub)}) | "
          f"{max(r['lane_departures'] for r in rs)} | {stm} | {sum(bool(r.get('route_complete')) for r in rs)}/{len(rs)} | {tr} | "
          f"{'PASS' if a else 'FAIL'} | {('PASS' if b else 'FAIL') if stop_col else '(same)'} |")
print(f"\nPASS rows: {n05}/{len(g)} with stop error ≤ 0.5 m (R6 strict), {n20}/{len(g)} with stop error ≤ 2.0 m (MISSION_00 PPT criterion).")
s5 = [r for r in d["results"] if r["scenario"].startswith("s5")]
if s5:
    print("\nS5 per run: | scenario | noise | seed | stopped (stop err m) | last board t s | depart t s | depart delay s | depart with passenger | depart with side car | route |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in s5:
        print(f"| {r['scenario']} | {'ON' if r['noise'] else 'OFF'} | {r['config']} | {r['stop_err_m']} | {r.get('last_board_t_s')} | {r.get('depart_t_s')} | {r.get('depart_delay_s')} | {r.get('depart_with_pax')} | {r.get('depart_with_side_car')} | {r.get('route_complete')} |")
fps = [r["ctl_fps_mean"] for r in d["results"]]
p95 = [r["ctl_ms_p95"] for r in d["results"] if "ctl_ms_p95" in r]
print(f"\nFPS (controller, {d.get('machine')}): mean over runs {sum(fps)/len(fps):.1f}, min {min(fps)}; ctl p95 ms max {max(p95) if p95 else None}. Parallel runs share CPU -> contention, not solo FPS.")
