"""Runs a scenario closed-loop. Reads ground truth for SCORING ONLY; the controller only gets image + speed + commands."""
import csv
import math
import time
import numpy as np
import cv2
from sim.world import Bus, Renderer, CAM_FWD, EGO_D, F, CY, CAM_H, render_mirror
from road_vision.control.planner import Controller, D0, T_GAP
from road_vision import config as C
from road_vision.config import DT
from road_vision.perception import distance as D

def overlay(img, dbg):
    out = img.copy()
    c = dbg.get("center")
    if c is not None:
        for X in np.arange(6.0, 30.0, 0.5):
            for off, col in ((0.0, (0, 255, 0)), (1.75, (0, 0, 255)), (-1.75, (0, 0, 255))):
                u, v = D.ground_to_pixel(X, np.polyval(c, X) + off)
                cv2.circle(out, (int(u), int(v)), 1, col, -1)
    yh = int(round(dbg.get("y_h", CY)))
    cv2.line(out, (0, yh), (60, yh), (0, 255, 0), 1)
    if dbg.get("sign") is not None:
        x, y, w, h = dbg["sign"][0]
        cv2.rectangle(out, (x - 2, y - 2), (x + w + 2, y + h + 2), (0, 255, 255), 1)
    if dbg.get("line") is not None:
        cv2.line(out, (0, dbg["line"][0]), (639, dbg["line"][0]), (255, 0, 255), 1)
    for d in dbg.get("dets", []):
        x, y, w, h = d["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 165, 255), 1)
    ld = dbg.get("lead")
    if ld is not None:
        x, y, w, h = ld.box
        cv2.rectangle(out, (x - 2, y - 2), (x + w + 2, y + h + 2), (0, 0, 255), 2)
        cv2.putText(out, f"Z={ld.Z:.1f}m TTCz={min(ld.ttc_range(), 99):.1f} TTCs={min(ld.ttc_size(), 99):.1f}",
                    (x, max(12, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1, cv2.LINE_AA)
    for d in dbg.get("pdets", []):
        x, y, w, h = d["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 255, 0), 1)
    for t, hit, te, ta in dbg.get("ped_info", []):
        x, y, w, h = t.box
        col = (0, 0, 255) if hit else (0, 255, 0)
        cv2.rectangle(out, (x - 2, y - 2), (x + w + 2, y + h + 2), col, 2)
        cv2.putText(out, f"Z={t.Z:.1f} Y={t.Y:.1f} vy={t.dY:.1f} te={min(te, 99):.1f} ta={min(ta, 99):.1f}", (max(0, x - 60), max(12, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
    for o in dbg.get("occ", []):
        x, y, w, h = o["box"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 0, 255), 2)
    extra = []
    if dbg.get("cw_d") is not None:
        extra.append(f"CROSSWALK {dbg['cw_d']:.1f}m")
    if dbg.get("occ_d") is not None:
        extra.append(f"OCCLUDER {dbg['occ_d']:.1f}m")
    if dbg.get("brake_src"):
        extra.append(f"BRAKE:{dbg['brake_src']}")
    cv2.putText(out, " ".join(extra), (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    sd = dbg.get("stop_d")
    txt = f"{dbg.get('state')} conf={dbg.get('conf', 0):.2f} v_tgt={dbg.get('v_tgt', 0):.1f}" + (f" stop_d={sd:.1f}m" if sd is not None else "")
    cv2.putText(out, txt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    out[-160:, -80:] = cv2.cvtColor(cv2.resize(dbg["bev"], (80, 160)), cv2.COLOR_GRAY2BGR)
    return out

STAGES = ("lane", "mc", "freespace", "blob", "track")

GOAL_SLACK_M = 10.0      # follow scenarios: goal = lead final position - (ACC gap d0 + T*v_lead + 10 m slack)
STOP_GOAL_M = 2.0        # stop scenarios: route complete = stopped within +-2.0 m of the stop line (MISSION_00 stop criterion)

def expected_wait(sc):
    """Extra time [s] a correct bus legitimately loses: for every triggered walker the crossing time
    (d_end - d)/vd plus the slow-down/re-acceleration loss cruise/2*(1/A_PED + 1/1.5). Lead/stop scenarios: 0
    (their goal already includes the stop). Model-based allowance, not measured."""
    w = 0.0
    for p_ in sc.get("peds", []):
        if p_.trigger_m is not None and p_.vd > 0:
            w += (p_.d_end - p_.d) / p_.vd + sc["cruise"] / 2 * (1 / 2.5 + 1 / 1.5)
    return w

NAV_ROUND_M, NAV_ERR_REL = 10.0, 0.15

def nav_distances(sc):
    """R7 turn-by-turn hint like a navigation app ("bus stop in ~190 m"): one coarse number per command, given once at
    t=0. True distance x (1 + U(-15 %, +15 %)), rounded to 10 m; own RNG stream so the image noise stays identical."""
    if sc["stop_s"] is None or "stop_at_next_bus_stop" not in sc["commands"]:
        return {}
    d = sc["stop_s"] - (sc["start_s"] + CAM_FWD)
    e = np.random.default_rng(sc["seed"] + 2000).uniform(-NAV_ERR_REL, NAV_ERR_REL)
    return {"stop_at_next_bus_stop": float(NAV_ROUND_M * round(d * (1 + e) / NAV_ROUND_M))}

def run(sc, frame_dir=None, log_dir=None, controller_cls=None):
    road, tag = sc["road"], f"{sc['name']}_{'noise' if sc['noise'] else 'clean'}"
    x, y, p = road.pose(sc["start_s"], EGO_D)
    bus = Bus(x, y, p, sc["v0"], steer_delay_steps=2 if sc["noise"] else 0)
    cars, peds = sc["cars"], sc.get("peds", [])
    rend = Renderer(road, sc["stop_s"], sc["seed"], sc["noise"], cars, peds, sc.get("crosswalk_s"))
    rend.sidewalks = sc.get("sidewalks", True)
    rend.shadows = list(rend.shadows) + list(sc.get("extra_shadows", []))
    tl = rend.tlight = sc.get("tlight")      # R8-4b (new, synthetic): traffic light; None for every pre-R8-4b scenario
    tl_red_run, tl_stop_err, tl_prev_front, tl_last_ng = False, None, None, 0.0     # S6 negative case: fixed shadow on the box
    C.OPTS.clear(); C.OPTS.update(C.OPTS_DEFAULT, **sc.get("opts", {}))     # ablation / bisection switches
    ctl = (controller_cls or Controller)(sc["cruise"], sc["commands"], sc.get("occlusion_limit", True),
                                         nav_dist=nav_distances(sc))
    s_front0 = sc["start_s"] + CAM_FWD
    wait_s = expected_wait(sc)
    t_limit = sc["max_t"] + wait_s            # route time limit (max_t unchanged; only walker scenarios get extra)
    reached_end = False
    # R7-3 S9: a car with a scripted lane change (lc) into the ego lane is scored as a mover (lead) from the start
    movers = [c for c in cars if not c.parked and (abs(c.d - EGO_D) < 1.0 or getattr(c, "lc", None) is not None)]
    side_cars = [c for c in cars if not c.parked and c not in movers]     # S5: adjacent-lane traffic (not a lead)
    riders = sc.get("riders", [])
    s5_still, depart_t, dep_pax, dep_car, side_img_n = 0.0, None, None, None, 0
    parked = [c for c in cars if c.parked]
    inlane = [c for c in parked if abs(c.d - EGO_D) < 1.0]          # S6: parked obstacle in the ego lane (stop box)
    stop_target = (min(c.s for c in inlane) - D0) if (sc.get("alt_expected") and inlane) else sc["stop_s"]
    obs_gaps = []
    unb_src = {}
    unb, prev_unb, ph_lead, ph_ped, run_lead, run_ped, max_ph = 0, False, 0, 0, 0, 0, 0
    ped_min, ped_coll, cw_first, trace, shots = float("inf"), False, None, [], {}
    lat, ctl_time, hint, t, prof, flog = [], [], 0, 0.0, [], []
    still_t, stop_err, min_conf = 0.0, None, 1.0
    gaps, ttcs, derr, tz_err, ts_err, fp = [], [], [], [], [], 0
    lead_frames = missed = 0
    pitch_log, stop_log, best_det = [], [], None
    saved_stop = False
    while t < t_limit:
        cx, cy, _ = bus.camera()
        s_front, _, _ = road.project(cx, cy, hint)
        s_rear, d_rear, hint = road.project(bus.x, bus.y, hint)
        if s_front > sc["end_s"]:
            reached_end = True
            break
        img = rend.render(bus, s_front, t)
        for pd in peds:
            pd.step(s_front, DT)
        t0 = time.perf_counter()
        side = None
        if riders and bus.v < 0.3 and depart_t is None:              # S5: mirror camera rendered only while (nearly) stopped
            side = render_mirror(rend, bus, s_front, t, riders); side_img_n += 1
            if sc.get("dump_side") and side_img_n % 20 == 1:
                cv2.imwrite(f"{sc['dump_side']}/{tag}_side_t{t:05.1f}.png", side)
        steer, accel = ctl.step(img, bus.v, side=side) if riders else ctl.step(img, bus.v)
        ctl_time.append(time.perf_counter() - t0)
        prof.append([ctl.prof[k] for k in STAGES])
        dbg = ctl.dbg
        lat.append(d_rear - EGO_D)
        min_conf = min(min_conf, dbg["conf"])
        pitch_log.append((rend.pitch, rend.true_horizon(), dbg["y_h"], dbg["vp_raw"], dbg.get("pitch_est"), bus.v))
        lead = dbg["lead"]
        # --- GT hazards (scoring only) ---
        # R7-3: a car whose lane change toward the ego lane has started (GT) is a lead hazard (braking for it is needed)
        lead_haz = any(0 < c.s - s_front < 60 and (abs(c.d - EGO_D) < 1.0 or getattr(c, "lc_started", False))
                       for c in movers + inlane)
        if inlane:
            obs_gaps.append(min(c.s for c in inlane) - s_front)
        ped_haz_r3 = any(0 < p_.s - s_front < 50 and abs(p_.d - EGO_D) < 6.0 for p_ in peds)
        # R4 (sidewalk ROI): a pedestrian walking toward the lane from the sidewalk (<= 9 m, > 0.3 m/s) is also a hazard
        ped_haz = ped_haz_r3 or any(0 < p_.s - s_front < 50 and abs(p_.d - EGO_D) < 9.0 and p_.walking
                                    and abs(p_.vd) > 0.3 and (EGO_D - p_.d) * p_.vd > 0 for p_ in peds)
        ped_near = any(0 < p_.s - s_front < 50 and abs(p_.d - EGO_D) < 9.0 for p_ in peds)
        occ_haz = any(-5 < c.s - s_front < 50 for c in parked)
        for p_ in peds:                                             # distance to bus body (front 12 m), (s, d) frame
            dx = max(0.0, p_.s - s_front, (s_front - 12.0) - p_.s)
            dy = max(0.0, abs(p_.d - d_rear) - 1.25)
            dist = math.hypot(dx, dy)
            ped_min = min(ped_min, dist)
            ped_coll = ped_coll or dist < 0.25
        src = dbg["brake_src"]
        if sc.get("frame_log"):
            cp = ctl.peds.confirmed()
            hp = [p_ for p_ in peds if p_.walking or p_.walked > 0]
            flog.append(dict(t=round(t, 2), s_front=round(s_front, 3), v=round(bus.v, 3), a=round(float(accel), 3), src=dbg["brake_src"],
                             gt_dx=round(hp[0].s - s_front, 2) if hp else None, gt_d=round(hp[0].d - d_rear, 2) if hp else None,
                             n_det=len(dbg["pdets"]), conf_Z=round(min(q.Z for q in cp), 2) if cp else None,
                             conf_Y=round(min(cp, key=lambda q: q.Z).Y, 2) if cp else None, conf_dY=round(min(cp, key=lambda q: q.Z).dY, 2) if cp else None,
                             conf_miss=min(cp, key=lambda q: q.Z).misses if cp else None,
                             hit=any(h for _, h, _, _ in dbg["ped_info"]), v_tgt=round(dbg["v_tgt"], 2),
                             lead_Z=round(lead.Z, 2) if lead is not None else None, lead_dZ=round(lead.dZ, 2) if lead is not None else None,
                             lead_blind=int(getattr(lead, "blind", False)) if lead is not None else None,
                             lead_clear=getattr(lead, "clear_n", None) if lead is not None else None,
                             lead_W=round(lead.W_m, 2) if lead is not None else None, lead_hits=lead.hits if lead is not None else None,
                             lead_latv=round(getattr(lead, "lat_v", 0.0), 2) if lead is not None else None,
                             near_frac=round(getattr(ctl, "near_frac", -1.0), 3),
                             occ_gt=round(parked[0].s - s_front, 2) if parked else None,
                             occ_d=round(dbg["occ_d"], 2) if dbg["occ_d"] is not None else None, bad=int(bool(
                                 (src == "lead" and not lead_haz) or (src == "ped" and not ped_haz) or (src == "occlusion" and not occ_haz))),
                             dist=round(math.hypot(max(0.0, hp[0].s - s_front), max(0.0, abs(hp[0].d - d_rear) - 1.25)), 2) if hp else None))
        bad = (src == "lead" and not lead_haz) or (src == "ped" and not ped_haz) or (src == "occlusion" and not occ_haz)
        if tl is not None:
            col = rend.tl_color(t)
            if col != "green":
                tl_last_ng = t
            if tl_prev_front is not None and tl_prev_front <= tl["s"] < s_front and col == "red":
                tl_red_run = True                    # bus front crossed the stop line while red (yellow crossing allowed)
            tl_prev_front = s_front
            if col == "red" and bus.v < 0.05 and tl_stop_err is None and s_front < tl["s"] + 5:
                tl_stop_err = s_front - (tl["s"] - 1.0)   # target: bus front 1 m before the stop line (+ = past it)
            bad = bad or (src == "tl" and col == "green" and t - tl_last_ng > 0.5)   # 0.5 s grace for the 3/5 filter
        if bad and not prev_unb:
            unb_src[src] = unb_src.get(src, 0) + 1
        unb += int(bad and not prev_unb)
        prev_unb = bad
        run_lead = run_lead + 1 if (lead is not None and not lead_haz) else 0
        ph_lead += int(lead is not None and not lead_haz)
        nconf = len(ctl.peds.confirmed())
        run_ped = run_ped + 1 if (nconf and not ped_near) else 0     # phantom = tracked with no GT pedestrian within 9 m
        ph_ped += int(nconf > 0 and not ped_near)
        max_ph = max(max_ph, run_lead, run_ped)
        if sc.get("crosswalk_s") is not None and cw_first is None and dbg["cw_d"] is not None:
            cw_first = sc["crosswalk_s"] - s_front
            shots["crosswalk"] = overlay(img, dbg)
        if any(h for _, h, _, _ in dbg["ped_info"]) and "ped" not in shots:
            shots["ped"] = overlay(img, dbg)
        if src == "occlusion" and "occlusion" not in shots and parked and parked[0].s - s_front < 25:
            shots["occlusion"] = overlay(img, dbg)
        if parked:
            trace.append((parked[0].s - s_front, bus.v))
        if movers:
            gap = movers[0].s - s_front                                   # GT bumper gap along road
            if abs(movers[0].d - EGO_D) >= 1.25 + movers[0].Wd / 2:      # R7-3 S9: no lateral overlap with the bus body
                gap = float("inf")
            gaps.append(gap)
            closing = bus.v - movers[0].v
            gt_ttc = gap / closing if closing > 0.3 else float("inf")
            ttcs.append(gt_ttc)
            if gap <= 50:
                lead_frames += 1
                if lead is None:
                    missed += 1
                else:
                    derr.append(abs(lead.Z - gap))
                    if gt_ttc < 20:
                        tz_err.append(abs(min(lead.ttc_range(), 40) - gt_ttc))
                        ts_err.append(abs(min(lead.ttc_size(), 40) - gt_ttc))
                    if best_det is None and 8 < gap < 20 and t > 3:
                        best_det = overlay(img, dbg)
        elif lead is not None and not movers:
            fp += 1
        if sc["stop_s"] is not None:
            stop_log.append((round(t, 2), sc["stop_s"] - s_front, dbg["stop_d"], dbg["line"][1] if dbg["line"] else None, bus.v, dbg["v_tgt"]))
        if frame_dir is not None:
            n = len(lat)
            if n % 100 == 1 or (dbg["state"] == "STOPPED" and not saved_stop):
                saved_stop = saved_stop or dbg["state"] == "STOPPED"
                cv2.imwrite(f"{frame_dir}/{tag}_{'stop' if dbg['state'] == 'STOPPED' else f't{t:04.1f}'}.png", overlay(img, dbg))
        for td in sc.get("dump_t", ()):                                   # debug: overlay + fg mask at chosen times
            if abs(t - td) < DT / 2:
                cv2.imwrite(f"{sc['dump_dir']}/{tag}_t{t:05.2f}.png", overlay(img, dbg))
                fsd = getattr(ctl, "fs_dbg", None)
                if fsd is not None and "fg" in fsd:
                    m = np.dstack([fsd["fg"] * 255, (fsd["res"] if fsd.get("res") is not None else fsd["fg"] * 0) * 255, fsd["diff"] * 255]).astype(np.uint8)
                    cv2.imwrite(f"{sc['dump_dir']}/{tag}_t{t:05.2f}_mask.png", m)
                    print("DUMP", round(t, 2), "raw pdets", ctl.pdets_raw, "flat", fsd.get("flat"))
        bus.step(steer, accel, DT)
        for c in cars:
            c.step(t, DT)
        t += DT
        if sc["stop_s"] is not None:
            still_t = still_t + DT if bus.v < 0.05 else 0.0
            if still_t > 2.0 and stop_err is None:
                stop_err = s_front - stop_target
                if not riders:
                    break
            if riders:
                if stop_err is not None and depart_t is None:
                    s5_still += DT
                    for rd in riders:
                        rd.step_board(s5_still, t, DT)
                    if bus.v > 0.3:
                        depart_t = t
                        dep_pax = any(not rd.boarded for rd in riders)
                        dep_car = any(c.s < s_front + 2.0 and c.s + c.L > s_front - 12.0 - 25.0 for c in side_cars)
    if frame_dir is not None and best_det is not None:
        cv2.imwrite(f"{frame_dir}/{tag}_vehicle_det.png", best_det)
    if frame_dir is not None:
        for k, im in shots.items():
            cv2.imwrite(f"{frame_dir}/{tag}_{k}.png", im)
    lat, ct = np.abs(np.array(lat)), np.array(ctl_time)
    r = dict(scenario=sc["name"], noise=sc["noise"], sim_time_s=round(t, 2), frames=len(ct),
             mean_lat_err_m=round(float(lat.mean()), 3), max_lat_err_m=round(float(lat.max()), 3),
             stop_err_m=None if stop_err is None else round(float(stop_err), 2),
             lane_departures=int((lat > 0.5).sum()), min_lane_conf=round(min_conf, 2),
             ctl_fps_mean=round(float(1.0 / ct.mean()), 1), ctl_ms_p95=round(float(np.percentile(ct, 95) * 1000), 2),
             stage_ms={k: [round(float(np.mean(c)), 2), round(float(np.percentile(c, 95)), 2)] for k, c in zip(STAGES, np.array(prof).T)})
    r.update(unnecessary_brakes=unb, unnecessary_by_src=unb_src, phantom_lead_s=round(ph_lead * DT, 2), phantom_ped_s=round(ph_ped * DT, 2),
             phantom_max_run_s=round(max_ph * DT, 2))
    if peds:
        r.update(ped_min_dist_m=round(float(ped_min), 2), ped_collision=bool(ped_coll))
    if cw_first is not None or sc.get("crosswalk_s") is not None:
        r["crosswalk_first_det_gt_m"] = None if cw_first is None else round(float(cw_first), 1)
    if trace:
        r["_trace"] = trace
    if movers:
        g = np.array(gaps)
        hit_i = int(np.argmax(g <= 0)) if (g <= 0).any() else len(g)     # R5: no contact physics -> gap keeps falling
        r.update(collision=bool((g <= 0).any()), min_gap_m=round(float(g[: hit_i + 1].min()), 2),  # after a hit; stop there
                 collision_t_s=round(hit_i * DT, 2) if hit_i < len(g) else None,
                 min_ttc_gt_s=round(float(min(ttcs)), 2) if min(ttcs) < 1e6 else None,
                 dist_err_mean_m=round(float(np.mean(derr)), 2) if derr else None,
                 dist_err_p95_m=round(float(np.percentile(derr, 95)), 2) if derr else None,
                 missed_ratio=round(missed / max(lead_frames, 1), 3),
                 ttc_range_abs_err_s=round(float(np.median(tz_err)), 2) if tz_err else None,
                 ttc_size_abs_err_s=round(float(np.median(ts_err)), 2) if ts_err else None)
    else:
        r.update(collision=bool(peds) and ped_coll, false_lead_frames=fp)
    if log_dir is not None and stop_log:
        with open(f"{log_dir}/{tag}_stop_log.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t", "gt_d", "est_d", "line_meas", "v", "v_tgt"]); w.writerows(stop_log)
        r["stop_decomp"] = stop_decomp(stop_log)
    # --- route completion (R6 evaluator fix: a bus that never arrives must not PASS) ---
    cars_m = movers
    if inlane:
        og = float(min(obs_gaps)) if obs_gaps else None
        r.update(min_gap_m=round(og, 2) if og is not None else None, obs_collision=bool(og is not None and og <= 0))
        r["collision"] = bool(r["collision"] or r["obs_collision"])
    if tl is not None:
        r.update(tl_red_run=bool(tl_red_run), stop_err_m=None if tl_stop_err is None else round(float(tl_stop_err), 2))
    if sc["stop_s"] is not None:          # every stop scenario: did the controller declare an alternate stop?
        sc = dict(sc, alt_expected=sc.get("alt_expected", False))
        r.update(alt_expected=sc["alt_expected"], alt_declared=bool(ctl.alt), alt_ok=bool(ctl.alt) == sc["alt_expected"],
                 stop_target_m=round(stop_target - s_front0, 2),
                 box_occ_min=round(ctl.box_occ[0], 3), box_occ_max=round(ctl.box_occ[1], 3), box_occ_n=ctl.box_occ[2])
    if riders:
        tb = [rd.t_board for rd in riders]
        last = max(tb) if all(x is not None for x in tb) else None
        r.update(departed=depart_t is not None, depart_t_s=None if depart_t is None else round(depart_t, 2),
                 last_board_t_s=None if last is None else round(last, 2),
                 depart_delay_s=round(depart_t - last, 2) if (depart_t is not None and last is not None) else None,
                 depart_with_pax=dep_pax, depart_with_side_car=dep_car, mirror_frames=side_img_n)
        goal_s = sc["end_s"]
        done = reached_end and stop_err is not None and abs(stop_err) <= STOP_GOAL_M and depart_t is not None
        t_goal = t if done else None
        goal_kind = "stop_board_depart_end"
    elif sc["stop_s"] is not None:
        goal_s = stop_target
        done = stop_err is not None and abs(stop_err) <= STOP_GOAL_M
        t_goal = t - 2.0 if done else None
        goal_kind = "stop_line"
    elif cars_m:
        lead_c = min(cars_m, key=lambda c: c.s)
        goal_s = lead_c.s - (D0 + T_GAP * lead_c.v + GOAL_SLACK_M)
        cx_, cy_, _ = bus.camera()
        s_end_front = road.project(cx_, cy_, hint)[0]
        done = s_end_front >= goal_s and not r["collision"]
        t_goal = t if done else None
        goal_kind = "follow_lead"
    else:
        goal_s = sc["end_s"]
        done = reached_end and not (tl is not None and tl_red_run)
        t_goal = t if done else None
        goal_kind = "end_s" if tl is None else "end_s_no_red_run"
    t_ref = max(goal_s - s_front0, 1.0) / sc["cruise"]          # free-drive reference = route length / cruise speed
    r.update(route_complete=bool(done), time_ratio=round(t_goal / t_ref, 3) if t_goal is not None else None,
             route_goal=goal_kind, route_goal_m=round(goal_s - s_front0, 1), route_t_limit_s=round(t_limit, 1),
             route_wait_allow_s=round(wait_s, 1))
    r["_pitch_log"] = pitch_log
    if flog:
        r["_gaps"] = gaps
        r["_frames"] = flog
    return r

def stop_decomp(log):
    """overshoot = E_meas + E_odo + E_ctl (exact). E_meas: est-gt right after last line measurement;
    E_odo: drift of est-gt after that (odometry); E_ctl: -est at rest (controller stopping short/long of its own belief)."""
    meas = [i for i, row in enumerate(log) if row[3] is not None and row[3] > 5.5]
    if not meas or log[-1][2] is None:
        return None
    i = meas[-1]
    e_meas = log[i][2] - log[i][1]
    e_tot = log[-1][2] - log[-1][1]
    return dict(last_meas_gt_m=round(log[i][1], 2), E_meas_m=round(-e_meas, 3), E_odo_m=round(-(e_tot - e_meas), 3),
                E_ctl_m=round(-log[-1][2], 3), overshoot_m=round(-log[-1][1], 3),
                note="양수 = 정차선을 지나치는 방향 기여")

def _filters(raw):
    """Offline filters over the per-frame raw vanishing row (None = invalid): EMA 0.5 (R2), EMA 0.2 (low-pass), 1-D Kalman."""
    out = {"ema05": [], "lpf02": [], "kalman": []}
    e5 = e2 = CY
    kx, kp, q, r = CY, 4.0, 0.3, 4.0
    for z in raw:
        kp += q
        if z is None:
            e5 = 0.9 * e5 + 0.1 * CY; e2 = 0.9 * e2 + 0.1 * CY
        else:
            e5 = 0.5 * e5 + 0.5 * z; e2 = 0.8 * e2 + 0.2 * z
            k = kp / (kp + r); kx += k * (z - kx); kp *= (1 - k)
        out["ema05"].append(e5); out["lpf02"].append(e2); out["kalman"].append(kx)
    return out

def pitch_table(pitch_log, Zs=(10, 20, 30, 50)):
    th = [p[0] for p in pitch_log]; yt = [p[1] for p in pitch_log]
    filt = _filters([p[3] for p in pitch_log])
    variants = dict(fixed=[CY] * len(th), ema05=filt["ema05"], lpf02=filt["lpf02"], kalman=filt["kalman"], oracle=yt)
    rows = []
    for Z in Zs:
        row = dict(Z_m=Z)
        for name, yh in variants.items():
            e = []
            for k in range(len(th)):
                Xc = Z * math.cos(th[k]) + CAM_H * math.sin(th[k])
                Uc = Z * math.sin(th[k]) - CAM_H * math.cos(th[k])
                yb = round(CY - F * Uc / Xc)
                e.append(abs(F * CAM_H / (yb - yh[k]) - Z))
            row[name] = (round(float(np.mean(e)), 2), round(float(np.percentile(e, 95)), 2))
        rows.append(row)
    yh_err = {n: round(float(np.percentile(np.abs(np.array(v) - np.array(yt)), 95)), 2) for n, v in variants.items()}
    return dict(rows=rows, yh_p95_err_px=yh_err, yh_true_swing_px=round(float(np.ptp(yt)), 2))
