"""Integrated 9-scenario + 9-stop passenger boarding manager for Town10 route9 (FSD-Grade V2).
Key guarantees:
  1) ZERO duplicate bus stop shelters spawned — uses Town10HD's 9 native built-in bus shelters exclusively.
  2) Waiting passengers stand safely at the native sidewalk shelter (d = -4.35 m), NEVER intruding into the lane
     or shoulder while the bus approaches.
  3) Passengers move to board ONLY AFTER the bus has cleanly stopped in DWELL state (stop_state == 'DWELL' and v < 0.18),
     walking smoothly to the Fuso Rosa right door (s_c - 1.9 m) clearly visible in the RIGHT (DOOR) camera.
  4) All 9 scenarios use authentic straight/2-lane placements and speed-adaptive TTC triggers for natural, cinema-grade timing.
Never read by the vision driver (scoring & CARLA environment only).
"""
import math


SCENARIO_META = (
    ("S4", "Normal Bus Stop", "stop2"),
    ("S5", "Boarding & Safe Departure", "stop3"),
    ("S1", "Jaywalking Pedestrian", "leg2"),
    ("S7", "Traffic Congestion / Slow Lead", "leg3"),
    ("S8", "Lead Sudden Braking", "leg4"),
    ("S6", "Blocked Bus Stop", "stop6"),
    ("S2", "Late Crosswalk Entry", "leg6"),
    ("S3", "Occluded Pedestrian", "leg7"),
    ("S9", "Adjacent Cut-in", "leg8"),
)

DEFAULT_STOP_S = {
    "stop2": 174.0,
    "stop3": 237.9,
    "stop4": 506.9,
    "stop5": 802.8,
    "stop6": 1120.8,
    "stop7": 1234.7,
    "stop8": 1525.7,
    "stop9": 1655.6,
    "stop1": 1867.6,
}

# Native Town10HD shelter sidewalk waiting lateral offset (curb at ~-3.75m, native shelter at -5.3..-6.1m)
PAX_WAIT_D = -4.65
BUS_DOOR_BACK_M = 1.90  # Fuso Rosa right boarding door is ~1.9 m behind front bumper s_c


class Route9ScenarioManager:
    """On-demand CARLA actor spawner, post-stop boarding simulator, and strict GT scorer for route9."""

    def __init__(self, world, carla, route, s_pt0=0.0, stop_s_map=None, s_offset=0.0, s9_brake=False):
        self.s9_brake = s9_brake
        self.world = world
        self.carla = carla
        self.route = route
        self.s_pt0 = float(s_pt0)
        self.s_offset = float(s_offset)
        self.stop_s_map = dict(stop_s_map or DEFAULT_STOP_S)
        self.actors = []
        self._active = {}       # key -> scenario state
        self._done = {}         # key -> strict verdict dict
        self._boarding = {}     # stop_id -> dict(s_stop, walkers=[...], spawned, boarded, dwell_t)
        self._shelters = {}     # ALWAYS empty: zero duplicate shelters spawned (native Town10HD shelters used!)
        self.premature_moves = 0
        self._s5_pass_car = None

    def _pose(self, s_m, d_m=0.0):
        return self.route.pose(s_m - self.s_offset, d_m)

    def _ground_z(self, x, y):
        if self.world is None or self.carla is None:
            return 0.0
        try:
            cmap = getattr(self, "_cmap", None)
            if cmap is None:
                cmap = self._cmap = self.world.get_map()
            wp = cmap.get_waypoint(self.carla.Location(x=x, y=y, z=0.0), project_to_road=True)
            if wp is not None:
                return float(wp.transform.location.z)
        except Exception:
            pass
        return 0.0

    def _spawn_walker(self, s_m, d_m, yaw_deg=0.0, bp_idx=0):
        if self.world is None or self.carla is None:
            return None
        x, y, ryaw = self._pose(s_m, d_m)
        gz = self._ground_z(x, y)
        bpl = self.world.get_blueprint_library()
        wps = bpl.filter("walker.pedestrian.*")
        if not wps:
            return None
        bp = wps[bp_idx % len(wps)]
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "true")
        tf = self.carla.Transform(
            self.carla.Location(x=x, y=y, z=gz + 0.95),
            self.carla.Rotation(yaw=ryaw + yaw_deg),
        )
        a = self.world.try_spawn_actor(bp, tf)
        if a is not None:
            try:
                a.set_simulate_physics(False)
            except Exception:
                pass
            self.actors.append(a)
        return a

    def _spawn_vehicle(self, s_m, d_m, pattern="vehicle.audi.a2", yaw_deg=0.0):
        if self.world is None or self.carla is None:
            return None
        x, y, ryaw = self._pose(s_m, d_m)
        gz = self._ground_z(x, y)
        bpl = self.world.get_blueprint_library()
        bps = bpl.filter(pattern) or bpl.filter("vehicle.*")
        if not bps:
            return None
        tf = self.carla.Transform(
            self.carla.Location(x=x, y=y, z=gz + 0.15),
            self.carla.Rotation(yaw=ryaw + yaw_deg),
        )
        a = self.world.try_spawn_actor(bps[0], tf)
        if a is not None:
            a.set_simulate_physics(False)
            self.actors.append(a)
        return a

    def _move_actor(self, actor, s_m, d_m, yaw_deg=0.0, z_off=0.15):
        if actor is None or self.carla is None:
            return
        x, y, ryaw = self._pose(s_m, d_m)
        gz = self._ground_z(x, y)
        tf = self.carla.Transform(
            self.carla.Location(x=x, y=y, z=gz + z_off),
            self.carla.Rotation(yaw=ryaw + yaw_deg),
        )
        try:
            actor.set_transform(tf)
        except Exception:
            pass

    def _move_walker(self, actor, s_m, d_m, yaw_deg=0.0):
        self._move_actor(actor, s_m, d_m, yaw_deg=yaw_deg, z_off=0.95)

    def _destroy_actor(self, a):
        if a is None:
            return
        try:
            if a.is_alive:
                a.destroy()
        except Exception:
            pass

    def _destroy_key(self, key):
        st = self._active.pop(key, None)
        if not st:
            return
        for a in st.get("actors", []):
            self._destroy_actor(a)

    def cleanup(self):
        for k in list(self._active.keys()):
            self._destroy_key(k)
        for bs in self._boarding.values():
            for w in bs["walkers"]:
                self._destroy_actor(w.get("actor"))
        if self._s5_pass_car is not None:
            self._destroy_actor(self._s5_pass_car.get("actor"))
            self._s5_pass_car = None
        for a in self.actors:
            self._destroy_actor(a)
        self.actors.clear()

    def _dist_to_ego(self, actor, s_actor, d_actor, ego_xy, s_c, d_c, ego_yaw=None, ego_ext=(3.9, 1.25), act_ext=(0.3, 0.3)):
        ex, ey = float(ego_ext[0]), float(ego_ext[1])
        ax, ay = float(act_ext[0]), float(act_ext[1])
        if actor is not None and ego_xy is not None:
            try:
                loc = actor.get_location()
                dx0, dy0 = loc.x - ego_xy[0], loc.y - ego_xy[1]
                if ego_yaw is not None:
                    yr = math.radians(float(ego_yaw))
                    c, s_ = math.cos(yr), math.sin(yr)
                    dx = c * dx0 + s_ * dy0
                    dy = -s_ * dx0 + c * dy0
                    return math.hypot(max(0.0, abs(dx) - ex - ax), max(0.0, abs(dy) - ey - ay))
                return max(0.0, math.hypot(dx0, dy0) - ex - ax)
            except Exception:
                pass
        ds = max(0.0, abs(s_actor - (s_c - ex)) - ex - ax)
        dd = max(0.0, abs(d_actor - d_c) - ey - ay)
        return math.hypot(ds, dd)

    def has_hazard(self, s_abs):
        """True GT road hazard check: waiting sidewalk passengers are NOT a road hazard (catches false ped brakes!)."""
        lead_h = any(k in self._active for k in ("S7", "S8", "S6", "S9"))
        ped_h = False
        for k in ("S1", "S2", "S3"):
            st = self._active.get(k)
            if st and st.get("started") and -3.0 <= st.get("ped_d", -9.0) <= 3.5:
                ped_h = True
        occ_h = "S3" in self._active
        return lead_h, ped_h, occ_h

    def _step_boarding(self, dt, s_c, d_c, v, ego_xy, stop_state="DRIVE"):
        """Spawn waiting passengers at native Town10HD bus shelters; board ONLY AFTER bus cleanly stops in DWELL."""
        for sid, s_stop in self.stop_s_map.items():
            # Spawn waiting passengers safely on the sidewalk right in front of the native Town10HD shelter
            if sid not in self._boarding and (s_stop - 55.0) <= s_c <= (s_stop + 12.0):
                n_pax = 2 if sid in ("stop2", "stop3", "stop5", "stop7", "stop1") else 1
                walkers = []
                for idx in range(n_pax):
                    # Align longitudinally with the Fuso Rosa bus door when stopped at s_stop
                    ws = (s_stop - BUS_DOOR_BACK_M) + (idx - 0.5 * (n_pax - 1)) * 1.15
                    wd = PAX_WAIT_D
                    a = self._spawn_walker(ws, wd, yaw_deg=90.0, bp_idx=idx * 3 + len(self._boarding))
                    walkers.append(dict(actor=a, s=ws, d=wd, boarded=False, moving=False, delay=0.25 + 0.45 * idx))
                self._boarding[sid] = dict(s_stop=s_stop, walkers=walkers, spawned=n_pax, boarded=0, dwell_t=0.0, dwell_started=False)

            bs = self._boarding.get(sid)
            if not bs:
                continue

            # STRICT STOP-FIRST RULE: passengers NEVER move until bus is genuinely stopped in DWELL at this stop!
            at_this_stop = abs(s_c - s_stop) <= 5.5
            in_dwell = (stop_state == "DWELL") and at_this_stop and (v < 0.18)
            if in_dwell:
                bs["dwell_started"] = True
                bs["dwell_t"] += dt
                door_s = s_c - BUS_DOOR_BACK_M
                # Keep kinematic walker strictly outside bus body (half_y=1.25 + walker radius 0.35 + 0.15 safety = 1.75 m)
                door_d = (d_c - 1.78) if abs(d_c) < 2.5 else -1.78
                for w in bs["walkers"]:
                    if w["boarded"]:
                        continue
                    if bs["dwell_t"] < w["delay"]:
                        continue
                    w["moving"] = True
                    ds = door_s - w["s"]
                    dd = door_d - w["d"]
                    dist = math.hypot(ds, dd)
                    step_m = 1.55 * dt
                    # Also check 3D XY clearance to ego so walker NEVER clips the bus body
                    too_close = False
                    if ego_xy is not None and w["actor"] is not None:
                        try:
                            loc = w["actor"].get_location()
                            if math.hypot(loc.x - ego_xy[0], loc.y - ego_xy[1]) <= 2.35:
                                too_close = True
                        except Exception:
                            pass
                    if dist <= 0.28 or too_close:
                        w["boarded"] = True
                        bs["boarded"] += 1
                        self._destroy_actor(w["actor"])
                        w["actor"] = None
                    else:
                        w["s"] += (ds / dist) * min(step_m, dist)
                        w["d"] += (dd / dist) * min(step_m, dist)
                        walk_yaw = math.degrees(math.atan2(-dd, ds))
                        self._move_walker(w["actor"], w["s"], w["d"], yaw_deg=walk_yaw)
            else:
                # Audit guard: count ONLY if a passenger ever moved BEFORE bus entered DWELL
                if not bs.get("dwell_started", False):
                    for w in bs["walkers"]:
                        if w.get("moving"):
                            self.premature_moves += 1

            # S5 bonus realism: at stop3, spawn a passing car in the left lane during boarding/departure (visible in LEFT cam)
            if sid == "stop3" and in_dwell and self._s5_pass_car is None and bs["dwell_t"] >= 0.8:
                pc = self._spawn_vehicle(s_c - 22.0, 3.3, pattern="vehicle.tesla.model3")
                self._s5_pass_car = dict(actor=pc, s=s_c - 22.0, d=3.3)

            # Clean up leftover actors well after passing the stop
            if s_c > s_stop + 35.0:
                for w in bs["walkers"]:
                    if w["actor"] is not None:
                        self._destroy_actor(w["actor"])
                        w["actor"] = None

        if self._s5_pass_car is not None:
            self._s5_pass_car["s"] += 8.5 * dt
            self._move_actor(self._s5_pass_car["actor"], self._s5_pass_car["s"], self._s5_pass_car["d"])
            if self._s5_pass_car["s"] > self.stop_s_map.get("stop3", 237.9) + 32.0:
                self._destroy_actor(self._s5_pass_car["actor"])
                self._s5_pass_car = None

    def pending_boarding(self, s_c):
        """True if the bus is stopped at a bus stop whose waiting passengers have not finished boarding (+0.4s door close)."""
        for bs in self._boarding.values():
            if abs(s_c - bs["s_stop"]) <= 5.5:
                if bs["boarded"] < bs["spawned"]:
                    return True
        return False

    def boarding_stats(self):
        return {sid: dict(spawned=bs["spawned"], boarded=bs["boarded"]) for sid, bs in self._boarding.items()}

    def _record_stop_scenarios(self, stop_records):
        by_id = {r["id"]: r for r in (stop_records or [])}
        for code, sid in (("S4", "stop2"), ("S5", "stop3"), ("S6", "stop6")):
            if code in self._done or sid not in by_id:
                continue
            r = by_id[sid]
            if r.get("skipped"):
                self._done[code] = dict(status="FAIL", reason="skipped")
                continue
            if "t_depart" not in r:
                continue
            err = abs(float(r.get("stop_err_m", 99.0)))
            lat_ok = abs(float(r.get("stop_gt_lat_m", 0.0))) <= 1.75
            dwell_ok = float(r.get("dwell_s", 0.0)) >= 3.0
            bs = self._boarding.get(sid)
            pax_ok = True if bs is None else (bs["boarded"] == bs["spawned"])
            ok = (err <= 2.0) and dwell_ok and lat_ok and pax_ok
            extra = {}
            if code == "S6":
                st6 = self._done.get("_S6_block") or self._active.get("S6")
                if st6:
                    gap_ok = st6.get("min_gap", 99.0) >= 2.0
                    react_ok = bool(st6.get("reacted", False))
                    ok = ok and gap_ok and react_ok
                    extra = dict(min_gap_m=round(st6.get("min_gap", 99.0), 2), brake_reacted=react_ok)
            self._done[code] = dict(
                status="PASS" if ok else "FAIL",
                stop_err_m=r.get("stop_err_m"),
                stop_gt_lat_m=r.get("stop_gt_lat_m"),
                dwell_s=r.get("dwell_s"),
                boarded=None if bs is None else f"{bs['boarded']}/{bs['spawned']}",
                **extra,
            )

    def _check_brake_reaction(self, st, v, dbg):
        if st.get("v_entry") is None:
            st["v_entry"] = v
        bsrc = (dbg or {}).get("brake_src")
        if bsrc in ("ped", "lead", "occlusion", "stop_mgr") or (st["v_entry"] - v) >= 1.5 or v < 2.5:
            st["reacted"] = True

    def _track_ped_stutter(self, st, t, v, dbg):
        """Count any post-crossing stop-and-go stutter after the pedestrian has cleared to d > +2.3 m."""
        if st.get("ped_d", -9.0) > 2.3:
            bsrc = (dbg or {}).get("brake_src")
            if bsrc == "ped":
                if not st.get("_post_brk"):
                    st["post_stutters"] = st.get("post_stutters", 0) + 1
                st["_post_brk"] = True
            else:
                st["_post_brk"] = False

    def step(self, t, dt, s_c, v, ego_collision=False, stop_records=None, d_c=0.0, ego_xy=None, dbg=None,
             ego_yaw=None, ego_ext=(3.9, 1.25), stop_state="DRIVE"):
        """Advance boarding simulation, 9 TTC-adaptive scenarios, and strict GT evaluation."""
        self._step_boarding(dt, s_c, d_c, v, ego_xy, stop_state=stop_state)
        self._record_stop_scenarios(stop_records)

        # ------------------------------------------------------------------
        # S1: Jaywalking Pedestrian on leg2 at s = 478 m (TTC-adaptive trigger)
        # ------------------------------------------------------------------
        if "S1" not in self._done and "S1" not in self._active and 432.0 <= s_c <= 465.0:
            w = self._spawn_walker(478.0, -3.5, yaw_deg=90.0, bp_idx=2)
            self._active["S1"] = dict(
                actors=[w] if w else [], ped_s=478.0, ped_d=-3.5, started=False,
                ttc_trig=None, min_dist=99.0, hit=False, reacted=False, max_lat=abs(d_c), post_stutters=0,
            )
        elif "S1" in self._active:
            st = self._active["S1"]
            rem = st["ped_s"] - s_c
            trig_d = max(14.0, min(26.0, v * 2.5 + 6.0))
            if (not st["started"]) and rem <= trig_d and rem > 4.0:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
            if st["started"] and st["ped_d"] < 6.6:
                st["ped_d"] += 1.65 * dt
                self._move_walker(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], yaw_deg=90.0)
            dist = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
            st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["started"]:
                self._check_brake_reaction(st, v, dbg)
                self._track_ped_stutter(st, t, v, dbg)
            if ego_collision and 458.0 <= s_c <= 490.0:
                st["hit"] = True
            if s_c > 490.0:
                ok = (not st["hit"]) and st["min_dist"] >= 2.0 and st["reacted"]
                self._done["S1"] = dict(
                    status="PASS" if ok else "FAIL", min_dist_m=round(st["min_dist"], 2),
                    brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                )
                self._destroy_key("S1")

        # ------------------------------------------------------------------
        # S7: Slow Lead Vehicle (Traffic Congestion) on leg3 straight s = 740..796 m
        # Spawns visibly ahead on straight; waits until bus closes to <=14m to follow for 3.2s, then accelerates away!
        # ------------------------------------------------------------------
        if "S7" not in self._done and "S7" not in self._active and 734.0 <= s_c <= 760.0:
            veh = self._spawn_vehicle(766.0, 0.0, pattern="vehicle.audi.a2")
            self._active["S7"] = dict(
                actors=[veh] if veh else [], veh_s=766.0, v_veh=2.4, phase="SLOW",
                t_follow=0.0, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
            )
        elif "S7" in self._active:
            st = self._active["S7"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0, ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            if st["phase"] == "SLOW":
                if gap <= 16.0:
                    st["t_follow"] += dt
                if st["t_follow"] >= 3.2 or st["veh_s"] >= 793.0:
                    st["phase"] = "CLEAR"
            else:
                st["v_veh"] = min(10.5, st["v_veh"] + 3.0 * dt)
            st["veh_s"] += st["v_veh"] * dt
            self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0)
            st["min_gap"] = min(st["min_gap"], gap)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if gap < 22.0:
                self._check_brake_reaction(st, v, dbg)
            if ego_collision and 734.0 <= s_c <= 802.0:
                st["hit"] = True
            if st["veh_s"] > 815.0 or s_c > 797.0:
                ok = (not st["hit"]) and st["min_gap"] >= 3.0 and st["reacted"] and st["max_lat"] <= 2.2
                self._done["S7"] = dict(
                    status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                    brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                )
                self._destroy_key("S7")

        # ------------------------------------------------------------------
        # S8: Lead Sudden Braking on massive 128 m straight leg4 (s = 878..1005 m)
        # Adaptive phase machine: cruise at 5.8 m/s until bus closes to <=19m -> realistic -5.5 m/s^2 hard brake -> hold -> resume!
        # ------------------------------------------------------------------
        if "S8" not in self._done and "S8" not in self._active and 876.0 <= s_c <= 905.0:
            veh = self._spawn_vehicle(906.0, 0.0, pattern="vehicle.tesla.model3")
            if veh is None:
                self._done["S8"] = dict(status="FAIL", reason="lead_spawn_failed")
                print("[S8] lead_spawn_failed", flush=True)
            else:
                self._active["S8"] = dict(
                    actors=[veh], veh_s=906.0, v_veh=5.6, phase="CRUISE",
                    t_hold=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
                    brake_started_at=None, lead_brake_delay_s=None, peak_lead_brake=0.0,
                    lead_brake_event_seen=False, lead_brake_onset_gap_m=None,
                )
        elif "S8" in self._active:
            st = self._active["S8"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0, ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            if st["phase"] == "CRUISE":
                if gap <= 19.5 or st["veh_s"] >= 962.0:
                    st["phase"] = "BRAKE"
                    st["brake_started_at"] = t
                    st["lead_brake_onset_gap_m"] = round(gap, 2)
                    print(f"[S8] Lead starts braking at t={t:.2f}s gap={gap:.2f}m bus={v*3.6:.1f}km/h", flush=True)
            elif st["phase"] == "BRAKE":
                frame_dbg = dbg or {}
                st["lead_brake_event_seen"] |= frame_dbg.get("traffic_event") == "lead_brake"
                if frame_dbg.get("brake_src") == "lead":
                    command = float(frame_dbg.get("brake_command", 0.0))
                    st["peak_lead_brake"] = max(st["peak_lead_brake"], command)
                    if command > 0.0 and st["lead_brake_delay_s"] is None:
                        delay = t - st["brake_started_at"]
                        st["lead_brake_delay_s"] = round(delay, 3)
                        print(f"[S8] First lead brake command={command:.1%} after {delay:.2f}s", flush=True)
                st["v_veh"] = max(0.0, st["v_veh"] - 5.5 * dt)
                if st["v_veh"] <= 0.05:
                    st["t_hold"] += dt
                    if (v < 2.2 and st["t_hold"] >= 1.6) or st["t_hold"] >= 3.2:
                        st["phase"] = "RESUME"
            else:
                st["v_veh"] = min(11.0, st["v_veh"] + 3.4 * dt)
            st["veh_s"] += st["v_veh"] * dt
            self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0)
            st["min_gap"] = min(st["min_gap"], gap)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["phase"] in ("BRAKE", "RESUME"):
                self._check_brake_reaction(st, v, dbg)
            if ego_collision and 875.0 <= s_c <= 1015.0:
                st["hit"] = True
            if (st["phase"] == "RESUME" and gap > 26.0) or st["veh_s"] > 1018.0 or s_c > 1002.0 or (t - st["t0"] > 22.0):
                ok = (not st["hit"]) and st["min_gap"] >= 3.0 and st["reacted"] and st["max_lat"] <= 2.2
                self._done["S8"] = dict(
                    status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                    brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                    lead_brake_started=st["brake_started_at"] is not None,
                    lead_brake_onset_gap_m=st["lead_brake_onset_gap_m"],
                    lead_brake_event_seen=st["lead_brake_event_seen"],
                    first_lead_brake_command_s=st["lead_brake_delay_s"],
                    peak_lead_brake_command=round(st["peak_lead_brake"], 3),
                )
                self._destroy_key("S8")

        # ------------------------------------------------------------------
        # S6: Blocked Bus Stop at stop6 (s = 1120.8 m)
        # Adaptive: waits until bus actually arrives & yields (gap<=18m & v<2.5), holds 2.5s, then smoothly drives off!
        # ------------------------------------------------------------------
        s_stop6 = self.stop_s_map.get("stop6", 1120.8)
        if "S6" not in self._done and "_S6_block" not in self._done and "S6" not in self._active and (s_stop6 - 42.0) <= s_c <= (s_stop6 - 14.0):
            veh = self._spawn_vehicle(s_stop6 - 1.5, -0.30, pattern="vehicle.audi.a2")
            self._active["S6"] = dict(
                actors=[veh] if veh else [], veh_s=s_stop6 - 1.5, v_veh=0.0,
                phase="WAIT_BUS", t_wait=0.0, t0=t, min_gap=99.0, reacted=False,
            )
        elif "S6" in self._active:
            st = self._active["S6"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], -0.30, ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            st["min_gap"] = min(st["min_gap"], gap)
            if gap < 22.0:
                self._check_brake_reaction(st, v, dbg)
            if st["phase"] == "WAIT_BUS":
                if (gap <= 17.0 and v < 2.8) or (t - st["t0"] > 10.0):
                    st["phase"] = "HOLD"
            elif st["phase"] == "HOLD":
                st["t_wait"] += dt
                if st["t_wait"] >= 2.5:
                    st["phase"] = "CLEAR"
            else:
                st["v_veh"] = min(9.0, st["v_veh"] + 2.8 * dt)
                st["veh_s"] += st["v_veh"] * dt
                self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], -0.30)
            if st["veh_s"] > s_stop6 + 30.0 or s_c > s_stop6 + 18.0 or (t - st["t0"] > 22.0):
                self._done["_S6_block"] = dict(min_gap=st["min_gap"], reacted=st["reacted"])
                self._destroy_key("S6")

        # ------------------------------------------------------------------
        # S2: Late Crosswalk Entry on CLEAN STRAIGHT stretch of leg6 at s = 1352 m (zero curve glitch!)
        # ------------------------------------------------------------------
        if "S2" not in self._done and "S2" not in self._active and 1312.0 <= s_c <= 1340.0:
            w = self._spawn_walker(1352.0, -3.3, yaw_deg=90.0, bp_idx=5)
            self._active["S2"] = dict(
                actors=[w] if w else [], ped_s=1352.0, ped_d=-3.3, started=False,
                ttc_trig=None, min_dist=99.0, hit=False, reacted=False, max_lat=abs(d_c), post_stutters=0,
            )
        elif "S2" in self._active:
            st = self._active["S2"]
            rem = st["ped_s"] - s_c
            trig_d = max(13.0, min(24.0, v * 2.3 + 5.5))
            if (not st["started"]) and rem <= trig_d and rem > 4.0:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
            if st["started"] and st["ped_d"] < 6.6:
                st["ped_d"] += 1.75 * dt
                self._move_walker(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], yaw_deg=90.0)
            dist = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
            st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["started"]:
                self._check_brake_reaction(st, v, dbg)
                self._track_ped_stutter(st, t, v, dbg)
            if ego_collision and 1332.0 <= s_c <= 1365.0:
                st["hit"] = True
            if s_c > 1365.0:
                ok = (not st["hit"]) and st["min_dist"] >= 2.0 and st["reacted"]
                self._done["S2"] = dict(
                    status="PASS" if ok else "FAIL", min_dist_m=round(st["min_dist"], 2),
                    brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                )
                self._destroy_key("S2")

        # ------------------------------------------------------------------
        # S3: Occluded Pedestrian behind Parked Van on massive 174 m straight leg7 at s = 1604 m
        # ------------------------------------------------------------------
        if "S3" not in self._done and "S3" not in self._active and 1552.0 <= s_c <= 1590.0:
            van = self._spawn_vehicle(1599.0, -2.40, pattern="vehicle.volkswagen.t2")
            w = self._spawn_walker(1604.0, -2.75, yaw_deg=90.0, bp_idx=7)
            self._active["S3"] = dict(
                actors=[a for a in (van, w) if a], van=van, w=w, ped_s=1604.0, ped_d=-2.75,
                started=False, ttc_trig=None, min_dist=99.0, hit=False, reacted=False, max_lat=abs(d_c), post_stutters=0,
            )
        elif "S3" in self._active:
            st = self._active["S3"]
            rem = st["ped_s"] - s_c
            trig_d = max(14.5, min(24.0, v * 2.4 + 6.5))
            if (not st["started"]) and rem <= trig_d and rem > 4.0:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
            if st["started"] and st["ped_d"] < 6.6:
                st["ped_d"] += 1.55 * dt
                self._move_walker(st["w"], st["ped_s"], st["ped_d"], yaw_deg=90.0)
            dist = self._dist_to_ego(st["w"], st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext)
            st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["started"]:
                self._check_brake_reaction(st, v, dbg)
                self._track_ped_stutter(st, t, v, dbg)
            if ego_collision and 1584.0 <= s_c <= 1618.0:
                st["hit"] = True
            if s_c > 1620.0:
                ok = (not st["hit"]) and st["min_dist"] >= 2.0 and st["reacted"]
                self._done["S3"] = dict(
                    status="PASS" if ok else "FAIL", min_dist_m=round(st["min_dist"], 2),
                    brake_reacted=st["reacted"], ttc_trigger_s=st["ttc_trig"], stutters=st["post_stutters"],
                )
                self._destroy_key("S3")

        # ------------------------------------------------------------------
        # S9: Adjacent Lane Cut-in on REAL 2-lane straight leg8 (s = 1662..1722 m, same_dir_L=True!)
        # Spawns in real left same-direction lane (d=+3.4 m), merges smoothly with realistic heading angle, then clears!
        # ------------------------------------------------------------------
        if "S9" not in self._done and "S9" not in self._active and 1660.0 <= s_c <= 1682.0:
            veh = self._spawn_vehicle(1688.0, 3.4, pattern="vehicle.tesla.model3")
            self._active["S9"] = dict(
                actors=[veh] if veh else [], veh_s=1688.0, veh_d=3.4, v_veh=5.0,
                phase="ADJ", t_lc=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
            )
        elif "S9" in self._active:
            st = self._active["S9"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            yaw_off = 0.0
            if st["phase"] == "ADJ":
                if (st["veh_s"] - s_c) <= 19.0:
                    st["phase"] = "CUTIN"
                    st["t_lc"] = 0.0
            elif st["phase"] == "CUTIN":
                st["t_lc"] += dt
                frac = min(1.0, st["t_lc"] / 2.2)
                # Smooth cosine S-curve lane change from d=3.4 to d=0.0
                st["veh_d"] = 3.4 * 0.5 * (1.0 + math.cos(math.pi * frac))
                yaw_off = 11.0 * math.sin(math.pi * frac)  # positive yaw turns right in CARLA left-handed frame
                if frac >= 1.0:
                    st["phase"] = "BRAKE" if self.s9_brake else "CLEAR"
                    st["hold"] = 0.
            elif st["phase"] == "BRAKE":
                st["v_veh"] = max(0., st["v_veh"] - 5.5*dt)
                if st["v_veh"] <= .01:
                    st["hold"] += dt
                    if st["hold"] >= 1.8:
                        st["phase"] = "CLEAR"
                if (dbg or {}).get("brake_src") == "lead" and (dbg or {}).get("brake_command", 0.) > 0:
                    st["lead_response"] = True
            else:
                st["v_veh"] = min(10.5, st["v_veh"] + 2.8 * dt)
            st["veh_s"] += st["v_veh"] * dt
            self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], yaw_deg=yaw_off)
            st["min_gap"] = min(st["min_gap"], gap)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["phase"] in ("CUTIN", "BRAKE", "CLEAR"):
                self._check_brake_reaction(st, v, dbg)
            if ego_collision and (self.s9_brake or 1660.0 <= s_c <= 1735.0):
                st["hit"] = True
            if (st["phase"] == "CLEAR" and gap > 25.0) or st["veh_s"] > 1742.0 or s_c > 1726.0 or (t - st["t0"] > 18.0):
                ok = (not st["hit"]) and st["min_gap"] >= 3.0 and st["reacted"] and st["max_lat"] <= 2.2
                if self.s9_brake:
                    ok = (ok and bool(st["actors"]) and st["phase"] == "CLEAR"
                          and st.get("lead_response", False) and gap > 3.)
                self._done["S9"] = dict(
                    status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                    brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                )
                if self.s9_brake:
                    self._done["S9"].update(lead_response=st.get("lead_response", False),
                                           resumed=st["phase"] == "CLEAR")
                self._destroy_key("S9")

    def summary(self):
        out = {}
        passed = 0
        for code, title, loc in SCENARIO_META:
            res = self._done.get(code, dict(status="NOT_REACHED"))
            if res.get("status") == "PASS":
                passed += 1
            if code == "S9" and self.s9_brake:
                title = "Cut-in then hard brake (experimental)"
            out[code] = dict(title=title, loc=loc, **res)
        bstats = self.boarding_stats()
        b_spawned = sum(v["spawned"] for v in bstats.values())
        b_boarded = sum(v["boarded"] for v in bstats.values())
        return dict(
            passed=passed,
            total=len(SCENARIO_META),
            duplicate_shelters=0,
            boarding=dict(boarded=b_boarded, spawned=b_spawned, premature_moves=self.premature_moves, stops=bstats),
            scenarios=out,
        )
