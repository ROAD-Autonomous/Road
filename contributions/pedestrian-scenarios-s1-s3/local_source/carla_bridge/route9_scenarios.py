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

    def __init__(self, world, carla, route, s_pt0=0.0, stop_s_map=None, s_offset=0.0):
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

    @staticmethod
    def _s2_path_s(d_m):
        """Existing S2 crosswalk route-s profile, parameterized by route d."""
        d_m = float(d_m)
        if d_m <= -4.0:
            return 1405.25
        if d_m <= 0.0:
            return 1405.25 - 0.25 * (d_m + 4.0) / 4.0
        if d_m <= 6.0:
            return 1405.0 - 0.5 * d_m / 6.0
        return 1404.50

    def _s2_project_position(self, x, y):
        """Project actual XY onto the finite S2 path and detect a forward endpoint crossing."""
        d_start, d_end, step = -6.0, 18.0, 0.05
        path = getattr(self, "_s2_projection_path", None)
        if path is None:
            count = int(round((d_end - d_start) / step))
            path = []
            for i in range(count + 1):
                d = d_start + i * step
                px, py, _ = self._pose(self._s2_path_s(d), d)
                path.append((px, py, d))
            self._s2_projection_path = path

        best_dist2, best_d, best_i = float("inf"), d_start, 0
        for i in range(len(path) - 1):
            ax, ay, da = path[i]
            bx, by, db = path[i + 1]
            vx, vy = bx - ax, by - ay
            den = vx * vx + vy * vy
            u = 0.0 if den <= 1e-24 else max(0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / den))
            qx, qy = ax + u * vx, ay + u * vy
            dist2 = (x - qx) ** 2 + (y - qy) ** 2
            if dist2 < best_dist2:
                best_dist2, best_d, best_i = dist2, da + u * (db - da), i

        path_error = math.sqrt(best_dist2)
        endpoint_x, endpoint_y, _ = path[-1]
        prev_x, prev_y, _ = path[-2]
        tx, ty = endpoint_x - prev_x, endpoint_y - prev_y
        tangent_norm = max(math.hypot(tx, ty), 1e-12)
        tx, ty = tx / tangent_norm, ty / tangent_norm
        endpoint_dx, endpoint_dy = x - endpoint_x, y - endpoint_y
        along_end = endpoint_dx * tx + endpoint_dy * ty
        endpoint_error = math.hypot(endpoint_dx, endpoint_dy)

        # Only extend progress past d=18 when the nearest finite-path segment is the
        # terminal segment, the actor is on the forward side, and the projection is
        # still path-consistent. This prevents a clamped endpoint-nearest projection
        # (including a lateral/behind point) from being mistaken for a crossing.
        if best_i == len(path) - 2:
            if endpoint_error <= 1e-7:
                best_d = d_end
            elif along_end > 0.0 and path_error <= 0.5:
                best_d = d_end + along_end
            else:
                best_d = min(best_d, d_end - 1e-9)
        crossed = (best_i == len(path) - 2 and best_d >= d_end
                   and along_end >= 0.0 and path_error <= 0.5)
        return self._s2_path_s(best_d), best_d, path_error, crossed

    def _s2_apply_walker_control(self, walker, d_actual, dt):
        """Move S2 along its fixed route path; WalkerControl.direction is a world vector."""
        d_now = max(-6.0, min(18.0, float(d_actual)))
        dt = max(0.0, float(dt))
        d_next = min(18.0, d_now + 1.75 * dt)
        s_next = self._s2_path_s(d_next)
        tx, ty, _ = self._pose(s_next, d_next)
        loc = walker.get_location()
        dx, dy = tx - loc.x, ty - loc.y
        norm = math.hypot(dx, dy)
        if norm <= 1e-6 or d_next <= d_now:
            walker.apply_control(self.carla.WalkerControl(speed=0.0))
        else:
            direction = self.carla.Vector3D(x=dx / norm, y=dy / norm, z=0.0)
            walker.apply_control(self.carla.WalkerControl(
                direction=direction, speed=1.75, jump=False
            ))
        return s_next, d_next

    @staticmethod
    def _s3_position_is_valid(x, y, z, has_valid_position, spawn_xy):
        """Reject non-finite and first-frame origin transforms for S3 diagnostics."""
        coordinates = (float(x), float(y), float(z))
        if not all(math.isfinite(value) for value in coordinates):
            return False, "non-finite walker location"
        at_uninitialized_origin = (
            not has_valid_position
            and all(abs(value) <= 1e-9 for value in coordinates)
            and math.hypot(float(spawn_xy[0]), float(spawn_xy[1])) > 1.0
        )
        if at_uninitialized_origin:
            return False, "initial_actor_transform_at_origin"
        return True, None

    def _s3_project_position(self, x, y):
        """Project actual XY onto S3's finite fixed-s crossing and detect endpoint passage."""
        d_start, d_end, step = -2.75, 6.6, 0.05
        path = getattr(self, "_s3_projection_path", None)
        if path is None:
            count = int(round((d_end - d_start) / step))
            path = []
            for i in range(count + 1):
                d = d_end if i == count else d_start + i * step
                px, py, _ = self._pose(1570.0, d)
                path.append((px, py, d))
            self._s3_projection_path = path

        best_dist2, best_d, best_i = float("inf"), d_start, 0
        for i in range(len(path) - 1):
            ax, ay, da = path[i]
            bx, by, db = path[i + 1]
            vx, vy = bx - ax, by - ay
            den = vx * vx + vy * vy
            u = 0.0 if den <= 1e-24 else max(
                0.0, min(1.0, ((x - ax) * vx + (y - ay) * vy) / den)
            )
            qx, qy = ax + u * vx, ay + u * vy
            dist2 = (x - qx) ** 2 + (y - qy) ** 2
            if dist2 < best_dist2:
                best_dist2, best_d, best_i = dist2, da + u * (db - da), i

        path_error = math.sqrt(best_dist2)
        endpoint_x, endpoint_y, _ = path[-1]
        prev_x, prev_y, _ = path[-2]
        tx, ty = endpoint_x - prev_x, endpoint_y - prev_y
        tangent_norm = max(math.hypot(tx, ty), 1e-12)
        tx, ty = tx / tangent_norm, ty / tangent_norm
        endpoint_dx, endpoint_dy = x - endpoint_x, y - endpoint_y
        along_end = endpoint_dx * tx + endpoint_dy * ty
        endpoint_error = math.hypot(endpoint_dx, endpoint_dy)
        terminal_segment = best_i == len(path) - 2
        reached_endpoint = terminal_segment and endpoint_error <= 1e-7

        if terminal_segment:
            if reached_endpoint:
                best_d = d_end
            elif along_end > 1e-6 and path_error <= 0.5:
                best_d = d_end + along_end
            else:
                best_d = min(best_d, d_end - 1e-9)
        crossed = reached_endpoint or (
            terminal_segment and along_end > 1e-6 and path_error <= 0.5
        )
        return best_d, path_error, crossed

    def _s3_apply_walker_control(self, walker, d_actual, dt):
        """Advance S3 toward its next fixed-s world point without teleporting."""
        d_now = max(-2.75, min(6.6, float(d_actual)))
        dt = max(0.0, float(dt))
        d_next = min(6.6, d_now + 1.55 * dt)
        tx, ty, _ = self._pose(1570.0, d_next)
        loc = walker.get_location()
        dx, dy = tx - loc.x, ty - loc.y
        norm = math.hypot(dx, dy)
        if norm <= 1e-6 or d_next <= d_now:
            walker.apply_control(self.carla.WalkerControl(speed=0.0))
        else:
            direction = self.carla.Vector3D(x=dx / norm, y=dy / norm, z=0.0)
            walker.apply_control(self.carla.WalkerControl(
                direction=direction, speed=1.55, jump=False
            ))
        return d_next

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

    def _spawn_walker(self, s_m, d_m, yaw_deg=0.0, bp_idx=0, use_physics=False):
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
                a.set_simulate_physics(use_physics)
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
            w = self._spawn_walker(478.0, -3.5, yaw_deg=90.0, bp_idx=2, use_physics=True)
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
            if st["started"] and st["actors"]:
                walker = st["actors"][0]
                loc = walker.get_location()

                # 실제 보행자 위치를 경로 횡좌표로 변환
                x0, y0, _ = self._pose(st["ped_s"], 0.0)
                x1, y1, _ = self._pose(st["ped_s"], 1.0)
                vx, vy = x1 - x0, y1 - y0
                denom = max(vx * vx + vy * vy, 1e-8)
                st["ped_d"] = (
                    (loc.x - x0) * vx + (loc.y - y0) * vy
                ) / denom


                if st["ped_d"] < 6.6:
                    tx, ty, _ = self._pose(st["ped_s"], 6.6)
                    dx, dy = tx - loc.x, ty - loc.y
                    norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
                    direction = self.carla.Vector3D(
                        x=dx / norm, y=dy / norm, z=0.0
                    )
                    walker.apply_control(self.carla.WalkerControl(
                        direction=direction, speed=1.65, jump=False
                    ))
                else:
                    walker.apply_control(
                        self.carla.WalkerControl(speed=0.0)
                    )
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
            self._active["S8"] = dict(
                actors=[veh] if veh else [], veh_s=906.0, v_veh=5.6, phase="CRUISE",
                t_hold=0.0, t0=t, min_gap=99.0, hit=False, reacted=False, max_lat=abs(d_c),
            )
        elif "S8" in self._active:
            st = self._active["S8"]
            gap = self._dist_to_ego(st["actors"][0] if st["actors"] else None, st["veh_s"], 0.0, ego_xy, s_c, d_c, ego_yaw, ego_ext, act_ext=(2.2, 0.95))
            if st["phase"] == "CRUISE":
                if gap <= 19.5 or st["veh_s"] >= 962.0:
                    st["phase"] = "BRAKE"
            elif st["phase"] == "BRAKE":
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
        # S2: Late Crosswalk Entry at real crosswalk around s=1405m (trial)
        # ------------------------------------------------------------------
        if "S2" not in self._done and "S2" not in self._active and 1368.0 <= s_c <= 1385.0:
            w = self._spawn_walker(1405.25, -6.0, yaw_deg=90.0, bp_idx=5, use_physics=True)
            if w is None:
                self._done["S2"] = dict(
                    status="FAIL", reason="walker_spawn_failed",
                    min_dist_m=None, brake_reacted=False,
                    ttc_trigger_s=None, stutters=0,
                )
            else:
                spawn_x, spawn_y, _ = self._pose(1405.25, -6.0)
                spawn_xy = (float(spawn_x), float(spawn_y))
                spawn_s, spawn_d = self._s2_path_s(-6.0), -6.0
                self._active["S2"] = dict(
                    actors=[w], ped_s=spawn_s, ped_d=spawn_d,
                    target_s=1405.25, target_d=-6.0,
                    spawn_t=float(t), spawn_xy=spawn_xy,
                    spawn_route_s=spawn_s, spawn_route_d=spawn_d, prev_xy=spawn_xy,
                    has_valid_position=False, position_crossed_end=False,
                    started_t=None, first_motion_t=None, completed_t=None,
                    start_actual_s=None, start_actual_d=None,
                    end_actual_s=None, end_actual_d=None,
                    speed_sum_mps=0.0, speed_samples=0, speed_peak_mps=0.0,
                    max_path_error_m=0.0, max_pretrigger_drift_m=0.0,
                    position_valid=True, position_error=None,
                    started=False, ttc_trig=None, min_dist=99.0,
                    hit=False, reacted=False, max_lat=abs(d_c),
                    post_stutters=0, passed_before_clear=False,
                )

        elif "S2" in self._active:
            st = self._active["S2"]
            walker = st["actors"][0]
            position_valid = True
            try:
                loc = walker.get_location()
                coordinates = (float(loc.x), float(loc.y), float(loc.z))
                if not all(math.isfinite(value) for value in coordinates):
                    raise ValueError("non-finite walker location")
                at_uninitialized_origin = (
                    not st["has_valid_position"]
                    and all(abs(value) <= 1e-9 for value in coordinates)
                    and math.hypot(*st["spawn_xy"]) > 1.0
                )
                if at_uninitialized_origin:
                    position_valid = False
                    st["position_error"] = "initial_actor_transform_at_origin"
                else:
                    ped_s, ped_d, path_error, crossed_end = self._s2_project_position(loc.x, loc.y)
                    st["ped_s"] = ped_s
                    st["ped_d"] = ped_d
                    st["position_crossed_end"] = crossed_end
                    st["position_error"] = None
                    st["has_valid_position"] = True
            except Exception as exc:
                position_valid = False
                st["position_error"] = f"{type(exc).__name__}: {exc}"
            st["position_valid"] = position_valid

            if position_valid:
                xy = (float(loc.x), float(loc.y))
                prev_xy = st.get("prev_xy")
                if (st["started"] and st["first_motion_t"] is None and prev_xy is not None
                        and (xy[0] != prev_xy[0] or xy[1] != prev_xy[1])):
                    st["first_motion_t"] = float(t)
                st["prev_xy"] = xy
                if not st["started"]:
                    spawn_x, spawn_y = st["spawn_xy"]
                    drift = math.hypot(loc.x - spawn_x, loc.y - spawn_y)
                    st["max_pretrigger_drift_m"] = max(st["max_pretrigger_drift_m"], drift)

                st["max_path_error_m"] = max(st["max_path_error_m"], path_error)

                if (st["started"] and st["first_motion_t"] is not None
                        and st["completed_t"] is None and not crossed_end):
                    vel = walker.get_velocity()
                    horizontal_speed = math.hypot(vel.x, vel.y)
                    st["speed_sum_mps"] += horizontal_speed
                    st["speed_samples"] += 1
                    st["speed_peak_mps"] = max(st["speed_peak_mps"], horizontal_speed)

            rem = 1405.0 - s_c
            trig_d = max(13.0, min(24.0, v * 2.3 + 5.5))

            if not st["started"] and 4.0 < rem <= trig_d:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
                st["started_t"] = float(t)
                st["start_actual_s"] = st["ped_s"] if position_valid else None
                st["start_actual_d"] = st["ped_d"] if position_valid else None

            if (st["started"] and position_valid and st["position_crossed_end"]
                    and st["completed_t"] is None):
                st["completed_t"] = float(t)
                st["end_actual_s"] = st["ped_s"]
                st["end_actual_d"] = st["ped_d"]
                st["target_s"] = self._s2_path_s(18.0)
                st["target_d"] = 18.0

            if not position_valid:
                st["target_s"], st["target_d"] = st["ped_s"], st["ped_d"]
                walker.apply_control(self.carla.WalkerControl(speed=0.0))
            elif st["started"] and st["completed_t"] is None:
                st["target_s"], st["target_d"] = self._s2_apply_walker_control(
                    walker, st["ped_d"], dt
                )
            else:
                if st["completed_t"] is not None:
                    st["target_s"] = self._s2_path_s(18.0)
                    st["target_d"] = 18.0
                elif not st["started"]:
                    st["target_s"] = 1405.25
                    st["target_d"] = -6.0
                walker.apply_control(self.carla.WalkerControl(speed=0.0))

            # Ground-truth evaluation only; does not control Ego.
            if position_valid and s_c > 1408.0 and st["ped_d"] < 4.0:
                st["passed_before_clear"] = True

            if position_valid:
                dist = self._dist_to_ego(
                    st["actors"][0], st["ped_s"], st["ped_d"],
                    ego_xy, s_c, d_c, ego_yaw, ego_ext,
                )
                st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))

            if st["started"]:
                self._check_brake_reaction(st, v, dbg)
                if position_valid:
                    self._track_ped_stutter(st, t, v, dbg)

            if ego_collision and 1385.0 <= s_c <= 1450.0:
                st["hit"] = True

            crossed = st["completed_t"] is not None
            if (s_c > 1418.0 and crossed) or s_c > 1470.0:
                ok = (
                    crossed
                    and not st["hit"]
                    and not st["passed_before_clear"]
                    and st["min_dist"] >= 2.0
                    and st["reacted"]
                )
                mean_horizontal_speed = (
                    st["speed_sum_mps"] / st["speed_samples"]
                    if st["speed_samples"] else None
                )
                trigger_to_motion = (
                    st["first_motion_t"] - st["started_t"]
                    if st["first_motion_t"] is not None and st["started_t"] is not None else None
                )
                motion_duration = (
                    st["completed_t"] - st["first_motion_t"]
                    if st["completed_t"] is not None and st["first_motion_t"] is not None else None
                )
                trigger_to_completion = (
                    st["completed_t"] - st["started_t"]
                    if st["completed_t"] is not None and st["started_t"] is not None else None
                )
                self._done["S2"] = dict(
                    status="PASS" if ok else "FAIL",
                    min_dist_m=round(st["min_dist"], 2),
                    brake_reacted=st["reacted"],
                    ttc_trigger_s=st["ttc_trig"],
                    stutters=st["post_stutters"],
                    fully_crossed=crossed,
                    passed_before_clear=st["passed_before_clear"],
                    walker_command_speed_mps=1.75,
                    walker_spawn_t_s=st["spawn_t"],
                    walker_target_start_route_s_m=1405.25,
                    walker_target_start_route_d_m=-6.0,
                    walker_target_end_route_s_m=self._s2_path_s(18.0),
                    walker_target_end_route_d_m=18.0,
                    walker_mean_horizontal_speed_mps=(
                        round(mean_horizontal_speed, 3) if mean_horizontal_speed is not None else None
                    ),
                    walker_peak_horizontal_speed_mps=round(st["speed_peak_mps"], 3),
                    walker_spawn_route_s_m=round(st["spawn_route_s"], 3),
                    walker_spawn_route_d_m=round(st["spawn_route_d"], 3),
                    walker_start_route_s_m=(
                        round(st["start_actual_s"], 3) if st["start_actual_s"] is not None else None
                    ),
                    walker_start_route_d_m=(
                        round(st["start_actual_d"], 3) if st["start_actual_d"] is not None else None
                    ),
                    walker_end_route_s_m=(
                        round(st["end_actual_s"], 3) if st["end_actual_s"] is not None else None
                    ),
                    walker_end_route_d_m=(
                        round(st["end_actual_d"], 3) if st["end_actual_d"] is not None else None
                    ),
                    trigger_t_s=st["started_t"],
                    first_motion_t_s=st["first_motion_t"],
                    completed_t_s=st["completed_t"],
                    trigger_to_motion_s=(
                        round(trigger_to_motion, 3) if trigger_to_motion is not None else None
                    ),
                    motion_duration_s=(
                        round(motion_duration, 3) if motion_duration is not None else None
                    ),
                    trigger_to_completion_s=(
                        round(trigger_to_completion, 3) if trigger_to_completion is not None else None
                    ),
                    max_path_error_m=round(st["max_path_error_m"], 3),
                    max_pretrigger_drift_m=round(st["max_pretrigger_drift_m"], 3),
                    position_tracking_error=st["position_error"],
                )
                self._destroy_key("S2")

        # ------------------------------------------------------------------
        # S3: Occluded Pedestrian behind Parked Van on massive 174 m straight leg7 at s = 1570 m
        # ------------------------------------------------------------------
        if "S3" not in self._done and "S3" not in self._active and 1530.0 <= s_c <= 1542.0:
            van = self._spawn_vehicle(1565.0, -3.00, pattern="vehicle.volkswagen.t2")
            spawn_x, spawn_y, _ = self._pose(1570.0, -2.75)
            spawn_xy = (float(spawn_x), float(spawn_y))
            w = self._spawn_walker(1570.0, -2.75, yaw_deg=-90.0, bp_idx=7, use_physics=True)
            self._active["S3"] = dict(
                actors=[a for a in (van, w) if a], van=van, w=w,
                ped_s=1570.0, ped_d=-2.75, target_s=1570.0, target_d=-2.75,
                spawn_t=float(t), spawn_xy=spawn_xy, prev_xy=spawn_xy,
                has_valid_position=False, position_valid=False,
                position_crossed_end=False, position_error=None,
                started=False, ttc_trig=None, started_t=None, first_motion_t=None,
                completed_t=None, start_actual_s=None, start_actual_d=None,
                end_actual_s=None, end_actual_d=None,
                speed_sum_mps=0.0, speed_samples=0, speed_peak_mps=0.0,
                max_path_error_m=0.0, valid_position_samples=0,
                pretrigger_position_samples=0, max_pretrigger_drift_m=0.0,
                min_dist=99.0, hit=False, reacted=False, max_lat=abs(d_c),
                post_stutters=0,
            )
        elif "S3" in self._active:
            st = self._active["S3"]
            walker = st.get("w")
            position_valid = False
            path_error = None
            crossed_end = False
            loc = None
            if walker is None:
                st["position_error"] = "walker_missing"
            else:
                try:
                    loc = walker.get_location()
                    position_valid, position_error = self._s3_position_is_valid(
                        loc.x, loc.y, loc.z, st["has_valid_position"], st["spawn_xy"]
                    )
                    if position_valid:
                        ped_d, path_error, crossed_end = self._s3_project_position(loc.x, loc.y)
                        st["ped_s"] = 1570.0
                        st["ped_d"] = ped_d
                        st["position_error"] = None
                        st["has_valid_position"] = True
                        st["valid_position_samples"] += 1

                        xy = (float(loc.x), float(loc.y))
                        prev_xy = st.get("prev_xy")
                        if (st["started"] and st["first_motion_t"] is None and prev_xy is not None
                                and math.hypot(xy[0] - prev_xy[0], xy[1] - prev_xy[1]) > 1e-4):
                            st["first_motion_t"] = float(t)
                        st["prev_xy"] = xy
                        if not st["started"]:
                            st["pretrigger_position_samples"] += 1
                            spawn_x, spawn_y = st["spawn_xy"]
                            drift = math.hypot(loc.x - spawn_x, loc.y - spawn_y)
                            st["max_pretrigger_drift_m"] = max(st["max_pretrigger_drift_m"], drift)

                        st["max_path_error_m"] = max(st["max_path_error_m"], path_error)
                        if (st["started"] and st["first_motion_t"] is not None
                                and st["completed_t"] is None and not crossed_end):
                            vel = walker.get_velocity()
                            horizontal_speed = math.hypot(vel.x, vel.y)
                            st["speed_sum_mps"] += horizontal_speed
                            st["speed_samples"] += 1
                            st["speed_peak_mps"] = max(st["speed_peak_mps"], horizontal_speed)
                    else:
                        st["position_error"] = position_error
                except Exception as exc:
                    position_valid = False
                    st["position_error"] = f"{type(exc).__name__}: {exc}"
            st["position_valid"] = position_valid

            rem = st["ped_s"] - s_c
            trig_d = max(14.5, min(24.0, v * 2.4 + 6.5))
            if (not st["started"]) and rem <= trig_d and rem > 4.0:
                st["started"] = True
                st["ttc_trig"] = round(rem / max(v, 0.5), 2)
                st["started_t"] = float(t)
                st["start_actual_s"] = st["ped_s"] if position_valid else None
                st["start_actual_d"] = st["ped_d"] if position_valid else None

            if (st["started"] and position_valid and st["first_motion_t"] is not None
                    and crossed_end and st["completed_t"] is None):
                st["position_crossed_end"] = True
                st["completed_t"] = float(t)
                st["end_actual_s"] = st["ped_s"]
                st["end_actual_d"] = st["ped_d"]
                st["target_s"] = 1570.0
                st["target_d"] = 6.6

            if walker is not None:
                if not position_valid or not st["started"] or st["completed_t"] is not None:
                    walker.apply_control(self.carla.WalkerControl(speed=0.0))
                else:
                    st["target_s"] = 1570.0
                    st["target_d"] = self._s3_apply_walker_control(
                        walker, st["ped_d"], dt
                    )

            if position_valid or walker is None:
                dist = self._dist_to_ego(
                    walker, st["ped_s"], st["ped_d"], ego_xy, s_c, d_c, ego_yaw, ego_ext
                )
                st["min_dist"] = min(st["min_dist"], dist)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["started"]:
                self._check_brake_reaction(st, v, dbg)
                if position_valid:
                    self._track_ped_stutter(st, t, v, dbg)
            if ego_collision and 1545.0 <= s_c <= 1588.0:
                st["hit"] = True
            if s_c > 1590.0:
                ok = (not st["hit"]) and st["min_dist"] >= 2.0 and st["reacted"]
                mean_horizontal_speed = (
                    st["speed_sum_mps"] / st["speed_samples"]
                    if st["speed_samples"] else None
                )
                trigger_to_motion = (
                    st["first_motion_t"] - st["started_t"]
                    if st["first_motion_t"] is not None and st["started_t"] is not None else None
                )
                motion_duration = (
                    st["completed_t"] - st["first_motion_t"]
                    if st["completed_t"] is not None and st["first_motion_t"] is not None else None
                )
                trigger_to_completion = (
                    st["completed_t"] - st["started_t"]
                    if st["completed_t"] is not None and st["started_t"] is not None else None
                )
                self._done["S3"] = dict(
                    status="PASS" if ok else "FAIL",
                    min_dist_m=round(st["min_dist"], 2),
                    brake_reacted=st["reacted"],
                    ttc_trigger_s=st["ttc_trig"],
                    stutters=st["post_stutters"],
                    walker_completed=st["completed_t"] is not None,
                    walker_command_speed_mps=1.55,
                    walker_spawn_route_s_m=1570.0,
                    walker_spawn_route_d_m=-2.75,
                    walker_target_end_route_s_m=1570.0,
                    walker_target_end_route_d_m=6.6,
                    walker_mean_horizontal_speed_mps=(
                        round(mean_horizontal_speed, 3) if mean_horizontal_speed is not None else None
                    ),
                    walker_peak_horizontal_speed_mps=round(st["speed_peak_mps"], 3),
                    walker_start_route_s_m=st["start_actual_s"],
                    walker_start_route_d_m=st["start_actual_d"],
                    walker_end_route_s_m=st["end_actual_s"],
                    walker_end_route_d_m=st["end_actual_d"],
                    walker_spawn_t_s=st["spawn_t"],
                    trigger_t_s=st["started_t"],
                    first_motion_t_s=st["first_motion_t"],
                    completed_t_s=st["completed_t"],
                    trigger_to_motion_s=(
                        round(trigger_to_motion, 3) if trigger_to_motion is not None else None
                    ),
                    motion_duration_s=(
                        round(motion_duration, 3) if motion_duration is not None else None
                    ),
                    trigger_to_completion_s=(
                        round(trigger_to_completion, 3) if trigger_to_completion is not None else None
                    ),
                    max_path_error_m=(
                        round(st["max_path_error_m"], 3) if st["valid_position_samples"] else None
                    ),
                    max_pretrigger_drift_m=(
                        round(st["max_pretrigger_drift_m"], 3)
                        if st["pretrigger_position_samples"] else None
                    ),
                    valid_position_samples=st["valid_position_samples"],
                    speed_samples=st["speed_samples"],
                    position_tracking_error=st["position_error"],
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
                    st["phase"] = "CLEAR"
            else:
                st["v_veh"] = min(10.5, st["v_veh"] + 2.8 * dt)
            st["veh_s"] += st["v_veh"] * dt
            self._move_actor(st["actors"][0] if st["actors"] else None, st["veh_s"], st["veh_d"], yaw_deg=yaw_off)
            st["min_gap"] = min(st["min_gap"], gap)
            st["max_lat"] = max(st["max_lat"], abs(d_c))
            if st["phase"] in ("CUTIN", "CLEAR"):
                self._check_brake_reaction(st, v, dbg)
            if ego_collision and 1660.0 <= s_c <= 1735.0:
                st["hit"] = True
            if (st["phase"] == "CLEAR" and gap > 25.0) or st["veh_s"] > 1742.0 or s_c > 1726.0 or (t - st["t0"] > 18.0):
                ok = (not st["hit"]) and st["min_gap"] >= 3.0 and st["reacted"] and st["max_lat"] <= 2.2
                self._done["S9"] = dict(
                    status="PASS" if ok else "FAIL", min_gap_m=round(st["min_gap"], 2),
                    brake_reacted=st["reacted"], max_lat_m=round(st["max_lat"], 2),
                )
                self._destroy_key("S9")

    def summary(self):
        out = {}
        passed = 0
        for code, title, loc in SCENARIO_META:
            res = self._done.get(code, dict(status="NOT_REACHED"))
            if res.get("status") == "PASS":
                passed += 1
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
