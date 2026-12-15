"""R8-27 CARLA closed-loop evaluation (CARLA 미검증: never run against a CARLA server; box checks = import with a mocked
carla module + unit tests of carla/adapter.py + scenario-table loading).

The 13 sim rows (s1-s9 + s10, with the s5n / s6n / s9n variants) are replayed in CARLA 0.9.15 / Town10HD_Opt, synchronous
mode, 20 Hz. The sim scenario objects themselves (sim.scenarios: Car / Ped / Rider with their scripted motion, trigger
distances, lane changes and the s10 signal phases) drive kinematic CARLA actors placed in the (s, d) frame of a lane-centre
route, so the scripts are identical to the sim. Only the image (CARLA renderer) and the ego dynamics (CARLA bus physics)
change. Scoring uses the sim criteria (eval/evaluator.py): collisions (collision sensor + geometric gap), unnecessary
brakes (same GT hazard rules), lane departures (|lateral| > 0.5 m), worst pedestrian distance to the bus body, stop error
(still > 2 s), route_complete (same goal kinds), red-light run, controller FPS. Writes reports/carla/carla_<stamp>.json/.md.

Known CARLA gaps (written into every report row as "approx"): no blue bus-stop box paint (s4/s5/s5n/s6/s6n stop on the
navigation hint only), no zebra outside junctions (s2), the s6n building shadow is not rendered, s10 uses the nearest real
CARLA signal whose stop line is RUN_IN m ahead (its state is forced to the sim phases).

python -m eval.carla_run [--rows s1_jaywalk,s3_occluded | lane_only] [--pitch_osc] [--dump N] [--host 127.0.0.1 --port 2000] [--out reports/carla]
R10: the bus reaches v0 in an unscored pre-roll on real throttle (no set_target_velocity); lateral error is scored at the
rear axle like the sim; --dump N writes reports/carla/dump_<row>_<ts>/ (see eval/carla_dump.py)."""
import argparse, json, math, os, queue, sys, threading, time, traceback, weakref
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from road_vision import config as C
from road_vision.config import DT, CAM_FWD
from carla_bridge import adapter as A
from carla_bridge import config as K
from carla_bridge import textio as T
from sim import scenarios as S
from sim.world import EGO_D, PITCH_AMP, PITCH_HZ
from eval.evaluator import nav_distances, expected_wait, STOP_GOAL_M, D0, T_GAP, GOAL_SLACK_M

ROWS = ["s1_jaywalk", "s2_crosswalk_late", "s3_occluded", "s4_normal_stop", "s5_board_depart", "s5n_side_car",
        "s6_stop_blocked", "s6n_box_shadow", "s7_jam", "s8_hard_brake", "s9_cut_in", "s9n_side_pass", "s10_traffic_light"]
APPROX = {"s2_crosswalk_late": "no zebra paint outside junctions in Town10HD (crosswalk cue missing)",
          "s4_normal_stop": "no blue bus-stop box paint: stop from the navigation hint only",
          "s5_board_depart": "no bus-stop box paint; riders are kinematic walkers",
          "s5n_side_car": "no bus-stop box paint; riders are kinematic walkers",
          "s6_stop_blocked": "no bus-stop box paint: box-occupancy cue missing",
          "s6n_box_shadow": "no bus-stop box paint and the scripted building shadow is not rendered",
          "s10_traffic_light": "real CARLA signal (overhead/pole geometry differs from the sim lamp), state forced to the sim phases"}
MAP = K.MAP
LARGE_MAP = False                                                # R34 --large_map: hero role_name on the bus
EGO_BP = K.EGO_BP   # bus in 0.9.15; fallback: van
WALKER_BP, CAR_BP = "walker.pedestrian.0001", ("vehicle.mercedes.sprinter", "vehicle.tesla.model3")

PPT_SCEN = ["s1_jaywalk", "s2_crosswalk_late", "s3_occluded", "s7_jam", "s8_hard_brake", "s9_cut_in", "s10_traffic_light"]
PPT_SCEN_ROWS = ["ppt_" + n for n in PPT_SCEN]    # R13-C: --rows route_ppt_scen = all seven
EXTRA_ROWS = ["lane_only", "lane_only_mem", "route_ppt", "route_ppt_noridge", "route9"] + PPT_SCEN_ROWS   # R10 (+R12 lane_only_mem = same row with OPTS lane_mem ON): --rows lane_only (not in the default 13): sim lane_keep, no pedestrians / vehicles


def _finite_number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _xyz(value):
    return {axis: _finite_number(getattr(value, axis, None)) for axis in ("x", "y", "z")}


def _convex_hull_xy(points):
    """Monotone-chain convex hull of XY projections from CARLA world-space bbox vertices."""
    pts = sorted(set((float(p[0]), float(p[1])) for p in points))
    if len(pts) <= 1:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _point_segment_distance(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    den = dx * dx + dy * dy
    if den <= 1e-24:
        return math.hypot(point[0] - start[0], point[1] - start[1])
    u = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / den))
    return math.hypot(point[0] - (start[0] + u * dx), point[1] - (start[1] + u * dy))


def _polygon_clearance_2d(poly_a, poly_b):
    """Return exact XY clearance and overlap for two convex projected footprints (including rotated boxes)."""
    if len(poly_a) < 3 or len(poly_b) < 3:
        return None, False
    separated = False
    for poly in (poly_a, poly_b):
        for i, p in enumerate(poly):
            q = poly[(i + 1) % len(poly)]
            axis = (-(q[1] - p[1]), q[0] - p[0])
            pa = [x * axis[0] + y * axis[1] for x, y in poly_a]
            pb = [x * axis[0] + y * axis[1] for x, y in poly_b]
            if max(pa) < min(pb) - 1e-9 or max(pb) < min(pa) - 1e-9:
                separated = True
                break
        if separated:
            break
    if not separated:
        return 0.0, True
    gap = min(
        _point_segment_distance(p, q, poly[(i + 1) % len(poly)])
        for ppoly, poly in ((poly_a, poly_b), (poly_b, poly_a))
        for p in ppoly for i, q in enumerate(poly)
    )
    return gap, False


def _jsonable(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return _finite_number(value)
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return _jsonable(value.tolist())
        except Exception:
            pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if all(hasattr(value, k) for k in ("x", "y", "z")):
        return _xyz(value)
    return str(value)


def _s3_actor_record(actor, role, route=None, s_offset=0.0):
    if actor is None:
        return None
    record = {"role": role, "actor_id": int(actor.id), "type_id": str(actor.type_id)}
    try:
        tf = actor.get_transform()
        loc, rot = tf.location, tf.rotation
        record["transform"] = {
            "location_m": _xyz(loc),
            "rotation_deg": {k: _finite_number(getattr(rot, k, None)) for k in ("roll", "pitch", "yaw")},
        }
        vel = actor.get_velocity()
        record["velocity_mps"] = _xyz(vel)
        if route is not None:
            rs, rd, _ = route.project(float(loc.x), float(loc.y))
            record["route_position"] = {"s_m": _finite_number(rs + s_offset), "d_m": _finite_number(rd)}
        bb = actor.bounding_box
        vertices = [_xyz(v) for v in bb.get_world_vertices(tf)]
        zvals = [v["z"] for v in vertices if v["z"] is not None]
        record["bounding_box"] = {
            "local_location_m": _xyz(bb.location),
            "local_rotation_deg": {k: _finite_number(getattr(bb.rotation, k, None)) for k in ("roll", "pitch", "yaw")},
            "extent_m": _xyz(bb.extent),
            "world_vertices_m": vertices,
            "xy_hull_m": _convex_hull_xy([(v["x"], v["y"]) for v in vertices if v["x"] is not None and v["y"] is not None]),
            "world_z_interval_m": [min(zvals), max(zvals)] if zvals else None,
        }
    except Exception as exc:
        record["state_error"] = f"{type(exc).__name__}: {exc}"
    return record


def _s3_bbox_metrics(ego_record, van_record):
    """Ground-plane OBB footprint gap; Z interval is logged separately for contact triage."""
    try:
        eb, vb = ego_record["bounding_box"], van_record["bounding_box"]
        gap, xy_overlap = _polygon_clearance_2d(eb["xy_hull_m"], vb["xy_hull_m"])
        ez, vz = eb["world_z_interval_m"], vb["world_z_interval_m"]
        z_gap = None if ez is None or vz is None else max(0.0, max(ez[0] - vz[1], vz[0] - ez[1]))
        z_overlap = None if z_gap is None else z_gap <= 1e-9
        return {
            "method": "world-vertex XY convex-hull / separating-axis footprint distance; Z interval separately",
            "minimum_xy_body_clearance_m": _finite_number(gap),
            "xy_footprint_overlap": xy_overlap,
            "z_interval_clearance_m": _finite_number(z_gap),
            "z_interval_overlap": z_overlap,
            "bbox_overlap_3d_prism": None if z_overlap is None else bool(xy_overlap and z_overlap),
            "minimum_3d_clearance_prism_proxy_m": None if gap is None or z_gap is None else math.hypot(gap, z_gap),
        }
    except (KeyError, TypeError, ValueError, IndexError):
        return {"minimum_xy_body_clearance_m": None, "xy_footprint_overlap": None,
                "z_interval_clearance_m": None, "z_interval_overlap": None,
                "bbox_overlap_3d_prism": None, "minimum_3d_clearance_prism_proxy_m": None}


def _s3_controller_record(controller):
    dbg = controller.dbg or {}
    tracks = list(getattr(controller.peds, "tracks", []))

    def track_record(track):
        return {k: _jsonable(getattr(track, attr, None)) for k, attr in (
            ("box_px", "box"), ("range_m", "Z"), ("lateral_m", "Y"), ("lateral_speed_mps", "dY"),
            ("misses", "misses"), ("confirmed", "confirmed"), ("hits", "hist"),
            ("seen_in_corridor", "seen_in_corridor"), ("last_seen_range_m", "last_seen_Z"),
            ("last_seen_lateral_m", "last_seen_Y"), ("last_hit_latch", "last_hit"),
        )}

    risks = []
    for item in dbg.get("ped_info", []):
        try:
            track, hit, t_enter, t_arr = item[:4]
            risks.append({"track_index": next((i for i, tr in enumerate(tracks) if tr is track), None),
                          "hit": bool(hit), "t_enter_s": _jsonable(t_enter), "t_arrival_s": _jsonable(t_arr)})
        except (TypeError, ValueError):
            risks.append({"value": _jsonable(item)})
    return {
        "detection": {"yolo_viz": _jsonable(dbg.get("yolo_viz", [])), "pdets_after_filters": _jsonable(dbg.get("pdets", [])),
                      "occluders": _jsonable(dbg.get("occ", []))},
        "pedestrian_tracks": [track_record(tr) for tr in tracks],
        "pedestrian_risk": risks,
        "decision": {k: _jsonable(dbg.get(k)) for k in (
            "brake_src", "brake_reason", "accel_src", "v_src", "v_tgt", "a_acc", "state", "occ_d", "conf")},
    }


class S3Diagnostics:
    """Per-run isolated sidecar logs; logger failures never interrupt vehicle control."""
    def __init__(self, output_root, scenario):
        parent = os.path.join(output_root, "s3_diagnostics")
        os.makedirs(parent, exist_ok=True)
        self.dir = os.path.join(parent, f"route9_s3_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{time.time_ns()}")
        os.mkdir(self.dir)
        self._lock = threading.Lock()
        self.error = None
        self._roles = {}
        self.frame_count = 0
        self.minimum_xy_clearance_m = None
        self.xy_overlap_frames = 0
        self.first_frame = None
        self.last_frame = None
        self._trace = open(os.path.join(self.dir, "s3_trace.jsonl"), "w", encoding="utf-8")
        self._collisions = open(os.path.join(self.dir, "collision_events.jsonl"), "w", encoding="utf-8")
        with open(os.path.join(self.dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump({"scenario": scenario, "distance_units": "metres", "angle_units": "degrees",
                       "trace_frame_source": "world.tick() frame / matching RGB image frame",
                       "controller_options": {k: _jsonable(C.OPTS.get(k)) for k in
                                              ("det_backend", "peds", "ped_lane_frame", "mofn", "yield_latch", "occ_hold")},
                       "bbox_distance_note": "XY footprint is exact for projected bbox vertices; 3D prism overlap is a conservative proxy, not a CARLA collision event"},
                      f, ensure_ascii=False, indent=2)

    def _write(self, stream, value):
        if self.error is not None:
            return
        try:
            with self._lock:
                stream.write(json.dumps(_jsonable(value), ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"

    def collision(self, event):
        actor_id = event.get("other_actor_id")
        event["other_actor_role"] = self._roles.get(actor_id, "unmapped")
        self._write(self._collisions, event)

    def frame(self, frame, sim_time, ego, s3_state, controller, command, readback, route, s_offset):
        van = s3_state.get("van")
        walker = s3_state.get("w")
        ego_rec = _s3_actor_record(ego, "ego", route, s_offset)
        van_rec = _s3_actor_record(van, "parked_van", route, s_offset)
        walker_rec = _s3_actor_record(walker, "s3_pedestrian", route, s_offset)
        for rec in (ego_rec, van_rec, walker_rec):
            if rec is not None:
                self._roles[rec["actor_id"]] = rec["role"]
        ctrl = lambda c: None if c is None else {k: _jsonable(getattr(c, k, None)) for k in
                                                  ("throttle", "brake", "steer", "hand_brake", "reverse", "manual_gear_shift", "gear")}
        metrics = _s3_bbox_metrics(ego_rec, van_rec) if ego_rec and van_rec else None
        self.frame_count += 1
        self.first_frame = int(frame) if self.first_frame is None else self.first_frame
        self.last_frame = int(frame)
        if metrics is not None:
            gap = metrics.get("minimum_xy_body_clearance_m")
            if gap is not None:
                self.minimum_xy_clearance_m = gap if self.minimum_xy_clearance_m is None else min(self.minimum_xy_clearance_m, gap)
            self.xy_overlap_frames += int(metrics.get("xy_footprint_overlap") is True)
            metrics["running_minimum_xy_body_clearance_m"] = self.minimum_xy_clearance_m
        row = {
            "frame": int(frame), "sim_time_s": _finite_number(sim_time),
            "actors": {"ego": ego_rec, "van": van_rec, "pedestrian": walker_rec},
            "s3_state": {"spawned_actors": {"van": van is not None, "pedestrian": walker is not None},
                         **{k: _jsonable(s3_state.get(k)) for k in
                            ("started", "ttc_trig", "ped_s", "ped_d", "hit", "reacted", "min_dist", "post_stutters")}},
            "ego_van_bbox_metrics": metrics,
            "control_readback_before_command": {"frame": int(frame), "value": ctrl(readback)},
            "control_command": {"issued_after_frame": int(frame), "value": ctrl(command)},
            "controller": _s3_controller_record(controller),
        }
        self._write(self._trace, row)

    def close(self):
        for stream in (self._trace, self._collisions):
            try:
                stream.close()
            except Exception:
                pass
        try:
            with open(os.path.join(self.dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump({"trace_frames": self.frame_count, "first_frame": self.first_frame, "last_frame": self.last_frame,
                           "minimum_xy_body_clearance_m": self.minimum_xy_clearance_m,
                           "xy_footprint_overlap_observed": self.xy_overlap_frames > 0,
                           "xy_footprint_overlap_frames": self.xy_overlap_frames,
                           "logger_error": self.error}, f, ensure_ascii=False, indent=2, allow_nan=False)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"


def _s2_gt_snapshot(manager, frame, relation, effective_from_frame=None):
    row = {"observed_at_frame": int(frame), "frame_relation": relation,
           "effective_from_frame": effective_from_frame}
    if manager is None:
        return None
    try:
        state = manager._active.get("S2")
        row["scenario_active"] = state is not None
        if state is None:
            row["done_state"] = _jsonable(manager._done.get("S2"))
            return row
        row["scenario_state"] = {k: _jsonable(state.get(k)) for k in
                                  ("started", "ttc_trig", "ped_s", "ped_d", "min_dist", "hit", "reacted")}
        actors = state.get("actors", [])
        actor = actors[0] if actors else None
        if actor is None:
            row["walker"] = None
            return row
        walker = {"actor_id": int(actor.id), "type_id": str(getattr(actor, "type_id", "unknown"))}
        try:
            walker["alive"] = bool(actor.is_alive)
            tf = actor.get_transform()
            walker["transform"] = {
                "location_m": _xyz(tf.location),
                "rotation_deg": {k: _finite_number(getattr(tf.rotation, k, None)) for k in ("roll", "pitch", "yaw")},
            }
        except Exception as exc:
            walker["state_error"] = f"{type(exc).__name__}: {exc}"
        row["walker"] = walker
        return row
    except Exception as exc:
        row["state_error"] = f"{type(exc).__name__}: {exc}"
        return row


class S2Diagnostics:
    """S2-only buffered sidecars. Logging failures are contained and never escape to the control loop."""
    def __init__(self, output_root, scenario):
        self.dir = None
        self.error = None
        self._rows = []
        self._brake_events = []
        self._latch_events = []
        self._open_latches = {}
        self._track_ids = {}
        self._track_refs = {}
        self._next_track_id = 1
        self.first_frame = None
        self.last_frame = None
        self.last_time_s = None
        try:
            parent = os.path.join(output_root, "s2_diagnostics")
            os.makedirs(parent, exist_ok=True)
            self.dir = os.path.join(parent, f"route9_s2_{time.strftime('%Y%m%d_%H%M%S')}_{os.getpid()}_{time.time_ns()}")
            os.mkdir(self.dir)
            with open(os.path.join(self.dir, "meta.json"), "x", encoding="utf-8") as f:
                json.dump({"scenario": scenario, "frame_source": "world.tick() / matched RGB sensor frame",
                           "track_id_scope": "sidecar-local; stable only for the lifetime of each in-process PedTrack object",
                           "raw_detection_scope": "YOLO PERSON boxes after detector confidence threshold and NMS, before controller pedestrian filters"},
                          f, ensure_ascii=False, indent=2, allow_nan=False)
        except Exception as exc:
            self._fail(exc)

    def _fail(self, exc):
        if self.error is None:
            self.error = f"{type(exc).__name__}: {exc}"
        self._rows = []
        self._brake_events = []
        self._latch_events = []
        self._open_latches = {}

    def _track_id(self, track):
        key = id(track)
        ref = self._track_refs.get(key)
        same_object = (ref() is track) if isinstance(ref, weakref.ReferenceType) else ref is track
        if key not in self._track_ids or not same_object:
            self._track_ids[key] = f"ped-{self._next_track_id:04d}"
            try:
                self._track_refs[key] = weakref.ref(track)
            except TypeError:
                self._track_refs[key] = track
            self._next_track_id += 1
        return self._track_ids[key]

    @staticmethod
    def _control_record(command):
        if command is None:
            return None
        names = ("throttle", "brake", "steer", "hand_brake", "reverse", "manual_gear_shift", "gear")
        return {name: _jsonable(getattr(command, name, command.get(name) if isinstance(command, dict) else None))
                for name in names}

    def _controller_record(self, controller):
        dbg = getattr(controller, "dbg", None) or {}
        diag = dbg.get("s2_diagnostics") or {}
        tracks = list(getattr(getattr(controller, "peds", None), "tracks", []))
        ped_info = {}
        for item in dbg.get("ped_info", []):
            try:
                track, hit, t_enter, t_arr = item[:4]
                ped_info[id(track)] = {"effective_hit": bool(hit), "t_enter_s": t_enter, "t_arrival_s": t_arr}
            except (TypeError, ValueError):
                continue
        risk_by_track = diag.get("risk_by_track", {})
        latch_by_track = diag.get("latch_by_track", {})
        track_rows = []
        for track in tracks:
            key = id(track)
            confirmed = bool(getattr(track, "confirmed", False))
            risk = risk_by_track.get(key, risk_by_track.get(str(key)))
            latch = latch_by_track.get(key, latch_by_track.get(str(key)))
            evaluated = ped_info.get(key)
            if latch is None and evaluated is not None:
                latch = {"effective_active": evaluated["effective_hit"], "reason": "planner_effective_hit"}
            track_rows.append({
                "track_id": self._track_id(track),
                "box_px": _jsonable(getattr(track, "box", None)),
                "range_m": _jsonable(getattr(track, "Z", None)),
                "lateral_m": _jsonable(getattr(track, "Y", None)),
                "lateral_speed_mps": _jsonable(getattr(track, "dY", None)),
                "misses": _jsonable(getattr(track, "misses", None)),
                "confirmed": confirmed,
                "hits_history": _jsonable(getattr(track, "hist", None)),
                "last_seen_range_m": _jsonable(getattr(track, "last_seen_Z", None)),
                "last_seen_lateral_m": _jsonable(getattr(track, "last_seen_Y", None)),
                "risk": {
                    "evaluated": risk is not None,
                    "raw_hit": None if risk is None else _jsonable(risk.get("raw_hit")),
                    "effective_hit": None if evaluated is None else evaluated["effective_hit"],
                    "decision_reason": None if risk is None else risk.get("reason"),
                    "false_reason": ("not_confirmed" if not confirmed else "not_evaluated")
                                    if risk is None else (risk.get("reason") if not risk.get("raw_hit") else None),
                    "t_enter_s": _jsonable(risk.get("t_enter_s") if risk is not None else
                                            (evaluated.get("t_enter_s") if evaluated else None)),
                    "t_arrival_s": _jsonable(risk.get("t_arrival_s") if risk is not None else
                                              (evaluated.get("t_arrival_s") if evaluated else None)),
                    "approach_frames": None if risk is None else _jsonable(risk.get("approach_frames")),
                },
                "yield_latch": None if latch is None else _jsonable(latch),
            })
        yield_guard = _jsonable(dbg.get("s2_yield_guard"))
        if isinstance(yield_guard, dict):
            guard_key = yield_guard.pop("track_key", None)
            if guard_key is not None:
                matched = next((track for track in tracks
                                if getattr(track, "_s2_yield_guard_track_key", None) == guard_key), None)
                yield_guard["track_id"] = None if matched is None else self._track_id(matched)
        return {
            "detector": {
                "mode": diag.get("detector_mode", "not_recorded"),
                "cache_reused": diag.get("cache_reused"),
                "inference_frame": diag.get("inference_frame"),
                "raw_pedestrians": _jsonable(diag.get("raw_pedestrians")),
                "diagnostic_error": diag.get("error"),
            },
            "pedestrian_tracks": track_rows,
            "yield_guard": yield_guard,
            "brake_src": dbg.get("brake_src"),
            "accel_src": dbg.get("accel_src"),
        }

    def _update_latches(self, frame, sim_time_s, tracks):
        current = {}
        reasons = {}
        for row in tracks:
            latch = row.get("yield_latch")
            if latch is None or latch.get("effective_active") is None:
                continue
            tid = row["track_id"]
            current[tid] = bool(latch["effective_active"])
            reasons[tid] = latch.get("reason", "state_transition")
            if current[tid] and tid not in self._open_latches:
                opened = {"start_frame": int(frame), "start_time_s": _finite_number(sim_time_s)}
                self._open_latches[tid] = opened
                self._latch_events.append({"event": "yield_latch_activated", "track_id": tid, **opened})
            elif not current[tid] and tid in self._open_latches:
                opened = self._open_latches.pop(tid)
                self._latch_events.append({
                    "event": "yield_latch_released", "track_id": tid,
                    **opened, "end_frame": int(frame), "end_time_s": _finite_number(sim_time_s),
                    "duration_s": _finite_number(float(sim_time_s) - float(opened["start_time_s"])),
                    "reason": reasons[tid],
                })
        track_ids = {row["track_id"] for row in tracks}
        for tid in list(self._open_latches):
            if tid not in track_ids:
                opened = self._open_latches.pop(tid)
                self._latch_events.append({
                    "event": "yield_latch_released", "track_id": tid,
                    **opened, "end_frame": int(frame), "end_time_s": _finite_number(sim_time_s),
                    "duration_s": _finite_number(float(sim_time_s) - float(opened["start_time_s"])),
                    "reason": "track_missing",
                })

    def frame(self, frame, sim_time_s, camera_frame, controller, command, evaluation, gt_before, gt_after,
              ego_state=None):
        if self.error is not None or self.dir is None:
            return
        try:
            controller_row = self._controller_record(controller)
            command_row = self._control_record(command)
            if command_row is not None:
                command_row["issued_after_frame"] = int(frame)
                command_row["effective_from_frame"] = int(frame) + 1
            row = {
                "carla_frame": int(frame), "sim_time_s": _finite_number(sim_time_s),
                "camera_frame": None if camera_frame is None else int(camera_frame),
                "ego": _jsonable(ego_state), "control_command": command_row,
                "controller": controller_row, "evaluator": _jsonable(evaluation),
                "ground_truth": {"before_update": _jsonable(gt_before), "after_update": _jsonable(gt_after)},
            }
            self._rows.append(row)
            self.first_frame = int(frame) if self.first_frame is None else self.first_frame
            self.last_frame = int(frame)
            self.last_time_s = _finite_number(sim_time_s)
            guard = controller_row.get("yield_guard") or {}
            if guard.get("event"):
                self._latch_events.append({
                    "event": guard["event"], "carla_frame": int(frame),
                    "sim_time_s": _finite_number(sim_time_s), "phase": guard.get("phase"),
                    "reason": guard.get("reason"), "active": bool(guard.get("active")),
                    "held_range_m": _finite_number(guard.get("held_range_m")),
                    "track_id": guard.get("track_id"),
                })
            self._update_latches(frame, sim_time_s, controller_row["pedestrian_tracks"])
        except Exception as exc:
            self._fail(exc)

    def unnecessary_brake_event(self, frame, sim_time_s, event):
        if self.error is not None or self.dir is None:
            return
        try:
            self._brake_events.append({"carla_frame": int(frame), "control_effective_from_frame": int(frame) + 1,
                                       "sim_time_s": _finite_number(sim_time_s), **_jsonable(event)})
        except Exception as exc:
            self._fail(exc)

    def close(self):
        if self.error is not None or self.dir is None:
            return
        for tid, opened in list(self._open_latches.items()):
            self._latch_events.append({
                "event": "yield_latch_still_active", "track_id": tid, **opened,
                "end_frame": self.last_frame, "end_time_s": self.last_time_s,
                "duration_s": (None if self.last_time_s is None else
                               _finite_number(float(self.last_time_s) - float(opened["start_time_s"]))),
            })
        self._open_latches.clear()
        for filename, rows in (("s2_trace.jsonl", self._rows),
                               ("unnecessary_brake_events.jsonl", self._brake_events),
                               ("s2_latch_events.jsonl", self._latch_events)):
            try:
                with open(os.path.join(self.dir, filename), "x", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(_jsonable(row), ensure_ascii=False, allow_nan=False) + "\n")
            except Exception as exc:
                self._fail(exc)
                return
        summary = {"trace_frames": len(self._rows), "first_frame": self.first_frame, "last_frame": self.last_frame,
                   "unnecessary_brake_episode_frames": [row["carla_frame"] for row in self._brake_events],
                   "yield_latch_events": self._latch_events, "logger_error": self.error}
        try:
            with open(os.path.join(self.dir, "summary.json"), "x", encoding="utf-8") as f:
                json.dump(_jsonable(summary), f, ensure_ascii=False, indent=2, allow_nan=False)
        except Exception as exc:
            self._fail(exc)


def lane_only(noise=False):
    """Simplest lane keeping: the sim lane_keep row (no cars, no pedestrians, no stop), shortened to a 260 m end_s like
    s4-s6 so a near-straight Town10 route exists."""
    sc = S.lane_keep(noise)
    assert not sc["cars"] and not sc.get("peds") and not sc.get("riders") and sc["stop_s"] is None
    sc.update(name="lane_only", end_s=260.0, max_t=60)
    return sc

def lane_only_mem(noise=False):
    """R12 A/B row: lane_only with the LaneMemory steering (OPTS lane_mem). Off in the sim defaults and in every other
    CARLA row: ON across the 140-run sim it lost 7 PASS rows and caused 1 pedestrian collision (reports/r12)."""
    sc = lane_only(noise)
    sc.update(name="lane_only_mem", opts=dict(sc.get("opts", {}), lane_mem=True))
    return sc

def route9(noise=False):
    """R14: Town10 9-stop loop (carla_bridge/route9.json from road_bus_app/config.json), one lap ~1814 m from stop1,
    stops 2..9 then stop1, fixed dwell, nav turn hints, lane_mem ON like route_ppt. No pedestrians / vehicles."""
    sc = route_ppt(noise)
    sc.update(name="route9", route_file="route9.json", max_t=1500)
    return sc

ROUTE_JSON = None                                                # R34 --route_json: a generated loop (carla_bridge/route_gen.py)


def route_gen(noise=False, path=None):
    """R34: a generated loop (route json + label yaml side by side, carla_bridge/route_gen.py), run like route9."""
    sc = route9(noise)
    sc.update(name="route_gen", route_file=os.path.abspath(path or ROUTE_JSON), max_t=2500)
    return sc


def label_path(route_file):
    """R34: routes/<name>.yaml for the shipped routes, else the yaml next to a generated route json."""
    p = os.path.join(os.path.dirname(os.path.dirname(K.__file__)), "routes",
                     os.path.basename(route_file).replace(".json", ".yaml"))
    return p if os.path.isfile(p) else os.path.splitext(route_file)[0] + ".yaml"


def busstop_props(world, carla, stops_cfg, sgn):
    """R34: spawn the static.prop.busstop of each generated stop that carries a 'prop' (route_gen json) -> actors."""
    out = []
    bpl = world.get_blueprint_library()
    for st in stops_cfg.values():
        pr = st.get("prop")
        if not pr or not bpl.filter(pr["blueprint"]):
            continue
        tf = carla.Transform(carla.Location(x=pr["x"], y=sgn * pr["y"], z=0.1), carla.Rotation(yaw=sgn * pr["yaw"]))
        a_ = world.try_spawn_actor(bpl.find(pr["blueprint"]), tf)
        if a_ is not None:
            out.append(a_)
    return out


def route_ppt_noridge(noise=False):
    """R14 A/B: route_ppt with the lane ridge filter OFF (the other R14 CARLA_OPTS stay ON)."""
    sc = route_ppt(noise)
    sc.update(name="route_ppt_noridge", opts=dict(sc["opts"], lane_ridge=False))
    return sc

def route_ppt(noise=False):
    """R13: Town10 4-stop outer loop (carla_bridge/route_ppt.json), one lap ~638 m from BusStop5, stops at BusStop2,
    BusStop3, BusStop4 and BusStop5, fixed dwell, lane_mem ON. No pedestrians / vehicles."""
    sc = S.lane_keep(noise)
    sc.update(name="route_ppt", ppt=True, start_s=0.0, end_s=1e9, max_t=600, opts=dict(sc.get("opts", {}), lane_mem=True,
              tlight=False))   # R14-5: Town10 signals held green on route rows; the sim HSV light detector fires on the
    return sc                  # yellow signal housings and red posters in CARLA (R14 laptop run: 'yellow' on the housing
                               # 12 m ahead every frame, bus parked 10 s -> stuck abort) -> OFF until a CARLA detector exists

def ppt_scen(name, noise=False):
    """R13-C: the sim row `name` replayed on a segment of the route_ppt loop instead of a searched Town10 route. The
    segment is chosen at run time (eval/carla_route.straightest_window: least heading change where the actors meet the
    bus; s10: tl_window, a real traffic light whose stop line lies on the loop, found through the CARLA API). Other
    signals on the segment are held green. lane_mem stays OFF (sim default) like the plain CARLA rows. No bus stops."""
    sc = {f.__name__: f for f in S.ALL}[name](noise)
    sc.update(name="ppt_" + name, ppt_seg=True)
    return sc

def expand_rows(rows):
    """--rows value -> row names; route_ppt_scen expands to the seven ppt_* rows."""
    return [w for x in rows.split(",") for w in (PPT_SCEN_ROWS if x == "route_ppt_scen" else [x])]

def ppt_event_m(sc):
    """Sim-s range (a, b) where the scenario's actors interact with the bus (scored straightness window)."""
    movers = [c for c in sc["cars"] if not c.parked]
    if movers:
        a = min(c.s for c in movers); return a, a + 120.0
    keys = [p.s for p in sc.get("peds", [])] + [c.s for c in sc["cars"]] + [x for x in (sc.get("crosswalk_s"),) if x is not None]
    k = max(keys) if keys else sc["start_s"] + 100.0
    return k - 50.0, k + 20.0

def scenario_table(noise=False, extra=False):
    """The 13 evaluation rows as sim scenario dicts (noise=False: CARLA renders its own image; pitch is a separate flag).
    extra=True appends EXTRA_ROWS (selected only by name with --rows)."""
    fns = {f.__name__: f for f in S.ALL}
    return [fns[n](noise) for n in ROWS] + ([lane_only(noise), lane_only_mem(noise), route_ppt(noise), route_ppt_noridge(noise), route9(noise)]
                                            + [ppt_scen(n, noise) for n in PPT_SCEN]
                                            + ([route_gen(noise)] if ROUTE_JSON else []) if extra else [])

def route_need_m(sc):
    """Route length the scenario needs ahead of the ego spawn (sim end_s + margin, in route metres)."""
    return float(sc["end_s"]) - (sc["start_s"] + CAM_FWD) + 40.0

# ---------------------------------------------------------------- CARLA side (needs a server) ----------------------------
def _straightest_next(wp, step):
    nxt = wp.next(step)
    if not nxt:
        return None
    y0 = wp.transform.rotation.yaw
    return min(nxt, key=lambda w: abs(((w.transform.rotation.yaw - y0) + 180.0) % 360.0 - 180.0))

def _straightest_prev(wp, step):
    prv = wp.previous(step)
    if not prv:
        return None
    y0 = wp.transform.rotation.yaw
    return min(prv, key=lambda w: abs(((w.transform.rotation.yaw - y0) + 180.0) % 360.0 - 180.0))

def build_route(start_wp, length, step=1.0):
    pts, wp, s = [], start_wp, 0.0
    while wp is not None and s <= length:
        t = wp.transform
        pts.append((t.location.x, t.location.y, t.rotation.yaw))
        wp = _straightest_next(wp, step); s += step
    return pts, s >= length

def find_start(cmap, length, carla):
    """Deterministic start: the spawn-point waypoint (outside junctions) whose straightest-successor route of the
    required length has the smallest total heading change. Returns (waypoint, route points)."""
    best = None
    cands = {}
    for sp in cmap.get_spawn_points():                           # official spawn points (~150 in Town10HD) as candidates
        w = cmap.get_waypoint(sp.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        if w is not None and not w.is_junction:
            cands[(w.road_id, w.lane_id, round(w.s, 1))] = w
    for key in sorted(cands):
        wp = cands[key]
        pts, ok = build_route(wp, length, 2.0)
        if not ok:
            continue
        yaw = np.unwrap(np.radians([p[2] for p in pts]))
        turn = float(np.abs(np.diff(yaw)).sum())
        if best is None or turn < best[0]:
            best = (turn, wp)
    if best is None:
        raise RuntimeError(f"no {length:.0f} m route in {cmap.name}")
    return best[1], build_route(best[1], length)[0]

def find_tl_start(world, run_in, length):
    """s10: a signal whose stop waypoint has a straight run-in of run_in m; returns (start wp, route, traffic light)."""
    best = None
    for tl in sorted(world.get_actors().filter("traffic.traffic_light"), key=lambda a: a.id):
        for swp in tl.get_stop_waypoints():
            wp, s, turn, y = swp, 0.0, 0.0, swp.transform.rotation.yaw
            while wp is not None and s < run_in:
                p = _straightest_prev(wp, 2.0)
                if p is None:
                    break
                turn += abs(((p.transform.rotation.yaw - y) + 180.0) % 360.0 - 180.0); y = p.transform.rotation.yaw
                wp, s = p, s + 2.0
            if wp is None or s < run_in:
                continue
            pts, ok = build_route(wp, length)
            if ok and (best is None or turn < best[0]):
                best = (turn, wp, pts, tl)
    if best is None:
        raise RuntimeError("no traffic light with a straight run-in")
    return best[1], best[2], best[3]

STUCK_V, STUCK_S = 0.3, 10.0                         # R14 stuck abort
OBST_S = (370.0, 415.0)                              # R26 log only: ppt route_s stretch with the stopped NPC bus / parked cars


def obst_str(world, ego, tf_e):
    """Vehicles 0-40 m ahead and within 8 m sideways of the ego (ego frame, GT, logging only): 'type dx/dy/v; ...'."""
    try:
        yaw = math.radians(tf_e.rotation.yaw); c, s_ = math.cos(yaw), math.sin(yaw); out = []
        for a in world.get_actors().filter("vehicle.*"):
            if a.id == ego.id:
                continue
            l = a.get_location(); dx0, dy0 = l.x - tf_e.location.x, l.y - tf_e.location.y
            dx, dy = c * dx0 + s_ * dy0, -s_ * dx0 + c * dy0         # CARLA left-handed: +dy = right
            if 0.0 < dx < 40.0 and abs(dy) < 8.0:
                vv = a.get_velocity()
                out.append((dx, f"{a.type_id.split('.', 1)[-1]} {dx:.1f}/{dy:+.1f}/{math.hypot(vv.x, vv.y):.1f}"))
        return "; ".join(s for _, s in sorted(out))
    except Exception as e:                                   # logging must never break a run
        return f"err {type(e).__name__}"
PRE_A, PRE_MARGIN_M, PRE_T_MAX = 1.0, 15.0, 60.0    # R10 pre-roll: distance budget at 1 m/s^2 (+15 m), wall of 60 s

def preroll_m(sc):
    """Route metres reserved before the scored start so the bus reaches v0 on its own wheels (0 if v0 = 0)."""
    v0 = float(sc.get("v0", 0.0))
    return 0.0 if v0 <= 0 else v0 * v0 / (2.0 * PRE_A) + PRE_MARGIN_M

def gt_lateral(route, x, y, yaw_deg, dx, hint=0):
    """GT lateral offset (m, LEFT +) of the vehicle point dx metres ahead of the actor orig(x, y) from the route
    lane centre (CARLA left-handed y-right world -> RouteFrame.project). Returns (s, d, hint)."""
    px, py = A.point_ahead(x, y, yaw_deg, dx)
    return route.project(px, py, hint)

def preroll_cmd(route, x, y, yaw_deg, v, v0, hint, wheelbase):
    """Privileged pre-roll driver (NOT scored): pure pursuit on the GT route + P speed control -> (steer rad LEFT +, accel)."""
    s, _, _ = route.project(x, y, hint)
    look = max(6.0, 1.0 * v + 4.0)
    tx, ty, _ = route.pose(s + look)
    c, s_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    fwd = (tx - x) * c + (ty - y) * s_; left = -(-(tx - x) * s_ + (ty - y) * c)
    alpha = math.atan2(left, max(fwd, 0.1))
    steer = math.atan(2.0 * wheelbase * math.sin(alpha) / math.hypot(fwd, left))
    return steer, float(np.clip(1.5 * (v0 - v), -3.0, 2.5))

def parse_opt(s):
    """R21: --opt key=value (bool / int / float / str). Unknown keys raise ValueError."""
    if not s or "=" not in s or s.split("=", 1)[0].strip() == "":
        raise ValueError(f"expected key=value, got {s!r}")
    k, v = (p.strip() for p in s.split("=", 1))
    if k == "preset":                                            # HYBRID2: named bundle, expanded in run_row
        if v not in C.PRESETS:
            raise ValueError(f"unknown preset {v!r}; known: {sorted(C.PRESETS)}")
        return k, v
    if k not in C.OPTS_DEFAULT and k not in K.CARLA_OPTS and k not in C.OPTS:
        raise ValueError(f"unknown opt {k!r} (not in OPTS / CARLA_OPTS)")
    vl = v.lower()
    if vl in ("true", "false"):
        return k, vl == "true"
    try:
        return k, int(v)
    except ValueError:
        pass
    try:
        return k, float(v)
    except ValueError:
        return k, v


def run_row(client, world, carla, sc, pitch_osc=False, log=print, dump_n=0, dump_root=None, stop_det=None, opt_overrides=(),
            seg=None, record=None, expert=None, recovery=None, npc=None, rec_actors=False, real_signals=False, route9_scen9=False,
            quad_cam=False, strict_gt=False, s3_diagnostics=False, s2_diagnostics=False, s2_yield_guard=False):
    """seg (R33 segment runner, eval/carla_segment.py): dict(start_s, end_s, jit=(lat m, yaw deg)) in full-lap route s;
    standing start at start_s (jitter applied to the spawn), ends at end_s. record: dict(dir, hz) -> carla_bridge/recorder.py
    (RGB JPEG + semantic ids + GT labels.jsonl, training data only). recovery (R36, needs expert): dict(cfg, seed) ->
    carla_bridge/recovery.py lateral / yaw kicks with the expert recovering (data collection only).
    HYBRID2 (all default off, recording only, CARLA 미검증): npc dict(vehicles, walkers, seed) -> carla_bridge/npc.py
    background traffic, destroyed in the finally block; rec_actors (needs record) -> instance camera (inst/) +
    actors.jsonl (carla_bridge/actor_labels.py); real_signals -> route rows no longer hold every signal green."""
    rseg = seg                                                   # (the ppt_seg sim rows below reuse the name seg)
    from road_vision.control.planner import Controller
    C.OPTS.clear(); C.OPTS.update({**C.OPTS_DEFAULT, **K.CARLA_OPTS, **sc.get("opts", {}), **dict(C.expand_presets(opt_overrides))})   # R12/R21: CARLA-only planner switches; --opt last
    cmap = world.get_map(); bpl = world.get_blueprint_library()
    s_front0 = sc["start_s"] + CAM_FWD
    ego_bp = next((bpl.find(n) for n in EGO_BP if bpl.filter(n)), None)
    if LARGE_MAP:                                                # R34: large maps stream around role_name 'hero'
        from carla_bridge import large_map as LM
        LM.set_hero(ego_bp)
    tl_actor = None
    actors, sensors, rows_t = [], [], []
    dumper = None
    npcs = None
    s3diag = None
    s2diag = None
    if s3_diagnostics and not route9_scen9:
        raise ValueError("--s3-diagnostics requires --route9_scen9")
    if s2_diagnostics and (not route9_scen9 or sc.get("name") != "route9"):
        raise ValueError("--s2-diagnostics requires --rows route9 --route9_scen9")
    if s2_yield_guard and (not route9_scen9 or sc.get("name") != "route9"):
        raise ValueError("--s2-yield-guard requires --rows route9 --route9_scen9")
    if s2_yield_guard and expert is not None:
        raise ValueError("--s2-yield-guard requires the vision driver")
    if rec_actors and not record:
        raise ValueError("rec_actors needs record")
    try:
        ego_tmp_ext = 6.0                                        # bus half-length guess only for the route search margin
        pre_m = preroll_m(sc)
        need = route_need_m(sc) + ego_tmp_ext + pre_m
        ppt = None
        if sc.get("ppt"):                                        # R13 route_ppt: fixed 4-stop loop, not a searched route
            from eval import carla_route as CR
            rfile = os.path.join(os.path.dirname(CR.ROUTE_PATH), sc.get("route_file", "route_ppt.json"))
            pts_xy, stops_cfg, dwell = CR.load_ppt(rfile)
            sgn, yerr = CR.choose_y_sign(cmap, carla, pts_xy)
            actors += busstop_props(world, carla, stops_cfg, sgn)  # R34: generated routes only (stops with 'prop')
            pts, n_lead = CR.loop_points(pts_xy, sgn, pre_m + ego_tmp_ext)
            seg_stops = None
            if rseg is not None:                                  # R33: full-lap stop s, then the segment's own window
                from eval import carla_segment as CS
                full = A.RouteFrame(CR.loop_points(pts_xy, sgn, CS.LEAD_FULL)[0])
                n_full = CR.loop_points(pts_xy, sgn, CS.LEAD_FULL)[1]
                stops_full = CR.stop_route_s(full, stops_cfg, sgn, n_full, CR.stop_order(rfile))
                rseg["s_pt0_full"] = float(full.s[n_full])          # full-lap route s of route point 0 (start stop)
                pts, rseg["s0"] = CS.segment_window(pts_xy, sgn, rseg["start_s"], rseg["end_s"], back=CS.BACK_M)
                rseg["i_spawn"] = CS.spawn_index(pts, rseg["start_s"] - rseg["s0"])
                seg_stops = [(k, v_ - rseg["s0"]) for k, v_ in stops_full if rseg["start_s"] + 5.0 < v_ < rseg["end_s"]]
                log(f"  segment {rseg['start_s']}-{rseg['end_s']} (window s0 {rseg['s0']:.1f}), jitter {rseg['jit']}, stops {seg_stops}")
            yaw_med = CR.check_direction(cmap, carla, pts)
            i_sp = 0 if rseg is None else rseg["i_spawn"]           # R33: spawn BACK_M into the segment window
            start = cmap.get_waypoint(carla.Location(x=pts[i_sp][0], y=pts[i_sp][1], z=0.0), project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
            ppt = dict(CR=CR, y_sign=sgn, order=CR.stop_order(rfile), y_fit_median_m={str(k): round(v_, 3) for k, v_ in yerr.items()},
                       yaw_diff_median_deg=round(yaw_med, 1), stops_cfg=stops_cfg, dwell=dwell, n_lead=n_lead)
            log(f"  {sc['name']}: y sign {sgn:+d} (median lane fit {ppt['y_fit_median_m']} m), yaw vs lane {yaw_med:.1f} deg, "
                f"{len(pts)} pts")
        elif sc.get("ppt_seg"):                                  # R13-C: sim row on a segment of the ppt loop
            from eval import carla_route as CR
            pts_xy = CR.load_ppt()[0]
            sgn, yerr = CR.choose_y_sign(cmap, carla, pts_xy)
            p_xy, closed = CR.loop_xy(pts_xy, sgn)
            to_r = lambda s_sim: s_sim - s_front0 + ego_tmp_ext + pre_m   # sim s -> window metres (before the exact anchor)
            seg = dict(y_sign=sgn, y_fit_median_m={str(k): round(v_, 3) for k, v_ in yerr.items()})
            if sc.get("tlight"):
                i0, tl_actor, info = CR.tl_window(world, p_xy, closed, to_r(sc["tlight"]["s"]), need)
                seg.update(info)
            else:
                ev = ppt_event_m(sc)
                i0, turn = CR.straightest_window(p_xy, closed, need, (max(0.0, to_r(ev[0])), to_r(ev[1])))
                seg.update(event_turn_deg=round(math.degrees(turn), 1), event_route_m=[round(to_r(e), 1) for e in ev])
            pts = CR.window_points(p_xy, closed, i0, need)
            seg.update(ppt_start_idx=i0, yaw_diff_median_deg=round(CR.check_direction(cmap, carla, pts), 1))
            i_sp = 0 if rseg is None else rseg["i_spawn"]           # R33: spawn BACK_M into the segment window
            start = cmap.get_waypoint(carla.Location(x=pts[i_sp][0], y=pts[i_sp][1], z=0.0), project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
            log(f"  {sc['name']}: ppt segment {seg}")
        elif sc.get("tlight"):                                   # camera -> stop line run-in (route metres) + ego half-length
            start, pts, tl_actor = find_tl_start(world, sc["tlight"]["s"] - s_front0 + ego_tmp_ext + pre_m, need)
        elif ppt is None:
            start, pts = find_start(cmap, need, carla)
        route = A.RouteFrame(pts)
        tf = start.transform; tf.location.z += 0.5
        if rseg is not None:                                      # R33: spawn jitter (lateral + yaw) at the segment start
            jx, jy, jyaw = CS.jittered_pose(tf.location.x, tf.location.y, tf.rotation.yaw, *rseg["jit"])
            tf.location.x, tf.location.y, tf.rotation.yaw = jx, jy, jyaw
        ego = world.spawn_actor(ego_bp, tf); actors.append(ego)
        ext = ego.bounding_box.extent; bbz = ego.bounding_box.location.z
        if npc and (npc.get("vehicles") or npc.get("walkers")):  # HYBRID2: background traffic, clear of the route start
            from carla_bridge import npc as NP
            keep = []
            try:
                s_sp = route.project(tf.location.x, tf.location.y)[0]
                keep = [tuple(route.pose(s_sp + d_)[:2]) for d_ in (15.0, 30.0, 45.0, 60.0)]
            except Exception:
                pass
            npcs = NP.spawn(client, world, carla, int(npc.get("vehicles") or 0), int(npc.get("walkers") or 0),
                            int(npc.get("seed") or 0), (tf.location.x, tf.location.y), keep_clear=keep, tm_port=K.TM_PORT, log=log)
        off = s_front0 - ext.x - pre_m                           # sim s of route s = 0 (ego origin at spawn, camera ext.x ahead;
                                                                 # the scored start is pre_m further along the route)
        if tl_actor is not None:                                 # s10: anchor the real stop line exactly at the sim line s
            swl = min((route.project(w.transform.location.x, w.transform.location.y)[0] for w in tl_actor.get_stop_waypoints()),
                      key=lambda q: abs(q - (sc["tlight"]["s"] - off)))
            off = sc["tlight"]["s"] - swl
        to_route = lambda s_sim: s_sim - off                     # sim s -> route s
        to_sim = lambda s_r: s_r + off
        phys = ego.get_physics_control()
        max_steer = phys.wheels[0].max_steer_angle if phys.wheels else A.MAX_STEER_DEG_DEFAULT
        m = A.camera_mount(ext.x, ext.z, bbz)
        cam_bp = bpl.find("sensor.camera.rgb")
        for k, v in A.camera_attributes().items():
            cam_bp.set_attribute(k, v)
        cam_tf = carla.Transform(carla.Location(x=m["x"], z=m["z"]), carla.Rotation(pitch=m["pitch"]))
        cam = world.spawn_actor(cam_bp, cam_tf, attach_to=ego); sensors.append(cam)
        q_rgb, q_mir = queue.Queue(), queue.Queue()             # sync mode: one image per tick, matched by frame id
        cam.listen(q_rgb.put)
        q_seg = None
        if record:                                               # R33: semantic segmentation twin of the RGB camera
            seg_bp = bpl.find("sensor.camera.semantic_segmentation")
            for k, v in A.camera_attributes().items():
                if seg_bp.has_attribute(k):
                    seg_bp.set_attribute(k, v)
            segcam = world.spawn_actor(seg_bp, cam_tf, attach_to=ego); sensors.append(segcam)
            q_seg = queue.Queue(); segcam.listen(q_seg.put)
        q_inst = None
        if rec_actors:                                           # HYBRID2: instance segmentation twin (CARLA >= 0.9.14)
            if bpl.filter("sensor.camera.instance_segmentation"):
                inst_bp = bpl.find("sensor.camera.instance_segmentation")
                for k, v in A.camera_attributes().items():
                    if inst_bp.has_attribute(k):
                        inst_bp.set_attribute(k, v)
                instcam = world.spawn_actor(inst_bp, cam_tf, attach_to=ego); sensors.append(instcam)
                q_inst = queue.Queue(); instcam.listen(q_inst.put)
            else:
                log("  rec_actors: no sensor.camera.instance_segmentation (CARLA < 0.9.14?) -> visibility from the semantic camera")
        mir = None
        if sc.get("riders"):                                     # S5 right-rear mirror camera (sim mirror_pose: 1.3 m right, yaw 135 deg)
            mir = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=m["x"], y=1.3, z=m["z"]), carla.Rotation(yaw=135.0)),
                                    attach_to=ego); sensors.append(mir)
            mir.listen(q_mir.put)
        col_bp = bpl.find("sensor.other.collision")
        col = world.spawn_actor(col_bp, carla.Transform(), attach_to=ego); sensors.append(col)
        hits = []
        scon = A.StaticContact() if C.OPTS.get("static_contact") else None   # R17: static-mesh contact scorer
        def on_collision(e):
            other = getattr(e, "other_actor", None)
            type_id = str(getattr(other, "type_id", "unknown"))
            hits.append((int(e.frame), type_id))
            if s3diag is not None:
                impulse = getattr(e, "normal_impulse", None)
                iv = _xyz(impulse) if impulse is not None else {"x": None, "y": None, "z": None}
                ix, iy, iz = iv["x"], iv["y"], iv["z"]
                s3diag.collision({
                    "frame": int(e.frame), "timestamp_s": _finite_number(getattr(e, "timestamp", None)),
                    "other_actor_id": None if other is None else int(other.id), "other_actor_type_id": type_id,
                    "normal_impulse_Ns": iv,
                    "normal_impulse_magnitude_Ns": None if None in (ix, iy, iz) else math.sqrt(ix * ix + iy * iy + iz * iz),
                })
        col.listen(on_collision)
        # kinematic replay of the sim scripts
        cars, peds, riders = sc["cars"], sc.get("peds", []), sc.get("riders", [])
        def spawn_kin(bp_names, s_sim, d_sim):
            bp = next((bpl.find(n) for n in bp_names if bpl.filter(n)), None)
            x, y, yaw = route.pose(to_route(s_sim), d_sim - EGO_D)
            a = world.try_spawn_actor(bp, carla.Transform(carla.Location(x=x, y=y, z=cmap.get_waypoint(carla.Location(x=x, y=y)).transform.location.z + 0.3), carla.Rotation(yaw=yaw)))
            if a is not None:
                a.set_simulate_physics(False); actors.append(a)
            return a
        kin = [(c, spawn_kin(CAR_BP, c.s + c.L / 2, c.d), "car") for c in cars]
        kin += [(p, spawn_kin((WALKER_BP,), p.s, p.d), "ped") for p in peds + riders]
        def place(obj, a, kind):
            if a is None:
                return
            s_sim = obj.s + (obj.L / 2 if kind == "car" else 0.0)
            gone = kind == "ped" and getattr(obj, "boarded", False)
            x, y, yaw = route.pose(to_route(s_sim), obj.d - EGO_D)
            z = cmap.get_waypoint(carla.Location(x=x, y=y)).transform.location.z + (0.0 if kind == "car" else 0.95)
            a.set_transform(carla.Transform(carla.Location(x=x, y=y, z=z - (500.0 if gone else 0.0)), carla.Rotation(yaw=yaw)))
        ctl = Controller(sc["cruise"], sc["commands"], sc.get("occlusion_limit", True), nav_dist=nav_distances(sc))
        drv = A.Driver(ctl, max_steer)
        # R10 pre-roll (not scored): drive on real throttle from standstill to v0 until the camera reaches the sim start
        # s. R8 teleported v0 with set_target_velocity: the wheels were not spinning and tyre slip stopped the bus.
        world.tick()
        rear_dx = A.rear_axle_dx(ego.get_physics_control(), ego.get_transform())
        rear_dx = -0.6 * ext.x if rear_dx is None else rear_dx
        # R11: the planner shifts the camera-frame lane fit to the rear axle by C.CAM_FWD (pure pursuit, odometry, mc).
        # The sim value 8.6 m is the sim bus; the CARLA bus measures camera x - rear axle x (R10 run: 5.14 + 2.615 = 7.755 m).
        cam_fwd_used = (m["x"] - rear_dx) if K.CAM_FWD_MEASURED else C.CAM_FWD
        C.CAM_FWD = cam_fwd_used
        L_pre = K.WHEELBASE_EFF or C.WHEELBASE
        t_pre, hint_p, v = 0.0, 0, 0.0
        while True:
            tf_e = ego.get_transform(); loc = tf_e.location; vel = ego.get_velocity(); v = A.speed(vel.x, vel.y)
            s_c, _, hint_p = gt_lateral(route, loc.x, loc.y, tf_e.rotation.yaw, ext.x, hint_p)
            if to_sim(s_c) >= s_front0 or t_pre >= PRE_T_MAX:
                break
            stp, acc = preroll_cmd(route, loc.x, loc.y, tf_e.rotation.yaw, v, sc["v0"], hint_p, L_pre)
            th, br, st = A.control_from_cmd(stp, acc, max_steer, v)
            ego.apply_control(carla.VehicleControl(throttle=th, brake=br, steer=st))
            frame = world.tick(); t_pre += DT
            get_frame(q_rgb, frame)                              # keep the sensor queues drained
            if q_seg is not None:
                get_frame(q_seg, frame)
            if q_inst is not None:
                get_frame(q_inst, frame)
            if mir is not None:
                get_frame(q_mir, frame)
        _, lat_pre, _ = gt_lateral(route, loc.x, loc.y, tf_e.rotation.yaw, rear_dx)
        pre = dict(t_s=round(t_pre, 2), route_m=round(pre_m, 1), v_start=round(v, 2), v0=sc["v0"], lat_start_m=round(lat_pre, 3),
                   reached_v0=bool(v >= 0.9 * sc["v0"]), hits=len(hits))
        log(f"  pre-roll {pre}")
        hits.clear()
        sm = None
        hints = None
        nav_on = C.OPTS.get("nav_hints", True)                   # R33: False = no route-geometry hints; the label + vision
        nav_q = nav_lab = None
        wp_r4_q = None
        if C.OPTS.get("wp_r4_queue") and ppt is not None:
            from road_vision.nav import route_label as RL, commands as NQ
            nav_lab = RL.load(label_path(sc.get("route_file", "route_ppt.json")))
            wp_r4_q = NQ.WPCommandQueue(nav_lab)
            s_pt0_r4 = float(route.s[ppt["n_lead"]]) if rseg is None else rseg["s_pt0_full"] - rseg["s0"]
            leg0_r4 = sum(1 for st_ in nav_lab["stops"] if st_["s_m"] < (s_c - s_pt0_r4) - 5.0)
            wp_r4_q.anchor_leg(leg0_r4, odo=ctl.odo)
            wp_r4_q.leg0 = leg0_r4
            ctl.wp_nav = wp_r4_q
            log(f"  wp_r4_queue=True (R4): legs {wp_r4_q.leg_cmds}, start leg {leg0_r4}")
        r9_scen = None
        if route9_scen9 and ppt is not None:
            from carla_bridge.route9_scenarios import Route9ScenarioManager
            s_off_scen = float(rseg["s0"]) if rseg is not None else 0.0
            stop_map_scen = {k_: v_ + s_off_scen for k_, v_ in (ppt.get("stop_s") or {}).items()} or None
            s_pt0_scen = float(route.s[ppt["n_lead"]]) if rseg is None else (rseg["s_pt0_full"] - rseg["s0"])
            r9_scen = Route9ScenarioManager(world, carla, route, s_pt0=s_pt0_scen,
                                            stop_s_map=stop_map_scen, s_offset=s_off_scen)
            log(f"  route9_scen9=True: 9 PPT scenarios + 9-stop boarding active (s_offset={s_off_scen:.1f})")
        if s3_diagnostics:
            if r9_scen is None:
                raise ValueError("--s3-diagnostics requires an active Route9ScenarioManager")
            diag_root = dump_root or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "carla")
            s3diag = S3Diagnostics(diag_root, sc["name"])
            log(f"  S3 diagnostics -> {s3diag.dir}")
        if s2_diagnostics:
            if r9_scen is None:
                raise ValueError("--s2-diagnostics requires an active Route9ScenarioManager")
            diag_root = dump_root or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "carla")
            s2diag = S2Diagnostics(diag_root, sc["name"])
            log(f"  S2 diagnostics -> {s2diag.dir}")
        qcam = None
        if quad_cam:
            from carla_bridge.quad_cam import QuadCamViewer
            snap_path = os.path.join(dump_root or os.path.join(os.path.dirname(os.path.dirname(K.__file__)), "reports", "carla"), "tri_cam_check.jpg")
            door_snap_path = os.path.join(dump_root or os.path.join(os.path.dirname(os.path.dirname(K.__file__)), "reports", "carla"), "tri_cam_door_check.jpg")
            qcam = QuadCamViewer(world, carla, ego, show=True, save_first_path=snap_path, save_door_path=door_snap_path)
            log("  quad_cam=True: 3-way camera viewer active")
        off_route_t = 0.0
        wrong_way_n = 0
        s_max_seen = 0.0
        fail_snap_saved = False
        if not nav_on and ppt is not None:                       # R33 nav_hints=False: routes/<route>.yaml (stop order, ~s,
            from road_vision.nav import route_label as RL, commands as NQ   # per-leg L/S/R + lane-change intents) + odometry
            nav_lab = RL.load(label_path(sc.get("route_file", "route_ppt.json")))
            s_pt0 = float(route.s[ppt["n_lead"]]) if rseg is None else rseg["s_pt0_full"] - rseg["s0"]
            ppt["s_pt0"] = s_pt0                                 # label s = route s - s_pt0 (GT s anchor, once, harness)
            nav_q = NQ.CommandQueue(nav_lab)
            nav_q.label_floor = bool(C.OPTS.get("nh_label_floor"))   # R35 A/B (off): turn start >= label s_in + 8 m
            if C.OPTS.get("nh_lc_comp"):                         # R36 A/B (off): lane-frame junction cue -> D_TURN_COMP
                nav_q.d_turn = NQ.D_TURN_COMP
            s_lab0 = s_c - s_pt0
            nav_q.leg0 = sum(1 for st_ in nav_lab["stops"] if st_["s_m"] < s_lab0 - 5.0)
            nav_q.anchor(s_lab0, ctl.odo, leg=nav_q.leg0)
            ctl.nav = nav_q
            log(f"  nav_hints=False: label {nav_lab['route']} legs {[[j['cmd'] for j in g['junctions']] for g in nav_lab['legs']]}, "
                f"start label s {s_lab0:.1f} (leg {nav_q.leg0}); no route turn / lane-change hints")
        if nav_on and (ppt is not None or sc.get("ppt_seg")) and C.OPTS.get("junction"):   # R14: turn-by-turn hints from the route
            from eval import carla_route as CR
            turns = CR.route_turns(route)
            hints = CR.TurnHints(turns, s_c)
            log(f"  nav turns (route s start, end, kind, deg): {[(round(a, 1), round(b, 1), k, d) for a, b, k, d in turns]}")
        lc_hints = None
        if nav_on and (ppt is not None or sc.get("ppt_seg")) and C.OPTS.get("lane_change"):   # R14-5: lane guidance from the route
            from eval import carla_route as CR
            lcs = CR.route_lane_changes(route)
            nav = CR.lc_nav_hints(lcs, CR.route_turns(route))          # R16: announced so it is done before the turn
            lc_hints = CR.TurnHints(nav, s_c, geo=False)
            log(f"  nav lane changes (route s start, end, side, offset m): {[(round(a, 1), round(b, 1), k, o) for a, b, k, o in lcs]}"
                f" announced at {[round(a, 1) for a, *_ in nav]}")
        stuck_t, still_hard_t, aborted = 0.0, 0.0, None
        obst_t, obst_s, guard_stuck = -1e9, "", []
        if ppt is not None:                                      # R13: stops; nav hint from odometry, GT s only once at handover
            CR = ppt["CR"]
            det = None
            right_det = None
            det_mode = stop_det or sc.get("stop_det")
            if det_mode == "onnx":
                from road_vision.perception.busstop_det import BusStopONNX, BusStopRightONNX, DEFAULT_RIGHT_MODEL, ROOT as _BS_ROOT
                det = BusStopONNX()
                if os.path.isfile(os.path.join(_BS_ROOT, DEFAULT_RIGHT_MODEL)):
                    right_det = BusStopRightONNX()
            elif det_mode == "cv" or nav_q is not None:
                from road_vision.perception.shelter import CvShelterDetector
                det = CvShelterDetector.from_file(os.path.join(os.path.dirname(K.__file__), "shelter_params.json"))
            gt_stops = (CR.stop_route_s(route, ppt["stops_cfg"], ppt["y_sign"], ppt["n_lead"], ppt["order"]) if rseg is None
                        else (seg_stops or []))
            ppt["stop_s"] = dict(gt_stops)                       # GT stop s: scoring (stop_err_m) and the dump labels only
            run_stops = gt_stops
            if nav_q is not None:                                # R33: the bus stops at the LABEL distance (+ shelter detector)
                run_stops = [(st_["id"], st_["s_m"] + ppt["s_pt0"]) for st_ in nav_lab["stops"]][nav_q.leg0:]
                if rseg is not None:
                    run_stops = [(k_, v_) for k_, v_ in run_stops if s_c + 5.0 < v_ < rseg["end_s"] - rseg["s0"]]
                ppt["stop_s"] = {k_: v_ for k_, v_ in ppt["stop_s"].items() if k_ in dict(run_stops)}
                log(f"  label stops (route s): {[(k_, round(v_, 1)) for k_, v_ in run_stops]}")
            if run_stops:
                dwell_s = 3.0 if C.OPTS.get("stopgo") else ppt["dwell"]
                sm = CR.StopManager(run_stops, s_c, dwell_s, detector=det, right_detector=right_det)
            ppt["dump_dir"] = os.path.join(dump_root or ".", f"stops_{sc['name']}_{time.strftime('%Y%m%d_%H%M%S')}")
            os.makedirs(ppt["dump_dir"], exist_ok=True)
            ppt["dump_csv"] = open(os.path.join(ppt["dump_dir"], "stops_frames.csv"), "w", encoding="utf-8")
            ppt["dump_csv"].write("file,t,stop_id,hint_m,gt_dist_m,v,state\n")
            ppt["dump_k"] = 0
            log(f"  stops (route s): {ppt['stop_s']}  dump -> {ppt['dump_dir']}")
        dumper = None
        if dump_n or ((rseg is not None or strict_gt) and dump_root):           # write lightweight frames.csv on segment / strict_gt runs
            from eval.carla_dump import Dumper, dump_dir
            dname = sc["name"] if rseg is None else f"{sc['name']}_s{rseg['start_s']:g}_{rseg['end_s']:g}"
            dumper = Dumper(dump_dir(dump_root, dname), dump_n or 0)
            log(f"  dump -> {dumper.dir}")
        movers = [c for c in cars if not c.parked and (abs(c.d - EGO_D) < 1.0 or getattr(c, "lc", None) is not None)]
        side_cars = [c for c in cars if not c.parked and c not in movers]
        parked = [c for c in cars if c.parked]; inlane = [c for c in parked if abs(c.d - EGO_D) < 1.0]
        stop_target = (min(c.s for c in inlane) - D0) if (sc.get("alt_expected") and inlane) else sc["stop_s"]
        t_limit = sc["max_t"] + expected_wait(sc)
        if rseg is not None:
            t_limit = min(t_limit, (rseg["end_s"] - rseg["start_s"]) / 1.5 + 30.0 * (1 + len(seg_stops or [])))
        rec = None
        busstop_fh = None
        if record:                                               # R33 raw recorder (training data only, carla_bridge/recorder.py)
            from carla_bridge import recorder as RC
            os.makedirs(record["dir"], exist_ok=True)
            rdir = os.path.join(record["dir"], f"{sc['name']}{'_rcv' if recovery else ''}_{time.strftime('%Y%m%d_%H%M%S')}" +
                                (f"_s{rseg['start_s']:.0f}" if rseg is not None else ""))
            w_ = world.get_weather() if hasattr(world, "get_weather") else None
            rec = RC.Recorder(rdir, record["hz"], dict(
                map=MAP, row=sc["name"], segment=None if rseg is None else dict(start_s=rseg["start_s"], end_s=rseg["end_s"], jit=rseg["jit"]),
                weather={k: getattr(w_, k) for k in ("cloudiness", "precipitation", "sun_altitude_angle", "sun_azimuth_angle",
                                                      "fog_density", "wetness") if w_ is not None and hasattr(w_, k)},
                camera=dict(x=m["x"], z=m["z"], pitch=m["pitch"], jitter=None), commit=RC.git_hash(os.path.dirname(K.__file__)),
                note="CARLA GT labels, training only; never a runtime input",
                driver="expert" if expert else "vision", expert_noise=(expert or {}).get("noise"),
                recovery=None if not recovery else recovery.get("spec"),
                npc=None if npcs is None else npcs.info, rec_actors=bool(rec_actors), inst=q_inst is not None,
                real_signals=bool(real_signals)), DT)
            log(f"  record -> {rdir}")
        t, hint, unb, unb_src, prev_unb, prev_hits_n = 0.0, 0, 0, {}, False, 0
        lat, ctl_dt, gaps, ped_min = [], [], [], float("inf")
        lat_st = {}                                            # R35: junction state -> max |gt_lat|
        still_t, stop_err, s5_still, depart_t, dep_pax, dep_car, mir_n = 0.0, None, 0.0, None, None, None, 0
        tl_red_run, tl_stop_err, tl_prev, reached_end = False, None, None, False
        tl_states = {"green": carla.TrafficLightState.Green, "yellow": carla.TrafficLightState.Yellow, "red": carla.TrafficLightState.Red}
        tl_others = []
        if (sc.get("ppt_seg") or ppt is not None) and not real_signals:   # R13-C / R14-5: real signals must not stop the row
            for a_ in world.get_actors().filter("traffic.traffic_light"):
                if tl_actor is None or a_.id != tl_actor.id:
                    a_.set_state(carla.TrafficLightState.Green); tl_others.append(a_)
            if tl_others:
                tl_others[0].freeze(True)
        if tl_actor is not None:
            tl_actor.freeze(True)
        def tl_color(tt):
            for t_end, col_ in sc["tlight"]["phases"]:
                if tt < t_end:
                    return col_
            return sc["tlight"]["phases"][-1][1]
        xp = None
        if expert:                                               # R34 GT expert (carla_bridge/expert.py, data collection only)
            from carla_bridge import expert as XP
            xp = XP.Expert(C.WHEELBASE, expert.get("v_cruise", XP.V_CRUISE))
            xp_noise = XP.TriangularNoise(XP.parse_noise(expert.get("noise")), DT,
                                          np.random.default_rng(expert.get("seed", 0)))
            xp_n, xp_act, xp_exec = 0, [], []
            log(f"  driver=expert noise={expert.get('noise')} (GT autopilot, data collection only)")
        kick_ = None
        if recovery:                                             # R36 recovery kicks (carla_bridge/recovery.py, harness only)
            if xp is None:
                raise ValueError("recovery needs the expert driver")
            from carla_bridge import recovery as RV
            from eval import carla_route as CRv
            s0_ = rseg["s0"] if rseg is not None else 0.0
            kick_ = RV.Kicker(recovery["cfg"], np.random.default_rng(1000 + recovery.get("seed", 0)),
                              RV.windows(recovery["cfg"], CRv.route_turns(route), s0_))
            log(f"  recovery {recovery.get('spec')}: weighted windows (full s) {[(round(a, 1), round(b, 1)) for a, b in kick_.wins]}")
        while t < t_limit:
            if tl_actor is not None:
                tl_actor.set_state(tl_states[tl_color(t)])
            frame = world.tick()
            rgb_im = get_frame(q_rgb, frame)
            img = A.image_to_bgr(rgb_im.raw_data)
            mir_im = get_frame(q_mir, frame) if mir is not None else None
            if pitch_osc:                                        # sim noise model: camera pitch +-0.5 deg at 0.7 Hz, applied
                img = A.pitch_warp(img, PITCH_AMP * math.sin(2 * math.pi * PITCH_HZ * t))   # as an exact rotation warp
            tf_e = ego.get_transform(); loc = tf_e.location; vel = ego.get_velocity(); v = A.speed(vel.x, vel.y)
            s_c, d_c, hint = gt_lateral(route, loc.x, loc.y, tf_e.rotation.yaw, ext.x, hint)          # camera / front point
            _, d_ax, _ = gt_lateral(route, loc.x, loc.y, tf_e.rotation.yaw, rear_dx, max(0, hint - int(ext.x - rear_dx)))
            s_front = to_sim(s_c); d_rear = d_c + EGO_D
            if s_front > sc["end_s"] or (sm is not None and sm.done and rseg is None) or (
                    rseg is not None and s_c + rseg["s0"] >= rseg["end_s"]):
                reached_end = True; break
            for p_ in peds:
                p_.step(s_front, DT)
            side = None
            if riders and v < 0.3 and depart_t is None and mir_im is not None:
                side = A.image_to_bgr(mir_im.raw_data); mir_n += 1
            if nav_on:
                ctl.nav_turn = hints.step(v, DT) if hints is not None else None
                ctl.nav_lc = lc_hints.step(v, DT) if lc_hints is not None else None
            if s2diag is not None:
                ctl._s2_diag_enabled = bool(s2diag.error is None and r9_scen is not None and "S2" in r9_scen._active)
                if ctl._s2_diag_enabled:
                    ctl._s2_diag_frame = int(frame)
            ctl._s2_yield_guard_enabled = bool(
                s2_yield_guard and r9_scen is not None and "S2" in r9_scen._active)
            th, br, st, steer, accel, cdt = drv.step(img, v, side)
            guard_event = (ctl.dbg.get("s2_yield_guard") or {}).get("event")
            if guard_event:
                guard = ctl.dbg["s2_yield_guard"]
                log(f"  S2_YIELD_GUARD frame {frame} t {t:.2f}: {guard_event} "
                    f"phase={guard.get('phase')} reason={guard.get('reason')} "
                    f"range_m={guard.get('held_range_m')}")
            nz, xlab = 0.0, None
            if xp is not None:                                   # R34: GT expert drives (data collection only); the vision
                if xp_n % 5 == 0:                                #   stack above still runs in shadow and is logged
                    xp_act = XP.actor_list(world, ego.id)
                xp_n += 1
                xr, yr = A.point_ahead(loc.x, loc.y, tf_e.rotation.yaw, rear_dx)
                d_off_ = kick_.offset(t) if kick_ is not None else 0.0
                steer, accel, xinfo = xp.step(route, xr, yr, tf_e.rotation.yaw, v, s_c, xp_act, XP.red_light(carla, ego),
                                              d_off=d_off_)
                if kick_ is not None:
                    xinfo.update(xp_doff=round(d_off_, 3), rcv_phase=kick_.phase(t), rcv_kick=kick_.n)
                th, br, st = A.control_from_cmd(steer, accel, max_steer, v)
                ctl.dbg["accel_src"] = "expert"; ctl.dbg["brake_src"] = "expert" if accel < -0.5 else None
                nz = xp_noise.step()
                xlab = dict(driver="expert", expert_steer=round(st, 4), expert_steer_rad=round(steer, 4),
                            expert_accel=round(accel, 3), noise_steer=round(nz, 4), **xinfo)
            if ppt is not None and OBST_S[0] <= s_c <= OBST_S[1]:   # R26 log only: stopped vehicles near the ppt bus-stop stretch
                if t - obst_t >= 1.0 - 1e-6:
                    obst_t, obst_s = t, obst_str(world, ego, tf_e)
                    if obst_s:
                        log(f"  OBST t {t:.1f} route_s {s_c:.1f}: {obst_s}")
                if hasattr(ctl, "dbg_r25"):
                    ctl.dbg_r25["obst"] = obst_s
            ctl_dt.append(cdt)
            if rec is not None and rec.due():
                seg_ids = None
                if q_seg is not None:
                    sim_ = get_frame(q_seg, frame)
                    seg_ids = np.frombuffer(sim_.raw_data, np.uint8).reshape(sim_.height, sim_.width, 4)[:, :, 2].copy()
                s_full = s_c + (rseg["s0"] if rseg is not None else 0.0)
                ahead = [] if sm is None else [(k_, v_ + (rseg["s0"] if rseg is not None else 0.0)) for k_, v_ in sm.stops[sm.k:]]
                nt_ = getattr(ctl, "nav_turn", None)
                inst_raw, objs = None, None
                if rec_actors:                                   # HYBRID2: GT 2D boxes (training labels only)
                    from carla_bridge import actor_labels as AL
                    tags_, ids_ = (seg_ids, None) if seg_ids is not None else (None, None)
                    if q_inst is not None:
                        im_ = get_frame(q_inst, frame)
                        inst_raw = np.frombuffer(im_.raw_data, np.uint8).reshape(im_.height, im_.width, 4)
                        tags_, ids_ = AL.decode_inst(inst_raw)
                    ca_ = A.camera_attributes()
                    w_px, h_px = int(ca_["image_size_x"]), int(ca_["image_size_y"])
                    ctf_ = getattr(rgb_im, "transform", None)    # sensor pose at capture; else ego pose x mount
                    cam_m = (AL.tf_matrix(ctf_.location, ctf_.rotation) if ctf_ is not None else
                             AL.tf_matrix(tf_e.location, tf_e.rotation) @ AL.tf_matrix(cam_tf.location, cam_tf.rotation))
                    objs = AL.frame_objects(world, ego, cam_m, AL.intrinsics(w_px, h_px, float(ca_["fov"])), w_px, h_px,
                                            cmap, carla, tags_, ids_)
                rec.write(img, seg_ids, RC.label(carla, cmap, ego, tf_e, route, s_c, s_full, v, d_c, d_ax, ahead,
                                                 getattr(getattr(ctl, "jn", None), "state", None),
                                                 None if nt_ is None else nt_.get("kind"), t, extra=xlab),
                          inst_bgra=inst_raw, objs=objs)
                if rec_actors and r9_scen is not None:
                    if busstop_fh is None:
                        busstop_fh = open(os.path.join(rec.dir, "busstops.jsonl"), "a", encoding="utf-8")
                    bs_list = []
                    K_cam = AL.intrinsics(w_px, h_px, float(ca_["fov"]))
                    cam_xyz = cam_m[:3, 3]
                    for sid_, sh_ in r9_scen._shelters.items():
                        sa_ = sh_.get("actor")
                        gt_route_d = float(sh_["s_stop"] - s_full)
                        if sa_ is None or not (3.0 <= gt_route_d <= 58.0):
                            continue
                        try:
                            if not sa_.is_alive:
                                continue
                            atf_ = sa_.get_transform()
                            cr_ = AL.bbox_corners(sa_.bounding_box, AL.tf_matrix(atf_.location, atf_.rotation))
                            pr_ = AL.project(cr_, cam_m, K_cam, w_px, h_px)
                            if pr_ is None:
                                continue
                            box_, trunc_, _ = pr_
                            dist_cam = float(np.linalg.norm(cr_.mean(0) - cam_xyz))
                            bs_list.append(dict(sid=sid_, dist_m=round(dist_cam, 2), gt_route_d=round(gt_route_d, 2),
                                                bbox=box_, trunc=trunc_))
                        except Exception:
                            continue
                    busstop_fh.write(json.dumps(dict(n=rec.n - 1, s_full=round(float(s_full), 2), stops=bs_list)) + "\n")
            else:
                if q_seg is not None:
                    get_frame(q_seg, frame)                      # keep the segmentation queues drained
                if q_inst is not None:
                    get_frame(q_inst, frame)
            if sm is not None:
                if sm.in_dump_window():                          # R13: raw pre-stop frames + GT distance label
                    sid = sm.stops[sm.k][0]; gt_d = ppt["stop_s"][sid] - s_c
                    stop_step = 2 if dump_n > 0 else 10
                    if ppt["dump_k"] % stop_step == 0:
                        fn = f"{sid}_{t:07.2f}.jpg"
                        import cv2
                        cv2.imwrite(os.path.join(ppt["dump_dir"], fn), img, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                        ppt["dump_csv"].write(f"{fn},{t:.2f},{sid},{sm.hint():.2f},{gt_d:.2f},{v:.3f},{sm.state}\n")
                    ppt["dump_k"] += 1
                if sm.state == "DWELL" and r9_scen is not None and r9_scen.pending_boarding(s_c) and sm.t_still >= sm.dwell_s - 0.15:
                    if sm.t_still < 14.0:
                        sm.t_still = sm.dwell_s - 0.15
                right_bgr = qcam.get_right_curb() if qcam is not None else None
                a_cap = sm.step(img, v, DT, t, may_stop=ctl.stop_lane_ok() if hasattr(ctl, "stop_lane_ok") else True, steer=steer, right_bgr=right_bgr)
                ctl.dbg["stop_front_det"] = getattr(sm, "last_front_det", None)
                ctl.dbg["stop_right_det"] = getattr(sm, "last_right_det", None)
                if a_cap is not None and a_cap < accel:
                    accel = a_cap
                    th, br, st = A.control_from_cmd(steer, accel, max_steer, v)
                    ctl.dbg["accel_src"] = "stop_mgr"           # R15: the route stop manager bound the accel
                    ctl.dbg["brake_src"] = "stop_mgr" if accel < -0.5 else None
                if sm.cur is not None and "t_stop" in sm.cur and "stop_err_m" not in sm.cur:
                    sm.cur["stop_err_m"] = round(s_c - ppt["stop_s"][sm.cur["id"]], 2)   # GT, scoring only (+ = past)
                    sm.cur["stop_gt_lat_m"] = round(float(d_ax), 2)
                if nav_q is not None and sm.k != getattr(nav_q, "k_seen", 0):   # R33: a stop done / skipped -> re-anchor
                    nav_q.k_seen = sm.k                          #   the label odometry and drop the earlier legs
                    rec_ = sm.records[-1] if sm.records else {}
                    s_lab = (dict(run_stops)[rec_["id"]] - ppt["s_pt0"]) if rec_.get("t_stop") is not None else nav_q.s(ctl.odo)
                    nav_q.anchor(s_lab, ctl.odo, leg=nav_q.leg0 + sm.k)
                if wp_r4_q is not None and sm.k != getattr(wp_r4_q, "k_seen", 0):
                    wp_r4_q.k_seen = sm.k
                    wp_r4_q.anchor_leg(wp_r4_q.leg0 + sm.k, odo=ctl.odo)
                if sm.done and rseg is None:
                    reached_end = True
            ctl.dbg["brake_reason"] = A.brake_reason(ctl.dbg.get("brake_src"), ctl.dbg.get("accel_src"), br, accel)
            assert br <= 0.0 or ctl.dbg["brake_reason"], "R15: brake without a reason"   # (scoring keeps brake_src)
            if xp is not None:                                   # R34: noise on the EXECUTED steer only (label = clean)
                st = float(np.clip(st + nz, -1.0, 1.0)); xp_exec.append(abs(nz) > 0)
            control_cmd = carla.VehicleControl(throttle=th, brake=br, steer=st)
            if s3diag is not None and r9_scen is not None:
                active_s3 = r9_scen._active.get("S3")
                if active_s3 is not None:
                    s3diag.frame(frame, t, ego, active_s3, ctl, control_cmd, ego.get_control(), route, r9_scen.s_offset)
            ego.apply_control(control_cmd)
            if kick_ is not None:                                # R36: kick after the control (GT pose, harness only)
                s_fk = s_c + (rseg["s0"] if rseg is not None else 0.0)
                psi_k = (math.degrees(route.yaw[min(int(np.searchsorted(route.s, s_c)), len(route.s) - 1)])
                         - tf_e.rotation.yaw + 180.0) % 360.0 - 180.0
                if v > 1.0 and kick_.due(s_fk, t, d_c, psi_k):
                    s_ctr_k = route.project(loc.x, loc.y, hint)[0]
                    kl_ = RV.kick(carla, cmap, ego, route, kick_, s_ctr_k, s_fk, t, hint)
                    if kl_ is not None:
                        log(f"  KICK t {t:.1f} s {s_fk:.1f}: {kl_}")
            lat.append(d_ax)                                     # R10: rear axle, as the sim (was the front bumper d_c)
            jst = getattr(getattr(ctl, "jn", None), "state", None) or "LANE"   # R35: per-state |gt_lat| (scoring only)
            lat_st[jst] = max(lat_st.get(jst, 0.0), abs(float(d_ax)))
            if dumper is not None:
                dumper.frame(t, img, ctl, d_ax, d_c, v, steer, accel, th, br, st, gt_yaw=tf_e.rotation.yaw,
                             route_s=s_c + (rseg["s0"] if rseg is not None else 0.0))   # camera / front point route s
            if s2diag is not None:
                s2_gt_before = _s2_gt_snapshot(r9_scen, frame, "before_scenario_update", frame)
                s2_prev_unb = bool(prev_unb)
            dbg = ctl.dbg; src = dbg["brake_src"]
            lead_haz = any(0 < c.s - s_front < 60 and (abs(c.d - EGO_D) < 1.0 or getattr(c, "lc_started", False)) for c in movers + inlane)
            ped_haz = any(0 < p_.s - s_front < 50 and abs(p_.d - EGO_D) < 6.0 for p_ in peds) or any(
                0 < p_.s - s_front < 50 and abs(p_.d - EGO_D) < 9.0 and p_.walking and abs(p_.vd) > 0.3 and (EGO_D - p_.d) * p_.vd > 0 for p_ in peds)
            occ_haz = any(-5 < c.s - s_front < 50 for c in parked)
            if r9_scen is not None:
                rlh, rph, roh = r9_scen.has_hazard(s_c + r9_scen.s_offset)
                lead_haz = lead_haz or rlh
                ped_haz = ped_haz or rph
                occ_haz = occ_haz or roh
            for p_ in peds:
                dx = max(0.0, p_.s - s_front, (s_front - 12.0) - p_.s); dy = max(0.0, abs(p_.d - d_rear) - 1.25)
                ped_min = min(ped_min, math.hypot(dx, dy))
            bad = (src == "lead" and not lead_haz) or (src == "ped" and not ped_haz) or (src == "occlusion" and not occ_haz)
            if tl_actor is not None:
                col_ = tl_color(t); tls = sc["tlight"]["s"]
                if tl_prev is not None and tl_prev <= tls < s_front and col_ == "red":
                    tl_red_run = True
                tl_prev = s_front
                if col_ == "red" and v < 0.05 and tl_stop_err is None and s_front < tls + 5:
                    tl_stop_err = s_front - (tls - 1.0)
                bad = bad or (src == "tl" and col_ == "green")
            if s2diag is not None and bad and not prev_unb:
                try:
                    s2diag.unnecessary_brake_event(frame, t, {
                        "brake_src": src, "bad": bool(bad), "previous_bad": bool(prev_unb),
                        "hazard_state": {
                            "lead": bool(lead_haz), "pedestrian": bool(ped_haz), "occlusion": bool(occ_haz),
                            "route9_components": (None if r9_scen is None else
                                                  {"lead": bool(rlh), "pedestrian": bool(rph), "occlusion": bool(roh)}),
                            "traffic_light_color": col_ if tl_actor is not None else None,
                        },
                        "s2_ground_truth": s2_gt_before,
                    })
                except Exception as exc:
                    s2diag._fail(exc)

            if s2diag is not None:
                try:
                    s2_evaluation = {
                        "bad": bool(bad), "previous_bad": s2_prev_unb,
                        "unnecessary_brake_episode_start": bool(bad and not s2_prev_unb),
                        "brake_src": src,
                        "hazard_state": {
                            "lead": bool(lead_haz), "pedestrian": bool(ped_haz), "occlusion": bool(occ_haz),
                            "route9_components": (None if r9_scen is None else
                                                  {"lead": bool(rlh), "pedestrian": bool(rph), "occlusion": bool(roh)}),
                            "traffic_light_color": col_ if tl_actor is not None else None,
                        },
                    }
                except Exception as exc:
                    s2diag._fail(exc)
                    s2_evaluation = None
            if bad and not prev_unb:
                unb_src[src] = unb_src.get(src, 0) + 1
            unb += int(bad and not prev_unb); prev_unb = bad
            if movers:
                g = movers[0].s - s_front
                gaps.append(float("inf") if abs(movers[0].d - EGO_D) >= 1.25 + movers[0].Wd / 2 else g)
            for c in cars:
                c.step(t, DT)
            for obj, a, kind in kin:
                place(obj, a, kind)
            if r9_scen is not None:
                new_hit = len(hits) > prev_hits_n
                prev_hits_n = len(hits)
                r9_scen.step(t, DT, s_c + r9_scen.s_offset, v, ego_collision=new_hit,
                             stop_records=(sm.records if sm is not None else None),
                             d_c=d_c, ego_xy=(loc.x, loc.y), dbg=ctl.dbg,
                             ego_yaw=tf_e.rotation.yaw, ego_ext=(ext.x, ext.y),
                             stop_state=(sm.state if sm is not None else "DRIVE"))
            if s2diag is not None:
                try:
                    s2_gt_after = _s2_gt_snapshot(r9_scen, frame, "after_scenario_update_for_next_frame", frame + 1)
                    if ((s2_gt_before is not None and s2_gt_before.get("scenario_active")) or
                            (s2_gt_after is not None and s2_gt_after.get("scenario_active"))):
                        s2diag.frame(
                            frame, t, getattr(rgb_im, "frame", None), ctl, control_cmd, s2_evaluation,
                            s2_gt_before, s2_gt_after,
                            ego_state={
                                "frame": int(frame), "speed_mps": _finite_number(v),
                                "route_s_m": _finite_number(s_c + (rseg["s0"] if rseg is not None else 0.0)),
                                "route_d_m": _finite_number(d_c),
                                "transform": {"location_m": _xyz(loc),
                                              "rotation_deg": {k: _finite_number(getattr(tf_e.rotation, k, None))
                                                               for k in ("roll", "pitch", "yaw")}},
                            },
                        )
                except Exception as exc:
                    s2diag._fail(exc)

            if qcam is not None:
                qcam.step(img, v, steer, wp_cmd=ctl.dbg_r25.get("wp_cmd", "S"),
                          stop_state=(sm.state if sm is not None else "DRIVE"),
                          dbg=ctl.dbg, dbg_r25=ctl.dbg_r25)
            s_max_seen = max(s_max_seen, float(s_c))
            try:
                wp_map = cmap.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                in_jx_gt = bool(wp_map and wp_map.is_junction)
            except Exception:
                in_jx_gt = False
            if (not in_jx_gt) and d_ax > 1.75:
                wrong_way_n += 1
            if strict_gt:
                off_route_t = (off_route_t + DT) if abs(d_ax) > 4.5 else 0.0
                if off_route_t >= 2.0:
                    aborted = f"off_route: |gt_lat|={abs(d_ax):.2f} m > 4.5 m for 2.0 s at s={s_c:.1f} m"
                    log(f"  ABORT {aborted}")
                    if not fail_snap_saved:
                        import cv2
                        from carla_bridge.quad_cam import draw_front_overlay
                        ov_dir = os.path.join(dump_root or os.path.join(os.path.dirname(os.path.dirname(K.__file__)), "reports", "carla"), "bench_overlays")
                        os.makedirs(ov_dir, exist_ok=True)
                        ov = draw_front_overlay(img, dbg=ctl.dbg, dbg_r25=ctl.dbg_r25, v=v, steer_rad=steer, wp_cmd=ctl.dbg_r25.get("wp_cmd", "S"))
                        cv2.imwrite(os.path.join(ov_dir, f"offroute_s{int(s_c)}.jpg"), ov)
                        fail_snap_saved = True
                    break
            t += DT
            # R14 stuck abort: standing still > STUCK_S while the planner is not deliberately stopping (it asks to drive,
            # or its stop reason is an unneeded brake by the GT hazard rules) and no bus-stop dwell is running
            deliberate = (sm is not None and sm.state == "DWELL") or (accel < -0.5 and not bad and not (
                src == "tl" and tl_actor is None and not real_signals)) or (   # R15: a tl hold with no scenario light is never deliberate unless real_signals
                sc["stop_s"] is not None and stop_err is not None) or (
                xp is not None and (bool(xinfo.get("xp_red")) or (xinfo.get("xp_gap") is not None and xinfo["xp_gap"] < 14.0))
            ) or (bool(npcs is not None and src == "lead" and v < STUCK_V))
            if scon is not None:
                scon.step(t, v, br, th, DT, deliberate, accel)
            if getattr(ctl, "fs_stuck", False):                 # R26 fs_recover: a guard stop past fs_stop_cap is stuck,
                deliberate = False                              #   counted from the start of the guard stop
                stuck_t = max(stuck_t, getattr(ctl, "fs_stop_s", 0.0) - DT)
                if not guard_stuck or t - guard_stuck[-1] > 1.0:
                    log(f"  GUARD STUCK t {t:.1f} (guard stop {ctl.fs_stop_s:.1f} s)")
                guard_stuck.append(round(t, 2))
            stuck_t = stuck_t + DT if (v < STUCK_V and not deliberate) else 0.0
            still_hard_t = still_hard_t + DT if v < 0.15 else 0.0
            if strict_gt and still_hard_t > 90.0:
                aborted = f"hard_stall: v < 0.15 m/s for 90 s at s={s_c:.1f} m"
                log(f"  ABORT {aborted}")
                break
            if stuck_t > STUCK_S:
                guard_state = dbg.get("s2_yield_guard") or {}
                if isinstance(guard_state, dict) and bool(guard_state.get("active")):
                    aborted = (f"s2_yield_guard_unresolved: phase={guard_state.get('phase')} "
                               f"after the existing {STUCK_S:.0f} s stuck window (t {t:.1f} s)")
                else:
                    aborted = f"stuck: v < {STUCK_V} m/s for {STUCK_S:.0f} s without a deliberate stop (t {t:.1f} s)"
                log(f"  ABORT {aborted}")
                break
            if sc["stop_s"] is not None:
                still_t = still_t + DT if v < 0.05 else 0.0
                if still_t > 2.0 and stop_err is None:
                    stop_err = s_front - stop_target
                    if not riders:
                        break
                if riders and stop_err is not None and depart_t is None:
                    s5_still += DT
                    for rd in riders:
                        rd.step_board(s5_still, t, DT)
                    if v > 0.3:
                        depart_t = t; dep_pax = any(not rd.boarded for rd in riders)
                        dep_car = any(c.s < s_front + 2.0 and c.s + c.L > s_front - 12.0 - 25.0 for c in side_cars)
        if ppt is not None:
            ppt["dump_csv"].close()
        if rec is not None:
            rec.close()
        if busstop_fh is not None:
            busstop_fh.close()
        lat = np.abs(np.array(lat)); ct = np.array(ctl_dt)
        coll_geom = bool(gaps and min(gaps) <= 0) or (bool(peds) and ped_min <= 0.0)
        r = dict(scenario=sc["name"], map=MAP, pitch_osc=pitch_osc, approx=APPROX.get(sc["name"]), sim_time_s=round(t, 2),
                 frames=len(ct), collision=bool(hits) or coll_geom or bool(scon and scon.counted()),
                 collision_actors=sorted({h[1] for h in hits}),
                 static_contact=None if scon is None else scon.report(),   # R17 (counted in collision; R35 launch artefacts flagged)
                 guard_stuck_s=round(len(guard_stuck) * DT, 2), guard_stuck_first_t=guard_stuck[0] if guard_stuck else None,
                 unnecessary_brakes=unb, unnecessary_by_src=unb_src, lane_departures=int((lat > 0.5).sum()),
                 mean_lat_err_m=round(float(lat.mean()), 3) if len(lat) else None,
                 ped_min_dist_m=round(float(ped_min), 2) if peds else None,
                 min_gap_m=round(float(min(gaps)), 2) if gaps and min(gaps) < 1e6 else None,
                 stop_err_m=None if stop_err is None else round(float(stop_err), 2),
                 tl_red_run=tl_red_run if tl_actor is not None else None,
                 tl_stop_err_m=None if tl_stop_err is None else round(float(tl_stop_err), 2),
                 ctl_fps_mean=round(float(1.0 / ct.mean()), 1) if len(ct) else None, route_len_m=round(route.length, 1),
                 lat_ref="rear_axle", rear_axle_dx_m=round(rear_dx, 3), cam_fwd_m=round(cam_fwd_used, 3), preroll=pre, dump=dumper.dir if dumper else None)
        if riders:
            r.update(departed=depart_t is not None, depart_with_pax=dep_pax, depart_with_side_car=dep_car, mirror_frames=mir_n)
            done = reached_end and stop_err is not None and abs(stop_err) <= STOP_GOAL_M and depart_t is not None
        elif sc["stop_s"] is not None:
            done = stop_err is not None and abs(stop_err) <= STOP_GOAL_M
            r.update(alt_expected=sc.get("alt_expected"), alt_declared=bool(getattr(ctl, "alt", False)))
        elif movers:
            lc = min(movers, key=lambda c: c.s)
            done = s_front >= lc.s - (D0 + T_GAP * lc.v + GOAL_SLACK_M) and not r["collision"]
        else:
            done = reached_end and not tl_red_run
        if aborted:
            done = False
        r["route_complete"] = bool(done)
        r["aborted"] = aborted
        if sc.get("ppt_seg"):
            r.update(ppt_segment=seg, note="CARLA 미검증; sim row on a route_ppt segment")
        if xp is not None:                                       # R34: expert run summary (driver, noise share)
            r["expert"] = dict(noise=expert.get("noise"), episodes=xp_noise.episodes,
                               noise_share=round(float(np.mean(xp_exec)), 3) if xp_exec else 0.0)
            if kick_ is not None:                                # R36
                r["expert"].update(recovery=recovery.get("spec"), kicks=kick_.n, kicks_skipped=kick_.skipped)
        if nav_q is not None:                                    # R33: command queue outcome
            r.update(nav=dict(taken=nav_q.taken, missed=nav_q.missed, ignored=nav_q.ignored, label=nav_lab["route"]))
        if rseg is not None:
            r.update(segment=dict(start_s=rseg["start_s"], end_s=rseg["end_s"], s0=round(rseg["s0"], 1), jit=rseg["jit"],
                                  reached_end=bool(reached_end), s_reached=round(float(s_c + rseg["s0"]), 1),
                                  max_abs_gt_lat_m=round(float(lat.max()), 3) if len(lat) else None,
                                  max_lat_by_state={k_: round(v_, 3) for k_, v_ in sorted(lat_st.items())}))
        if ppt is not None and sm is None:
            r.update(stops=[], stops_done=0, stops_total=0, y_sign=ppt["y_sign"])
        elif ppt is not None:                                    # R13 stops: stop_err_m = GT front s - stop s (+ past)
            recs = sm.records + ([dict(sm.cur, incomplete=True)] if sm.cur else [])
            r.update(stops=recs, stops_done=len(sm.records), stops_total=len(sm.stops), stop_detector=sm.det.name,
                     y_sign=ppt["y_sign"], y_fit_median_m=ppt["y_fit_median_m"], yaw_diff_median_deg=ppt["yaw_diff_median_deg"],
                     stop_route_s={k: round(v_, 1) for k, v_ in ppt["stop_s"].items()}, stops_dump=ppt["dump_dir"],
                     note="CARLA 미검증; stop position = nav-hint fallback unless vision=True")
        if r9_scen is not None:
            r.update(route9_scenarios=r9_scen.summary())
        if s3diag is not None:
            r["s3_diagnostics"] = s3diag.dir
            if s3diag.error is not None:
                r["s3_diagnostics_error"] = s3diag.error
        if s2diag is not None:
            r["s2_diagnostics"] = s2diag.dir
            if s2diag.error is not None:
                r["s2_diagnostics_error"] = s2diag.error
        r.update(
            s_reached_m=round(s_max_seen, 1),
            p95_lat_err_m=round(float(np.percentile(lat, 95)), 3) if len(lat) else None,
            wrong_way_s=round(wrong_way_n * DT, 2),
            wrong_way_share=round(float(wrong_way_n / max(1, len(lat))), 4),
        )
        r["pass_strict"], r["pass_2m"] = judge(r)
        return r
    finally:
        if "qcam" in locals() and qcam is not None:
            qcam.close()
        if "r9_scen" in locals() and r9_scen is not None:
            r9_scen.cleanup()
        C.CAM_FWD = CAM_FWD                                      # R11: back to the sim geometry for the next row / process
        if dumper is not None:
            dumper.close()
        for x in sensors:
            try: x.stop()
            except Exception: pass
        if s3diag is not None:
            s3diag.close()
        if s2diag is not None:
            try:
                s2diag.close()
            except Exception as exc:
                s2diag._fail(exc)
            if "r" in locals() and s2diag.error is not None:
                r["s2_diagnostics_error"] = s2diag.error
        for a_ in ([tl_actor] if tl_actor is not None else []) + (tl_others if "tl_others" in locals() else []):
            try: a_.freeze(False)
            except Exception: pass
        if npcs is not None:                                     # HYBRID2: background traffic goes first
            npcs.destroy(client, world, carla)
        client.apply_batch([carla.command.DestroyActor(x) for x in sensors + actors])
        world.tick()

def judge(r):
    """Sim PASS rule (reports/r8/cmp.py): 0 collisions, 0 unnecessary brakes, 0 lane departures, route complete,
    ped >= 2 m, no red-light run; strict: stop error <= 0.5 m, 2 m: <= 2.0 m."""
    ok = (not r["collision"] and r["unnecessary_brakes"] == 0 and r["lane_departures"] == 0 and r["route_complete"]
          and (r.get("ped_min_dist_m") is None or r["ped_min_dist_m"] >= 2.0) and not r.get("tl_red_run"))
    se = r.get("stop_err_m")
    return bool(ok and (se is None or abs(se) <= 0.5)), bool(ok and (se is None or abs(se) <= 2.0))

def write_reports(res, out):
    os.makedirs(out, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jp, mp = os.path.join(out, f"carla_{stamp}.json"), os.path.join(out, f"carla_{stamp}.md")
    T.dump_json(dict(label="CARLA 0.9.15 closed loop (first real run; compare with the synthetic sim tables)", results=res), jp)
    L = ["| scenario | coll | unneeded brakes | lane dep | min ped m | min gap m | stop err m | route | PASS strict | PASS 2 m | FPS | approx |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        if "error" in r:
            L.append(f"| {r['scenario']} | ERROR: {r['error']} |||||||||||"); continue
        L.append(f"| {r['scenario']} | {int(r['collision'])} | {r['unnecessary_brakes']} {r['unnecessary_by_src'] or ''} | {r['lane_departures']} | "
                 f"{r['ped_min_dist_m'] if r['ped_min_dist_m'] is not None else '-'} | {r['min_gap_m'] if r['min_gap_m'] is not None else '-'} | "
                 f"{r['stop_err_m'] if r['stop_err_m'] is not None else '-'} | {int(r['route_complete'])} | {'PASS' if r['pass_strict'] else 'FAIL'} | "
                 f"{'PASS' if r['pass_2m'] else 'FAIL'} | {r['ctl_fps_mean']} | {r['approx'] or ''} |")
    ok = [r for r in res if "error" not in r]
    L.append(f"\nPASS strict {sum(r['pass_strict'] for r in ok)}/{len(res)}, PASS 2 m {sum(r['pass_2m'] for r in ok)}/{len(res)}, "
             f"collisions {sum(r['collision'] for r in ok)}/{len(res)}")
    T.write_text(mp, "# CARLA closed-loop run\n\n" + "\n".join(L) + "\n")
    return jp, mp

def get_frame(q, frame, timeout=K.FRAME_TIMEOUT_S):
    """Image of exactly this world frame from a sensor queue; older images are dropped. Fails loudly instead of hanging."""
    t_end = time.monotonic() + timeout
    while True:
        try:
            im = q.get(timeout=max(0.0, t_end - time.monotonic()))
        except queue.Empty:
            raise TimeoutError(f"no camera image for frame {frame} within {timeout} s (sensor_tick / sync mode?)")
        if im.frame >= frame:
            return im

def open_world(client, a):
    """R34: --map / --large_map -> loaded world. Default: Town10HD_Opt exactly as before (no map list query)."""
    global MAP, LARGE_MAP
    LARGE_MAP = bool(getattr(a, "large_map", False))
    if getattr(a, "map", None) or LARGE_MAP:
        from carla_bridge import large_map as LM
        path = LM.check_map(client, a.map or MAP)
        MAP = LM.map_short(path)
    world = client.get_world()
    if not world.get_map().name.endswith(MAP):
        world = client.load_world(MAP)
    return world


def expert_cfg(a, rep=0):
    """R34: CLI -> run_row(expert=...) (None = vision drives, the default); noise seed = --seed + rep."""
    if getattr(a, "driver", "vision") != "expert":
        if getattr(a, "expert_noise", None):
            raise SystemExit("--expert_noise needs --driver expert")
        return None
    from carla_bridge import expert as XP
    XP.parse_noise(a.expert_noise)                               # fail before CARLA work on a bad spec
    return dict(noise=a.expert_noise, seed=getattr(a, "seed", 0) + rep)


def recovery_cfg(a, rep=0):
    """R36: --recovery SPEC -> run_row(recovery=...) (None = off, the default); needs --driver expert."""
    spec = getattr(a, "recovery", None)
    if not spec:
        return None
    if getattr(a, "driver", "vision") != "expert":
        raise SystemExit("--recovery needs --driver expert")
    from carla_bridge import recovery as RV
    cfg = RV.parse(spec)                                         # fail before CARLA work on a bad spec
    return dict(cfg=cfg, spec=RV.DEFAULT if spec == "default" else spec, seed=getattr(a, "seed", 0) + rep)


def hy2_cfg(a, rep=0):
    """HYBRID2: CLI -> run_row(npc=..., rec_actors=..., real_signals=...). All off unless given; npc seed = --npc_seed
    (default --seed) + rep, so segment reps get different but reproducible traffic."""
    nv, nw = getattr(a, "npc_vehicles", 0) or 0, getattr(a, "npc_walkers", 0) or 0
    if getattr(a, "rec_actors", False) and not getattr(a, "record", None):
        raise SystemExit("--rec_actors needs --record")
    seed = getattr(a, "npc_seed", None)
    seed = (getattr(a, "seed", 0) if seed is None else seed) + rep
    return dict(npc=dict(vehicles=nv, walkers=nw, seed=seed) if (nv or nw) else None,
                rec_actors=bool(getattr(a, "rec_actors", False)), real_signals=bool(getattr(a, "real_signals", False)))


def apply_weather(world, carla, name):
    """HYBRID2 --weather: a carla.WeatherParameters preset by name (e.g. ClearNoon, WetCloudyNoon); None = unchanged."""
    if not name:
        return None
    w = getattr(carla.WeatherParameters, name, None)
    if w is None:
        raise SystemExit(f"--weather {name!r}: not a carla.WeatherParameters preset")
    world.set_weather(w)
    return name


def run_segments(client, world, carla, a, want):
    """R33: --reps runs of one route segment; one CSV row per rep (eval/carla_segment.FIELDS)."""
    from eval import carla_segment as CS
    if len(want) != 1 or want[0] not in ("route_ppt", "route9", "route_gen"):
        raise SystemExit("--start_s/--end_s need exactly one of --rows route_ppt / route9")
    sc0 = next(x for x in scenario_table(extra=True) if x["name"] == want[0])
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out, exist_ok=True)
    csv_p = os.path.join(a.out, f"seg_{want[0]}_{a.start_s:.0f}_{a.end_s:.0f}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    res = []
    for k in range(1, a.reps + 1):
        jit = CS.jitter(rng, *CS.parse_jitter(a.jitter)) if a.jitter else (0.0, 0.0)
        sc = dict(sc0, v0=0.0)                                   # standing start: no pre-roll, the jitter is kept
        seg = dict(start_s=a.start_s, end_s=a.end_s, jit=jit)
        print(f"segment {want[0]} {a.start_s}-{a.end_s} rep {k}/{a.reps} jitter {jit}", flush=True)
        try:
            r = run_row(client, world, carla, sc, a.pitch_osc, dump_n=a.dump, dump_root=a.out,
                        stop_det=None if a.stop_det == "none" else a.stop_det, opt_overrides=a.opt, seg=seg,
                        record=None if not a.record else dict(dir=a.record, hz=a.rec_hz),
                        expert=expert_cfg(a, rep=k), recovery=recovery_cfg(a, rep=k),
                        route9_scen9=bool(getattr(a, "route9_scen9", False)),
                        s3_diagnostics=bool(getattr(a, "s3_diagnostics", False)),
                        s2_diagnostics=bool(getattr(a, "s2_diagnostics", False)),
                        s2_yield_guard=bool(getattr(a, "s2_yield_guard", False)),
                        strict_gt=bool(getattr(a, "strict_gt", False)), **hy2_cfg(a, rep=k))
            sg = r.get("segment", {})
            row = CS.rep_row(k, a.start_s, a.end_s, jit, r, sg.get("max_abs_gt_lat_m") or 0.0, sg.get("reached_end", False),
                             sg.get("s_reached") or a.start_s, by_state=sg.get("max_lat_by_state"), dump=r.get("dump"))
        except Exception as e:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            r = dict(scenario=sc["name"], error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-800:])
            row = dict(rep=k, start_s=a.start_s, end_s=a.end_s, jit_lat_m=round(jit[0], 3), jit_yaw_deg=round(jit[1], 2),
                       result="error", reason=r["error"])
        CS.write_rows(csv_p, [row])
        print(T.dumps(r), flush=True)
        print(f"SEGMENT REP {k}: {row['result']} {row.get('reason', '')} -> {csv_p}", flush=True)
        res.append(r)
    print("wrote", *write_reports(res, a.out), csv_p)
    return res

def main():
    T.utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--rows", default=",".join(ROWS)); ap.add_argument("--pitch_osc", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "reports", "carla"))
    ap.add_argument("--dump", type=int, default=0, help="every N frames save raw + overlay png; frames.csv every frame "
                    "(reports/carla/dump_<row>_<ts>/)")
    ap.add_argument("--stop_det", default="none", choices=["none", "cv", "onnx"], help="R14: stop-position detector for route "
                    "rows; none = nav-hint fallback (default), cv = untuned OpenCV shelter detector, onnx = BusStopONNX")
    def _opt_arg(s):
        try:
            return parse_opt(s)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e))
    ap.add_argument("--opt", action="append", default=[], type=_opt_arg, metavar="KEY=VALUE",
                    help="R21: planner OPTS override on top of CARLA_OPTS, repeatable (e.g. --opt lat_odo_gate=False)")
    ap.add_argument("--start_s", type=float, default=None, help="R33 segment runner: full-lap route s to start at (standing "
                    "start, route_ppt / route9 only); with --end_s")
    ap.add_argument("--end_s", type=float, default=None)
    ap.add_argument("--reps", type=int, default=1, help="R33: repetitions of the segment")
    ap.add_argument("--jitter", nargs="?", const="0.5,3", default=None, metavar="LAT,YAW",
                    help="R33: uniform spawn jitter per rep, lateral m and yaw deg (bare --jitter = 0.5,3)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--record", default=None, help="R33: raw recorder folder (RGB JPEG, semantic PNG, labels.jsonl, meta.json; "
                    "CARLA GT labels, training data only)")
    ap.add_argument("--rec_hz", type=float, default=10.0)
    ap.add_argument("--map", default=None, help="R34: CARLA map name (default carla_bridge/config.py MAP); checked with "
                    "get_available_maps() first")
    ap.add_argument("--large_map", action="store_true", help="R34: hero role_name on the bus + spectator_as_ego False")
    ap.add_argument("--tile_stream_distance", type=float, default=None, help="R34: large-map tile streaming radius m")
    ap.add_argument("--actor_active_distance", type=float, default=None, help="R34: large-map actor active radius m")
    ap.add_argument("--route_json", default=None, help="R34: generated loop json (carla_bridge/route_gen.py; its .yaml "
                    "label sits next to it) -> row route_gen")
    ap.add_argument("--driver", choices=("vision", "expert"), default="vision",
                    help="R34: expert = GT autopilot (carla_bridge/expert.py) for data collection only; vision stays in shadow")
    ap.add_argument("--expert_noise", default=None, help="R34: e.g. triangular:steer=0.3,p=0.1[,dur=1.0] (executed steer only)")
    ap.add_argument("--recovery", default=None, metavar="SPEC", help="R36 recovery data (needs --driver expert): 'default' = "
                    "lat=1:4,yaw=10,gap=30:60,w=3,hold=2:5,win=300:430,turns=1 (carla_bridge/recovery.py)")
    ap.add_argument("--npc_vehicles", type=int, default=0, help="HYBRID2: autopilot background vehicles (default 0 = none)")
    ap.add_argument("--npc_walkers", type=int, default=0, help="HYBRID2: AI walkers (default 0 = none)")
    ap.add_argument("--npc_seed", type=int, default=None, help="HYBRID2: traffic seed (default --seed; + rep for segments)")
    ap.add_argument("--rec_actors", action="store_true", help="HYBRID2: with --record, instance camera (inst/) + actors.jsonl "
                    "2D boxes of vehicles / walkers / traffic lights (training labels only, carla_bridge/actor_labels.py)")
    ap.add_argument("--real_signals", action="store_true", help="HYBRID2: route rows keep CARLA's signal cycle (default: all "
                    "held green); use with --driver expert (the vision stack has tlight off on route rows)")
    ap.add_argument("--weather", default=None, help="HYBRID2: carla.WeatherParameters preset name (default: unchanged)")
    ap.add_argument("--route9_scen9", action="store_true", help="Integrated 9 PPT scenarios across route9 9 bus stops")
    ap.add_argument("--s3-diagnostics", action="store_true", help="Opt-in S3 actor/bbox/collision/perception sidecar logs (needs --rows route9 --route9_scen9)")
    ap.add_argument("--s2-diagnostics", action="store_true", help="Opt-in S2 pedestrian perception/planner/GT/evaluator sidecars (requires --rows route9 --route9_scen9)")
    ap.add_argument("--s2-yield-guard", action="store_true", help="Opt-in S2 perception-only yield guard (requires --rows route9 --route9_scen9; vision driver only)")
    ap.add_argument("--quad_cam", action="store_true", help="Show 3-way/4-way camera viewer stream during CARLA run")
    ap.add_argument("--strict_gt", action="store_true", help="Strict GT benchmark mode: abort on >4.5m off-route for 2s and log wrong-way time")
    a = ap.parse_args()
    recovery_cfg(a); hy2_cfg(a)
    if a.s3_diagnostics and (not a.route9_scen9 or "route9" not in expand_rows(a.rows)):
        raise SystemExit("--s3-diagnostics requires --rows route9 --route9_scen9")
    if a.s2_diagnostics and (not a.route9_scen9 or expand_rows(a.rows) != ["route9"]):
        raise SystemExit("--s2-diagnostics requires --rows route9 --route9_scen9")
    if a.s2_yield_guard and (not a.route9_scen9 or expand_rows(a.rows) != ["route9"]):
        raise SystemExit("--s2-yield-guard requires --rows route9 --route9_scen9")
    if a.s2_yield_guard and a.driver != "vision":
        raise SystemExit("--s2-yield-guard requires --driver vision")
    if a.route_json:                                             # R34: generated loop -> row route_gen
        global ROUTE_JSON
        if not os.path.isfile(a.route_json):
            raise SystemExit(f"--route_json not found: {a.route_json}")
        ROUTE_JSON = os.path.abspath(a.route_json)
        if a.rows == ",".join(ROWS):
            a.rows = "route_gen"
    if (a.start_s is None) != (a.end_s is None) or (a.start_s is not None and a.end_s <= a.start_s):
        raise SystemExit("--start_s and --end_s go together, end_s > start_s")
    import carla
    print("calib:", K.CALIB_APPLIED or f"없음 ({K.CALIB_PATH} 없음 또는 PASS 항목 없음) -> 기본 추정값", flush=True)
    client = carla.Client(a.host, a.port); client.set_timeout(K.TIMEOUT_S)
    world = open_world(client, a)
    apply_weather(world, carla, a.weather)
    orig = world.get_settings(); s = world.get_settings()
    s.synchronous_mode = True; s.fixed_delta_seconds = K.FIXED_DT
    if a.large_map or a.tile_stream_distance is not None or a.actor_active_distance is not None:
        from carla_bridge import large_map as LM
        LM.apply_settings(s, a.large_map, a.tile_stream_distance, a.actor_active_distance)
    world.apply_settings(s)
    want = expand_rows(a.rows)
    res = []
    try:
        unknown = [w for w in want if w not in ROWS + EXTRA_ROWS + (["route_gen"] if ROUTE_JSON else [])]
        if unknown:
            raise SystemExit(f"unknown --rows {unknown}; known: {ROWS + EXTRA_ROWS}")
        if a.start_s is not None:                                # R33 segment runner
            res = run_segments(client, world, carla, a, want)
            return
        for sc in scenario_table(extra=True):
            if sc["name"] not in want:
                continue
            print("row", sc["name"], flush=True)
            try:
                r = run_row(client, world, carla, sc, a.pitch_osc, dump_n=a.dump, dump_root=a.out,
                            stop_det=None if a.stop_det == "none" else a.stop_det, opt_overrides=a.opt,
                            record=None if not a.record else dict(dir=a.record, hz=a.rec_hz),
                            expert=expert_cfg(a), recovery=recovery_cfg(a),
                            route9_scen9=bool(getattr(a, "route9_scen9", False)),
                            s3_diagnostics=bool(getattr(a, "s3_diagnostics", False)),
                            s2_diagnostics=bool(getattr(a, "s2_diagnostics", False)),
                            s2_yield_guard=bool(getattr(a, "s2_yield_guard", False)),
                            quad_cam=bool(getattr(a, "quad_cam", False)),
                            strict_gt=bool(getattr(a, "strict_gt", False)), **hy2_cfg(a))
            except Exception as e:                               # one broken row must not lose the others
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                r = dict(scenario=sc["name"], error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-800:])
            print(T.dumps(r), flush=True)
            res.append(r)
    finally:
        world.apply_settings(orig)
    print("wrote", *write_reports(res, a.out))
    for r in res:
        if r.get("dump"):
            print(f"dump folder ({r['scenario']}): {r['dump']}")

if __name__ == "__main__":
    main()
