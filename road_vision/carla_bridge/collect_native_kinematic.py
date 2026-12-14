"""Kinematic Dual-Camera (Front + Unified Right-Wide 118°) Native Town10HD Bus-Stop Collector.

Harness-only data collection script (NEVER imported by road_vision/ runtime).
Places the Fuso Rosa ego bus kinematically along Town10HD_Opt route9 around all 9 native
bus shelters (gt_d in [-3.0, +43.5] m, step 0.75 m, 2 lateral/yaw jitter poses per distance)
plus negative road frames away from shelters, capturing synchronized Front (640x360) and
Right-Wide (480x270, x=1.45, y=lat_y, z=2.3, yaw=+62 deg, pitch=-15 deg, fov=118) RGB images
matching QuadCamViewer and eval/carla_run.py mounts.

Supports all weather presets + automatic night lighting (LightGroup.Street + ego LowBeam|Position
whenever sun_altitude_angle < 5.0).

Output layout (matches data/native_busstops/kin_*):
  OUT_DIR/front/000000.jpg   (640x360 BGR JPEG q=90)
  OUT_DIR/right/000000.jpg   (480x270 BGR JPEG q=90)
  OUT_DIR/labels.jsonl       ({"n", "s", "d", "stop_id", "gt_d", "weather"})
  OUT_DIR/meta.json
"""
import argparse
import json
import math
import os
import queue
import sys
import time
import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from carla_bridge import adapter as A
from carla_bridge import config as K
from carla_bridge.quad_cam import right_wide_mount
from eval import carla_route as CR
from eval.carla_run import apply_weather, apply_night_lighting, is_night_weather, open_world, get_frame


LEAD_M = 21.0
POS_GT_D = [round(-3.0 + 0.75 * i, 2) for i in range(63)]   # -3.0 .. 43.5 m (step 0.75 m -> 63 vals; clipped below)
DEFAULT_POS_RANGE = (-3.0, 43.5, 0.75)
NEG_STEP_M = 3.0
NEG_EXCLUSION_LO = -6.0   # exclude negative frames if stop is within [-6, +48] m
NEG_EXCLUSION_HI = 48.0
JPEG_Q = 90


def _drain_and_get(q, target_frame, timeout=5.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        rem = max(0.05, deadline - time.monotonic())
        try:
            im = q.get(timeout=rem)
        except queue.Empty:
            break
        last = im
        if im.frame == target_frame:
            return im
        if im.frame > target_frame:
            return im
    if last is not None:
        return last
    raise TimeoutError(f"Timed out waiting for frame {target_frame}")


def build_pose_plan(route, gt_stops, rng, step_m=0.75, reps_per_d=2, neg_step=NEG_STEP_M):
    """Build deterministic list of (s_front, d_lat, yaw_jit_deg, stop_id, gt_d) poses."""
    plan = []
    d_min, d_max = DEFAULT_POS_RANGE[0], DEFAULT_POS_RANGE[1]
    n_steps = int(round((d_max - d_min) / step_m)) + 1
    gtds = [round(d_min + i * step_m, 2) for i in range(n_steps)]
    max_s = float(route.length) - 2.0

    for sid, s_stop in gt_stops:
        for gd in gtds:
            s_front = float(s_stop) - float(gd)
            if s_front < 10.0 or s_front > max_s:
                continue
            for _ in range(int(reps_per_d)):
                d_lat = round(float(rng.uniform(-0.65, 0.55)), 2)
                yaw_j = round(float(rng.uniform(-3.5, 3.5)), 2)
                plan.append((round(s_front, 2), d_lat, yaw_j, sid, gd))

    stop_s_vals = [float(v) for _, v in gt_stops]
    s_cur = 15.0
    while s_cur < max_s - 30.0:
        near_any = any(NEG_EXCLUSION_LO <= (ss - s_cur) <= NEG_EXCLUSION_HI for ss in stop_s_vals)
        if not near_any:
            d_lat = round(float(rng.uniform(-0.70, 0.70)), 2)
            yaw_j = round(float(rng.uniform(-4.0, 4.0)), 2)
            plan.append((round(s_cur, 2), d_lat, yaw_j, None, None))
        s_cur += float(neg_step)
    return plan


def collect(host="127.0.0.1", port=2000, weather="ClearNoon", out_dir=None, seed=0,
            step_m=0.75, reps_per_d=2, neg_step=NEG_STEP_M, max_frames=0, settle_ticks=2):
    import carla

    if not out_dir:
        out_dir = os.path.join(REPO, "reports", "carla", "native_busstops", f"kin_{weather.lower()}")
    front_dir = os.path.join(out_dir, "front")
    right_dir = os.path.join(out_dir, "right")
    os.makedirs(front_dir, exist_ok=True)
    os.makedirs(right_dir, exist_ok=True)

    client = carla.Client(host, int(port))
    client.set_timeout(K.TIMEOUT_S)

    class _Args:
        map = K.MAP

    world = open_world(client, _Args())
    apply_weather(world, carla, weather)

    orig_settings = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = K.FIXED_DT
    world.apply_settings(settings)

    cmap = world.get_map()
    bpl = world.get_blueprint_library()
    rfile = os.path.join(os.path.dirname(CR.ROUTE_PATH), "route9.json")
    pts_xy, stops_cfg, _ = CR.load_ppt(rfile)
    sgn, _ = CR.choose_y_sign(cmap, carla, pts_xy)
    pts, n_lead = CR.loop_points(pts_xy, sgn, LEAD_M)
    route = A.RouteFrame(pts)
    gt_stops = CR.stop_route_s(route, stops_cfg, sgn, n_lead, CR.stop_order(rfile))

    rng = np.random.default_rng(int(seed))
    plan = build_pose_plan(route, gt_stops, rng, step_m=step_m, reps_per_d=reps_per_d, neg_step=neg_step)
    if max_frames and int(max_frames) > 0:
        plan = plan[:int(max_frames)]

    actors, sensors = [], []
    try:
        ego_bp = next((bpl.find(n) for n in K.EGO_BP if bpl.filter(n)), None)
        if ego_bp is None:
            raise RuntimeError(f"No ego blueprint found from {K.EGO_BP}")
        if ego_bp.has_attribute("role_name"):
            ego_bp.set_attribute("role_name", "hero")

        x0, y0, yaw0 = route.pose(10.0, 0.0)
        wp0 = cmap.get_waypoint(carla.Location(x=x0, y=y0, z=0.0), project_to_road=True)
        z0 = (wp0.transform.location.z if wp0 is not None else 0.0) + 0.5
        ego = world.spawn_actor(ego_bp, carla.Transform(carla.Location(x=x0, y=y0, z=z0), carla.Rotation(yaw=yaw0)))
        ego.set_simulate_physics(False)
        actors.append(ego)

        night_on = apply_night_lighting(world, carla, actors=[ego])
        ext = ego.bounding_box.extent
        bbz = ego.bounding_box.location.z
        m = A.camera_mount(ext.x, ext.z, bbz)

        # Front camera (exact eval/carla_run.py mount: 640x360, fov=90)
        f_bp = bpl.find("sensor.camera.rgb")
        for k, v in A.camera_attributes().items():
            f_bp.set_attribute(k, v)
        f_tf = carla.Transform(carla.Location(x=m["x"], y=0.0, z=m["z"]), carla.Rotation(pitch=m["pitch"]))
        f_cam = world.spawn_actor(f_bp, f_tf, attach_to=ego)
        q_front = queue.Queue()
        f_cam.listen(q_front.put)
        sensors.append(f_cam)

        # Unified wide-angle right camera (exact carla_bridge/quad_cam.py mount:
        # x=1.45, y=max(1.65, half_y+0.45), z=2.3, yaw=+62.0, pitch=-15.0, fov=118, 480x270)
        rm = right_wide_mount(ext.y)
        lat_y = rm["y"]
        r_bp = bpl.find("sensor.camera.rgb")
        r_bp.set_attribute("image_size_x", str(rm["w"]))
        r_bp.set_attribute("image_size_y", str(rm["h"]))
        r_bp.set_attribute("fov", str(rm["fov"]))
        r_bp.set_attribute("sensor_tick", "0.0")
        r_tf = carla.Transform(
            carla.Location(x=rm["x"], y=rm["y"], z=rm["z"]),
            carla.Rotation(pitch=rm["pitch"], yaw=rm["yaw"]),
        )
        r_cam = world.spawn_actor(r_bp, r_tf, attach_to=ego)
        q_right = queue.Queue()
        r_cam.listen(q_right.put)
        sensors.append(r_cam)

        # Warm-up 4 ticks so lighting/exposure/rain settles cleanly
        for _ in range(4):
            fr = world.tick()
            _drain_and_get(q_front, fr)
            _drain_and_get(q_right, fr)

        w_ = world.get_weather()
        meta = dict(
            weather_preset=weather,
            weather={k: getattr(w_, k) for k in ("cloudiness", "precipitation", "precipitation_deposits",
                                                 "sun_altitude_angle", "sun_azimuth_angle", "fog_density", "wetness")
                     if hasattr(w_, k)},
            night_lights=bool(night_on),
            ego_ext_x=round(float(ext.x), 3),
            ego_ext_y=round(float(ext.y), 3),
            front_mount=m,
            right_mount=dict(
                x=rm["x"], y=round(lat_y, 3), z=rm["z"],
                yaw=rm["yaw"], pitch=rm["pitch"], fov=rm["fov"], w=rm["w"], h=rm["h"],
            ),
            seed=int(seed),
            total_planned=len(plan),
        )
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2, ensure_ascii=False)

        t0 = time.time()
        lbl_path = os.path.join(out_dir, "labels.jsonl")
        with open(lbl_path, "w", encoding="utf-8") as lf:
            for idx, (s_front, d_lat, yaw_j, sid, gd) in enumerate(plan):
                # Place ego origin at s_front - ext.x so the bus front bumper matches carla_run.py's s_c!
                s_ego = max(1.0, float(s_front) - float(ext.x))
                xe, ye, ryaw = route.pose(s_ego, float(d_lat))
                wp = cmap.get_waypoint(carla.Location(x=xe, y=ye, z=0.0), project_to_road=True)
                gz = float(wp.transform.location.z) if wp is not None else 0.0
                ego.set_transform(carla.Transform(
                    carla.Location(x=xe, y=ye, z=gz + 0.05),
                    carla.Rotation(pitch=0.0, yaw=float(ryaw) + float(yaw_j), roll=0.0),
                ))
                for _ in range(max(1, int(settle_ticks))):
                    fr = world.tick()
                    f_im = _drain_and_get(q_front, fr)
                    r_im = _drain_and_get(q_right, fr)

                f_bgr = A.image_to_bgr(f_im.raw_data)
                r_bgr = np.frombuffer(r_im.raw_data, dtype=np.uint8).reshape(r_im.height, r_im.width, 4)[:, :, :3].copy()
                name = f"{idx:06d}.jpg"
                cv2.imwrite(os.path.join(front_dir, name), f_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])
                cv2.imwrite(os.path.join(right_dir, name), r_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])

                row = dict(n=idx, s=float(s_front), d=float(d_lat), stop_id=sid, gt_d=gd, weather=weather)
                lf.write(json.dumps(row, ensure_ascii=False) + "\n")

                if (idx + 1) % 200 == 0 or (idx + 1) == len(plan):
                    dt_el = max(0.1, time.time() - t0)
                    print(f"  [{weather}] {idx + 1}/{len(plan)} frames ({(idx + 1) / dt_el:.1f} fr/s)", flush=True)

        print(f"COLLECT_NATIVE_DONE weather={weather} frames={len(plan)} night={night_on} wall_s={time.time() - t0:.1f} out={out_dir}", flush=True)
        return dict(weather=weather, frames=len(plan), night_lights=bool(night_on), out_dir=out_dir)
    finally:
        for s_ in sensors:
            try:
                s_.stop()
            except Exception:
                pass
        if sensors or actors:
            try:
                client.apply_batch([carla.command.DestroyActor(a) for a in sensors + actors])
                world.tick()
            except Exception:
                pass
        try:
            world.apply_settings(orig_settings)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Collect dual-camera native bus-stop dataset along route9")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--weather", default="ClearNoon")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--step_m", type=float, default=0.75)
    ap.add_argument("--reps_per_d", type=int, default=2)
    ap.add_argument("--neg_step", type=float, default=NEG_STEP_M)
    ap.add_argument("--max_frames", type=int, default=0)
    ap.add_argument("--settle_ticks", type=int, default=2)
    a = ap.parse_args()
    collect(
        host=a.host, port=a.port, weather=a.weather, out_dir=a.out, seed=a.seed,
        step_m=a.step_m, reps_per_d=a.reps_per_d, neg_step=a.neg_step,
        max_frames=a.max_frames, settle_ticks=a.settle_ticks,
    )


if __name__ == "__main__":
    main()
