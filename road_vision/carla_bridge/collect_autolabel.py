"""R7DL draft (NOT RUN on the box: no CARLA here). CARLA 0.9.15 auto-labelling for later YOLO fine-tuning.

Records front-camera RGB (640x360, FOV 90, 3.0 m high = same intrinsics/mount as road_vision/config.py) plus ground-truth
2D boxes of CARLA vehicles and walkers, projected from actor 3D boxes with the official 0.9.15 bounding-box tutorial math
(https://carla.readthedocs.io/en/0.9.15/tuto_G_bounding_boxes/). Occluded actors are dropped with a depth camera check.
Output (Ultralytics YOLO format, COCO class ids so the pretrained head is reused):
  OUT/images/000123.png, OUT/labels/000123.txt  ("cls cx cy w h", normalised), OUT/meta.jsonl (actor id, type, distance m,
  ego speed, weather) -> also usable as range ground truth for Z = f*H/(y_b - y_h).
Classes: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus, 7 truck.
Usage (Windows, CARLA server already running; R8-27: moved to carla_bridge/ so the folder does not shadow the carla module):
  .\\.venv310\\Scripts\\python.exe .\\collect_autolabel.py --map Town10HD_Opt --frames 600 --every 5 --out .\\autolabel_out
"""
import argparse, json, math, os, queue, random, sys, time
import numpy as np
import cv2
import carla
from carla_bridge import textio as T

W, H, FOV = 640, 360, 90.0
CAM_Z, CAM_X = 3.0, 2.0          # m above ground, m ahead of the ego origin (bus: near the windscreen)
CLS = {"car": 2, "van": 2, "truck": 7, "bus": 5, "motorcycle": 3, "bicycle": 1}
WEATHERS = ["ClearNoon", "CloudyNoon", "WetNoon", "HardRainNoon", "ClearSunset", "WetCloudySunset", "ClearNight"]

def build_projection_matrix(w, h, fov):
    f = w / (2.0 * math.tan(fov * math.pi / 360.0))
    K = np.identity(3); K[0, 0] = K[1, 1] = f; K[0, 2] = w / 2.0; K[1, 2] = h / 2.0
    return K

def project(loc, K, w2c):
    p = w2c @ np.array([loc.x, loc.y, loc.z, 1.0])
    p = np.array([p[1], -p[2], p[0]])          # UE4 (x fwd, y right, z up) -> camera (x right, y down, z fwd)
    if p[2] <= 0.1:
        return None, p[2]
    q = K @ p
    return (q[0] / q[2], q[1] / q[2]), p[2]

def vehicle_class(bp_or_actor):
    t = bp_or_actor.attributes.get("base_type", "").lower() if hasattr(bp_or_actor, "attributes") else ""
    if t in CLS:
        return CLS[t]
    wheels = int(bp_or_actor.attributes.get("number_of_wheels", "4")) if hasattr(bp_or_actor, "attributes") else 4
    return 3 if wheels == 2 else 2

def box_2d(actor, K, w2c):
    verts = actor.bounding_box.get_world_vertices(actor.get_transform())
    pts, depths = [], []
    for v in verts:
        uv, z = project(v, K, w2c)
        if uv is None:
            return None, None
        pts.append(uv); depths.append(z)
    pts = np.array(pts)
    x0, y0 = pts.min(0); x1, y1 = pts.max(0)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W - 1, x1), min(H - 1, y1)
    if x1 - x0 < 4 or y1 - y0 < 6:
        return None, None
    return (x0, y0, x1, y1), (min(depths), max(depths))

def visible(depth_m, box, zr, min_frac=0.15, tol=1.5):
    """Fraction of depth pixels inside the box that lie within the actor's own depth range (not hidden behind others)."""
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    patch = depth_m[y0:y1 + 1, x0:x1 + 1]
    if patch.size == 0:
        return False
    return float(((patch >= zr[0] - tol) & (patch <= zr[1] + tol)).mean()) >= min_frac

def depth_to_m(img):
    a = np.frombuffer(img.raw_data, np.uint8).reshape(H, W, 4).astype(np.float32)   # BGRA
    return (a[..., 2] + a[..., 1] * 256.0 + a[..., 0] * 65536.0) / (256.0 ** 3 - 1) * 1000.0

def main():
    T.utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1"); ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--map", default="Town10HD_Opt"); ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--every", type=int, default=5, help="save every N ticks (20 Hz)")
    ap.add_argument("--vehicles", type=int, default=40); ap.add_argument("--walkers", type=int, default=60)
    ap.add_argument("--max_dist", type=float, default=60.0); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="autolabel_out")
    ap.add_argument("--keep_empty", action="store_true", help="R8-27: also save frames without labels (consecutive clips for "
                    "the temporal blob pipeline in carla_bridge/det_compare.py)")
    a = ap.parse_args()
    random.seed(a.seed)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True); os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    client = carla.Client(a.host, a.port); client.set_timeout(30.0)
    world = client.get_world()
    if not world.get_map().name.endswith(a.map):
        world = client.load_world(a.map)
    orig = world.get_settings()
    s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = 0.05
    world.apply_settings(s)
    tm = client.get_trafficmanager(8000); tm.set_synchronous_mode(True); tm.set_random_device_seed(a.seed)
    bpl = world.get_blueprint_library()
    actors, walkers, controllers, sensors = [], [], [], []
    try:
        spawns = world.get_map().get_spawn_points(); random.shuffle(spawns)
        ego_bp = (bpl.filter("vehicle.mitsubishi.fusorosa") or bpl.filter("vehicle.*"))[0]   # bus if available in 0.9.15
        ego = world.spawn_actor(ego_bp, spawns[0]); actors.append(ego); ego.set_autopilot(True, tm.get_port())
        vbps = [b for b in bpl.filter("vehicle.*")]
        for sp in spawns[1:a.vehicles + 1]:
            v = world.try_spawn_actor(random.choice(vbps), sp)
            if v:
                v.set_autopilot(True, tm.get_port()); actors.append(v)
        wbps = bpl.filter("walker.pedestrian.*"); cbp = bpl.find("controller.ai.walker")
        for _ in range(a.walkers):
            loc = world.get_random_location_from_navigation()
            if loc is None:
                continue
            w = world.try_spawn_actor(random.choice(wbps), carla.Transform(loc))
            if w:
                walkers.append(w)
        world.tick()
        for w in walkers:
            c = world.spawn_actor(cbp, carla.Transform(), w); controllers.append(c)
        world.tick()
        for c in controllers:
            c.start(); c.go_to_location(world.get_random_location_from_navigation()); c.set_max_speed(1.0 + random.random())
        cam_x = max(CAM_X, ego.bounding_box.extent.x)        # R8-27: front bumper (camera inside a bus body sees the bus)
        cam_tf = carla.Transform(carla.Location(x=cam_x, z=CAM_Z))
        rgb_bp = bpl.find("sensor.camera.rgb"); dep_bp = bpl.find("sensor.camera.depth")
        for bp in (rgb_bp, dep_bp):
            bp.set_attribute("image_size_x", str(W)); bp.set_attribute("image_size_y", str(H)); bp.set_attribute("fov", str(FOV))
        cam = world.spawn_actor(rgb_bp, cam_tf, attach_to=ego); dep = world.spawn_actor(dep_bp, cam_tf, attach_to=ego)
        sensors += [cam, dep]
        q_rgb, q_dep = queue.Queue(), queue.Queue()
        cam.listen(q_rgb.put); dep.listen(q_dep.put)
        K = build_projection_matrix(W, H, FOV)
        meta = open(os.path.join(a.out, "meta.jsonl"), "a", encoding="utf-8")
        saved, tick = 0, 0
        while saved < a.frames:
            if tick % 400 == 0:
                wname = WEATHERS[(tick // 400) % len(WEATHERS)]
                world.set_weather(getattr(carla.WeatherParameters, wname))
            frame = world.tick(); tick += 1
            im = q_rgb.get(timeout=10.0); dm = q_dep.get(timeout=10.0)
            while im.frame < frame: im = q_rgb.get(timeout=10.0)
            while dm.frame < frame: dm = q_dep.get(timeout=10.0)
            if tick % a.every:
                continue
            w2c = np.array(cam.get_transform().get_inverse_matrix())
            depth = depth_to_m(dm); ego_loc = ego.get_location()
            lines, objs = [], []
            for act in list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.pedestrian.*")):
                if act.id == ego.id or act.get_location().distance(ego_loc) > a.max_dist:
                    continue
                box, zr = box_2d(act, K, w2c)
                if box is None or not visible(depth, box, zr):
                    continue
                c = 0 if act.type_id.startswith("walker") else vehicle_class(act)
                x0, y0, x1, y1 = box
                lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                objs.append(dict(id=act.id, type=act.type_id, cls=c, box=[round(v, 1) for v in box], z_cam_m=round(zr[0], 2)))
            if not lines and not a.keep_empty:
                continue
            name = f"{saved:06d}"
            arr = np.frombuffer(im.raw_data, np.uint8).reshape(H, W, 4)[..., :3]
            cv2.imwrite(os.path.join(a.out, "images", name + ".png"), arr)
            T.write_text(os.path.join(a.out, "labels", name + ".txt"), "\n".join(lines) + ("\n" if lines else ""))
            v = ego.get_velocity()
            meta.write(T.dumps(dict(img=name, frame=frame, ego_speed=round(math.hypot(v.x, v.y), 2),
                                       weather=WEATHERS[((tick - 1) // 400) % len(WEATHERS)], objects=objs)) + "\n")
            saved += 1
            if saved % 50 == 0:
                print(f"saved {saved}/{a.frames}", flush=True)
        meta.close()
    finally:
        for c in controllers:
            try: c.stop()
            except Exception: pass
        for x in sensors:
            try: x.stop()
            except Exception: pass
        client.apply_batch([carla.command.DestroyActor(x) for x in sensors + controllers + walkers + actors])
        tm.set_synchronous_mode(False); world.apply_settings(orig)
        print("done:", a.out)

if __name__ == "__main__":
    main()
