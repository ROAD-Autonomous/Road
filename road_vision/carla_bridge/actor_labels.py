"""HYBRID2 --rec_actors: per-frame 2D boxes of vehicles, walkers and traffic lights from the CARLA ground truth
(harness / training data only; road_vision/ never imports this file). CARLA 미검증: written and tested against
tests/fake_carla.py and synthetic projections only.

Geometry
  - CARLA (UE4) frame: x forward, y right, z up, left-handed; Transform matrix = carla.Transform.get_matrix().
  - Camera frame -> OpenCV pinhole: u right = y_cam, v down = -z_cam, depth = x_cam; f = W / (2 tan(HFOV / 2)).
  - A box = the 8 corners of the actor's bounding box (actor.bounding_box is relative to the actor; a traffic light's
    get_light_boxes() are already in world coordinates), projected, clipped to the image. Corners behind the camera
    are dropped; a box with fewer than 1 corner in front is not emitted.
Visibility (vis, 0-1, or None)
  - inst: pixels of the instance-segmentation image inside the box whose instance id (G + 256 B) equals the actor id
    (low 16 bits), divided by the box area. CARLA 0.9.14+ documents the instance id in G/B; that it equals the actor id
    is NOT verified here (vis_src says which rule produced the value).
  - sem: fallback when no instance pixel matches: share of box pixels whose semantic tag (R channel) is the class's tag.
  - None: no segmentation image this frame.
Each object: cls (vehicle / person / traffic_light), id (CARLA actor id = track id), type_id, bbox [x1, y1, x2, y2]
(pixels, clipped), trunc (share of the projected box outside the image), dist (m, camera to box centre), vis, vis_src;
traffic lights also: state (Red / Yellow / Green / Off / Unknown), ego_lane (the light controls the ego's lane), box_i
(index of the light box inside the light actor)."""
import math
import numpy as np

MAX_DIST = {"vehicle": 80.0, "person": 50.0, "traffic_light": 80.0}
MIN_PX = 2.0                     # boxes thinner than this (after clipping) are not emitted
# CARLA 0.9.14+ semantic tags (R channel of the semantic / instance cameras)
SEM_TAGS = {"vehicle": (14, 15, 16, 17, 18, 19), "person": (12, 13), "traffic_light": (7,)}
TL_EGO_LOOK = 60.0               # m: affected-lane waypoints ahead of the ego within this distance count as 'ego lane'


def tf_matrix(loc, rot):
    """carla.Transform.get_matrix() (4x4, UE4 left-handed, degrees)."""
    cy, sy = math.cos(math.radians(rot.yaw)), math.sin(math.radians(rot.yaw))
    cr, sr = math.cos(math.radians(rot.roll)), math.sin(math.radians(rot.roll))
    cp, sp = math.cos(math.radians(rot.pitch)), math.sin(math.radians(rot.pitch))
    return np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, loc.x],
                     [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, loc.y],
                     [sp, -cp * sr, cp * cr, loc.z],
                     [0.0, 0.0, 0.0, 1.0]])


def intrinsics(w, h, fov_deg):
    f = w / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]])


def bbox_corners(bb, parent_m=None):
    """8 world corners (8x3) of a carla.BoundingBox; parent_m = actor transform matrix (None: bb is in world)."""
    e, l = bb.extent, bb.location
    rot = getattr(bb, "rotation", None)
    sx = np.array([1, 1, 1, 1, -1, -1, -1, -1]) * e.x
    sy = np.array([1, -1, 1, -1, 1, -1, 1, -1]) * e.y
    sz = np.array([1, 1, -1, -1, 1, 1, -1, -1]) * e.z
    P = np.stack([sx, sy, sz, np.ones(8)])
    if rot is not None and (rot.yaw or rot.pitch or rot.roll):
        M = tf_matrix(l, rot)
    else:
        M = np.eye(4); M[:3, 3] = (l.x, l.y, l.z)
    W = (parent_m if parent_m is not None else np.eye(4)) @ M @ P
    return W[:3].T


def project(corners, cam_m, K, w, h):
    """World corners -> (bbox [x1, y1, x2, y2] clipped, trunc 0-1, depth of the centre) or None (behind / off image)."""
    inv = np.linalg.inv(cam_m)
    pc = (inv @ np.c_[corners, np.ones(len(corners))].T)[:3]          # camera frame x fwd, y right, z up
    front = pc[0] > 0.1
    if not front.any():
        return None
    cv = np.stack([pc[1], -pc[2], pc[0]])[:, front]
    uv = (K @ cv)[:2] / cv[2]
    x1, y1, x2, y2 = uv[0].min(), uv[1].min(), uv[0].max(), uv[1].max()
    area = max((x2 - x1) * (y2 - y1), 1e-6)
    cx1, cy1, cx2, cy2 = max(x1, 0.0), max(y1, 0.0), min(x2, w - 1.0), min(y2, h - 1.0)
    if cx2 - cx1 < MIN_PX or cy2 - cy1 < MIN_PX:
        return None
    trunc = 1.0 - (cx2 - cx1) * (cy2 - cy1) / area
    if not front.all():
        trunc = max(trunc, 1.0 - front.mean())
    return [round(float(cx1), 1), round(float(cy1), 1), round(float(cx2), 1), round(float(cy2), 1)], round(float(trunc), 3), float(pc[0].mean())


def decode_inst(bgra):
    """Instance camera raw (H x W x 4 BGRA) -> (semantic tag H x W, instance id H x W)."""
    a = np.asarray(bgra)
    return a[..., 2].astype(np.int32), a[..., 1].astype(np.int32) + 256 * a[..., 0].astype(np.int32)


def visibility(box, cls, actor_id, tags=None, ids=None):
    """(vis, vis_src): see the module doc."""
    if tags is None:
        return None, None
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    t = tags[y1:y2 + 1, x1:x2 + 1]
    if t.size == 0:
        return 0.0, "sem"
    if ids is not None:
        n = int((ids[y1:y2 + 1, x1:x2 + 1] == (actor_id & 0xFFFF)).sum())
        if n > 0:
            return round(n / t.size, 3), "inst"
    return round(float(np.isin(t, SEM_TAGS[cls]).sum()) / t.size, 3), "sem"


def cls_of(type_id):
    if type_id.startswith("vehicle."):
        return "vehicle"
    if type_id.startswith("walker.pedestrian"):
        return "person"
    if type_id.startswith("traffic.traffic_light"):
        return "traffic_light"
    return None


def light_state(tl):
    try:
        return str(tl.get_state()).split(".")[-1]
    except Exception:
        return "Unknown"


def ego_lane_light_ids(world, ego, cmap, carla):
    """Ids of traffic lights that control the ego's lane: the light CARLA reports for the ego (is_at_traffic_light) plus
    any light whose affected-lane waypoints lie on the ego's road / lane within TL_EGO_LOOK m ahead."""
    out = set()
    try:
        if ego.is_at_traffic_light():
            out.add(ego.get_traffic_light().id)
    except Exception:
        pass
    try:
        tf = ego.get_transform()
        wp = cmap.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        keys, d, w = set(), 0.0, wp
        while w is not None and d <= TL_EGO_LOOK:
            keys.add((w.road_id, w.lane_id)); nx = w.next(2.0); d += 2.0
            w = nx[0] if nx else None
        for tl in world.get_actors().filter("traffic.traffic_light*"):
            try:
                if any((a.road_id, a.lane_id) in keys for a in tl.get_affected_lane_waypoints()):
                    out.add(tl.id)
            except Exception:
                continue
    except Exception:
        pass
    return out


def frame_objects(world, ego, cam_m, K, w, h, cmap=None, carla=None, tags=None, ids=None):
    """All labelled objects of one frame (list of dicts, see the module doc). cam_m: camera world matrix at capture."""
    cam_xyz = cam_m[:3, 3]
    objs = []
    ego_tl = ego_lane_light_ids(world, ego, cmap, carla) if (cmap is not None and carla is not None) else set()
    acts = list(world.get_actors().filter("vehicle.*")) + list(world.get_actors().filter("walker.pedestrian.*"))
    for a in acts:
        if a.id == ego.id:
            continue
        cls = cls_of(a.type_id)
        if cls is None:
            continue
        atf = a.get_transform()
        if math.dist((atf.location.x, atf.location.y, atf.location.z), cam_xyz) > MAX_DIST[cls] + 10.0:
            continue
        pr = project(bbox_corners(a.bounding_box, tf_matrix(atf.location, atf.rotation)), cam_m, K, w, h)
        if pr is None:
            continue
        box, trunc, _ = pr
        c = bbox_corners(a.bounding_box, tf_matrix(atf.location, atf.rotation)).mean(0)
        dist = float(np.linalg.norm(c - cam_xyz))
        if dist > MAX_DIST[cls]:
            continue
        vis, src = visibility(box, cls, a.id, tags, ids)
        objs.append(dict(cls=cls, id=a.id, type_id=a.type_id, bbox=box, trunc=trunc, dist=round(dist, 2), vis=vis, vis_src=src))
    for tl in world.get_actors().filter("traffic.traffic_light*"):
        try:
            boxes = tl.get_light_boxes()
        except Exception:
            boxes = []
        st = light_state(tl)
        for i, bb in enumerate(boxes):
            cr = bbox_corners(bb, None)
            dist = float(np.linalg.norm(cr.mean(0) - cam_xyz))
            if dist > MAX_DIST["traffic_light"]:
                continue
            pr = project(cr, cam_m, K, w, h)
            if pr is None:
                continue
            box, trunc, _ = pr
            vis, src = visibility(box, "traffic_light", tl.id, tags, ids)
            objs.append(dict(cls="traffic_light", id=tl.id, type_id=tl.type_id, bbox=box, trunc=trunc, dist=round(dist, 2),
                             vis=vis, vis_src=src, state=st, ego_lane=tl.id in ego_tl, box_i=i))
    return objs
