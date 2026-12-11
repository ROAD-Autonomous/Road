"""R33 raw frame recorder (harness only; plan 9stop_vision P0P1 item 2, appendix B labels). Training data only: the
GT labels here are CARLA map / actor values and must never reach the runtime (road_vision/ does not import this file;
tests/test_r33.py checks it). Layout per run:
  DIR/meta.json          map, weather, camera mount + jitter, commit hash, rec_hz, row / segment
  DIR/rgb/<n>.jpg        camera frame, JPEG quality 90
  DIR/seg/<n>.png        semantic segmentation class ids (CARLA raw tag in the red channel), when the sensor runs
  DIR/labels.jsonl       one JSON object per saved frame (fields LABEL_KEYS)
  DIR/inst/<n>.png       HYBRID2 (--rec_actors): instance segmentation, BGR = raw BGRA minus alpha (R tag, G + 256 B id)
  DIR/actors.jsonl       HYBRID2 (--rec_actors): {"n", "objs": [...]} per saved frame (carla_bridge/actor_labels.py)"""
import json, math, os, subprocess

LABEL_KEYS = ("n", "t", "route_s", "v", "e_cam_m", "e_rear_m", "psi_rad", "W_m", "lane_w_m", "mark_left", "mark_right",
              "in_junction", "junction_ahead_m", "tl_state", "next_stop", "next_stop_m", "ctl_junction", "cmd", "jt_opts")
EXPERT_KEYS = ("driver", "expert_steer", "expert_steer_rad", "expert_accel", "noise_steer")   # R34, --driver expert only
JPEG_Q = 90
JUNC_LOOK_M, JUNC_STEP_M = 60.0, 2.0


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def psi_left(route_yaw_deg, bus_yaw_deg):
    """Bus heading relative to the road, + = left. CARLA yaw is clockwise (left-handed frame): a bus pointing left of
    the road has a smaller yaw, so psi = route yaw - bus yaw."""
    return wrap(math.radians(route_yaw_deg - bus_yaw_deg))


def right_edge_W(wp, driving, max_m=20.0):
    """Ego lane centre -> right edge of the drivable road: half the lane plus every Driving lane to the right."""
    if wp is None:
        return None, None
    lw = float(wp.lane_width); W = lw / 2.0; r = wp.get_right_lane()
    while r is not None and r.lane_type == driving and W < max_m:
        W += float(r.lane_width); r = r.get_right_lane()
    return W, lw


def junction_opts(wp, lane_type, look=JUNC_LOOK_M, step=JUNC_STEP_M):
    """R34: open branches 'LSR'-subset of the next junction from the bus's road and direction (CARLA map, training /
    scoring label only), or None. Entry lanes of the junction whose predecessor is our road in our direction; each
    classed by the yaw change entry -> exit (|dh| < 30 deg = S; CARLA yaw: a left turn decreases it)."""
    if wp is None or wp.is_junction:
        return None
    d, w, prev = 0.0, wp, wp
    while d < look:
        nxt = w.next(step)
        if not nxt:
            return None
        prev, w = w, nxt[0]; d += step
        if w.is_junction:
            break
    else:
        return None
    try:
        pairs = w.get_junction().get_waypoints(lane_type)
    except Exception:
        return None
    out = set()
    for a, b in pairs:
        pa = a.previous(1.0)
        if not pa or pa[0].road_id != prev.road_id or pa[0].lane_id * prev.lane_id <= 0:
            continue
        dh = (b.transform.rotation.yaw - a.transform.rotation.yaw + 180.0) % 360.0 - 180.0
        out.add("S" if abs(dh) < 30 else ("L" if dh < 0 else "R"))
    return "".join(c for c in "LSR" if c in out) or None


def junction_ahead(wp, look=JUNC_LOOK_M, step=JUNC_STEP_M):
    """(in_junction, metres to the next junction along the lane or None within `look`)."""
    if wp is None:
        return None, None
    if wp.is_junction:
        return True, 0.0
    d, w = 0.0, wp
    while d < look:
        nxt = w.next(step)
        if not nxt:
            return False, None
        w = nxt[0]; d += step
        if w.is_junction:
            return False, d
    return False, None


def mark(m):
    try:
        return str(m.type).split(".")[-1]
    except Exception:
        return None


def git_hash(repo):
    try:
        return subprocess.run(["git", "-C", repo, "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except Exception:
        return None


class Recorder:
    def __init__(self, out_dir, rec_hz, meta, dt):
        self.dir, self.every = out_dir, max(1, int(round(1.0 / (rec_hz * dt))))
        os.makedirs(os.path.join(out_dir, "rgb"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "seg"), exist_ok=True)
        with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
            json.dump(dict(meta, rec_hz=rec_hz, every_n_ticks=self.every, label_keys=list(LABEL_KEYS)), fh, indent=1,
                      ensure_ascii=False)
        self.fh = open(os.path.join(out_dir, "labels.jsonl"), "a", encoding="utf-8")
        self.k = self.n = 0

    def due(self):
        """Call once per tick; True on the ticks to save."""
        d = self.k % self.every == 0
        self.k += 1
        return d

    def write(self, img_bgr, seg_ids, label, inst_bgra=None, objs=None):
        import cv2
        name = f"{self.n:06d}"
        cv2.imwrite(os.path.join(self.dir, "rgb", name + ".jpg"), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_Q])
        if seg_ids is not None:
            cv2.imwrite(os.path.join(self.dir, "seg", name + ".png"), seg_ids)
        if inst_bgra is not None:                                  # HYBRID2: lossless PNG, alpha dropped
            os.makedirs(os.path.join(self.dir, "inst"), exist_ok=True)
            cv2.imwrite(os.path.join(self.dir, "inst", name + ".png"), inst_bgra[:, :, :3])
        if objs is not None:                                       # HYBRID2: one line per saved frame, also when empty
            if getattr(self, "afh", None) is None:
                self.afh = open(os.path.join(self.dir, "actors.jsonl"), "a", encoding="utf-8")
            self.afh.write(json.dumps(dict(n=self.n, objs=objs), ensure_ascii=False) + "\n")
        row = {k: label.get(k) for k in LABEL_KEYS}
        row.update({k: label[k] for k in label if k not in row})      # R34: expert / xp_* keys when --driver expert
        row["n"] = self.n
        self.fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.n += 1

    def close(self):
        self.fh.close()
        if getattr(self, "afh", None) is not None:
            self.afh.close()


def label(carla, cmap, ego, tf_e, route, s_c, s_full, v, d_cam, d_rear, stops_ahead, ctl_junction, cmd, t, extra=None):
    """Appendix-B label dict from the CARLA map at the camera point (harness only)."""
    loc = tf_e.location
    wp = cmap.get_waypoint(carla.Location(x=loc.x, y=loc.y, z=loc.z), project_to_road=True,
                           lane_type=carla.LaneType.Driving)
    W, lw = right_edge_W(wp, carla.LaneType.Driving)
    inj, jd = junction_ahead(wp)
    try:
        tl = str(ego.get_traffic_light_state()).split(".")[-1] if ego.is_at_traffic_light() else "none"
    except Exception:
        tl = None
    nxt = stops_ahead[0] if stops_ahead else (None, None)
    return dict(t=round(t, 2), route_s=round(s_full, 2), v=round(v, 3), e_cam_m=round(d_cam, 3), e_rear_m=round(d_rear, 3),
                psi_rad=round(psi_left(route.pose(s_c)[2], tf_e.rotation.yaw), 4),
                W_m=None if W is None else round(W, 3), lane_w_m=None if lw is None else round(lw, 2),
                mark_left=mark(wp.left_lane_marking) if wp is not None else None,
                mark_right=mark(wp.right_lane_marking) if wp is not None else None,
                in_junction=inj, junction_ahead_m=jd, tl_state=tl, next_stop=nxt[0],
                next_stop_m=None if nxt[1] is None else round(nxt[1] - s_full, 1), ctl_junction=ctl_junction, cmd=cmd,
                jt_opts=junction_opts(wp, carla.LaneType.Driving),
                **(extra or {}))
