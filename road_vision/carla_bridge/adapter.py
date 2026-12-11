"""R8-27 CARLA adapter (CARLA 미검증: written and unit-tested on the box with a mocked carla module only).
Pure math between CARLA 0.9.15 and the existing road_vision loop, so it can be tested without a CARLA server:
  - camera blueprint attributes and mount from road_vision/config.py (640x360, HFOV from F, 3.0 m high, front bumper)
  - carla.Image BGRA bytes -> BGR uint8 array (the sim renderer and the pipeline use OpenCV BGR)
  - planner output (front-wheel angle rad, left +; accel m/s^2) -> carla.VehicleControl (throttle, brake, steer right +)
  - RouteFrame: lane-centre polyline in CARLA world coords (x fwd, y right, left-handed) <-> (s, d) with d left +, the
    same (s, d) convention as the sim road, so sim scenario objects (Car / Ped / Rider) can be replayed kinematically."""
import math
import numpy as np
from road_vision import config as C
from carla_bridge import config as K
from carla_bridge.config import A_THR_MAX, A_BRK_MAX, COAST_BAND, MAX_STEER_DEG_DEFAULT

def camera_hfov_deg():
    return K.HFOV_DEG

def focal_from_fov(width, fov_deg):
    """CARLA pinhole: f = W / (2 tan(FOV/2)), FOV horizontal, square pixels."""
    return width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))

def camera_attributes():
    """sensor.camera.rgb attributes (strings, as CARLA blueprints want them); sensor_tick = controller period."""
    return {"image_size_x": str(C.IMG_W), "image_size_y": str(C.IMG_H), "fov": f"{camera_hfov_deg():.3f}",
            "sensor_tick": K.SENSOR_TICK}

def camera_mount(ego_extent_x, ego_extent_z=0.0, ego_center_z=0.0):
    """Camera location relative to the ego actor origin: at the front bumper (x = bbox extent), CAM_H above the ground.
    The actor origin of CARLA vehicles is near the ground plane, so z = CAM_H - origin height (bbox centre z - extent z)."""
    origin_h = K.ORIGIN_H if K.ORIGIN_H is not None else max(0.0, ego_center_z - ego_extent_z)
    return dict(x=float(ego_extent_x), y=0.0, z=float(C.CAM_H - origin_h), pitch=K.CAM_PITCH_DEG, yaw=0.0, roll=0.0)

def carla_pitch_deg(sim_pitch_rad):
    """sim pitch (rad, + nose down) -> CARLA Rotation.pitch (deg, + nose up)."""
    return K.PITCH_SIGN_SIM_TO_CARLA * math.degrees(sim_pitch_rad)

def pitch_warp(bgr, sim_pitch_rad):
    """Re-render a pure camera pitch exactly by the rotation homography H = K R K^-1 (no CARLA transform involved).
    Sim pitch + = nose down -> scene moves UP in the image (horizon row CY - F tan(pitch), as sim/world.py)."""
    import cv2
    if sim_pitch_rad == 0.0:
        return bgr
    Km = np.array([[C.F, 0, C.CX], [0, C.F, C.CY], [0, 0, 1.0]])
    c, s_ = math.cos(sim_pitch_rad), math.sin(sim_pitch_rad)
    R = np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])        # camera axes x right, y down, z fwd; nose down about +x
    H = Km @ R @ np.linalg.inv(Km)
    return cv2.warpPerspective(bgr, H, (bgr.shape[1], bgr.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def image_to_bgr(raw, width=C.IMG_W, height=C.IMG_H):
    """carla.Image.raw_data (BGRA, row-major) -> contiguous BGR uint8 (H, W, 3)."""
    a = np.frombuffer(raw, dtype=np.uint8)
    if a.size != width * height * 4:
        raise ValueError(f"raw size {a.size} != {width}x{height}x4")
    return np.ascontiguousarray(a.reshape(height, width, 4)[..., :3])

def speed(vx, vy, vz=0.0):
    return math.sqrt(vx * vx + vy * vy + vz * vz)

def control_from_cmd(steer_rad, accel, max_steer_deg=MAX_STEER_DEG_DEFAULT, v=None):
    """Planner command -> (throttle, brake, steer) in CARLA units. Sim steer is a front-wheel angle with left positive;
    CARLA steer is normalised to the wheel's max steer angle with right positive. Holding still: full brake at v < 0.05."""
    if K.WHEELBASE_EFF:                                  # same curvature on the CARLA bus: tan(d_c) = L_eff / L_sim * tan(d)
        steer_rad = math.atan(K.WHEELBASE_EFF / C.WHEELBASE * math.tan(steer_rad))
    st = float(np.clip(K.STEER_SIGN_SIM_TO_CARLA * steer_rad / math.radians(max_steer_deg), -1.0, 1.0))
    if accel >= COAST_BAND:
        return pedal_for(accel, K.THR_MAP), 0.0, st
    if accel <= -COAST_BAND:
        return 0.0, pedal_for(-accel, K.BRK_MAP), st
    if v is not None and v < K.HOLD_V and accel <= 0.0:
        return 0.0, 1.0, st
    return 0.0, 0.0, st

class StaticContact:
    """R17 scorer (CARLA_OPTS static_contact): contact with static map meshes (curbs, planters, poles), which
    sensor.other.collision does not report (CARLA R17 route_ppt t 71 s: v 8.78 -> 0.17 m/s in 1 s at brake 0.24, then
    throttle 1.0 at v 0.04 m/s; route9 t 108-118 s; both collision=false). An event is
    (a) 'decel': the speed fell faster than DECEL m/s^2 over >= MIN_DT s inside the last WIN s while brake < BRAKE_MAX
        and the planner's commanded accel >= 0 all that time (R18: CARLA R18 decel events at ppt 7.95 / 20.5 / 47.25 s
        and route9 7.15 s were commanded occlusion / ped / stop brakes at brake 0.24; R17 used brake < 0.3 and a
        commanded-decel margin), or
    (b) 'blocked': throttle >= THR_MIN and v < V_BLOCK for > BLOCK_S s without a deliberate stop / hold.
    Consecutive frames of one kind make one event.
    R35: an event at t < T_LAUNCH s or before the bus first reached V_LAUNCH m/s is a launch artefact, not a contact
    (CARLA R32 segments: 'blocked' at t 2.0-2.25 s from a standing start in 5/20 bus-stop and 9/10 turn1 reps, the
    bus then drove on). It stays in `events` but is left out of `counted()` and flagged in `flags`."""
    DECEL, WIN, MIN_DT, BRAKE_MAX = 6.0, 1.0, 0.2, 0.05
    THR_MIN, V_BLOCK, BLOCK_S = 0.6, 0.1, 2.0
    T_LAUNCH, V_LAUNCH = 2.5, 1.0

    def __init__(self):
        self.hist, self.blk_t, self.events, self._on = [], 0.0, [], {"decel": False, "blocked": False}
        self.launched, self.flags = False, []

    def counted(self):
        """Events that count as contact (launch artefacts removed)."""
        return [e for e, ign in zip(self.events, self.flags) if not ign]

    def report(self):
        return [dict(t=a, kind=b, **({"ignored": "launch"} if ign else {})) for (a, b), ign in zip(self.events, self.flags)]

    def _set(self, kind, on, t):
        if on and not self._on[kind]:
            self.events.append((round(t, 2), kind))
            self.flags.append(t < self.T_LAUNCH or not self.launched)
        self._on[kind] = on

    def step(self, t, v, brake, throttle, dt, deliberate=False, accel=0.0):
        self.hist = [h for h in self.hist if t - h[0] <= self.WIN] + [(t, v, brake, accel)]
        self.launched = self.launched or v >= self.V_LAUNCH
        dec = False
        for t0, v0, _, _ in self.hist:
            if t - t0 < self.MIN_DT:
                continue
            w = [h for h in self.hist if h[0] >= t0]
            if ((v0 - v) / (t - t0) > self.DECEL and max(h[2] for h in w) < self.BRAKE_MAX
                    and min(h[3] for h in w) >= 0.0):
                dec = True
                break
        self._set("decel", dec, t)
        self.blk_t = self.blk_t + dt if (throttle >= self.THR_MIN and v < self.V_BLOCK and not deliberate) else 0.0
        self._set("blocked", self.blk_t > self.BLOCK_S, t)
        return self.events


def brake_reason(planner_src, accel_src, brake, accel):
    """R15: every frame with brake > 0 gets a reason (CARLA R14 route_ppt t 18.9 s, R15 route9 t 24-33.6 s: brake 1.0
    with reason '-'). planner_src = the planner's brake_src (set when accel < -0.5); accel_src = whatever bound the final
    accel (a planner source or 'stop_mgr'); 'hold(<src>)' = the adapter's standstill hold (v < HOLD_V, accel <= 0)."""
    if brake <= 0.0:
        return planner_src or ""
    if planner_src:
        return planner_src
    src = accel_src or "pid"
    return src if accel <= -COAST_BAND else f"hold({src})"

def pedal_for(a, table):
    """Inverse of a piecewise-linear [pedal, accel] table (accel increasing): pedal in [0, 1] giving |accel| a."""
    t = np.asarray(table, float)
    return float(np.clip(np.interp(a, t[:, 1], t[:, 0], right=t[-1, 0]), 0.0, 1.0))

def point_ahead(x, y, yaw_deg, dx):
    """World point dx metres ahead (+) / behind (-) of (x, y) along the heading yaw_deg (CARLA world frame)."""
    c, s_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return x + dx * c, y + dx * s_

def rear_axle_dx(phys, tf):
    """R10: rear axle position along the vehicle heading relative to the actor origin (m, + forward; < 0 for a bus).
    Wheel positions in 0.9.15 physics control are WORLD coordinates in cm. Rear wheels = those with max_steer_angle 0
    (fallback: wheels[2:]). None without wheels. The sim scores lateral error at the rear axle (eval/evaluator.py
    d_rear - EGO_D); carla_run must use the same point."""
    ws = [w for w in getattr(phys, "wheels", []) if abs(w.max_steer_angle) < 1e-6] or list(getattr(phys, "wheels", []))[2:]
    if not ws:
        return None
    mx = sum(w.position.x for w in ws) / (100.0 * len(ws)); my = sum(w.position.y for w in ws) / (100.0 * len(ws))
    c, s_ = math.cos(math.radians(tf.rotation.yaw)), math.sin(math.radians(tf.rotation.yaw))
    return (mx - tf.location.x) * c + (my - tf.location.y) * s_

class RouteFrame:
    """Polyline of lane-centre points (x, y, yaw_deg) in CARLA world coords, ~1 m apart. s = arc length from point 0,
    d = lateral offset, LEFT positive (CARLA right vector of yaw psi is (-sin psi, cos psi))."""
    def __init__(self, pts):
        p = np.asarray(pts, dtype=float)
        self.x, self.y, self.yaw = p[:, 0], p[:, 1], np.radians(p[:, 2])
        seg = np.hypot(np.diff(self.x), np.diff(self.y))
        self.s = np.r_[0.0, np.cumsum(seg)]
        self.length = float(self.s[-1])

    def project(self, x, y, hint=0):
        lo, hi = max(0, hint - 60), min(len(self.s), hint + 60) if hint else len(self.s)
        dx, dy = self.x[lo:hi] - x, self.y[lo:hi] - y
        i = lo + int(np.argmin(dx * dx + dy * dy))
        c, sn = math.cos(self.yaw[i]), math.sin(self.yaw[i])
        ex, ey = x - self.x[i], y - self.y[i]
        along = ex * c + ey * sn
        right = -ex * sn + ey * c
        return float(self.s[i] + along), float(-right), i

    def pose(self, s, d=0.0):
        """(x, y, yaw_deg) of the point at arc length s, d metres to the LEFT of the lane centre."""
        s = float(np.clip(s, 0.0, self.length))
        i = int(np.clip(np.searchsorted(self.s, s) - 1, 0, len(self.s) - 2))
        f = (s - self.s[i]) / max(self.s[i + 1] - self.s[i], 1e-6)
        x = self.x[i] + f * (self.x[i + 1] - self.x[i]); y = self.y[i] + f * (self.y[i + 1] - self.y[i])
        psi = self.yaw[i]
        rx, ry = -math.sin(psi), math.cos(psi)
        return x - d * rx, y - d * ry, math.degrees(psi)

class Driver:
    """Wraps road_vision.control.planner.Controller: BGR frame + ego speed -> (throttle, brake, steer, dbg, ctl_s)."""
    def __init__(self, controller, max_steer_deg=MAX_STEER_DEG_DEFAULT):
        self.ctl, self.max_steer_deg = controller, max_steer_deg

    def step(self, bgr, v, side=None):
        import time
        t0 = time.perf_counter()
        steer, accel = self.ctl.step(bgr, v) if side is None else self.ctl.step(bgr, v, side=side)
        dt = time.perf_counter() - t0
        th, br, st = control_from_cmd(steer, accel, self.max_steer_deg, v)
        return th, br, st, steer, accel, dt
