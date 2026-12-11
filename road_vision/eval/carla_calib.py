"""R8-28b CARLA calibration: measures the three adapter risks left open by the checklist and writes reports/carla/calib.json,
which carla_bridge/config.py loads (only PASS entries override; no file -> the built-in estimates).
CARLA 미검증: on the box this ran only against tests/fake_carla.py (deterministic fake physics with known truth) and was
import-checked against the real carla==0.9.15 wheel; it has never talked to a CARLA server.
  a) pedal maps: steady acceleration per throttle step and deceleration per brake step on a straight empty road
  b) effective wheelbase from low-speed turning: L = R tan(delta), R = v / yaw_rate, delta = steer * max_steer_angle
  c) vehicle origin height above the road (road z from the map waypoint, cross-checked with the bbox bottom) -> camera z
Usage: python -m eval.carla_calib [--host 127.0.0.1 --port 2000 --out reports/carla --timeout 300]"""
import argparse, json, math, os, statistics, sys, time
import numpy as np
from carla_bridge import config as K
from carla_bridge import textio as T
from road_vision import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THR_STEPS = (0.2, 0.4, 0.6, 0.8, 1.0)
BRK_STEPS = (0.2, 0.4, 0.6, 0.8, 1.0)
STEER_STEPS = (0.2, -0.3, 0.4)            # alternating sides; each run starts from the same straight start pose
V_BAND = (1.5, 8.0)                       # m/s band for the steady-acceleration fit
# R9 brake run: reach BRK_V0 by DRIVING (throttle), then brake. R8-28b teleported to 8 m/s with set_target_velocity;
# on the real CARLA bus every brake level 0.2-1.0 then left the 1-7 m/s band within 4 ticks (0.2 s, >= 30 m/s^2 apparent,
# i.e. independent of the brake pedal): the body velocity was set but the PhysX wheels were not spinning, so tyre slip
# stopped the bus. slope() needs >= 5 samples -> decel None for every level.
BRK_V0 = 10.0                             # m/s start speed, reached under throttle (no teleport)
BRK_RUNUP_T = 15.0                        # s max to reach BRK_V0 (0.2 m/s^2 throttle maps would not: run-up uses full throttle)
BRK_FLOOR = 0.5                           # m/s: samples below this (creep / stop) are not fitted
BRK_SKIP_T = 0.5                          # s after the brake is applied (pedal / brake-torque build-up) not fitted
BRK_T_MAX = 15.0                          # s window: a 0.7 m/s^2 light brake from 10 m/s still stops inside it
BRK_MIN_N = 5
BRK_FIT_VMIN = 3.0                        # R10 diagnostic: second fit over v >= 3 m/s only (excludes a near-stop snap)
TURN_V = 2.5                              # m/s for the turning test
# thr_max: the table's top accel must be physically possible for a road vehicle and not a fit artefact. Lower 0.3 m/s^2:
# below that a bus could not start on a 3 % grade (g * 0.03 = 0.29). Upper 8.0 m/s^2: tyre-road friction limit mu*g with
# mu ~ 0.8 (dry asphalt) = 7.8 m/s^2 -- no vehicle accelerates harder on its wheels, so more means a broken measurement.
# R8-28b's 4.0 was a "real city bus" guess (~1-2 m/s^2) and rejected the real CARLA fusorosa table (4.69 m/s^2 at 1.0):
# CARLA's bus is stronger than a real one, and the adapter must invert what CARLA actually does.
# brk_max (R11): CARLA-based, see carla_bridge/config.py BRK_MAX_SANE (the old 12.0 = mu*g rejected CARLA's real 16.3)
SANE = dict(thr_max=(0.3, 8.0), brk_max=K.BRK_MAX_SANE, wheelbase=(3.0, 9.0), origin_h=(-0.5, 1.5), bbox_bottom=(-0.3, 0.3))
ROUTE_M = 120.0

def slope(ts, vs):
    """Least-squares dv/dt."""
    if len(ts) < 5:
        return None
    return float(np.polyfit(np.asarray(ts), np.asarray(vs), 1)[0])

def monotone_map(points, a_default):
    """[[pedal, accel], ...] -> table starting at (0, 0) with strictly increasing accel (drops pedal steps that add nothing)."""
    out = [[0.0, 0.0]]
    for p, a in sorted(points):
        if a is not None and a > out[-1][1] + 0.02:
            out.append([round(float(p), 3), round(float(a), 3)])
    return out if len(out) >= 2 else [[0.0, 0.0], [1.0, a_default]]

def wheelbase_from_turn(v, yaw_rate_deg, steer, max_steer_deg):
    w = math.radians(abs(yaw_rate_deg))
    if w < 1e-3 or v < 0.3:
        return None
    return (v / w) * math.tan(math.radians(abs(steer) * max_steer_deg))

def in_range(x, r):
    return x is not None and r[0] <= x <= r[1]

class Calib:
    def __init__(self, carla, world, ego, start_tf, route_len, deadline):
        self.carla, self.world, self.ego, self.start_tf, self.route_len, self.deadline = carla, world, ego, start_tf, route_len, deadline
        self.hits = []

    def tick(self):
        if time.monotonic() > self.deadline:
            raise TimeoutError("calibration wall-clock timeout")
        self.world.tick(10.0)

    def state(self):
        tf = self.ego.get_transform(); v = self.ego.get_velocity()
        return tf, math.sqrt(v.x * v.x + v.y * v.y + v.z * v.z)

    def reset(self, v0=0.0):
        c, st = self.carla, self.start_tf
        self.ego.apply_control(c.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
        self.ego.set_transform(c.Transform(c.Location(x=st.location.x, y=st.location.y, z=st.location.z),
                                           c.Rotation(pitch=st.rotation.pitch, yaw=st.rotation.yaw, roll=st.rotation.roll)))
        self.ego.set_target_velocity(c.Vector3D(0.0, 0.0, 0.0))
        for _ in range(20):                                      # 1 s settle on the ground
            self.tick()
        if v0 > 0:
            yaw = math.radians(self.ego.get_transform().rotation.yaw)
            self.ego.apply_control(c.VehicleControl(throttle=0.0, brake=0.0, steer=0.0))
            self.ego.set_target_velocity(c.Vector3D(v0 * math.cos(yaw), v0 * math.sin(yaw), 0.0))
            self.tick()
        self.hits.clear()

    def dist_from_start(self, tf):
        return tf.location.distance(self.start_tf.location)

    def throttle_run(self, th, t_max=8.0):
        self.reset()
        ts, vs, t = [], [], 0.0
        while t < t_max:
            self.ego.apply_control(self.carla.VehicleControl(throttle=th, brake=0.0, steer=0.0)); self.tick(); t += K.FIXED_DT
            tf, v = self.state()
            if t > 0.5 and V_BAND[0] <= v <= V_BAND[1]:
                ts.append(t); vs.append(v)
            if v > V_BAND[1] + 1.0 or self.dist_from_start(tf) > self.route_len - 20.0 or self.hits:
                break
        return slope(ts, vs), len(ts)

    def runup(self, v_target, t_max=BRK_RUNUP_T):
        """Drive from standstill to v_target under full throttle (wheels spin up with the body: no tyre slip).
        Returns (t, v) at the end, or None if v_target is not reached (timeout, route end, collision)."""
        self.reset()
        t = 0.0
        while t < t_max:
            self.ego.apply_control(self.carla.VehicleControl(throttle=1.0, brake=0.0, steer=0.0)); self.tick(); t += K.FIXED_DT
            tf, v = self.state()
            if v >= v_target:
                return t, v
            if self.dist_from_start(tf) > self.route_len - 20.0 or self.hits:
                return None
        return None

    def brake_run(self, br, t_max=BRK_T_MAX):
        """Brake from BRK_V0 (reached by driving). Fit dv/dt over the samples before the stop: from BRK_SKIP_T after the
        pedal down to the BRK_FLOOR speed. Returns (decel m/s^2 or None, n samples fitted, start speed or None)."""
        r = self.runup(BRK_V0)
        if r is None:
            return None, 0, None
        v_start = r[1]
        ts, vs, t, allts, allvs = [], [], 0.0, [], []
        while t < t_max:
            self.ego.apply_control(self.carla.VehicleControl(throttle=0.0, brake=br, steer=0.0)); self.tick(); t += K.FIXED_DT
            tf, v = self.state()
            if v < BRK_FLOOR or self.hits:
                break
            allts.append(t); allvs.append(v)
            if t >= BRK_SKIP_T:
                ts.append(t); vs.append(v)
            if self.dist_from_start(tf) > self.route_len - 5.0:        # straight route ends: fit what was seen so far
                break
        self.last_trace = [[round(a, 3), round(b, 3)] for a, b in zip(allts, allvs)]   # R10: v(t) for the report
        hi = [(a, b) for a, b in zip(allts, allvs) if b >= BRK_FIT_VMIN and a >= BRK_SKIP_T]   # R10/R11: v >= 3 m/s, after the build-up
        self.last_decel_hi = None if len(hi) < 3 else -float(np.polyfit(*np.array(hi).T, 1)[0])
        if len(ts) < BRK_MIN_N:                                           # hard brake: stopped soon after the pedal; use all
            ts, vs = allts, allvs
        s = slope(ts, vs)
        return (None if s is None else -s), len(ts), v_start
    def turn_run(self, steer, max_steer_deg, t_settle=1.0, t_meas=1.5):
        self.reset(TURN_V)
        t, yaws, vs = 0.0, [], []
        while t < t_settle + t_meas:
            _, v = self.state()
            th = float(np.clip(0.35 + 0.4 * (TURN_V - v), 0.0, 1.0)); br = 0.3 if v > TURN_V + 0.5 else 0.0
            self.ego.apply_control(self.carla.VehicleControl(throttle=th if br == 0 else 0.0, brake=br, steer=steer)); self.tick(); t += K.FIXED_DT
            tf, v = self.state()
            if t > t_settle:
                yaws.append(tf.rotation.yaw); vs.append(v)
            if self.hits:
                return None, None
        if len(yaws) < 5:
            return None, None
        dy = np.diff(np.unwrap(np.radians(yaws)))
        rate = math.degrees(float(np.sum(dy))) / (K.FIXED_DT * len(dy))
        return wheelbase_from_turn(statistics.mean(vs), rate, steer, max_steer_deg), rate

def measure(carla, world, ego, start_tf, route_len, timeout_s=300.0):
    """Runs a), b), c); returns the calib dict (each entry: value, status PASS/WARN, detail, sanity range)."""
    cal = Calib(carla, world, ego, start_tf, route_len, time.monotonic() + timeout_s)
    col = world.spawn_actor(world.get_blueprint_library().find("sensor.other.collision"), carla.Transform(), attach_to=ego)
    col.listen(lambda e: cal.hits.append(e.other_actor.type_id))
    out = {}
    def put(key, value, ok, detail, rng):
        out[key] = dict(value=value, status="PASS" if ok else "WARN", detail=detail, sanity=rng)
        print(f"[{'PASS' if ok else 'WARN'}] {key}: {detail} (정상 범위 {rng})", flush=True)
    try:
        # c) origin height: settle on the road at the start, compare origin z with the road surface z of the map
        cal.reset()
        tf, _ = cal.state()
        road_z = world.get_map().get_waypoint(tf.location).transform.location.z
        bb = ego.bounding_box
        origin_h = tf.location.z - road_z
        bottom_h = origin_h + bb.location.z - bb.extent.z
        cam_z = C.CAM_H - origin_h
        ok = in_range(origin_h, SANE["origin_h"]) and in_range(bottom_h, SANE["bbox_bottom"])
        put("origin_h", round(origin_h, 3), ok, f"원점 z − 도로 z = {origin_h:.3f} m, bbox 바닥 {bottom_h:+.3f} m, "
            f"카메라 마운트 z = CAM_H {C.CAM_H} − {origin_h:.3f} = {cam_z:.3f} m", SANE["origin_h"])
        # a) pedal maps
        thr = []
        for th in THR_STEPS:
            a, n = cal.throttle_run(th); thr.append([th, a])
            print(f"  throttle {th:.1f}: a = {a if a is None else round(a, 3)} m/s^2 ({n} samples, {V_BAND[0]}–{V_BAND[1]} m/s)", flush=True)
        tmap = monotone_map(thr, K.A_THR_MAX)
        put("thr_map", tmap, in_range(tmap[-1][1], SANE["thr_max"]) and len(tmap) >= 3,
            f"throttle→가속 표 {tmap} (최대 {tmap[-1][1]} m/s², 기본 추정 {K.A_THR_MAX})", SANE["thr_max"])
        brk, brk_diag = [], []
        for br in BRK_STEPS:
            d, n, v_start = cal.brake_run(br)
            dh = getattr(cal, "last_decel_hi", None)
            brk.append([br, dh if dh is not None else d])               # R11: the table uses the v >= 3 m/s fit when it exists
            print(f"  brake {br:.1f}: decel = {d if d is None else round(d, 3)} m/s^2 ({n} samples, "
                  f"start {v_start if v_start is None else round(v_start, 2)} m/s, floor {BRK_FLOOR} m/s); "
                  f"v>={BRK_FIT_VMIN} m/s only: {dh if dh is None else round(dh, 3)}", flush=True)
            brk_diag.append(dict(brake=br, decel=d, decel_v_ge_3=dh, n=n, v_start=v_start, trace=getattr(cal, "last_trace", None)))
        bmap = monotone_map(brk, K.A_BRK_MAX)
        put("brk_map", bmap, in_range(bmap[-1][1], SANE["brk_max"]) and len(bmap) >= 3,
            f"brake→감속 표 {bmap} (최대 {bmap[-1][1]} m/s², 기본 추정 {K.A_BRK_MAX})", SANE["brk_max"])
        # b) effective wheelbase
        out["brk_diag"] = brk_diag                                       # R10: per-level v(t) traces + v >= 3 m/s fit
        phys = ego.get_physics_control()
        out["wheel_physics"] = [dict(tire_friction=getattr(w, "tire_friction", None), max_brake_torque=getattr(w, "max_brake_torque", None),
                                     max_steer_angle=w.max_steer_angle) for w in phys.wheels]
        max_steer = phys.wheels[0].max_steer_angle if phys.wheels else K.MAX_STEER_DEG_DEFAULT
        Ls, signs = [], []
        for stv in STEER_STEPS:
            L, rate = cal.turn_run(stv, max_steer)
            print(f"  steer {stv:+.1f} ({abs(stv) * max_steer:.1f} deg): yaw rate {rate if rate is None else round(rate, 2)} deg/s, L = {L if L is None else round(L, 3)} m", flush=True)
            if L is not None:
                Ls.append(L); signs.append(rate * stv > 0)
        if Ls:
            med, spread = statistics.median(Ls), max(Ls) - min(Ls)
            ok = in_range(med, SANE["wheelbase"]) and spread < 0.15 * med and all(signs)
            put("wheelbase_eff", round(med, 3), ok, f"L = R·tan(δ) 중앙값 {med:.3f} m, 범위 {spread:.3f} m ({len(Ls)}회), "
                f"steer + → yaw + {'일치' if all(signs) else '불일치'}, max_steer_angle {max_steer:.1f} deg (sim WHEELBASE {C.WHEELBASE})", SANE["wheelbase"])
        else:
            put("wheelbase_eff", None, False, "회전 측정 실패(충돌 또는 샘플 부족)", SANE["wheelbase"])
    finally:
        col.stop(); col.destroy()
        ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
    return out

def main():
    T.utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=K.HOST); ap.add_argument("--port", type=int, default=K.PORT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "carla")); ap.add_argument("--timeout", type=float, default=300.0)
    a = ap.parse_args()
    import carla
    from eval.carla_run import find_start
    t0 = time.monotonic()
    client = carla.Client(a.host, a.port); client.set_timeout(K.TIMEOUT_S)
    world = client.get_world()
    if not world.get_map().name.endswith(K.MAP):
        world = client.load_world(K.MAP)
    others = [v for v in world.get_actors().filter("vehicle.*")]
    if others:
        print(f"[WARN] 맵에 차량 {len(others)}대가 남아 있음: 측정 경로를 막을 수 있음 (CarlaUE4 재시작 권장)", flush=True)
    orig = world.get_settings(); s = world.get_settings()
    s.synchronous_mode = True; s.fixed_delta_seconds = K.FIXED_DT
    world.apply_settings(s)
    ego = None
    try:
        cmap, bpl = world.get_map(), world.get_blueprint_library()
        wp, route = find_start(cmap, ROUTE_M, carla)
        ego_bp = next((bpl.find(n) for n in K.EGO_BP if bpl.filter(n)), None)
        st = wp.transform
        start_tf = carla.Transform(carla.Location(x=st.location.x, y=st.location.y, z=st.location.z + 0.3), carla.Rotation(yaw=st.rotation.yaw))
        ego = world.spawn_actor(ego_bp, start_tf)
        print(f"ego {ego.type_id} at ({st.location.x:.1f}, {st.location.y:.1f}), 직선 경로 {ROUTE_M:.0f} m", flush=True)
        res = measure(carla, world, ego, start_tf, ROUTE_M, a.timeout)
    finally:
        if ego is not None:
            ego.destroy()
        world.apply_settings(orig)
    res["meta"] = dict(vehicle=K.EGO_BP[0], map=K.MAP, fixed_dt=K.FIXED_DT, elapsed_s=round(time.monotonic() - t0, 1),
                       note="CARLA 측정값. carla_bridge/config.py는 status PASS 항목만 적용한다.")
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "calib.json")
    T.dump_json(res, path)
    applied = K.apply_calib(path)
    nw = sum(1 for k, v in res.items() if isinstance(v, dict) and v.get("status") == "WARN")
    print(f"=== carla_calib: {path} 저장, 적용 {sorted(applied)}, WARN {nw}개 (WARN 항목은 기본 추정값 유지), {res['meta']['elapsed_s']} s")

if __name__ == "__main__":
    main()
