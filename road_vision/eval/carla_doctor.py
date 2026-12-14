"""R8-28 CARLA doctor: one-shot self-check before eval/carla_run.py (target < 1 min when Town10HD_Opt is already loaded).
CARLA 미검증: on the box this ran only against tests/fake_carla.py and was import-checked against the real carla==0.9.15
wheel; it has never talked to a CARLA server. Each check prints PASS/FAIL (or INFO) with a likely fix. Exit 1 on any FAIL.
Usage: python -m eval.carla_doctor [--host 127.0.0.1 --port 2000 --out reports/carla]"""
import argparse, json, math, os, queue, statistics, sys, time
import numpy as np
from carla_bridge import adapter as A
from carla_bridge import config as K
from carla_bridge import textio as T
from road_vision import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

class Doctor:
    def __init__(self):
        self.rows, self.fail = [], 0
    def say(self, name, ok, detail, hint=""):
        ok = None if ok is None else bool(ok)
        tag = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        self.fail += ok is False
        line = f"[{tag}] {name}: {detail}" + (f"  -> 해결: {hint}" if ok is False and hint else "")
        print(line, flush=True); self.rows.append(dict(check=name, result=tag, detail=detail, hint=hint if ok is False else ""))

def run(carla, host=K.HOST, port=K.PORT, out=os.path.join(ROOT, "reports", "carla")):
    D, t0 = Doctor(), time.monotonic()
    os.makedirs(out, exist_ok=True)
    # 1) connection
    try:
        client = carla.Client(host, port); client.set_timeout(10.0)
        world = client.get_world()
        D.say("connect", True, f"{host}:{port} 연결, 응답 {time.monotonic() - t0:.1f} s")
    except Exception as e:
        D.say("connect", False, f"{type(e).__name__}: {e}", "CarlaUE4.exe를 먼저 실행하고 맵 로딩이 끝날 때까지 기다리기, 포트 2000, 방화벽 허용")
        return D, out
    # 2) versions
    try:
        cv, sv = client.get_client_version(), client.get_server_version()
        D.say("version", cv.split("-")[0] == sv.split("-")[0] == K.SERVER_VERSION, f"client {cv}, server {sv}, 필요 {K.SERVER_VERSION}",
              "pip install carla==0.9.15 (venv .venv310), 또는 PYTHONPATH에 CARLA_0.9.15\\PythonAPI\\carla 넣기")
    except Exception as e:
        D.say("version", False, f"{type(e).__name__}: {e}", "클라이언트/서버 버전 불일치 가능, carla==0.9.15 재설치")
    # 3) map
    try:
        name = world.get_map().name
        if not name.endswith(K.MAP):
            t1 = time.monotonic(); client.set_timeout(K.TIMEOUT_S)
            world = client.load_world(K.MAP); client.set_timeout(10.0)
            D.say("map", world.get_map().name.endswith(K.MAP), f"{name} -> {K.MAP} 로드 {time.monotonic() - t1:.1f} s")
        else:
            D.say("map", True, f"{name} 이미 로드됨")
    except Exception as e:
        D.say("map", False, f"{type(e).__name__}: {e}", "Town10HD_Opt 로드 실패: CarlaUE4 재시작 후 다시 실행 (첫 로드는 오래 걸림)")
        return D, out
    orig = world.get_settings()
    orig_sync, orig_dt = orig.synchronous_mode, orig.fixed_delta_seconds
    tm, actors, ok_sync = None, [], False
    try:
        # 4) synchronous mode on (restored in finally)
        try:
            s = world.get_settings(); s.synchronous_mode = True; s.fixed_delta_seconds = K.FIXED_DT
            world.apply_settings(s)
            tm = client.get_trafficmanager(K.TM_PORT); tm.set_synchronous_mode(True)
            world.tick(10.0)
            g = world.get_settings()
            ok_sync = bool(g.synchronous_mode) and abs((g.fixed_delta_seconds or 0) - K.FIXED_DT) < 1e-6
            D.say("sync_on", ok_sync, f"synchronous_mode={g.synchronous_mode}, fixed_delta_seconds={g.fixed_delta_seconds}",
                  "다른 클라이언트가 동기 모드를 잡고 있는지 확인, CarlaUE4 재시작")
        except Exception as e:
            D.say("sync_on", False, f"{type(e).__name__}: {e}", "CarlaUE4 재시작 후 다시 실행")
            return D, out
        # 5) ego + camera, one frame
        bpl, cmap = world.get_blueprint_library(), world.get_map()
        ego_bp = next((bpl.find(n) for n in K.EGO_BP if bpl.filter(n)), None)
        ego = None
        for sp in cmap.get_spawn_points()[:20]:
            ego = world.try_spawn_actor(ego_bp, sp)
            if ego is not None:
                break
        if ego is None:
            D.say("spawn_ego", False, f"{K.EGO_BP} 스폰 실패", "맵에 남은 액터가 스폰 위치를 막음: CarlaUE4 재시작")
            return D, out
        actors.append(ego); world.tick(10.0)
        ext, bbz = ego.bounding_box.extent, ego.bounding_box.location.z
        D.say("spawn_ego", True, f"{ego.type_id}, bbox 반길이 {ext.x:.2f} m, 반높이 {ext.z:.2f} m, 중심 z {bbz:.2f} m")
        cam_bp = bpl.find("sensor.camera.rgb")
        for k, v in A.camera_attributes().items():
            cam_bp.set_attribute(k, v)
        m = A.camera_mount(ext.x, ext.z, bbz)
        cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(x=m["x"], z=m["z"]), carla.Rotation(pitch=m["pitch"])), attach_to=ego)
        actors.append(cam)
        q = queue.Queue(); cam.listen(q.put)
        from eval.carla_run import get_frame
        frame = world.tick(10.0)
        try:
            im = get_frame(q, frame)
            bgr = A.image_to_bgr(im.raw_data, im.width, im.height)
            ok = (im.width, im.height) == (K.IMG_W, K.IMG_H) and abs(im.fov - K.HFOV_DEG) < 0.01
            f = A.focal_from_fov(im.width, im.fov)
            import cv2
            png = os.path.join(out, "doctor_frame.png"); cv2.imwrite(png, bgr)
            D.say("camera_frame", ok and abs(f - C.F) < 0.01 and bgr.std() > 0.5,
                  f"frame {im.frame}, {im.width}x{im.height}, fov {im.fov:.3f} deg -> f {f:.2f} px (sim {C.F:.2f}), "
                  f"마운트 x {m['x']:.2f} z {m['z']:.2f} m, 픽셀 std {bgr.std():.1f}, 저장 {png}",
                  "카메라 속성(image_size_x/y, fov) 확인; 화면이 단색이면 맵/렌더링(-RenderOffScreen 아님) 확인")
        except Exception as e:
            D.say("camera_frame", False, f"{type(e).__name__}: {e}", "sensor_tick=0.0 과 동기 모드 확인, GPU 메모리 부족이면 CarlaUE4 -quality-level=Low")
        # 6) tick latency (tick + matching frame), median of 20
        lat = []
        for _ in range(20):
            t1 = time.monotonic(); fr = world.tick(10.0); get_frame(q, fr); lat.append(time.monotonic() - t1)
        med = statistics.median(lat)
        rt_str = f"{K.FIXED_DT / med:.2f}x" if med > 0.0 else "inf"
        D.say("tick_latency", med < 0.5, f"중앙값 {med * 1000:.0f} ms / 20 tick (시뮬 {K.FIXED_DT * 1000:.0f} ms/tick, 실시간 배수 {rt_str})",
              "느림: CarlaUE4 -quality-level=Low, 다른 GPU 프로그램 종료 (동기 모드라 점수에는 영향 없음, 시간만 늘어남)")
        # 7) control conventions on the real vehicle (2 s): steer + must turn right (yaw increases), throttle must move
        phys = ego.get_physics_control(); wh = list(phys.wheels)
        if len(wh) >= 4:
            fx = (wh[0].position.x + wh[1].position.x) / 2, (wh[0].position.y + wh[1].position.y) / 2
            rx = (wh[2].position.x + wh[3].position.x) / 2, (wh[2].position.y + wh[3].position.y) / 2
            wb = math.dist(fx, rx) / 100.0                       # wheel positions are world coords in cm
            D.say("vehicle_geometry", None, f"max_steer_angle {wh[0].max_steer_angle:.1f} deg, 축간거리 약 {wb:.2f} m (sim WHEELBASE {C.WHEELBASE} m, 추정값)")
        yaw0 = ego.get_transform().rotation.yaw
        for _ in range(40):
            ego.apply_control(carla.VehicleControl(throttle=0.6, steer=0.3, brake=0.0)); fr = world.tick(10.0); get_frame(q, fr)
        v = ego.get_velocity(); sp = A.speed(v.x, v.y, v.z)
        dyaw = (ego.get_transform().rotation.yaw - yaw0 + 180.0) % 360.0 - 180.0
        D.say("control_sign", sp > 0.3 and dyaw > 0.5, f"throttle 0.6 + steer +0.3, 2 s 후 속도 {sp:.2f} m/s, yaw 변화 {dyaw:+.1f} deg (기대: +, 오른쪽)",
              "yaw가 음수면 config.STEER_SIGN_SIM_TO_CARLA 부호 재확인; 속도 0이면 hand_brake/기어 확인")
        ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
    finally:
        # 8) cleanup + restore
        try:
            for a in actors:
                if hasattr(a, "stop") and a.type_id.startswith("sensor"):
                    a.stop()
            for a in reversed(actors):
                a.destroy()
            if tm is not None:
                tm.set_synchronous_mode(False)
            r = world.get_settings(); r.synchronous_mode = orig_sync; r.fixed_delta_seconds = orig_dt
            world.apply_settings(r)
            g = world.get_settings()
            ok = g.synchronous_mode == orig_sync and g.fixed_delta_seconds == orig_dt
            D.say("cleanup", ok, f"액터 {len(actors)}개 삭제, 설정 복원 synchronous_mode={g.synchronous_mode}, fixed_delta_seconds={g.fixed_delta_seconds}",
                  "CarlaUE4가 동기 모드로 멈춰 있으면 재시작")
        except Exception as e:
            D.say("cleanup", False, f"{type(e).__name__}: {e}", "CarlaUE4 재시작")
    return D, out

def main():
    T.utf8_stdio()
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=K.HOST); ap.add_argument("--port", type=int, default=K.PORT)
    ap.add_argument("--out", default=os.path.join(ROOT, "reports", "carla"))
    a = ap.parse_args()
    t0 = time.monotonic()
    import carla
    D, out = run(carla, a.host, a.port, a.out)
    el = time.monotonic() - t0
    print(f"=== carla_doctor: FAIL {D.fail}개, {el:.1f} s ({'OK' if D.fail == 0 else '위 해결 방법 확인'}) [CARLA 미검증 도구]")
    os.makedirs(out, exist_ok=True)
    T.dump_json(dict(fail=D.fail, elapsed_s=round(el, 1), checks=D.rows), os.path.join(out, "doctor.json"))
    sys.exit(1 if D.fail else 0)

if __name__ == "__main__":
    main()
