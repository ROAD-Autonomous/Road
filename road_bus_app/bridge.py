"""Local read-only CARLA observer; never drives or advances the simulation."""
import argparse
import copy
import importlib
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from core import EtaPredictor, Progress, Route, estimate, map_supported, select_hero, validate_config

ROOT = Path(__file__).resolve().parent
MESSAGES = {
    'starting': 'CARLA 연결을 준비하고 있습니다.',
    'offline': '연결 전 개략도 · 실제 도로와 버스 위치는 아직 없습니다.',
    'missing_carla': '현재 Python 환경에 carla 모듈이 없습니다. README의 환경 확인을 보세요.',
    'disconnected': 'CARLA 연결 끊김 또는 읽기 실패 · 본체와 포트를 확인하세요.',
    'wrong_version': 'CARLA 클라이언트와 서버 모두 0.9.15가 필요합니다.',
    'wrong_map': 'Town10HD 또는 Town10HD_Opt 맵에서 실행하세요.',
    'no_hero': 'hero 차량이 없습니다. 버스 manual_control을 실행하세요.',
    'multiple_heroes': 'hero 차량이 여러 대입니다. 한 대만 남겨 주세요.',
    'wrong_vehicle': 'hero 모델이 설정의 vehicle_types와 다릅니다. 버스 모델을 확인하세요.',
    'missing_snapshot': '이 프레임에 버스가 없습니다. 다시 확인 중입니다.',
    'connected': 'CARLA 읽기 전용 연결',
    'stale': '새 프레임 없음 · 일시정지/외부 tick 중단/통신 지연 가능',
    'demo': '예시 모드 · 가상 위치와 가상 도착시간입니다. 실제 CARLA 연결이 아닙니다.'
}
ETA_MESSAGES = {
    'route_unavailable': '주행 경로가 없습니다. PythonAPI 경로 또는 route.points를 확인하세요.',
    'route_unconfirmed': '계산한 후보 노선 · 실제 주행 경로 확인 전 ETA 미제공',
    'offroute': '노선 이탈 · 도착시간 계산 보류',
    'ambiguous_projection': '경로 중복/교차로 위치 모호 · 계산 보류',
    'reverse_or_heading': '노선 진행 방향 불일치 · 계산 보류',
    'warming_up': '노선 진행 위치 확인 중',
    'progress_reset': '이동 불연속/역주행 가능 · 진행 위치 재확인 중',
    'stationary': '정지 중 · 출발 시각을 몰라 ETA 계산 보류',
    'available': '학습 기반 구간 소요시간 + 안정화 예측 모델 적용 · 신호/정차 반영'
}


def empty_route():
    return {'points': [], 'sha256': '', 'confirmed': False, 'source': 'none', 'message': ETA_MESSAGES['route_unavailable'], 'length_m': None}


class Store:
    def __init__(self, config):
        self.config = config
        self.lock = threading.Lock()
        self.data = {'status': 'starting', 'message': MESSAGES['starting'], 'bus': None, 'sim_seconds': None, 'frame': None,
                     'map_name': None, 'roads': [], 'route': empty_route(), 'stops': copy.deepcopy(config['stops']),
                     'eta_reason': 'route_unavailable', 'eta_message': ETA_MESSAGES['route_unavailable'], 'eta': None,
                     'route_name': config['route_name'], 'eta_assumptions': config['eta'], 'sampled_mono': None, 'identity_notice': ''}

    def update(self, **kwargs):
        with self.lock:
            self.data.update(kwargs)

    def unavailable(self, status, **kwargs):
        self.update(status=status, message=MESSAGES[status], bus=None, eta=None, sampled_mono=None, **kwargs)

    def read(self):
        with self.lock:
            d = copy.deepcopy(self.data)
        sampled = d.pop('sampled_mono')
        age = None if sampled is None else max(0, time.monotonic()-sampled)
        d['age_seconds'] = None if age is None else round(age, 2)
        d['stale_after_seconds'] = self.config['stale_seconds']
        if d['status'] == 'connected' and (age is None or age > self.config['stale_seconds']):
            d.update(status='stale', message=MESSAGES['stale'], bus=None, eta=None)
        if d['status'] != 'connected':
            d['eta'] = None
            d['eta_reason'] = d['status']
            d['eta_message'] = d['message']
        return d


def road_lines(cmap):
    groups = {}
    for w in cmap.generate_waypoints(4.0):
        if str(w.lane_type).split('.')[-1] != 'Driving':
            continue
        key = (w.road_id, w.section_id, w.lane_id)
        p = w.transform.location
        groups.setdefault(key, []).append((w.s, [round(p.x, 2), round(p.y, 2)]))
    lines = []
    for group in groups.values():
        group.sort(key=lambda x: x[0])
        # Do not bridge missing road sections with invented lines.
        chunk = []
        for _, p in group:
            if chunk and math.dist(chunk[-1], p) > 10:
                if len(chunk) > 1:
                    lines.append(chunk)
                chunk = []
            chunk.append(p)
        if len(chunk) > 1:
            lines.append(chunk)
    return lines


def planner_class(pythonapi):
    # Only discover a known sibling PythonAPI/carla tree, or an explicit --pythonapi.
    candidates = []
    if pythonapi:
        base = Path(pythonapi).expanduser().resolve()
        candidates.extend([base / 'carla', base])
    else:
        for base in ROOT.parents:
            if base.name == 'PythonAPI':
                candidates.append(base / 'carla')
                break
    for folder in candidates:
        if (folder / 'agents/navigation/global_route_planner.py').is_file():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            break
    return importlib.import_module('agents.navigation.global_route_planner').GlobalRoutePlanner


def build_route(cmap, carla, c, pythonapi):
    source = 'configured_polyline'
    points = c['route']['points']
    if not points:
        planner = planner_class(pythonapi)(cmap, 2.0)
        anchors = []
        for stop in c['stops']:
            anchors.append(stop['position'])
            anchors.extend(stop.get('via_after', []))
        points = []
        for a, b in zip(anchors, anchors[1:] + anchors[:1]):
            trace = planner.trace_route(carla.Location(x=a[0], y=a[1], z=0), carla.Location(x=b[0], y=b[1], z=0))
            if len(trace) < 2:
                raise ValueError('empty planner leg')
            for w, _ in trace:
                p = w.transform.location
                q = [round(p.x, 3), round(p.y, 3)]
                if not points or math.dist(points[-1], q) > .01:
                    points.append(q)
        source = 'carla_global_route_planner_candidate'
    route = Route(points, c['stops'], cmap.name.rsplit('/', 1)[-1])
    confirmed = c['route']['confirmed_sha256'] == route.digest
    return route, {'points': route.points, 'sha256': route.digest, 'confirmed': confirmed, 'source': source,
                   'message': '이 노선의 해시를 사용자가 확인함 · 실측/운행 보장 아님' if confirmed else ETA_MESSAGES['route_unconfirmed'],
                   'length_m': round(route.length)}


class Observer(threading.Thread):
    def __init__(self, store, args, stop):
        super().__init__(daemon=True)
        self.store, self.args, self.stop = store, args, stop

    def run(self):
        c = self.store.config
        while not self.stop.is_set():
            try:
                carla = importlib.import_module('carla')
            except ImportError:
                self.store.unavailable('missing_carla')
                self.stop.wait(3)
                continue
            except Exception:
                self.store.unavailable('disconnected')
                self.stop.wait(3)
                continue
            try:
                client = carla.Client(self.args.carla_host, self.args.carla_port)
                client.set_timeout(1.5)
                if client.get_client_version().split('-')[0] != '0.9.15' or client.get_server_version().split('-')[0] != '0.9.15':
                    self.store.unavailable('wrong_version')
                    self.stop.wait(3)
                    continue
                cached_key = None
                last_frame = None
                last_identity = None
                route = None
                tracker = Progress()
                predictor = EtaPredictor.from_file(ROOT / 'eta_model.json')
                route_info = empty_route()
                while not self.stop.is_set():
                    world = client.get_world()
                    cmap = world.get_map()
                    name = cmap.name.rsplit('/', 1)[-1]
                    if not map_supported(name, c):
                        self.store.unavailable('wrong_map', map_name=name, roads=[], route=empty_route())
                        tracker.reset(); predictor.reset()
                        cached_key = None
                        self.stop.wait(1)
                        continue
                    key = (world.id, name)
                    if key != cached_key:
                        self.store.unavailable('starting', map_name=name, roads=[], route=empty_route())
                        roads = road_lines(cmap)
                        try:
                            route, route_info = build_route(cmap, carla, c, self.args.pythonapi)
                        except Exception:
                            route, route_info = None, empty_route()
                            route_info['message'] = '경로 계산 실패 · agents/networkx/numpy 또는 경로 연속성/정류장 순서 확인'
                        self.store.update(roads=roads, route=route_info)
                        cached_key, last_frame, last_identity = key, None, None
                        tracker.reset(); predictor.reset()
                    actor, error = select_hero(world.get_actors(), c)
                    if error:
                        self.store.unavailable(error)
                        tracker.reset(); predictor.reset()
                        last_identity, last_frame = None, None
                        self.stop.wait(.4)
                        continue
                    snap = world.get_snapshot()
                    actor_snap = snap.find(actor.id)
                    if actor_snap is None:
                        self.store.unavailable('missing_snapshot')
                        tracker.reset(); predictor.reset()
                        last_frame = None
                        self.stop.wait(.4)
                        continue
                    identity = (world.id, actor.id)
                    replaced = last_identity is not None and identity != last_identity
                    if identity != last_identity:
                        tracker.reset(); predictor.reset()
                        last_frame = None
                    if snap.frame == last_frame:
                        # Crucially do not refresh freshness for a repeated simulation frame.
                        self.stop.wait(.2)
                        continue
                    now = time.monotonic()
                    t = actor_snap.get_transform()
                    v = actor_snap.get_velocity()
                    bus = {'id': actor.id, 'model': actor.type_id, 'x': t.location.x, 'y': t.location.y,
                           'heading': t.rotation.yaw, 'speed_kmh': math.sqrt(v.x*v.x+v.y*v.y+v.z*v.z)*3.6, 'vx': v.x, 'vy': v.y}
                    eta = None
                    q, reason = None, 'route_unavailable'
                    if route:
                        q, reason = tracker.update(route, bus, snap.timestamp.elapsed_seconds, c['eta'])
                        if not route_info['confirmed']:
                            reason = 'route_unconfirmed'
                        if reason is None:
                            reason = 'available'
                            eta = predictor.estimate(route, q, c['stops'], c['eta'], bus['speed_kmh'], sim_time=snap.timestamp.elapsed_seconds)
                    near = min(c['stops'], key=lambda s: math.dist([bus['x'], bus['y']], s['position']))
                    bus['motion'] = '주행 중' if bus['speed_kmh'] >= 1 else ('정류장 부근 정지 추정 · 승하차 미확인' if math.dist([bus['x'], bus['y']], near['position']) <= c['eta']['stop_radius_metres'] else '정지 중 · 원인 미확인')
                    self.store.update(status='connected', message=MESSAGES['connected'], map_name=name, bus=bus,
                                      eta=eta, eta_reason=reason, eta_message=ETA_MESSAGES[reason], sim_seconds=round(snap.timestamp.elapsed_seconds, 2),
                                      frame=snap.frame, sampled_mono=now,
                                      identity_notice='차량 교체 감지 · 진행 위치 재확인' if replaced else '')
                    last_frame, last_identity = snap.frame, identity
                    self.stop.wait(.2)
            except Exception:
                # Never expose arbitrary RPC text, filesystem paths or traceback in HTTP.
                self.store.unavailable('disconnected')
                self.stop.wait(2)


def demo_data(c):
    # Deliberately not the supplied world coordinates or a purported Town10 path.
    stops = copy.deepcopy(c['stops'][:4])
    points = [[0, 0], [120, 0], [120, 80], [0, 80], [0, 0]]
    for s, p in zip(stops, points):
        s['position'] = p
    return {'status': 'demo', 'message': MESSAGES['demo'], 'map_name': '예시 좌표계 (Town10 아님)', 'route_name': 'ROAD 기능 예시',
            'bus': {'x': 55, 'y': 0, 'heading': 0, 'speed_kmh': 18, 'motion': '가상 주행', 'model': '예시 버스', 'id': 'DEMO'},
            'stops': stops, 'roads': [], 'route': {'points': points, 'confirmed': False, 'source': 'synthetic_demo', 'sha256': '', 'message': '가상 사각형 경로 · 실제 도로 아님', 'length_m': 400},
            'eta': [{'low_seconds':60,'high_seconds':120},{'low_seconds':0,'high_seconds':30},{'low_seconds':30,'high_seconds':60},{'low_seconds':60,'high_seconds':90}],
            'eta_message': '화면 기능 확인을 위한 고정 예시값 · 실제 ETA 아님', 'eta_reason': 'demo', 'age_seconds': None,
            'sim_seconds': None, 'frame': None, 'identity_notice': '', 'stale_after_seconds': c['stale_seconds'], 'eta_assumptions': c['eta']}


CONTROL_GET_ROUTES = {
    '/api/control/status': '/api/live/status',
    '/api/control/scenarios': '/api/env/scenarios',
}
CONTROL_POST_ROUTES = {
    '/api/control/weather': '/api/env/weather',
    '/api/control/vehicles': '/api/env/vehicles',
    '/api/control/walkers': '/api/env/walkers',
    '/api/control/reset': '/api/env/reset',
    '/api/control/event': '/api/env/event',
    '/api/control/event/cancel': '/api/env/event/cancel',
    '/api/control/event/plan': '/api/env/event/plan',
    '/api/control/scenarios': '/api/env/scenarios',
    '/api/control/scenarios/trigger': '/api/env/scenarios/trigger',
}
MAX_CONTROL_BODY_BYTES = 65536
VISION_CAMERAS = ['front', 'left', 'right_wide']


def validate_control_url(raw):
    if raw is None or not str(raw).strip():
        return None
    u = urlsplit(str(raw).strip())
    if u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost'):
        raise ValueError('control-url must be local http://127.0.0.1:<port> or http://localhost:<port>')
    if u.username is not None or u.password is not None or u.query or u.fragment or u.path not in ('', '/'):
        raise ValueError('control-url must not contain credentials, path, query, or fragment')
    try:
        port = u.port
    except ValueError:
        raise ValueError('control-url port invalid')
    if port is None or not 1024 <= port <= 65535:
        raise ValueError('control-url port must be between 1024 and 65535')
    return 'http://%s:%d' % (u.hostname, port)


def validate_vision_url(raw):
    if raw is None or str(raw).strip().lower() in ('', 'none', 'off', 'false'):
        return None
    return validate_control_url(raw)


def _probe_vision(vision_url, timeout=0.8):
    req = Request(vision_url + '/', method='GET')
    try:
        with urlopen(req, timeout=timeout) as resp:
            resp.read(256)
            return resp.status == 200
    except (HTTPError, URLError, socket.timeout, TimeoutError, OSError, ValueError):
        return False


def _proxy_control(control_url, method, upstream_path, body_bytes=None, timeout=2.0):
    headers = {'Accept': 'application/json'}
    if body_bytes is not None:
        headers['Content-Type'] = 'application/json; charset=utf-8'
    req = Request(control_url + upstream_path, data=body_bytes, headers=headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read(MAX_CONTROL_BODY_BYTES * 2)
            data = json.loads(raw.decode('utf-8')) if raw else {'ok': True}
            if isinstance(data, dict):
                data.setdefault('enabled', True)
            return resp.status, data
    except HTTPError as exc:
        try:
            raw = exc.read(MAX_CONTROL_BODY_BYTES)
            data = json.loads(raw.decode('utf-8')) if raw else {'ok': False, 'error': 'control_http_error'}
            if not isinstance(data, dict):
                data = {'ok': False, 'error': 'control_http_error'}
        except Exception:
            data = {'ok': False, 'error': 'control_http_error'}
        return exc.code, data
    except (URLError, socket.timeout, TimeoutError, OSError, ValueError, UnicodeDecodeError):
        return 502, {'ok': False, 'enabled': True, 'error': 'control_unreachable'}


def handler_for(store, port, control_url=None, vision_url=None):
    control_base = validate_control_url(control_url)
    vision_base = validate_vision_url(vision_url)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _stream_vision(self):
            if not vision_base:
                return self.reply(404, {'ok': False, 'error': 'vision_disabled'})
            req = Request(vision_base + '/stream.mjpg', method='GET')
            try:
                resp = urlopen(req, timeout=2.0)
            except (HTTPError, URLError, socket.timeout, TimeoutError, OSError, ValueError):
                return self.reply(502, {'ok': False, 'error': 'vision_unreachable'})
            try:
                with resp:
                    ctype = resp.headers.get('Content-Type') or 'multipart/x-mixed-replace; boundary=frame'
                    self.send_response(200)
                    self.send_header('Content-Type', ctype)
                    self.send_header('Cache-Control', 'no-store')
                    self.send_header('X-Content-Type-Options', 'nosniff')
                    self.send_header('X-Frame-Options', 'DENY')
                    self.end_headers()
                    while True:
                        chunk = resp.read(16384)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, socket.timeout, TimeoutError, OSError):
                return

        def reply(self, status, body, kind='application/json; charset=utf-8'):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Referrer-Policy', 'no-referrer')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, socket.timeout):
                pass

        def _check_local_origin(self):
            valid_hosts = {'127.0.0.1:'+str(port), 'localhost:'+str(port)}
            host = self.headers.get('Host', '')
            origin = self.headers.get('Origin')
            if host not in valid_hosts or (origin and origin != 'http://'+host) or self.headers.get('Sec-Fetch-Site') == 'cross-site':
                self.reply(403, {'error':'local_same_origin_only'})
                return False
            return True

        def do_GET(self):
            if not self._check_local_origin():
                return
            path = urlsplit(self.path).path
            if path in ('/', '/index.html'):
                return self.reply(200, (ROOT / 'index.html').read_bytes(), 'text/html; charset=utf-8')
            if path == '/api/state':
                state = store.read()
                state['control_enabled'] = bool(control_base)
                state['vision_enabled'] = bool(vision_base)
                state['camera_layout'] = '3cam_wide'
                state['cameras'] = list(VISION_CAMERAS)
                return self.reply(200, state)
            if path == '/api/demo':
                return self.reply(200, demo_data(store.config))
            if path == '/api/route':
                return self.reply(200, store.read()['route'])
            if path == '/api/vision/status':
                if not vision_base:
                    return self.reply(200, {'ok': True, 'enabled': False, 'online': False, 'camera_layout': '3cam_wide', 'cameras': list(VISION_CAMERAS)})
                online = _probe_vision(vision_base)
                return self.reply(200, {'ok': True, 'enabled': True, 'online': online, 'camera_layout': '3cam_wide', 'cameras': list(VISION_CAMERAS), 'stream_path': '/api/vision/stream.mjpg'})
            if path == '/api/vision/stream.mjpg':
                return self._stream_vision()
            if path in CONTROL_GET_ROUTES:
                if not control_base:
                    return self.reply(200, {'ok': False, 'enabled': False, 'error': 'read_only'})
                code, payload = _proxy_control(control_base, 'GET', CONTROL_GET_ROUTES[path])
                return self.reply(code, payload)
            return self.reply(404, {'error':'not_found'})

        def do_POST(self):
            if not control_base:
                return self.reply(405, {'error':'read_only'})
            if not self._check_local_origin():
                return
            path = urlsplit(self.path).path
            if path not in CONTROL_POST_ROUTES:
                if path.startswith('/api/control/'):
                    return self.reply(404, {'ok': False, 'error': 'not_found'})
                return self.reply(405, {'error': 'read_only'})
            try:
                clen = int(self.headers.get('Content-Length', '0'))
            except ValueError:
                return self.reply(400, {'ok': False, 'error': 'invalid_content_length'})
            if clen < 0 or clen > MAX_CONTROL_BODY_BYTES:
                return self.reply(413, {'ok': False, 'error': 'payload_too_large'})
            try:
                raw = self.rfile.read(clen) if clen > 0 else b'{}'
                parsed = json.loads(raw.decode('utf-8'))
                if not isinstance(parsed, dict):
                    return self.reply(400, {'ok': False, 'error': 'json_object_required'})
                forwarded = json.dumps(parsed, ensure_ascii=False, allow_nan=False).encode('utf-8')
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                return self.reply(400, {'ok': False, 'error': 'invalid_json'})
            code, payload = _proxy_control(control_base, 'POST', CONTROL_POST_ROUTES[path], body_bytes=forwarded)
            return self.reply(code, payload)

        def _reject_mutation(self):
            self.reply(405, {'error':'read_only'})

        do_PUT = _reject_mutation
        do_DELETE = _reject_mutation
        do_PATCH = _reject_mutation
    return Handler


class LocalServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(3)
        return connection, address


def main():
    p = argparse.ArgumentParser(description='ROAD read-only Town10 bus observer')
    p.add_argument('--port', type=int, default=8765)
    p.add_argument('--carla-host', default='127.0.0.1')
    p.add_argument('--carla-port', type=int, default=2000)
    p.add_argument('--pythonapi', help='Explicit path to CARLA PythonAPI directory (optional)')
    p.add_argument('--config', type=Path, default=ROOT / 'config.json')
    p.add_argument('--offline', action='store_true', help='Do not import or connect to CARLA; never enables fake live data')
    p.add_argument('--control-url', default=None, help='Optional localhost live_control HTTP proxy URL (e.g. http://127.0.0.1:8767); bridge remains CARLA read-only')
    p.add_argument('--vision-url', default=None, help='Optional localhost 3-camera MJPEG viewer URL (default http://127.0.0.1:8766 when online; pass "none" to disable)')
    a = p.parse_args()
    if not 1024 <= a.port <= 65535 or not 1 <= a.carla_port <= 65535:
        p.error('invalid port')
    try:
        control_url = validate_control_url(a.control_url)
        raw_vision = a.vision_url if a.vision_url is not None else (None if a.offline else 'http://127.0.0.1:8766')
        vision_url = validate_vision_url(raw_vision)
    except ValueError as exc:
        p.error(str(exc))
    try:
        c = validate_config(json.loads(a.config.read_text(encoding='utf-8-sig')))
    except (ValueError, KeyError, TypeError, OSError):
        p.error('config.json invalid; check field names, finite numbers, stop IDs and ranges')
    store = Store(c)
    stop = threading.Event()
    try:
        server = LocalServer(('127.0.0.1', a.port), handler_for(store, a.port, control_url=control_url, vision_url=vision_url))
    except OSError:
        p.error('local port unavailable; use --port 8766')
    if a.offline:
        store.unavailable('offline')
    else:
        Observer(store, a, stop).start()
    mode_note = 'control proxy -> %s; CARLA observer read-only' % control_url if control_url else 'CARLA is never controlled'
    print('ROAD: http://127.0.0.1:%d  (Ctrl+C to stop; %s)' % (a.port, mode_note), flush=True)
    try:
        server.serve_forever(poll_interval=.3)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()


if __name__ == '__main__':
    main()
