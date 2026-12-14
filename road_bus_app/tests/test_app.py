import copy
import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
import socket
import subprocess
import threading
import time
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import Progress, Route, estimate, map_supported, select_hero, validate_config
from bridge import LocalServer, Observer, Store, demo_data, handler_for, validate_control_url, validate_vision_url

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT/'config.json').read_text(encoding='utf-8-sig'))


def fixture():
    c = config()
    c['stops'] = c['stops'][:4]
    corners = [[0,0],[100,0],[100,100],[0,100]]
    for s, p in zip(c['stops'], corners):
        s['position'] = p
    pts = []
    for a, b in zip(corners, corners[1:]+corners[:1]):
        for j in range(20):
            t = j/20
            pts.append([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])])
    pts.append(corners[0])
    c['route']['points'] = pts
    return c, Route(pts, c['stops'], 'Town10HD_Opt')


def bus(x=10, y=0, heading=0, speed=18, vx=5, vy=0):
    return {'x':x,'y':y,'heading':heading,'speed_kmh':speed,'vx':vx,'vy':vy}


class ConfigTests(unittest.TestCase):
    def test_default(self):
        validated = validate_config(config())
        self.assertEqual(len(validated['stops']), 9)
        self.assertEqual([s['id'] for s in validated['stops']], [f'stop{i}' for i in range(1, 10)])
    def test_duplicates(self):
        c=config();c['stops'][1]['id']='stop1'
        with self.assertRaises(ValueError):validate_config(c)
    def test_nan(self):
        c=config();c['stops'][0]['position'][0]=float('nan')
        with self.assertRaises(ValueError):validate_config(c)
    def test_bool_number(self):
        c=config();c['eta']['dwell_seconds']=True
        with self.assertRaises(ValueError):validate_config(c)
    def test_speed_zero(self):
        c=config();c['eta']['reference_speed_kmh']=0
        with self.assertRaises(ValueError):validate_config(c)
    def test_invalid_hash(self):
        c=config();c['route']['confirmed_sha256']='yes'
        with self.assertRaises(ValueError):validate_config(c)
    def test_only_loop(self):
        c=config();c['route']['loop']=False
        with self.assertRaises(ValueError):validate_config(c)
    def test_route_type(self):
        c=config();c['route']=[]
        with self.assertRaises(ValueError):validate_config(c)
    def test_maps(self):
        for name in ['Town10HD','/Game/Carla/Maps/Town10HD_Opt']:
            self.assertTrue(map_supported(name,config()))
        for name in ['Town10','Town01','Town10HD_fake']:
            self.assertFalse(map_supported(name,config()))
    def test_hero_missing(self):self.assertEqual(select_hero([],config())[1],'no_hero')
    def test_hero_multiple(self):
        h=NS(type_id='vehicle.mitsubishi.fusorosa',attributes={'role_name':'hero'})
        self.assertEqual(select_hero([h,h],config())[1],'multiple_heroes')
    def test_wrong_vehicle(self):
        h=NS(type_id='vehicle.tesla.model3',attributes={'role_name':'hero'})
        self.assertEqual(select_hero([h],config())[1],'wrong_vehicle')
    def test_hero_valid(self):
        h=NS(type_id='vehicle.mitsubishi.fusorosa',attributes={'role_name':'hero'})
        self.assertIs(select_hero([h],config())[0],h)


class RouteTests(unittest.TestCase):
    def setUp(self):self.c,self.r=fixture();self.p=Progress();self.o=self.c['eta']
    def test_route_length(self):self.assertEqual(self.r.length,400)
    def test_projection(self):
        q=self.r.project([25,2]);self.assertEqual(q['s'],25);self.assertEqual(q['distance'],2)
    def test_warmup(self):
        q, reason = self.p.update(self.r, bus(), 1, self.o)
        self.assertIsNotNone(q)
        self.assertIsNone(reason)
    def test_forward(self):
        self.p.update(self.r,bus(),1,self.o)
        self.assertIsNone(self.p.update(self.r,bus(15),2,self.o)[1])
    def test_wrap(self):
        self.p.update(self.r,bus(0,5,-90,18,0,-5),1,self.o)
        q,reason=self.p.update(self.r,bus(0,0,0),2,self.o)
        self.assertIsNone(reason);self.assertAlmostEqual(q['s'],0)
    def test_reverse_heading(self):self.assertEqual(self.p.update(self.r,bus(10,0,180),1,self.o)[1],'reverse_or_heading')
    def test_reverse_motion(self):self.assertEqual(self.p.update(self.r,bus(vx=-3),1,self.o)[1],'reverse_or_heading')
    def test_offroute(self):self.assertEqual(self.p.update(self.r,bus(50,50),1,self.o)[1],'offroute')
    def test_teleport(self):
        self.p.update(self.r,bus(),1,self.o)
        q, reason = self.p.update(self.r,bus(90),1.1,self.o)
        self.assertIsNone(reason); self.assertAlmostEqual(q['s'], 90)
    def test_negative_progress(self):
        self.p.update(self.r,bus(20),1,self.o)
        q, reason = self.p.update(self.r,bus(10),2,self.o)
        self.assertIsNone(reason); self.assertAlmostEqual(q['s'], 10)
    def test_time_reset(self):
        self.p.update(self.r,bus(),10,self.o)
        q, reason = self.p.update(self.r,bus(15),1,self.o)
        self.assertIsNone(reason); self.assertAlmostEqual(q['s'], 15)
    def test_pause(self):
        self.p.update(self.r,bus(),1,self.o)
        q, reason = self.p.update(self.r,bus(10,speed=0,vx=0),2,self.o)
        self.assertIsNone(reason); self.assertAlmostEqual(q['s'], 10)
        e = estimate(self.r, q, self.c['stops'], self.o, speed_kmh=0)
        self.assertEqual(e[1]['speed_basis'], 'reference')
    def test_gap_rejected(self):
        with self.assertRaises(ValueError):Route([[0,0],[100,0],[100,100],[0,100],[0,0]],self.c['stops'],'Town10HD')
    def test_order_rejected(self):
        stops=self.c['stops'];stops[1],stops[2]=stops[2],stops[1]
        with self.assertRaises(ValueError):Route(self.r.points,stops,'Town10HD')
    def test_ambiguous_projection(self):
        # Project against a manually made figure eight: two distant arcs at same point.
        r=object.__new__(Route);r.length=200;r.segments=[([-5,0],[5,0],10,0),([0,-5],[0,5],10,100)]
        self.assertTrue(r.project([0,0])['ambiguous'])
    def test_hash_changes_with_map(self):self.assertNotEqual(self.r.digest,Route(self.r.points,self.c['stops'],'Town10HD').digest)
    def test_hash_changes_with_stops(self):
        stops=copy.deepcopy(self.c['stops']);stops[0]['display_name']='다른 이름'
        self.assertNotEqual(self.r.digest,Route(self.r.points,stops,'Town10HD_Opt').digest)
    def test_eta_loop_not_straightline(self):
        e=estimate(self.r,{'s':50},self.c['stops'],self.o)
        self.assertEqual(e[0]['distance_m'],350);self.assertEqual(e[1]['distance_m'],50)
    def test_eta_dwell(self):
        e=estimate(self.r,{'s':0},self.c['stops'],dict(self.o,reference_speed_kmh=36,dwell_seconds=30))
        self.assertEqual(e[2]['seconds'],80)
        self.assertEqual(e[2]['high_seconds'],96)
    def test_eta_no_zero_division(self):
        e=estimate(self.r,{'s':0},self.c['stops'],self.o)
        self.assertTrue(all(math.isfinite(i['high_seconds']) for i in e))


class StateTests(unittest.TestCase):
    def test_stale_hides_bus(self):
        s=Store(config());s.update(status='connected',bus=bus(),eta=[1],sampled_mono=time.monotonic()-10)
        d=s.read();self.assertEqual(d['status'],'stale');self.assertIsNone(d['bus']);self.assertIsNone(d['eta'])
    def test_disconnected_clears(self):
        s=Store(config());s.update(bus=bus(),eta=[1]);s.unavailable('disconnected')
        self.assertIsNone(s.read()['bus']);self.assertIsNone(s.read()['eta'])
    def test_stale_reason(self):
        s=Store(config());s.update(status='connected',eta_message='available',sampled_mono=time.monotonic()-10)
        self.assertIn('프레임',s.read()['eta_message'])
    def test_atomic_copy(self):
        s=Store(config());d=s.read();d['stops'][0]['display_name']='bad'
        self.assertNotEqual(s.read()['stops'][0]['display_name'],'bad')
    def test_demo_is_explicit(self):
        s=Store(config());self.assertNotEqual(s.read()['status'],'demo')
        d=demo_data(config());self.assertEqual(d['status'],'demo');self.assertEqual(d['route']['source'],'synthetic_demo')
        self.assertEqual(len(d['stops']),4);self.assertEqual(len(d['eta']),4)


class StopAfter:
    def __init__(self,n):self.n=n;self.done=False
    def is_set(self):return self.done
    def wait(self,seconds):
        self.n-=1
        if self.n<=0:self.done=True
        return self.done


class MockObserverTests(unittest.TestCase):
    def run_observer(self, mapname='Town10HD_Opt', heroes=1, frames=None, confirm=False, replace=False):
        c,r=fixture()
        if confirm:c['route']['confirmed_sha256']=r.digest
        store=Store(c);stop=StopAfter(4);count=[0];seq=frames or [1,2,3,4]
        actor=NS(id=7,type_id='vehicle.mitsubishi.fusorosa',attributes={'role_name':'hero'})
        def snap():
            i=min(count[0],len(seq)-1);frame=seq[i];count[0]+=1
            actor.id=8 if replace and i>0 else 7
            a=NS(get_transform=lambda:NS(location=NS(x=10+frame*.5,y=0),rotation=NS(yaw=0)),get_velocity=lambda:NS(x=5,y=0,z=0))
            return NS(frame=frame,timestamp=NS(elapsed_seconds=frame*.1),find=lambda _:a)
        map_reads=[0]
        def get_map():
            names=mapname if isinstance(mapname,list) else [mapname]
            name=names[min(map_reads[0],len(names)-1)];map_reads[0]+=1
            return NS(name=name,generate_waypoints=lambda _:[])
        world=NS(id=1,get_map=get_map,get_snapshot=snap,get_actors=lambda:[actor]*heroes)
        client=NS(set_timeout=lambda _:None,get_client_version=lambda:'0.9.15',get_server_version=lambda:'0.9.15',get_world=lambda:world)
        module=NS(Client=lambda *_:client)
        args=NS(carla_host='127.0.0.1',carla_port=2000,pythonapi=None)
        with patch('bridge.importlib.import_module',return_value=module):Observer(store,args,stop).run()
        return store.read(),count
    def test_unavailable_server_is_sanitized(self):
        store=Store(config());stop=StopAfter(1);args=NS(carla_host='127.0.0.1',carla_port=2000,pythonapi=None)
        module=NS(Client=lambda *_:(_ for _ in ()).throw(RuntimeError('SECRET local traceback')))
        with patch('bridge.importlib.import_module',return_value=module):Observer(store,args,stop).run()
        self.assertEqual(store.read()['status'],'disconnected')
        self.assertNotIn('SECRET',json.dumps(store.read()))
    def test_missing_module(self):
        store=Store(config());stop=StopAfter(1);args=NS()
        with patch('bridge.importlib.import_module',side_effect=ImportError('missing')):Observer(store,args,stop).run()
        self.assertEqual(store.read()['status'],'missing_carla')
    def test_version_mismatch(self):
        store=Store(config());stop=StopAfter(1);args=NS(carla_host='127.0.0.1',carla_port=2000)
        module=NS(Client=lambda *_:NS(set_timeout=lambda _:None,get_client_version=lambda:'0.9.14'))
        with patch('bridge.importlib.import_module',return_value=module):Observer(store,args,stop).run()
        self.assertEqual(store.read()['status'],'wrong_version')
    def test_mock_live_confirmed(self):
        d,_=self.run_observer(confirm=True);self.assertEqual(d['status'],'connected');self.assertIsNotNone(d['eta'])
    def test_mock_candidate_eta_hidden(self):
        d,_=self.run_observer();self.assertEqual(d['eta_reason'],'route_unconfirmed');self.assertIsNone(d['eta'])
    def test_mock_wrongmap(self):self.assertEqual(self.run_observer(mapname='Town01')[0]['status'],'wrong_map')
    def test_map_change_clears_geometry_and_bus(self):
        d,_=self.run_observer(mapname=['Town10HD_Opt','Town01'],confirm=True)
        self.assertEqual(d['status'],'wrong_map');self.assertEqual(d['route']['points'],[]);self.assertIsNone(d['bus']);self.assertIsNone(d['eta'])
    def test_map_return_rebuilds(self):
        d,_=self.run_observer(mapname=['Town01','Town10HD_Opt'],confirm=True)
        self.assertEqual(d['status'],'connected');self.assertTrue(d['route']['confirmed'])
    def test_mock_multiple(self):self.assertEqual(self.run_observer(heroes=2)[0]['status'],'multiple_heroes')
    def test_mock_absent(self):self.assertEqual(self.run_observer(heroes=0)[0]['status'],'no_hero')
    def test_mock_same_frame_not_freshened(self):
        ticks = iter([100.0, 105.0, 110.0, 115.0])
        with patch('bridge.time.monotonic', side_effect=lambda: next(ticks, 120.0)):
            d,_=self.run_observer(frames=[1]*4,confirm=True)
        # Frame 1 sampled at t=100.0; repeated frame 1 ticks must NOT freshen sampled_mono, so read() at t=105.0 is stale!
        self.assertEqual(d['frame'],1)
        self.assertEqual(d['status'],'stale')
    def test_mock_replacement_resets(self):
        d,_=self.run_observer(confirm=True,replace=True,frames=[1,2,2,2])
        self.assertEqual(d['bus']['id'],8)
        self.assertIn('차량 교체 감지',d['identity_notice'])


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store=Store(config());cls.store.unavailable('offline')
        cls.server=LocalServer(('127.0.0.1',0),handler_for(cls.store,0));cls.port=cls.server.server_port
        cls.server.RequestHandlerClass=handler_for(cls.store,cls.port)
        cls.thread=threading.Thread(target=cls.server.serve_forever,daemon=True);cls.thread.start()
    @classmethod
    def tearDownClass(cls):cls.server.shutdown();cls.server.server_close();cls.thread.join()
    def fetch(self,path='/',headers=None,method='GET'):
        return urlopen(Request('http://127.0.0.1:'+str(self.port)+path,headers=headers or {},method=method),timeout=3)
    def test_html(self):
        with self.fetch() as r:self.assertIn('지금, 버스는 어디에',r.read().decode());self.assertEqual(r.headers['X-Frame-Options'],'DENY')
    def test_api_offline(self):
        with self.fetch('/api/state') as r:d=json.load(r)
        self.assertEqual(d['status'],'offline');self.assertIsNone(d['bus']);self.assertIsNone(d['eta'])
    def test_demo_endpoint(self):
        with self.fetch('/api/demo') as r:self.assertEqual(json.load(r)['status'],'demo')
        with self.fetch('/api/state') as r:self.assertEqual(json.load(r)['status'],'offline')
    def test_route_endpoint(self):
        with self.fetch('/api/route') as r:self.assertFalse(json.load(r)['confirmed'])
    def assert_status(self,code,**kwargs):
        with self.assertRaises(HTTPError) as e:self.fetch(**kwargs)
        self.assertEqual(e.exception.code,code)
    def test_host_rebinding(self):self.assert_status(403,headers={'Host':'evil.example'})
    def test_cross_origin(self):self.assert_status(403,headers={'Origin':'https://evil.example'})
    def test_cross_site(self):self.assert_status(403,headers={'Sec-Fetch-Site':'cross-site'})
    def test_post(self):self.assert_status(405,method='POST')
    def test_config_not_served(self):self.assert_status(404,path='/config.json')
    def test_traversal(self):self.assert_status(404,path='/../core.py')


class ReadOnlyGuardTests(unittest.TestCase):
    def test_no_simulator_mutation_calls(self):
        forbidden={'tick','apply_settings','load_world','reload_world','spawn_actor','try_spawn_actor','destroy','apply_control','set_autopilot','apply_batch','apply_batch_sync','set_transform','set_location','set_target_velocity','set_simulate_physics','set_weather','get_lightmanager','set_light_state'}
        tree=ast.parse((ROOT/'bridge.py').read_text(encoding='utf-8'))
        calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)}
        self.assertFalse(calls & forbidden)
        direct={n.func.id for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
        self.assertFalse(direct & {'eval','exec','compile'})


class ControlProxyTests(unittest.TestCase):
    def test_validate_control_url_localhost_only(self):
        self.assertIsNone(validate_control_url(None))
        self.assertEqual(validate_control_url('http://127.0.0.1:8767/'), 'http://127.0.0.1:8767')
        self.assertEqual(validate_control_url('http://localhost:8767'), 'http://localhost:8767')
        for bad in (
            'https://127.0.0.1:8767',
            'http://192.168.0.10:8767',
            'http://evil.example:8767',
            'http://127.0.0.1:80',
            'http://user:pass@127.0.0.1:8767',
            'http://127.0.0.1:8767/api',
        ):
            with self.assertRaises(ValueError):
                validate_control_url(bad)

    def test_read_only_default_blocks_control_post(self):
        store = Store(config())
        store.unavailable('offline')
        server = LocalServer(('127.0.0.1', 0), handler_for(store, 0))
        port = server.server_port
        server.RequestHandlerClass = handler_for(store, port)
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f'http://127.0.0.1:{port}/api/state', timeout=3) as r:
                st = json.load(r)
            self.assertFalse(st['control_enabled'])
            with urlopen(f'http://127.0.0.1:{port}/api/control/status', timeout=3) as r:
                cs = json.load(r)
            self.assertFalse(cs['enabled'])
            req = Request(
                f'http://127.0.0.1:{port}/api/control/weather',
                data=b'{"preset":"HardRainNoon"}',
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            with self.assertRaises(HTTPError) as e:
                urlopen(req, timeout=3)
            self.assertEqual(e.exception.code, 405)
        finally:
            server.shutdown()
            server.server_close()
            th.join()

    def test_proxy_forwards_whitelisted_routes_and_enforces_security(self):
        from http.server import BaseHTTPRequestHandler
        received = []

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def _send(self, code, obj):
                raw = json.dumps(obj).encode('utf-8')
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            def do_GET(self):
                received.append(('GET', self.path, None))
                self._send(200, {'ok': True, 'weather': {'preset': 'ClearNight'}, 'npcs': {'vehicles': 2, 'walkers': 3}})
            def do_POST(self):
                n = int(self.headers.get('Content-Length', '0'))
                body = json.loads(self.rfile.read(n).decode('utf-8')) if n else {}
                received.append(('POST', self.path, body))
                self._send(202, {'ok': True, 'queued': True, 'path': self.path})

        upstream = LocalServer(('127.0.0.1', 0), MockUpstream)
        uport = upstream.server_port
        uth = threading.Thread(target=upstream.serve_forever, daemon=True)
        uth.start()

        store = Store(config())
        store.unavailable('offline')
        server = LocalServer(('127.0.0.1', 0), handler_for(store, 0))
        port = server.server_port
        server.RequestHandlerClass = handler_for(store, port, control_url=f'http://127.0.0.1:{uport}')
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f'http://127.0.0.1:{port}/api/state', timeout=3) as r:
                self.assertTrue(json.load(r)['control_enabled'])
            with urlopen(f'http://127.0.0.1:{port}/api/control/status', timeout=3) as r:
                st = json.load(r)
            self.assertTrue(st['ok'])
            self.assertEqual(st['weather']['preset'], 'ClearNight')

            for route, upath, payload in (
                ('/api/control/weather', '/api/env/weather', {'preset': 'HardRainNoon', 'low_reflection_rain': True}),
                ('/api/control/vehicles', '/api/env/vehicles', {'count': 4, 'seed': 7, 'clear_m': 40}),
                ('/api/control/walkers', '/api/env/walkers', {'count': 6, 'seed': 7, 'cross_factor': 0.25}),
                ('/api/control/reset', '/api/env/reset', {'preset': 'ClearNoon'}),
                ('/api/control/event', '/api/env/event', {'action': {'type': 'ped_cross', 'params': {}}}),
                ('/api/control/event/cancel', '/api/env/event/cancel', {}),
                ('/api/control/event/plan', '/api/env/event/plan', {'action': {'type': 'ped_cross', 'params': {}}}),
                ('/api/control/scenarios', '/api/env/scenarios', {'id': 'custom_demo', 'title': 'Custom Demo', 'action': {'type': 'ped_cross', 'params': {}}}),
                ('/api/control/scenarios/trigger', '/api/env/scenarios/trigger', {'id': 'builtin_ped_cross'}),
            ):
                req = Request(
                    f'http://127.0.0.1:{port}{route}',
                    data=json.dumps(payload).encode('utf-8'),
                    headers={'Content-Type': 'application/json'},
                    method='POST',
                )
                with urlopen(req, timeout=3) as r:
                    self.assertEqual(r.status, 202)
                    self.assertEqual(json.load(r)['path'], upath)

            with urlopen(f'http://127.0.0.1:{port}/api/control/scenarios', timeout=3) as r:
                self.assertEqual(r.status, 200)
                self.assertTrue(json.load(r)['ok'])

            # Security checks on POST proxy: cross-origin, PUT, non-control POST, unknown control route, bad JSON
            with self.assertRaises(HTTPError) as e:
                urlopen(Request(f'http://127.0.0.1:{port}/api/control/weather', data=b'{}', headers={'Origin': 'https://evil.example'}, method='POST'), timeout=3)
            self.assertEqual(e.exception.code, 403)
            with self.assertRaises(HTTPError) as e:
                urlopen(Request(f'http://127.0.0.1:{port}/api/control/weather', data=b'{}', method='PUT'), timeout=3)
            self.assertEqual(e.exception.code, 405)
            with self.assertRaises(HTTPError) as e:
                urlopen(Request(f'http://127.0.0.1:{port}/', data=b'{}', method='POST'), timeout=3)
            self.assertEqual(e.exception.code, 405)
            with self.assertRaises(HTTPError) as e:
                urlopen(Request(f'http://127.0.0.1:{port}/api/control/unknown', data=b'{}', method='POST'), timeout=3)
            self.assertEqual(e.exception.code, 404)
            with self.assertRaises(HTTPError) as e:
                urlopen(Request(f'http://127.0.0.1:{port}/api/control/weather', data=b'not-json', method='POST'), timeout=3)
            self.assertEqual(e.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            th.join()
            upstream.shutdown()
            upstream.server_close()
            uth.join()

    def test_proxy_unreachable_upstream_returns_502_sanitized(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            dead_port = sock.getsockname()[1]
        store = Store(config())
        store.unavailable('offline')
        server = LocalServer(('127.0.0.1', 0), handler_for(store, 0))
        port = server.server_port
        server.RequestHandlerClass = handler_for(store, port, control_url=f'http://127.0.0.1:{dead_port}')
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with self.assertRaises(HTTPError) as e:
                urlopen(f'http://127.0.0.1:{port}/api/control/status', timeout=3)
            self.assertEqual(e.exception.code, 502)
            body = json.loads(e.exception.read().decode('utf-8'))
            self.assertEqual(body['error'], 'control_unreachable')
        finally:
            server.shutdown()
            server.server_close()
            th.join()

    def test_read_only_vision_stream_proxy_and_offline_fallback(self):
        from http.server import BaseHTTPRequestHandler
        self.assertIsNone(validate_vision_url('none'))
        self.assertEqual(validate_vision_url('http://127.0.0.1:8766/'), 'http://127.0.0.1:8766')
        with self.assertRaises(ValueError):
            validate_vision_url('http://evil.example:8766')

        class MockVision(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass
            def do_GET(self):
                if self.path == '/':
                    body = b'<html>3-Camera Vision</html>'
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == '/stream.mjpg':
                    chunk = b'--frame\r\nContent-Type: image/jpeg\r\n\r\nFAKEJPEG\r\n'
                    self.send_response(200)
                    self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                    self.send_header('Content-Length', str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(404)
                    self.end_headers()

        v_srv = LocalServer(('127.0.0.1', 0), MockVision)
        vport = v_srv.server_port
        vth = threading.Thread(target=v_srv.serve_forever, daemon=True)
        vth.start()

        store = Store(config())
        store.unavailable('offline')
        server = LocalServer(('127.0.0.1', 0), handler_for(store, 0))
        port = server.server_port
        server.RequestHandlerClass = handler_for(store, port, vision_url=f'http://127.0.0.1:{vport}')
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            with urlopen(f'http://127.0.0.1:{port}/api/state', timeout=3) as r:
                st = json.load(r)
            self.assertTrue(st['vision_enabled'])
            self.assertEqual(st['camera_layout'], '3cam_wide')
            self.assertEqual(st['cameras'], ['front', 'left', 'right_wide'])
            self.assertFalse(st['control_enabled'])

            with urlopen(f'http://127.0.0.1:{port}/api/vision/status', timeout=3) as r:
                vs = json.load(r)
            self.assertTrue(vs['enabled'])
            self.assertTrue(vs['online'])
            self.assertEqual(vs['cameras'], ['front', 'left', 'right_wide'])

            with urlopen(f'http://127.0.0.1:{port}/api/vision/stream.mjpg', timeout=3) as r:
                self.assertIn('multipart/x-mixed-replace', r.headers['Content-Type'])
                self.assertIn(b'FAKEJPEG', r.read())

            # Shut down upstream vision viewer -> bridge degrades gracefully (online=False, stream 502)
            v_srv.shutdown()
            v_srv.server_close()
            vth.join()
            with urlopen(f'http://127.0.0.1:{port}/api/vision/status', timeout=3) as r:
                vs_off = json.load(r)
            self.assertTrue(vs_off['enabled'])
            self.assertFalse(vs_off['online'])
            with self.assertRaises(HTTPError) as e:
                urlopen(f'http://127.0.0.1:{port}/api/vision/stream.mjpg', timeout=3)
            self.assertEqual(e.exception.code, 502)
        finally:
            server.shutdown()
            server.server_close()
            th.join()


class CLITests(unittest.TestCase):
    def test_real_offline_process(self):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        process=subprocess.Popen([sys.executable,str(ROOT/'bridge.py'),'--offline','--port',str(port)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
        try:
            ready=threading.Event();captured=[]
            def read_ready():
                captured.append(process.stdout.readline());ready.set()
            threading.Thread(target=read_ready,daemon=True).start()
            self.assertTrue(ready.wait(5),'CLI did not become ready')
            self.assertIn('ROAD:',captured[0])
            with urlopen('http://127.0.0.1:'+str(port)+'/api/state',timeout=3) as response:
                data=json.load(response)
            self.assertEqual(data['status'],'offline');self.assertIsNone(data['bus']);self.assertIsNone(data['eta'])
        finally:
            process.terminate();process.communicate(timeout=5)


def html_route():
    import re
    html = (ROOT/'index.html').read_text(encoding='utf-8')
    return json.loads(re.search(r'const TOWN10_ROUTE=(\[.*?\]);', html).group(1))


def seg_distance(p, a, b):
    dx, dy = b[0]-a[0], b[1]-a[1]; L2 = dx*dx+dy*dy
    t = 0 if L2 < 1e-12 else max(0, min(1, ((p[0]-a[0])*dx+(p[1]-a[1])*dy)/L2))
    return math.hypot(p[0]-a[0]-t*dx, p[1]-a[1]-t*dy)


class ReferenceRouteTests(unittest.TestCase):
    """The embedded Town10 route must lie on xodr driving-lane centerlines (fixture built by tools/build_route.py)."""
    @classmethod
    def setUpClass(cls):
        cls.pts = html_route()
        cls.lanes = json.loads((ROOT/'tests/fixtures/town10_lane_centerlines.json').read_text())
        cls.segs = [(l[i], l[i+1]) for l in cls.lanes for i in range(len(l)-1)]

    def nearest_lane(self, p):
        return min(seg_distance(p, a, b) for a, b in self.segs if abs(a[0]-p[0]) < 15 and abs(a[1]-p[1]) < 15)

    def test_route_stays_on_lane_centerlines(self):
        # 1.75 m = half a lane: only reached mid lane-change; elsewhere the path sits on a centerline.
        dev = [self.nearest_lane(p) for p in self.pts]
        self.assertLess(max(dev), 2.0)
        self.assertLess(sorted(dev)[int(.95*len(dev))], 0.5)
        self.assertLess(sorted(dev)[int(.90*len(dev))], 0.15)

    def test_route_is_dense_smooth_closed_loop(self):
        steps = [math.dist(a, b) for a, b in zip(self.pts, self.pts[1:])]
        self.assertLess(max(steps), 1.1)
        self.assertLess(math.dist(self.pts[0], self.pts[-1]), .01)
        h = [math.atan2(b[1]-a[1], b[0]-a[0]) for a, b in zip(self.pts, self.pts[1:])]
        turn = sorted(math.degrees(abs((y-x+math.pi) % (2*math.pi)-math.pi)) for x, y in zip(h, h[1:]))
        self.assertLess(turn[int(.99*len(turn))], 8.0)
        self.assertLess(turn[-1], 20.0)

    def test_route_passes_all_stops_in_order(self):
        c = config()
        self.assertEqual(len(c['stops']), 9)
        for s in c['stops']:
            self.assertLess(min(math.dist(s['position'], p) for p in self.pts), 2.2)
        r = Route(self.pts, c['stops'], 'Town10HD_Opt')
        self.assertAlmostEqual(r.length, 1813.6, delta=5.0)
        cyclic = [(x - r.stop_s[0]) % r.length for x in r.stop_s]
        self.assertEqual(cyclic, sorted(cyclic))

    def test_config_points_equal_html_route(self):
        self.assertEqual(config()['route']['points'], self.pts)

    def test_eta_uses_arc_length_along_path(self):
        c = config(); r = Route(self.pts, c['stops'], 'Town10HD_Opt')
        q = r.project(self.pts[50]); eta = estimate(r, q, c['stops'], c['eta'])
        straight = math.dist(self.pts[50], c['stops'][1]['position'])
        self.assertAlmostEqual(eta[1]['distance_m'], r.stop_s[1]-q['s'], delta=1)
        self.assertGreater(eta[1]['distance_m'], straight+10)  # follows the road, not a straight cut

    def test_fixture_matches_xodr_when_available(self):
        import os
        xodr = os.environ.get('ROAD_XODR', str(ROOT.parent/'town10_busstops'/'Town10HD.xodr'))
        if not Path(xodr).is_file():
            self.skipTest('Town10HD.xodr not available; set ROAD_XODR to check')
        sys.path.insert(0, str(ROOT/'tools'))
        from lanegraph import lane_pieces
        P = lane_pieces(xodr)
        self.assertEqual(len(P), len(self.lanes))
        for p, f in zip(P, self.lanes):
            self.assertLess(math.dist(p['pts'][0], f[0]), .02); self.assertLess(math.dist(p['pts'][-1], f[-1]), .02)



def point_in_ring(p, ring):
    x, y = p; inside = False
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]+ring[:1]):
        if (y1 > y) != (y2 > y) and x < (x2-x1)*(y-y1)/(y2-y1)+x1: inside = not inside
    return inside


class DisplayRouteTests(unittest.TestCase):
    """Display-only geometry: smoothed road shape and lane-accurate 9-stop display loop."""
    @classmethod
    def setUpClass(cls):
        import re
        html = (ROOT/'index.html').read_text(encoding='utf-8')
        m_center = re.search(r'const TOWN10_CENTER_ROUTE=(\[.*?\]);', html)
        if m_center:
            cls.center = json.loads(m_center.group(1))
        else:
            assert 'const TOWN10_CENTER_ROUTE=TOWN10_ROUTE;' in html
            cls.center = json.loads(re.search(r'const TOWN10_ROUTE=(\[.*?\]);', html).group(1))
        cls.shape = json.loads(re.search(r'const TOWN10_ROAD_SHAPE=(\[.*?\]);\n', html).group(1))
        cls.lanes = json.loads((ROOT/'tests/fixtures/town10_lane_centerlines.json').read_text())
        cls.lane_segs = [(l[i], l[i+1]) for l in cls.lanes for i in range(len(l)-1)]
        cls.rings = [r for part in cls.shape for r in part]
        cls.edges = [(r[i], r[(i+1) % len(r)]) for r in cls.rings for i in range(len(r))]

    def inside_road(self, p):
        return any(sum(point_in_ring(p, r) for r in part) % 2 == 1 for part in self.shape)

    def test_centre_route_inside_road_band_with_margin(self):
        # Lane-accurate loop runs along driving-lane centerlines (half-lane ~1.75 m inside carriageway edge).
        for p in self.center:
            self.assertTrue(self.inside_road(p), p)
            self.assertGreater(min(seg_distance(p, a, b) for a, b in self.edges), 1.2, p)

    def test_centre_route_on_road_midlines_away_from_junctions(self):
        # Display route is now lane-accurate (TOWN10_CENTER_ROUTE = TOWN10_ROUTE), staying tightly on xodr driving lanes.
        devs = [
            min(seg_distance(p, a, b) for a, b in self.lane_segs if abs(a[0]-p[0]) < 15 and abs(a[1]-p[1]) < 15)
            for p in self.center
        ]
        self.assertGreater(len(devs), 1500)
        self.assertLess(sorted(devs)[int(0.90*len(devs))], 0.15)
        self.assertLess(max(devs), 2.0)

    def test_centre_route_smooth_closed_and_near_stops(self):
        c = self.center
        self.assertLess(math.dist(c[0], c[-1]), .01)
        self.assertLess(max(math.dist(a, b) for a, b in zip(c, c[1:])), 1.1)
        h = [math.atan2(b[1]-a[1], b[0]-a[0]) for a, b in zip(c, c[1:])]
        turns = sorted(math.degrees(abs((y-x+math.pi) % (2*math.pi)-math.pi)) for x, y in zip(h, h[1:]))
        self.assertLess(turns[int(0.99*len(turns))], 8.0)
        self.assertLess(turns[-1], 20.0)
        for s in config()['stops']:  # all 9 kerbside stops sit cleanly beside the lane loop
            self.assertLess(min(math.dist(s['position'], p) for p in c), 2.5)

    def test_road_shape_is_clean(self):
        self.assertEqual(len(self.shape), 1)   # one connected network, no stray blobs
        self.assertLessEqual(len(self.rings), 8)

if __name__=='__main__':unittest.main(verbosity=2)
