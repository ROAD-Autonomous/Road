"""HYBRID2 recorder: --rec_actors projection / visibility / ego-lane lights, instance camera + actors.jsonl, NPC spawn
(seeded, clear zone, cleanup) on tests/fake_carla.py, CLI defaults, YOLO converter + target counts. No real CARLA (CARLA 미검증)."""
import json, math, os, types
import numpy as np
import pytest
from road_vision import config as C
from carla_bridge import actor_labels as AL
from tests import fake_carla as FC


def _cam(x=0.0, y=0.0, z=3.0, pitch=0.0, yaw=0.0):
    return AL.tf_matrix(FC.Location(x, y, z), FC.Rotation(pitch=pitch, yaw=yaw))


class BB:
    def __init__(self, ex, ey, ez, loc=(0, 0, 0), rot=None):
        self.extent, self.location, self.rotation = FC.Vector3D(ex, ey, ez), FC.Vector3D(*loc), rot


def test_projection_centre_right_behind_and_pitch():
    K = AL.intrinsics(640, 360, 90.0)
    ahead = AL.bbox_corners(BB(2, 1, 1), AL.tf_matrix(FC.Location(20, 0, 3), FC.Rotation()))
    box, trunc, depth = AL.project(ahead, _cam(), K, 640, 360)
    assert abs((box[0] + box[2]) / 2 - 320) < 0.5 and abs((box[1] + box[3]) / 2 - 180) < 0.5 and trunc == 0.0
    assert abs((box[2] - box[0]) - 320 * 2 / 18 * 2 / 2 * 1) < 40                    # ~ f * 2 m / 18-22 m
    right = AL.bbox_corners(BB(2, 1, 1), AL.tf_matrix(FC.Location(20, 4, 3), FC.Rotation()))
    assert AL.project(right, _cam(), K, 640, 360)[0][0] > 330                         # CARLA +y = right of the image
    behind = AL.bbox_corners(BB(2, 1, 1), AL.tf_matrix(FC.Location(-20, 0, 3), FC.Rotation()))
    assert AL.project(behind, _cam(), K, 640, 360) is None
    down = AL.project(ahead, _cam(pitch=-10.0), K, 640, 360)[0]                       # camera looks down -> object rises
    assert (down[1] + down[3]) / 2 < 180 - 50
    up_obj = AL.bbox_corners(BB(2, 1, 1), AL.tf_matrix(FC.Location(20, 0, 8), FC.Rotation()))
    assert AL.project(up_obj, _cam(), K, 640, 360)[0][3] < 180                        # higher in the world = higher in the image


def test_bbox_corners_follow_actor_yaw_and_truncation():
    c = AL.bbox_corners(BB(3, 1, 1), AL.tf_matrix(FC.Location(10, 0, 0), FC.Rotation(yaw=90)))
    assert np.allclose(sorted(set(np.round(c[:, 0], 6))), [9, 11]) and np.allclose(sorted(set(np.round(c[:, 1], 6))), [-3, 3])
    K = AL.intrinsics(640, 360, 90.0)
    side = AL.bbox_corners(BB(2, 1, 1), AL.tf_matrix(FC.Location(6, 7, 3), FC.Rotation()))
    box, trunc, _ = AL.project(side, _cam(), K, 640, 360)
    assert box[2] == 639.0 and 0.0 < trunc < 1.0


def test_visibility_inst_then_semantic_fallback():
    tags = np.zeros((50, 50), np.int32); ids = np.zeros((50, 50), np.int32)
    tags[10:20, 10:20] = 14; ids[10:15, 10:20] = 77
    assert AL.visibility([10, 10, 19, 19], "vehicle", 77, tags, ids) == (0.5, "inst")
    assert AL.visibility([10, 10, 19, 19], "vehicle", 99, tags, ids) == (1.0, "sem")   # id mismatch -> semantic share
    assert AL.visibility([10, 10, 19, 19], "vehicle", 77) == (None, None)
    bgra = np.zeros((2, 2, 4), np.uint8); bgra[0, 0] = (1, 2, 14, 255)
    t, i = AL.decode_inst(bgra)
    assert t[0, 0] == 14 and i[0, 0] == 2 + 256


class TL:
    type_id = "traffic.traffic_light"
    def __init__(self, id_, x, state, lane=(1, -1)):
        self.id, self.x, self.state, self.lane = id_, x, state, lane
    def get_light_boxes(self):
        return [BB(0.3, 0.3, 0.6, loc=(self.x, -3.0, 5.0))]
    def get_state(self):
        return self.state
    def get_affected_lane_waypoints(self):
        return [types.SimpleNamespace(road_id=self.lane[0], lane_id=self.lane[1])]


class MiniWorld:
    def __init__(self, acts, tls):
        self.acts, self.tls = acts, tls
    def get_actors(self):
        def f(p):
            if "traffic_light" in p:
                return list(self.tls)
            pre = p.rstrip("*")
            return [a for a in self.acts if a.type_id.startswith(pre)]
        return types.SimpleNamespace(filter=f)


def _actor(id_, type_id, x, y, ex=2.0):
    a = types.SimpleNamespace(id=id_, type_id=type_id, bounding_box=BB(ex, 1.0, 1.0, loc=(0, 0, 1.0)))
    a.get_transform = lambda: FC.Transform(FC.Location(x, y, 0.0), FC.Rotation())
    return a


def test_frame_objects_classes_lights_and_ego_lane():
    ego = _actor(1, "vehicle.fusorosa", 0, 0, 6.0)
    ego.is_at_traffic_light = lambda: False
    car, ped, far = _actor(2, "vehicle.tesla.model3", 25, 0), _actor(3, "walker.pedestrian.0001", 15, 3, 0.3), _actor(4, "vehicle.x", 200, 0)
    w = MiniWorld([ego, car, ped, far], [TL(10, 30, "Red"), TL(11, 30, "Green", lane=(5, 1))])
    objs = AL.frame_objects(w, ego, _cam(x=0.0), AL.intrinsics(640, 360, 90.0), 640, 360, FC.Map(), FC)
    by = {(o["cls"], o["id"]): o for o in objs}
    assert ("vehicle", 2) in by and ("person", 3) in by and ("vehicle", 4) not in by and ("vehicle", 1) not in by
    assert by[("traffic_light", 10)]["state"] == "Red" and by[("traffic_light", 10)]["ego_lane"] is True
    assert by[("traffic_light", 11)]["ego_lane"] is False
    assert by[("vehicle", 2)]["vis"] is None and 20 < by[("vehicle", 2)]["dist"] < 30


def test_recorder_inst_actors_and_data_check(tmp_path):
    from carla_bridge import recorder as RC
    from eval import data_check as DC
    r = RC.Recorder(str(tmp_path / "run"), 10.0, dict(rec_actors=True, inst=True), 0.05)
    for k in range(3):
        r.due()
        r.write(np.zeros((36, 64, 3), np.uint8), None, dict(t=0.1 * k), inst_bgra=np.zeros((36, 64, 4), np.uint8),
                objs=[dict(cls="vehicle", id=5, bbox=[1, 2, 30, 20], trunc=0, dist=10, vis=0.5)] if k else [])
    r.close()
    assert len(os.listdir(tmp_path / "run" / "inst")) == 3
    lines = [json.loads(x) for x in open(tmp_path / "run" / "actors.jsonl")]
    assert [x["n"] for x in lines] == [0, 1, 2] and lines[0]["objs"] == []
    rep, _ = DC.check_run(str(tmp_path / "run"))
    assert rep["inst"] == 3 and rep["actors_frames"] == 3 and not rep["errors"]
    os.remove(tmp_path / "run" / "inst" / "000002.png")         # (test fixture only)
    assert any("instance PNG" in e for e in DC.check_run(str(tmp_path / "run"))[0]["errors"])


class World2(FC.World):
    """fake_carla World + the calls carla_bridge/npc.py and actor_labels.py need (vehicles / walkers listed)."""
    def __init__(self):
        super().__init__(); self.nav_k = 0; self.ped_seed = None
    def get_actors(self):
        base = super().get_actors()
        def f(p):
            if "traffic_light" in p:
                return base.filter(p)
            pre = p.rstrip("*")
            return [a for a in self.actors if a.type_id.startswith(pre) and a.parent is None]
        return types.SimpleNamespace(filter=f)
    def get_random_location_from_navigation(self):
        self.nav_k += 1
        return FC.Location(100.0 + (self.nav_k * 137.0) % 900.0, 6.0, 0.0)
    def set_pedestrians_seed(self, s): self.ped_seed = s
    def set_pedestrians_cross_factor(self, f): pass


class Client2(FC.Client):
    def __init__(self):
        self.world, self.batches = World2(), []
    def apply_batch(self, cmds):
        self.batches.append(cmds)
        for c in cmds:
            if isinstance(c, tuple) and c[0] == "destroy":
                c[1].destroy()


def test_run_row_npc_rec_actors_real_signals_on_fake_carla(monkeypatch, tmp_path):
    from eval import carla_route as CR, carla_run as R
    from carla_bridge import npc as NP
    for n, f in dict(set_autopilot=lambda self, on, port=8000: setattr(self, "auto", on), start=lambda self: None,
                     go_to_location=lambda self, l: None, set_max_speed=lambda self, v: None).items():
        monkeypatch.setattr(FC.Actor, n, f, raising=False)
    greens = []
    monkeypatch.setattr(FC.Actor, "set_state", lambda self, s: greens.append(s))
    xs = np.arange(100.0, 1000.0, 1.0)
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (np.c_[xs, np.zeros_like(xs)],
                        {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}, 1.0))
    client = Client2(); world = client.get_world()
    monkeypatch.setattr(world.map, "get_spawn_points", lambda: [FC.Transform(FC.Location(x, 0, 0)) for x in (195.0, 290.0, 360.0, 900.0)])
    sc = dict(R.route9(), v0=0.0)
    r = R.run_row(client, world, FC, sc, dump_root=str(tmp_path), seg=dict(start_s=200.0, end_s=260.0, jit=(0.0, 0.0)),
                  record=dict(dir=str(tmp_path / "rec"), hz=10.0), npc=dict(vehicles=3, walkers=3, seed=7),
                  rec_actors=True, real_signals=True)
    assert "error" not in r, r
    run = tmp_path / "rec" / os.listdir(tmp_path / "rec")[0]
    meta = json.load(open(run / "meta.json"))
    assert meta["npc"]["vehicles"] == 3 and meta["npc"]["walkers"] == 3 and meta["inst"] and meta["real_signals"]
    labs = open(run / "labels.jsonl").read().splitlines()
    acts = [json.loads(x) for x in open(run / "actors.jsonl")]
    assert len(acts) == len(labs) == len(os.listdir(run / "inst")) > 0
    assert any(o["cls"] == "vehicle" and o["vis_src"] in ("inst", "sem") for a in acts for o in a["objs"])
    assert world.ped_seed == 7 and greens == []                  # real_signals: nothing forced green
    left = [a for a in world.actors if a.type_id.startswith(("vehicle.*", "walker", "controller"))]
    assert left == []                                            # NPCs destroyed in the finally block
    sp = [a for a in NP.spawn(client, world, FC, 4, 0, 7, (200.0, 0.0)).vehicles]
    assert sorted(a.tf.location.x for a in sp) == [290.0, 360.0, 900.0]   # 195 m point is inside the 40 m clear zone


def test_npc_seed_is_deterministic():
    from carla_bridge import npc as NP
    def xs(seed):
        c = Client2(); w = c.get_world()
        w.map.get_spawn_points = lambda: [FC.Transform(FC.Location(x, 0, 0)) for x in range(100, 1000, 50)]
        FC.Actor.set_autopilot = lambda self, on, port=8000: None
        return [a.tf.location.x for a in NP.spawn(c, w, FC, 5, 0, seed, (0.0, 0.0)).vehicles]
    assert xs(3) == xs(3) and xs(3) != xs(4)
    del FC.Actor.set_autopilot


def test_cli_flags_default_off():
    from eval import carla_run as R
    a = types.SimpleNamespace(seed=5, record=None)
    assert R.hy2_cfg(a) == dict(npc=None, rec_actors=False, real_signals=False)
    a = types.SimpleNamespace(seed=5, record="x", npc_vehicles=10, npc_walkers=0, npc_seed=None, rec_actors=True, real_signals=False)
    assert R.hy2_cfg(a, rep=2)["npc"] == dict(vehicles=10, walkers=0, seed=7)
    with pytest.raises(SystemExit):
        R.hy2_cfg(types.SimpleNamespace(seed=0, record=None, rec_actors=True))
    src = open(R.__file__, encoding="utf-8").read()
    for f in ("--npc_vehicles", "--npc_walkers", "--npc_seed", "--rec_actors", "--real_signals", "--weather"):
        assert f'"{f}"' in src
    assert R.apply_weather(None, FC, None) is None


def _synth_rec(root, name, n=6):
    import cv2
    d = os.path.join(root, name); os.makedirs(os.path.join(d, "rgb"))
    with open(os.path.join(d, "actors.jsonl"), "w") as fh:
        for k in range(n):
            cv2.imwrite(os.path.join(d, "rgb", f"{k:06d}.jpg"), np.zeros((360, 640, 3), np.uint8))
            objs = [dict(cls="vehicle", id=2, bbox=[100, 150, 200, 220], trunc=0.0, dist=12.0, vis=0.8),
                    dict(cls="person", id=3, bbox=[300, 150, 310, 160], trunc=0.0, dist=30.0, vis=0.9),      # 10 px tall: kept
                    dict(cls="vehicle", id=4, bbox=[0, 0, 5, 5], trunc=0.0, dist=60.0, vis=0.9),            # too small
                    dict(cls="traffic_light", id=9, bbox=[400, 40, 408, 60], trunc=0.0, dist=25.0, vis=0.5,
                         state="Red" if k % 2 else "Green", ego_lane=True),
                    dict(cls="traffic_light", id=8, bbox=[500, 40, 508, 60], trunc=0.0, dist=25.0, vis=0.05,
                         state="Red", ego_lane=False)]                                                     # vis too low
            fh.write(json.dumps(dict(n=k, objs=objs)) + "\n")
    return d


def test_to_yolo_convert_and_counts(tmp_path):
    from carla_bridge import to_yolo as TY
    runs = [_synth_rec(str(tmp_path / "rec"), f"route9_x{k}") for k in range(3)]
    c = TY.counts(TY.find_runs([str(tmp_path / "rec")]))
    assert c["total"]["frames"] == 18 and c["total"]["car_frames"] == 18 and c["total"]["red_yellow_frames"] == 9
    assert c["all_ok"] is False and c["targets"]["car_frames"]["target"] == 5000
    man = TY.convert(runs, str(tmp_path / "y"), tl_states=True, val_pats=["*x2"], w=640, h=360)
    assert man["images"] == {"train": 12, "val": 6} and man["objects"]["tl_red"] == 9 and man["objects"]["tl_green"] == 9
    lab = open(tmp_path / "y" / "labels" / "train" / "route9_x0__000001.txt").read().split("\n")
    v = [float(x) for x in lab[0].split()]
    assert v[0] == 0 and abs(v[1] - 150 / 640) < 1e-5 and abs(v[4] - 70 / 360) < 1e-5
    assert {l.split()[0] for l in lab if l} == {"0", "1", "2"}
    assert len(open(tmp_path / "y" / "lights.jsonl").read().splitlines()) == 18
    assert "tl_unknown" in open(tmp_path / "y" / "data.yaml").read()
    assert os.path.isfile(os.path.join(runs[0], "rgb", "000000.jpg"))       # the recording is untouched




def test_lan_recv_scope(tmp_path):
    """eval/lan_recv.py on localhost: wrong IP 403, wrong name 400, existing file 409, good part 201 + sha256."""
    import hashlib, http.client, threading, http.server
    from eval import lan_recv as LR
    done = []
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LR.make_handler("127.0.0.1", "rec_x.part", str(tmp_path), done))
    th = threading.Thread(target=srv.serve_forever, daemon=True); th.start()
    def put(name, body=b"abc"):
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1]); c.request("PUT", "/" + name, body)
        r = c.getresponse(); return r.status, r.read()
    st, body = put("rec_x.part00")
    assert st == 201 and body.decode().strip() == hashlib.sha256(b"abc").hexdigest()
    assert put("other.bin")[0] == 400 and put("rec_x.part00")[0] == 409
    srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LR.make_handler("10.9.9.9", "rec_x.part", str(tmp_path), []))
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    c = http.client.HTTPConnection("127.0.0.1", srv2.server_address[1]); c.request("PUT", "/rec_x.part01", b"z")
    assert c.getresponse().status == 403
    srv.shutdown(); srv2.shutdown()
    assert open(tmp_path / "rec_x.part00", "rb").read() == b"abc" and done[0][0] == "rec_x.part00"


def test_to_yolo_draw_writes_only_outside(tmp_path):
    from carla_bridge import to_yolo as TY
    run = _synth_rec(str(tmp_path / "rec"), "route_ppt_d0", n=3)
    before = sorted(os.listdir(run))
    assert TY.draw([run], str(tmp_path / "ov"), n=5) == 3
    assert len(os.listdir(tmp_path / "ov")) == 3 and sorted(os.listdir(run)) == before
