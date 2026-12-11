"""Minimal stand-in for the carla 0.9.15 Python API (box tests only; NOT a simulator of CARLA behaviour).
A straight east-going lane (y = 0) from x = 0 to 2000 m, one ego physics model (throttle/brake -> accel), sensors that
deliver a uniform grey image per tick. Enough to execute eval/carla_run.run_row end to end and catch API-usage errors."""
import math, types
import numpy as np

FAKE_THR_A, FAKE_THR_EXP, FAKE_BRK_A, FAKE_L_EFF = 2.0, 1.3, 6.0, 5.2   # known truth for the carla_calib fitting test
# R9: two effects that the R8 fake lacked and the real CARLA bus showed (calib 2026-11-23: every brake level 0.2-1.0 got
# only 4 samples in the 1-7 m/s band after a set_target_velocity teleport).
#  - TELEPORT SLIP: set_target_velocity sets the body speed but not the wheel speed. While the body is faster than the
#    wheels (which follow the pedals from 0), tyre slip decelerates the body at FAKE_SLIP_A regardless of the pedals.
#    30 m/s^2 is chosen to reproduce the observed symptom (7 -> 1 m/s in <= 4 ticks), it is NOT a CARLA physics value.
#  - BRAKE LAG: brake torque builds up as a first-order lag (FAKE_BRK_TAU) like a pneumatic bus brake (real buses
#    ~0.2-0.5 s; 0.1 s keeps the fit truth within 2 % after carla_calib's 0.5 s skip).
FAKE_SLIP_A, FAKE_BRK_TAU = 30.0, 0.1

class Vector3D:
    def __init__(self, x=0.0, y=0.0, z=0.0): self.x, self.y, self.z = x, y, z
class Location(Vector3D):
    def distance(self, o): return math.dist((self.x, self.y, self.z), (o.x, o.y, o.z))
class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0): self.pitch, self.yaw, self.roll = pitch, yaw, roll
class Transform:
    def __init__(self, location=None, rotation=None):
        self.location, self.rotation = location or Location(), rotation or Rotation()
class VehicleControl:
    def __init__(self, throttle=0.0, steer=0.0, brake=0.0, hand_brake=False, reverse=False, manual_gear_shift=False, gear=0):
        self.throttle, self.steer, self.brake = throttle, steer, brake
        self.hand_brake, self.reverse, self.manual_gear_shift, self.gear = hand_brake, reverse, manual_gear_shift, gear
class WorldSettings:   # field names = real 0.9.15 WorldSettings
    def __init__(self, synchronous_mode=False, no_rendering_mode=False, fixed_delta_seconds=None, substepping=True,
                 max_substep_delta_time=0.01, max_substeps=10, max_culling_distance=0.0, deterministic_ragdolls=False,
                 tile_stream_distance=3000.0, actor_active_distance=2000.0, spectator_as_ego=True):
        self.synchronous_mode, self.no_rendering_mode, self.fixed_delta_seconds = synchronous_mode, no_rendering_mode, fixed_delta_seconds
        self.substepping, self.max_substep_delta_time, self.max_substeps = substepping, max_substep_delta_time, max_substeps
        self.max_culling_distance, self.deterministic_ragdolls = max_culling_distance, deterministic_ragdolls
        self.tile_stream_distance, self.actor_active_distance, self.spectator_as_ego = tile_stream_distance, actor_active_distance, spectator_as_ego
class TrafficManager:
    def __init__(self, port=8000): self.port, self.sync = port, False
    def set_synchronous_mode(self, mode_switch): self.sync = mode_switch
    def get_port(self): return self.port
    def set_random_device_seed(self, seed): pass
class LaneType: Driving = 2
class TrafficLightState: Red, Yellow, Green, Off, Unknown = 0, 1, 2, 3, 4
class WeatherParameters: ClearNoon = 0
command = types.SimpleNamespace(DestroyActor=lambda a: ("destroy", a))

class LaneMarking:
    type = "Solid"

class Waypoint:
    def __init__(self, x, lane_id=-1):
        self.x, self.road_id, self.lane_id, self.s = x, 1, lane_id, x
        self.is_junction, self.lane_type = False, LaneType.Driving
        self.transform = Transform(Location(x, 0.0, 0.0), Rotation(yaw=0.0))
        self.lane_width = 3.5
        self.left_lane_marking = self.right_lane_marking = LaneMarking()
    def get_right_lane(self): return None
    def next(self, d): return [Waypoint(self.x + d)] if self.x + d <= 2000 else []
    def previous(self, d): return [Waypoint(self.x - d)] if self.x - d >= 0 else []

class Map:
    name = "Carla/Maps/Town10HD_Opt"
    def get_spawn_points(self): return [Transform(Location(x, 0, 0)) for x in (10.0, 400.0)]
    def get_waypoint(self, loc, project_to_road=True, lane_type=None): return Waypoint(max(0.0, min(2000.0, loc.x)))
    def generate_waypoints(self, d): return [Waypoint(x) for x in np.arange(0, 2000, d)]

class BBox:
    def __init__(self, ex): self.extent, self.location = Vector3D(ex, 1.2, 1.5), Vector3D(0, 0, 1.5)

class Actor:
    _n = 0
    def __init__(self, world, type_id, tf, parent=None):
        Actor._n += 1
        self.id, self.type_id, self.world, self.parent = Actor._n, type_id, world, parent
        self.tf, self.vel, self.ctrl, self.cb = tf, Vector3D(), VehicleControl(), None
        self.wheel_v, self.brk_eff = None, 0.0
        self.bounding_box = BBox(6.0 if "fusorosa" in type_id else 2.3)
    def get_transform(self): return self.tf
    def get_location(self): return self.tf.location
    def set_transform(self, tf): self.tf = tf
    def get_velocity(self): return self.vel
    def set_target_velocity(self, v):
        self.vel = v
        self.wheel_v = 0.0 if math.hypot(v.x, v.y) > 0.0 else None     # wheels not spun up -> slip until they match
    def set_simulate_physics(self, on): pass
    def apply_control(self, c): self.ctrl = c
    def get_physics_control(self):   # wheel position: world coords in cm (0.9.15 quirk); here front x+500 cm, rear x-100 cm
        x = self.tf.location.x * 100
        return types.SimpleNamespace(wheels=[types.SimpleNamespace(max_steer_angle=70.0, position=Vector3D(x + 500, -100, 0)),
                                             types.SimpleNamespace(max_steer_angle=70.0, position=Vector3D(x + 500, 100, 0)),
                                             types.SimpleNamespace(max_steer_angle=0.0, position=Vector3D(x - 100, -100, 0)),
                                             types.SimpleNamespace(max_steer_angle=0.0, position=Vector3D(x - 100, 100, 0))])
    def destroy(self):
        if self in self.world.actors: self.world.actors.remove(self)
        return True
    @property
    def is_alive(self): return self in self.world.actors
    def listen(self, cb): self.cb = cb
    def stop(self): self.cb = None
    def freeze(self, f): pass
    def set_state(self, s): pass
    def get_stop_waypoints(self): return [Waypoint(600.0)]

class Image:
    def __init__(self, frame, w, h, fov=90.0):
        self.frame, self.width, self.height, self.fov = frame, w, h, fov
        a = np.full((h, w, 4), 110, np.uint8); a[h // 2:, :, :3] = 70                 # sky / road
        self.raw_data = a.tobytes()
    def save_to_disk(self, path, color_converter=None): pass

class BP:
    def __init__(self, n): self.id, self.attrs = n, {}
    def set_attribute(self, k, v): self.attrs[k] = v
    def has_attribute(self, k): return True

class Library:
    def find(self, n): return BP(n)
    def filter(self, n): return [BP(n)]

class World:
    def __init__(self): self.actors, self.frame, self.map, self.settings = [], 0, Map(), WorldSettings()
    def get_map(self): return self.map
    def get_blueprint_library(self): return Library()
    def get_settings(self): return self.settings
    def apply_settings(self, s): self.settings = s; return self.frame
    def spawn_actor(self, bp, tf, attach_to=None):
        a = Actor(self, bp.id, tf, attach_to); a.bp_attrs = dict(bp.attrs); self.actors.append(a); return a
    try_spawn_actor = spawn_actor
    def get_actors(self):
        if not hasattr(self, "_tls"):   # one persistent signal (stable id across calls, like a real world)
            self._tls = [Actor(self, "traffic.traffic_light", Transform(Location(615, 4, 0)))]
        return types.SimpleNamespace(filter=lambda p: list(self._tls) if "traffic_light" in p else [])
    def tick(self, seconds=0.0):
        self.frame += 1
        for a in self.actors:
            if a.type_id.startswith("vehicle") and a.parent is None and a.ctrl is not None:
                a.brk_eff += (a.ctrl.brake - a.brk_eff) * (1.0 - math.exp(-0.05 / FAKE_BRK_TAU))
                acc = FAKE_THR_A * a.ctrl.throttle ** FAKE_THR_EXP - FAKE_BRK_A * a.brk_eff   # deterministic, nonlinear
                sp = math.hypot(a.vel.x, a.vel.y)
                if a.wheel_v is not None:                                  # teleport slip (see FAKE_SLIP_A)
                    a.wheel_v = max(0.0, a.wheel_v + acc * 0.05)
                    sp = max(a.wheel_v, sp - FAKE_SLIP_A * 0.05)
                    if sp <= a.wheel_v + 1e-9:
                        a.wheel_v = None
                else:
                    sp = max(0.0, sp + acc * 0.05)
                yaw = math.radians(a.tf.rotation.yaw)
                yaw += sp / FAKE_L_EFF * math.tan(math.radians(70.0) * a.ctrl.steer) * 0.05   # steer + = right = yaw + (left-handed)
                a.tf.rotation = Rotation(yaw=math.degrees(yaw))
                a.vel = Vector3D(sp * math.cos(yaw), sp * math.sin(yaw))
                a.tf = Transform(Location(a.tf.location.x + a.vel.x * 0.05, a.tf.location.y + a.vel.y * 0.05, 0), a.tf.rotation)
        for a in self.actors:
            if a.cb is not None and a.type_id.startswith("sensor.camera"):
                at = a.bp_attrs
                a.cb(Image(self.frame, int(at.get("image_size_x", 800)), int(at.get("image_size_y", 600)), float(at.get("fov", 90))))
        return self.frame

class Client:
    server_version = "0.9.15"
    def __init__(self, host="127.0.0.1", port=2000, worker_threads=0): self.world = World()
    def set_timeout(self, seconds): pass
    def get_world(self): return self.world
    def get_server_version(self): return self.server_version
    def get_client_version(self): return "0.9.15"
    def get_trafficmanager(self, port=8000): return TrafficManager(port)
    def load_world(self, map_name, reset_settings=True, map_layers=None):
        self.world.map.name = "Carla/Maps/" + map_name.split("/")[-1]; return self.world
    def apply_batch(self, cmds): pass
