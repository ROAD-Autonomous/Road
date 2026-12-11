"""R8-28: check every carla API name our code uses against a carla module (real 0.9.15 wheel or tests/fake_carla).
Usage: python tests/api_conformance.py [fake]  -> prints MISSING lines, exit 1 if any. Real wheel needs Python 3.7-3.10."""
import sys
USED = {
    "Client": ["set_timeout", "get_world", "load_world", "get_server_version", "get_client_version", "get_trafficmanager", "apply_batch"],
    "World": ["get_map", "get_blueprint_library", "get_settings", "apply_settings", "spawn_actor", "try_spawn_actor", "get_actors", "tick"],
    "WorldSettings": ["synchronous_mode", "fixed_delta_seconds", "no_rendering_mode"],
    "TrafficManager": ["set_synchronous_mode", "get_port"],
    "TrafficLight": ["set_state", "freeze", "get_stop_waypoints"],
    "TrafficLightState": ["Red", "Yellow", "Green"],
    "Image": ["raw_data", "frame", "width", "height", "fov"],
    "VehicleControl": ["throttle", "steer", "brake", "hand_brake", "reverse", "manual_gear_shift", "gear"],
    "Actor": ["get_transform", "get_location", "set_transform", "get_velocity", "set_target_velocity", "set_simulate_physics", "destroy", "bounding_box"],
    "Vehicle": ["apply_control", "get_physics_control"],
    "Sensor": ["listen", "stop"],
    "Map": ["get_waypoint", "get_spawn_points", "name"],
    "Location": ["distance"], "Transform": ["location", "rotation"], "Rotation": ["pitch", "yaw", "roll"],
}
FAKE_ALIASES = {"TrafficLight": "Actor", "Vehicle": "Actor", "Sensor": "Actor"}   # the fake uses one Actor class

def check(mod, fake=False):
    miss = []
    for cls, names in USED.items():
        obj = getattr(mod, FAKE_ALIASES.get(cls, cls) if fake else cls, None)
        if obj is None:
            miss.append(cls); continue
        inst = None
        if fake:
            try: inst = {"Image": lambda: obj(0, 4, 2), "Actor": lambda: obj(mod.World(), "vehicle.x", mod.Transform())}.get(
                FAKE_ALIASES.get(cls, cls), obj)()
            except Exception: inst = None
        for n in names:
            if not hasattr(obj, n) and not (inst is not None and hasattr(inst, n)):
                miss.append(f"{cls}.{n}")
    return miss

if __name__ == "__main__":
    fake = len(sys.argv) > 1 and sys.argv[1] == "fake"
    if fake:
        sys.path.insert(0, __import__("os").path.dirname(__file__)); import fake_carla as mod
    else:
        import carla as mod
    m = check(mod, fake)
    print(("fake" if fake else f"real {mod.__file__}"), "MISSING:" if m else "OK", *m)
    sys.exit(1 if m else 0)
