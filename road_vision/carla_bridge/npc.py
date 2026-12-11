"""HYBRID2 --npc_vehicles / --npc_walkers / --npc_seed: background traffic for data recording (harness only, default
off; road_vision/ never imports this). CARLA 미검증: tested on tests/fake_carla.py only.

- Determinism: spawn points, blueprints and walker targets come from random.Random(seed); the traffic manager gets
  set_random_device_seed(seed) and the walker navigation world.set_pedestrians_seed(seed). (Physics / TM timing is
  only as deterministic as CARLA's synchronous mode.)
- Clear zone: no vehicle spawn point and no walker start within CLEAR_M of the route start (the ego spawn) nor of any
  extra `keep_clear` point (e.g. the first route points), so the bus does not start inside traffic.
- Vehicles: 4-wheel 'vehicle.*' blueprints (no bikes / motorbikes: a separate class in COCO and in the CARLA tags),
  autopilot on the given traffic-manager port. Walkers: 'walker.pedestrian.*' + 'controller.ai.walker', started after
  one tick, sent to a random navigation point at 1.0-1.6 m/s, PED_CROSS share allowed to cross roads.
- Cleanup: Npcs.destroy() stops the walker controllers and destroys every spawned actor in one batch (called from the
  harness's finally block, also after an exception)."""
import math, random

CLEAR_M = 40.0
PED_CROSS = 0.2


def _far(loc, points, r):
    return all(math.hypot(loc.x - p[0], loc.y - p[1]) > r for p in points)


def _bp_ids(bpl, pattern):
    return sorted(b.id for b in bpl.filter(pattern))


class Npcs:
    def __init__(self):
        self.vehicles, self.walkers, self.controllers, self.info = [], [], [], {}

    def destroy(self, client, world, carla):
        for c in self.controllers:
            try: c.stop()
            except Exception: pass
        ids = self.controllers + self.walkers + self.vehicles
        if ids:
            try:
                client.apply_batch([carla.command.DestroyActor(x) for x in ids])
            except Exception:
                for x in ids:
                    try: x.destroy()
                    except Exception: pass
        self.vehicles, self.walkers, self.controllers = [], [], []


def spawn(client, world, carla, n_vehicles, n_walkers, seed, start_xy, keep_clear=(), tm_port=8000, clear_m=CLEAR_M,
          log=print):
    """-> Npcs (empty when both counts are 0). start_xy: (x, y) of the ego spawn; keep_clear: more (x, y) points."""
    out = Npcs()
    if not n_vehicles and not n_walkers:
        return out
    rng = random.Random(seed)
    clear = [tuple(start_xy)] + [tuple(p) for p in keep_clear]
    bpl = world.get_blueprint_library()
    cmap = world.get_map()
    if n_vehicles:
        tm = client.get_trafficmanager(tm_port)
        try: tm.set_random_device_seed(seed)
        except Exception: pass
        sps = [sp for sp in cmap.get_spawn_points() if _far(sp.location, clear, clear_m)]
        rng.shuffle(sps)
        vids = []
        for i in _bp_ids(bpl, "vehicle.*"):
            b = bpl.find(i)
            try:
                if b.has_attribute("number_of_wheels") and int(b.get_attribute("number_of_wheels")) != 4:
                    continue
            except Exception:
                pass
            vids.append(i)
        for sp in sps[:n_vehicles]:
            b = bpl.find(rng.choice(vids))
            if b.has_attribute("role_name"):
                b.set_attribute("role_name", "npc")
            a = world.try_spawn_actor(b, sp)
            if a is None:
                continue
            a.set_autopilot(True, tm_port)
            out.vehicles.append(a)
        out.info["vehicle_spawn_points_clear"] = len(sps)
    if n_walkers:
        try: world.set_pedestrians_seed(seed)
        except Exception: pass
        wids = _bp_ids(bpl, "walker.pedestrian.*")
        cbp = bpl.find("controller.ai.walker")
        tries = 0
        while len(out.walkers) < n_walkers and tries < 4 * n_walkers:
            tries += 1
            loc = world.get_random_location_from_navigation()
            if loc is None or not _far(loc, clear, clear_m):
                continue
            b = bpl.find(rng.choice(wids))
            if b.has_attribute("is_invincible"):
                b.set_attribute("is_invincible", "false")
            w = world.try_spawn_actor(b, carla.Transform(loc))
            if w is None:
                continue
            out.walkers.append(w)
        world.tick()                                           # controllers need the walkers in the world first
        try: world.set_pedestrians_cross_factor(PED_CROSS)
        except Exception: pass
        for w in out.walkers:
            c = world.spawn_actor(cbp, carla.Transform(), attach_to=w)
            out.controllers.append(c)
        world.tick()
        for c in out.controllers:
            c.start()
            dst = world.get_random_location_from_navigation()
            if dst is not None:
                c.go_to_location(dst)
            c.set_max_speed(1.0 + 0.6 * rng.random())
    out.info.update(vehicles=len(out.vehicles), walkers=len(out.walkers), seed=seed, clear_m=clear_m)
    log(f"  npc: {len(out.vehicles)}/{n_vehicles} vehicles, {len(out.walkers)}/{n_walkers} walkers, seed {seed}, "
        f"clear {clear_m} m around the start")
    return out
