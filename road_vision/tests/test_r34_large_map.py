"""R34 item 4: large-map options (carla_bridge/large_map.py, eval/carla_run.py --map/--large_map/--tile_stream_distance)."""
import os, types
import numpy as np
import pytest
from carla_bridge import large_map as LM
from tests import fake_carla

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAPS = ["/Game/Carla/Maps/Town10HD_Opt", "/Game/Carla/Maps/Town01", "/Game/Carla/Maps/Town12/Town12"]


def client(maps=MAPS):
    c = fake_carla.Client(); c.get_available_maps = lambda: list(maps); return c


def test_check_map_finds_installed_and_fails_clearly():
    assert LM.check_map(client(), "Town12") == "/Game/Carla/Maps/Town12/Town12"
    assert LM.check_map(client(), "/Game/Carla/Maps/Town01") == "/Game/Carla/Maps/Town01"
    with pytest.raises(SystemExit) as e:
        LM.check_map(client(), "Town13")
    msg = str(e.value)
    assert "Town13" in msg and "not installed" in msg and "Town12" in msg and "AdditionalMaps" in msg


def test_settings_untouched_by_default_and_set_when_asked():
    s = fake_carla.WorldSettings()
    LM.apply_settings(s)
    assert s.spectator_as_ego is True and s.tile_stream_distance == 3000.0 and s.actor_active_distance == 2000.0
    LM.apply_settings(s, large_map=True, tile_stream_distance=1500, actor_active_distance=800)
    assert s.spectator_as_ego is False and s.tile_stream_distance == 1500.0 and s.actor_active_distance == 800.0
    old = types.SimpleNamespace(tile_stream_distance=1.0)               # pre-0.9.14 settings without spectator_as_ego
    LM.apply_settings(old, large_map=True)
    assert not hasattr(old, "spectator_as_ego")


def test_set_hero():
    bp = fake_carla.World().get_blueprint_library().find("vehicle.mitsubishi.fusorosa")
    LM.set_hero(bp)
    assert bp.attrs["role_name"] == "hero"
    no = types.SimpleNamespace(has_attribute=lambda k: False, set_attribute=lambda k, v: (_ for _ in ()).throw(AssertionError))
    LM.set_hero(no); LM.set_hero(None)


def test_open_world_default_does_not_query_maps(monkeypatch):
    from eval import carla_run as R
    monkeypatch.setattr(R, "MAP", "Town10HD_Opt"); monkeypatch.setattr(R, "LARGE_MAP", False)
    c = fake_carla.Client()                                              # no get_available_maps on purpose
    w = R.open_world(c, types.SimpleNamespace(map=None, large_map=False))
    assert w.get_map().name.endswith("Town10HD_Opt") and R.LARGE_MAP is False


def test_open_world_checks_and_loads_the_named_map(monkeypatch):
    from eval import carla_run as R
    monkeypatch.setattr(R, "MAP", "Town10HD_Opt"); monkeypatch.setattr(R, "LARGE_MAP", False)
    w = R.open_world(client(), types.SimpleNamespace(map="Town12", large_map=True))
    assert w.get_map().name.endswith("Town12") and R.MAP == "Town12" and R.LARGE_MAP is True
    with pytest.raises(SystemExit):
        R.open_world(client(), types.SimpleNamespace(map="Town15", large_map=True))


def test_cli_flags():
    src = open(os.path.join(ROOT, "eval", "carla_run.py"), encoding="utf-8").read()
    for f in ("--map", "--large_map", "--tile_stream_distance", "--actor_active_distance"):
        assert f'"{f}"' in src


def test_hero_role_on_the_fake_bus(monkeypatch, tmp_path):
    from eval import carla_route as CR, carla_run as R
    xs = np.arange(100.0, 1000.0, 1.0)
    pts = np.c_[xs, np.zeros_like(xs)]
    stops = {f"stop{i}": dict(id=f"stop{i}", asset="x", position=[100.0 + 40.0 * (i - 1), 0.0]) for i in range(1, 10)}
    monkeypatch.setattr(CR, "load_ppt", lambda path=None: (pts, stops, 1.0))
    monkeypatch.setattr(R, "LARGE_MAP", True)
    c = fake_carla.Client(); world = c.get_world()
    r = R.run_row(c, world, fake_carla, dict(R.route9(), v0=0.0), dump_root=str(tmp_path),
                  seg=dict(start_s=200.0, end_s=215.0, jit=(0.0, 0.0)))
    assert "error" not in r, r
    buses = [a for a in world.actors if a.type_id.startswith("vehicle") and a.parent is None]
    assert buses and buses[0].bp_attrs.get("role_name") == "hero"
