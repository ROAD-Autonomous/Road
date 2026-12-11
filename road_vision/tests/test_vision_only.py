"""Controller package must not import sim/ or eval/ (ground truth)."""
import ast, pathlib
PKG = pathlib.Path(__file__).resolve().parents[1] / "road_vision"
FORBIDDEN = ("sim", "eval", "carla")

def test_no_ground_truth_imports():
    bad = []
    for f in PKG.rglob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                    [node.module or ""] if isinstance(node, ast.ImportFrom) and node.level == 0 else []
            bad += [f"{f.name}: {n}" for n in names if n.split(".")[0] in FORBIDDEN]
    assert not bad, bad

def test_stop_distance_formula():
    from road_vision.perception.distance import row_to_distance
    from road_vision import config as C
    assert abs(row_to_distance(C.CY + C.F * C.CAM_H / 10.0) - 10.0) < 1e-6

def test_controller_inputs_whitelist():
    """R7: the controller gets camera + speed + turn-by-turn only. Constructor args are fixed; the only numeric
    turn-by-turn field is the coarse 'next stop in ~D m' hint (multiple of 10 m, given once)."""
    import inspect, os, sys
    sys.path.insert(0, str(PKG.parent))
    from road_vision.control.planner import Controller
    assert list(inspect.signature(Controller.__init__).parameters) == ["self", "cruise", "commands", "occlusion_limit", "nav_dist"]
    assert list(inspect.signature(Controller.step).parameters) == ["self", "img", "v", "dt", "side"]
    from sim.scenarios import ALL
    from eval.evaluator import nav_distances
    for f in ALL:
        for seed in (None, 500, 501, 502, 503):
            sc = f(True)
            if seed:
                sc["seed"] = seed
            nav = nav_distances(sc)
            assert set(nav) <= {"stop_at_next_bus_stop"}
            for d in nav.values():
                assert isinstance(d, float) and d % 10.0 == 0.0      # coarse: rounded to 10 m, no coordinates / pose
