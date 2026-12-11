"""M2: clean whole-run split (train/wp/splits/m2_route9_holdout.json, train.split --split_file)."""
import json


def test_split_file_whole_runs(tmp_path):
    from train.wp.train import split
    fr = [dict(run=r) for r in ("route9_a_s1", "route9_b_s1", "route9_c_s2", "route_ppt_x")]
    p = tmp_path / "sp.json"; p.write_text(json.dumps(dict(test=["route9_a_s1", "route9_b_s1"], val=["route9_c_s2"])))
    sp = split(fr, ["route_ppt"], 0.2, 0, str(p))
    assert sp == dict(train=["route_ppt_x"], val=["route9_c_s2"], test=["route9_a_s1", "route9_b_s1"])


def test_m2_split_file_is_whole_groups():
    sp = json.load(open("train/wp/splits/m2_route9_holdout.json"))
    assert len(sp["test"]) >= 8 and all(r.startswith("route9_") for r in sp["test"]) and not set(sp["test"]) & set(sp["val"])
    grp = lambda r: r.split("_")[-1]
    assert not {grp(r) for r in sp["test"] if "_s" in r} & {grp(r) for r in sp["val"]}
