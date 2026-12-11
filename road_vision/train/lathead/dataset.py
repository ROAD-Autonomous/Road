"""R35 dataset loader for carla_bridge/recorder.py dumps (rec_r34 and later): DIR/meta.json, DIR/rgb/NNNNNN.jpg,
DIR/labels.jsonl. Training data only (GT labels from the CARLA map); road_vision/ never imports this.
Run dir name = <row>_<YYYYmmdd_HHMMSS>[_s<start_s>] (eval/carla_run.run_row --record): a segment rep carries _s<start>.
Split unit (never by frame):
  key="segment": all reps of one (row, start_s) segment go to the same side; a full-lap run is its own group;
  key="run": every run dir is its own group.
Groups are assigned by a stable hash of the group key (sha1), so the split does not change when more runs arrive,
except that explicit --test globs (fnmatch on the run dir name) always go to test.
  python -m train.lathead.dataset <rec_root> [...]     # summary + split counts"""
import fnmatch, glob, hashlib, json, os, re, sys

TARGETS = ("e_cam_m", "psi_rad", "W_m")     # -> road_vision.perception.lathead.OUTPUTS (e, psi, W)
# R36 label cleaning (same limits as eval/data_check.RANGES). rec_r34 route_gen lap 3 left the lane: |e_cam| up to
# 76.6 m, about 1.5 % of the train labels near 70 m (R35 PROGRESS). A frame is dropped when |e| > E_MAX or |psi| > PSI_MAX
# (the bus is not on the labelled lane: the image cannot show that offset); W outside [W_LO, W_HI] is masked, not dropped.
E_MAX, PSI_MAX = 5.0, 0.8
W_LO, W_HI = 0.0, 25.0


def clean(frames):
    """-> (kept frames, stats dict). Counts every reason; a frame failing both e and psi counts under both."""
    st = dict(before=len(frames), drop_e=0, drop_psi=0, w_masked=0)
    out = []
    for f in frames:
        e, psi, W = f["y"]
        bad_e = e is None or abs(e) > E_MAX
        bad_p = psi is not None and abs(psi) > PSI_MAX
        st["drop_e"] += bad_e; st["drop_psi"] += bad_p
        if bad_e or bad_p:
            continue
        if W is not None and not (W_LO <= W <= W_HI):
            f = dict(f, y=[e, psi, None]); st["w_masked"] += 1
        out.append(f)
    st["after"] = len(out); st["dropped"] = st["before"] - st["after"]
    return out, st
def junction_mask(frames):
    """M0 (NEXT_ARCH candidate C head (a)): lane e / psi / W loss weight 0 inside a junction (GT recorder in_junction;
    the lane geometry is not defined there, the waypoint head owns junctions). -> (frames with y = [None] * 3 on junction
    frames, number masked). Training only, opt-in (train.py --junction_mask)."""
    out, n = [], 0
    for f in frames:
        if f.get("in_junction"):
            f = dict(f, y=[None, None, None]); n += 1
        out.append(f)
    return out, n


RUN_RE = re.compile(r"^(?P<row>.+?)_(?P<ts>\d{8}_\d{6})(?:_s(?P<seg>[-\d.]+))?$")


def parse_run(name):
    m = RUN_RE.match(name)
    if not m:
        return dict(row=name, ts="", seg=None)
    return dict(row=m["row"], ts=m["ts"], seg=None if m["seg"] is None else float(m["seg"]))


def find_runs(roots):
    """Run dirs (with labels.jsonl) under each root (the root itself may be one run)."""
    out = []
    for r in roots:
        for lab in sorted(glob.glob(os.path.join(r, "labels.jsonl")) + glob.glob(os.path.join(r, "**", "labels.jsonl"), recursive=True)):
            d = os.path.dirname(lab)
            if d not in out:
                out.append(d)
    return out


def _f(x):
    try:
        v = float(x)
        return v if v == v else None
    except (TypeError, ValueError):
        return None


def run_frames(d):
    """Frames of one run dir that have a JPEG and an e label: dicts path, run, row, seg, n, t, route_s, v, junction,
    in_junction, y (list of 3 floats or None per target)."""
    name = os.path.basename(os.path.normpath(d)); info = parse_run(name)
    out = []
    for line in open(os.path.join(d, "labels.jsonl"), encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            L = json.loads(line)
        except ValueError:
            continue
        p = os.path.join(d, "rgb", f"{int(L['n']):06d}.jpg")
        y = [_f(L.get(k)) for k in TARGETS]
        if y[0] is None or not os.path.exists(p):
            continue
        out.append(dict(path=p, run=name, row=info["row"], seg=info["seg"], n=int(L["n"]), t=_f(L.get("t")),
                        route_s=_f(L.get("route_s")), v=_f(L.get("v")), junction=L.get("ctl_junction") or "",
                        in_junction=bool(L.get("in_junction")), driver=L.get("driver") or "", y=y))
    return out


def group_key(run_name, key="segment"):
    info = parse_run(run_name)
    if key == "segment" and info["seg"] is not None:
        return f"{info['row']}@s{info['seg']:g}"
    return run_name


def _u(s, seed):
    return int(hashlib.sha1(f"{seed}:{s}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def split_runs(run_names, key="segment", val=0.15, test=0.15, seed=0, test_globs=()):
    """-> dict(train=[...], val=[...], test=[...]) of run names; one group never spans two sides."""
    out = dict(train=[], val=[], test=[])
    for r in sorted(run_names):
        if any(fnmatch.fnmatch(r, g) for g in test_globs):
            out["test"].append(r); continue
        u = _u(group_key(r, key), seed)
        out["test" if u < test else "val" if u < test + val else "train"].append(r)
    return out


def in_window(fr, row=None, s_lo=None, s_hi=None):
    """Frame filter: route row prefix and full-lap route s window (e.g. route_ppt 401-406, the R32 bus-stop widening)."""
    if row and not fr["row"].startswith(row):
        return False
    s = fr["route_s"]
    return s is not None and (s_lo is None or s >= s_lo) and (s_hi is None or s <= s_hi)


def load(roots, clean_labels=True, stats=None, **split_kw):
    """stats: optional dict filled with the clean() counts summed over runs (plus per_run for runs that lost frames)."""
    runs = find_runs(roots)
    frames, tot = {}, dict(before=0, after=0, dropped=0, drop_e=0, drop_psi=0, w_masked=0, per_run={})
    for d in runs:
        name = os.path.basename(os.path.normpath(d)); fr = run_frames(d)
        if clean_labels:
            fr, st = clean(fr)
            for k in ("before", "after", "dropped", "drop_e", "drop_psi", "w_masked"):
                tot[k] += st[k]
            if st["dropped"] or st["w_masked"]:
                tot["per_run"][name] = {k: st[k] for k in ("before", "dropped", "drop_e", "drop_psi", "w_masked")}
        if fr:
            frames[name] = fr
    if stats is not None:
        stats.update(tot)
    sp = split_runs(list(frames), **split_kw)
    return frames, sp


def stats_line(st):
    return (f"labels before {st['before']}, after {st['after']} (dropped {st['dropped']}: |e| > {E_MAX} m {st['drop_e']}, "
            f"|psi| > {PSI_MAX} rad {st['drop_psi']}; W masked {st['w_masked']})")


class TorchFrames:
    """torch Dataset over frame dicts (lazy JPEG decode; preprocess = runtime road_vision.perception.lathead)."""

    def __init__(self, frames, spec, aug=False, seed=0):
        self.frames, self.spec, self.aug = frames, spec, aug
        self.seed = seed

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        import cv2, numpy as np, torch
        from road_vision.perception.lathead import preprocess
        fr = self.frames[i]
        img = cv2.imread(fr["path"])
        if self.aug:
            rng = np.random.default_rng()
            img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20, 3), 0, 255).astype(np.uint8)
            if rng.random() < 0.3:
                img = cv2.GaussianBlur(img, (3, 3), 0)
            dy = int(rng.integers(-6, 7))                   # pitch-like vertical shift (labels unchanged)
            img = np.roll(img, dy, axis=0)
        x = torch.from_numpy(preprocess(img, self.spec))
        y = torch.tensor([np.nan if v is None else v for v in fr["y"]], dtype=torch.float32)
        return x, y


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("roots", nargs="+"); ap.add_argument("--key", default="segment")
    ap.add_argument("--test", action="append", default=[])
    a = ap.parse_args(argv)
    st = {}
    frames, sp = load(a.roots, stats=st, key=a.key, test_globs=a.test)
    print(stats_line(st))
    for r, v in sorted(st["per_run"].items()):
        print(f"  {r}: {v}")
    n = {k: sum(len(frames[r]) for r in v) for k, v in sp.items()}
    w = sum(1 for v in frames.values() for f in v if in_window(f, "route_ppt", 401.0, 406.0))
    print(json.dumps(dict(runs=len(frames), frames=sum(map(len, frames.values())), split_runs={k: len(v) for k, v in sp.items()},
                          split_frames=n, route_ppt_401_406=w,
                          W_labelled=sum(1 for v in frames.values() for f in v if f["y"][2] is not None),
                          off_centre_gt1m=sum(1 for v in frames.values() for f in v if abs(f["y"][0]) > 1.0),   # R36 target >= 15k
                          off_centre_gt1m_by_split={k: sum(1 for r in v for f in frames[r] if abs(f["y"][0]) > 1.0)
                                                    for k, v in sp.items()}), indent=1))


if __name__ == "__main__":
    sys.exit(main())
