"""R33 route label (nav_hints=False): the only route knowledge the drive path gets besides odometry.
A per-route file routes/<route>.yaml (written offline by carla_bridge/make_route_labels.py; map / GT used only there)
lists, in driving order:
  stops : id, approximate route distance s_m from the start stop (rounded), side, shelter hint
  legs  : per stop-to-stop leg, the intersections in order with a command L / S / R (and the approximate s_in_m /
          s_out_m of the intersection, used only as a consume window, see CommandQueue) plus lane-change intents
          (side, s_m where the change should start, len_m).
No geometry, no map, no waypoints. The file format is a small YAML subset (block maps / lists, flow maps, scalars),
parsed here so the runtime needs no PyYAML.

The command queue that consumes it is road_vision/nav/commands.py."""
import ast, re

KIND = {"L": "left", "R": "right", "S": "straight"}


# ------------------------------------------------------------------------------------------------ YAML subset ----------
def _scalar(t):
    t = t.strip()
    if t in ("", "null", "~"):
        return None
    if t in ("true", "false"):
        return t == "true"
    if t == "[]":
        return []
    if t == "{}":
        return {}
    if t[0] in "\"'":
        return ast.literal_eval(t)
    if t[0] == "{":
        return _flow(t)
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(t)
    except ValueError:
        return t


def _split_top(s):
    out, cur, q = [], "", None
    for ch in s:
        if q:
            cur += ch
            if ch == q:
                q = None
        elif ch in "\"'":
            q = ch; cur += ch
        elif ch == ",":
            out.append(cur); cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return out


def _flow(t):
    body = t.strip()[1:-1]
    d = {}
    for part in _split_top(body):
        k, v = part.split(":", 1)
        d[k.strip()] = _scalar(v)
    return d


def _strip_comment(line):
    q = None
    for i, ch in enumerate(line):
        if q:
            q = None if ch == q else q
        elif ch in "\"'":
            q = ch
        elif ch == "#":
            return line[:i]
    return line


def loads(text):
    lines = [(len(l) - len(l.lstrip(" ")), l.strip()) for l in (_strip_comment(x).rstrip() for x in text.splitlines()) if l.strip()]
    val, i = _block(lines, 0, 0)
    if i != len(lines):
        raise ValueError(f"route label: cannot parse line {i + 1}: {lines[i][1]!r}")
    return val


def _block(lines, i, ind):
    if i >= len(lines):
        return None, i
    if lines[i][1].startswith("- "):
        out = []
        while i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
            item = lines[i][1][2:]
            if re.match(r"^[A-Za-z_][\w]*:\s", item + " ") and not item.startswith("{"):
                sub = [(ind + 2, item)] + [l for l in lines[i + 1:]]
                v, j = _block(sub, 0, ind + 2)
                out.append(v); i = i + j
            else:
                out.append(_scalar(item)); i += 1
        return out, i
    out = {}
    while i < len(lines) and lines[i][0] == ind and not lines[i][1].startswith("- "):
        k, v = lines[i][1].split(":", 1)
        i += 1
        if v.strip() == "" and i < len(lines) and lines[i][0] > ind:
            out[k.strip()], i = _block(lines, i, lines[i][0])
        elif v.strip() == "" and i < len(lines) and lines[i][0] == ind and lines[i][1].startswith("- "):
            out[k.strip()], i = _block(lines, i, ind)
        else:
            out[k.strip()] = _scalar(v)
    return out, i


def _fmt(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    s = str(v)
    return s if re.fullmatch(r"[A-Za-z_][\w.\-]*", s) and s not in ("null", "true", "false") else '"' + s.replace('"', "'") + '"'


def flow(d):
    return "{" + ", ".join(f"{k}: {_fmt(v)}" for k, v in d.items()) + "}"


def load(path):
    with open(path, encoding="utf-8") as fh:
        lab = loads(fh.read())
    check(lab)
    return lab


def check(lab):
    ids = [s["id"] for s in lab["stops"]]
    assert len(lab["legs"]) == len(ids), "one leg per stop"
    assert [g["to"] for g in lab["legs"]] == ids, "legs end at the stops in order"
    for g in lab["legs"]:
        for j in g["junctions"]:
            assert j["cmd"] in KIND and j["s_in_m"] <= j["s_out_m"], j
        for c in g["lane_changes"]:
            assert c["side"] in ("left", "right"), c
    ss = [s["s_m"] for s in lab["stops"]]
    assert ss == sorted(ss), "stops in route order"
    return True
