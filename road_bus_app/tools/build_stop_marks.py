"""Display position of each stop marker: from the route point, go to the RIGHT (curb/building side of a right-hand-traffic
lane) past the road edge, so the number sits beside the road instead of on it. Writes tools/stop_marks.json."""
import json, os, math, numpy as np
from shapely.geometry import Polygon, MultiPolygon, LineString, Point
from shapely.ops import unary_union
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
shape = json.load(open(os.path.join(HERE, 'road_shape.json')))
polys = [Polygon(p[0], p[1:]).buffer(0) for p in shape]
road = unary_union(polys)
c = json.load(open(os.path.join(ROOT, 'config.json'))); R = np.array(c['route']['points']); OUT = float(os.environ.get('MARK_OUT', 5.0))
marks = []
for s in c['stops']:
    p = np.array(s['position']); d = np.hypot(*(R - p).T); k = int(np.argmin(d)); q = R[k]
    t = R[(k+3) % len(R)] - R[k-3]; t = t/np.hypot(*t); n = np.array([-t[1], t[0]])
    ray = LineString([q, q + n*40]); inter = ray.intersection(road)
    segs = [inter] if inter.geom_type == 'LineString' else list(getattr(inter, 'geoms', []))
    segs = [g for g in segs if g.geom_type == 'LineString' and g.distance(Point(q)) < 0.5]
    edge = max((Point(q).distance(Point(g.coords[-1])) if Point(q).distance(Point(g.coords[0])) < 0.5 else 0) for g in segs) if segs else 3.5
    edge = min(edge, 14)
    m = q + n*(edge+OUT); marks.append({'stop': s['id'], 'route': [round(float(q[0]), 2), round(float(q[1]), 2)], 'mark': [round(float(m[0]), 2), round(float(m[1]), 2)], 'edge_m': round(float(edge), 1)})
    print(s['id'], 'edge', round(float(edge), 1), 'mark', marks[-1]['mark'])
json.dump(marks, open(os.path.join(HERE, 'stop_marks.json'), 'w'))
