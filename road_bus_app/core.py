"""Pure configuration, route geometry and conservative ETA logic (Python 3.10+)."""
import hashlib
import json
import math


def number(value, name, low=-100000, high=100000):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(name + ': invalid finite number/range')
    return float(value)


def point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError('point must be [x,y]')
    return [number(value[0], 'x'), number(value[1], 'y')]


def validate_config(c):
    if not isinstance(c, dict):
        raise ValueError('config must be an object')
    if c.get('map_names') != ['Town10HD', 'Town10HD_Opt']:
        raise ValueError('map_names must be Town10HD and Town10HD_Opt')
    for k in ('route_name', 'role_name'):
        if not isinstance(c.get(k), str) or not 1 <= len(c[k]) <= 100:
            raise ValueError(k + ': invalid text')
    types = c.get('vehicle_types')
    if not isinstance(types, list) or not types or any(not isinstance(t, str) or not t.startswith('vehicle.') for t in types):
        raise ValueError('vehicle_types requires explicit vehicle blueprint IDs')
    stops = c.get('stops')
    if not isinstance(stops, list) or not 2 <= len(stops) <= 50:
        raise ValueError('2..50 stops required')
    ids = set()
    for s in stops:
        if not isinstance(s, dict):
            raise ValueError('invalid stop')
        for k in ('id', 'display_name', 'asset_name'):
            if not isinstance(s.get(k), str) or not 1 <= len(s[k]) <= 150:
                raise ValueError('invalid stop text')
        if s['id'] in ids:
            raise ValueError('duplicate stop ID')
        ids.add(s['id'])
        s['position'] = point(s['position'])
        if not isinstance(s.get('via_after', []), list) or len(s.get('via_after', [])) > 50:
            raise ValueError('invalid via_after')
        s['via_after'] = [point(p) for p in s.get('via_after', [])]
    r = c.get('route', {})
    if not isinstance(r, dict) or not isinstance(c.get('eta'), dict):
        raise ValueError('route and eta must be objects')
    if r.get('loop') is not True:
        raise ValueError('this app requires loop=true')
    if not isinstance(r.get('points', []), list) or len(r.get('points', [])) > 20000:
        raise ValueError('invalid points')
    r['points'] = [point(p) for p in r.get('points', [])]
    digest = r.get('confirmed_sha256', '')
    if not isinstance(digest, str) or (digest and (len(digest) != 64 or any(x not in '0123456789abcdef' for x in digest))):
        raise ValueError('invalid confirmed_sha256')
    for k, lo, hi in [('reference_speed_kmh', 3, 80), ('dwell_seconds', 0, 120), ('offroute_metres', 2, 30), ('stop_radius_metres', 2, 25)]:
        number(c['eta'][k], k, lo, hi)
    number(c['stale_seconds'], 'stale_seconds', 1, 10)
    return c


def map_supported(name, c):
    return name.rsplit('/', 1)[-1] in c['map_names']


def select_hero(actors, c):
    # Reject even a second hero of a different model: never silently pick one.
    heroes = [a for a in actors if a.type_id.startswith('vehicle.') and a.attributes.get('role_name') == c['role_name']]
    if len(heroes) != 1:
        return None, 'no_hero' if not heroes else 'multiple_heroes'
    if heroes[0].type_id not in c['vehicle_types']:
        return None, 'wrong_vehicle'
    return heroes[0], None


def distance(a, b):
    return math.hypot(a[0]-b[0], a[1]-b[1])


class Route:
    def __init__(self, points, stops, map_name):
        self.points = [point(p) for p in points]
        if len(self.points) < 4 or distance(self.points[0], self.points[-1]) > 12:
            raise ValueError('route must be dense and closed')
        if distance(self.points[0], self.points[-1]) > .01:
            self.points.append(self.points[0][:])
        self.segments = []
        total = 0.0
        for a, b in zip(self.points, self.points[1:]):
            length = distance(a, b)
            if length > 12:
                raise ValueError('route has a gap greater than 12m')
            if length < .01:
                continue
            self.segments.append((a, b, length, total))
            total += length
        if total < 30:
            raise ValueError('route too short')
        self.length = total
        self.stop_s = []
        for s in stops:
            best = self.project(s['position'])
            if best['distance'] > 20 or best['ambiguous']:
                raise ValueError('stop not uniquely near route')
            self.stop_s.append(best['s'])
        advances = [(b-a) % total for a, b in zip(self.stop_s, self.stop_s[1:] + self.stop_s[:1])]
        if any(d < 5 for d in advances) or abs(sum(advances)-total) > .1:
            raise ValueError('stop order inconsistent or route repeats stops')
        payload = {'map': map_name, 'points': self.points, 'stops': stops}
        self.digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()

    def project(self, p):
        candidates = []
        for a, b, length, s in self.segments:
            dx, dy = b[0]-a[0], b[1]-a[1]
            t = max(0, min(1, ((p[0]-a[0])*dx + (p[1]-a[1])*dy) / length**2))
            q = [a[0]+t*dx, a[1]+t*dy]
            candidates.append({'s': (s+t*length) % self.length, 'distance': distance(p, q), 'tangent': [dx/length, dy/length]})
        best = min(candidates, key=lambda q: q['distance'])
        best = dict(best)
        best['ambiguous'] = any(c['distance'] <= best['distance']+1.0 and min((c['s']-best['s']) % self.length, (best['s']-c['s']) % self.length) > 20 for c in candidates)
        return best


class Progress:
    def __init__(self):
        self.last = None

    def reset(self):
        self.last = None

    def update(self, route, bus, sim_time, options):
        q = route.project([bus['x'], bus['y']])
        if q['ambiguous'] or q['distance'] > options['offroute_metres']:
            self.reset()
            return None, 'offroute' if q['distance'] > options['offroute_metres'] else 'ambiguous_projection'
        angle = math.radians(bus['heading'])
        alignment = math.cos(angle)*q['tangent'][0] + math.sin(angle)*q['tangent'][1]
        motion_dot = bus.get('vx', 0)*q['tangent'][0] + bus.get('vy', 0)*q['tangent'][1]
        if alignment < .1 or motion_dot < -.1:
            self.reset()
            return None, 'reverse_or_heading'
        previous = self.last
        self.last = (q['s'], sim_time)
        if previous is None:
            return q, None
        dt = sim_time-previous[1]
        delta = (q['s']-previous[0] + route.length/2) % route.length - route.length/2
        if dt <= 0 or dt > 3 or delta < -1.5 or delta > max(5, bus['speed_kmh']/3.6*dt*2+3):
            return q, None  # position is still valid for ETA; only the continuity check restarts
        return q, None


MIN_MOVING_KMH = 3.0


def estimate(route, q, stops, options, speed_kmh=None):
    """ETA from the CURRENT speed (metres to each stop / speed) + dwell per earlier stop.
    Below MIN_MOVING_KMH (standing still) the reference speed is used and marked as such."""
    moving = speed_kmh is not None and speed_kmh >= MIN_MOVING_KMH
    used = speed_kmh if moving else options['reference_speed_kmh']
    ordered = sorted(((s-q['s']) % route.length, i) for i, s in enumerate(route.stop_s))
    result = [None] * len(stops)
    for before, (metres, i) in enumerate(ordered):
        seconds = metres / (used/3.6) + before*options['dwell_seconds']
        result[i] = {'distance_m': round(metres), 'seconds': round(seconds), 'speed_kmh_used': round(used, 1),
                     'speed_basis': 'current' if moving else 'reference',
                     'low_seconds': max(0, int(seconds*.8)), 'high_seconds': max(5, math.ceil(seconds*1.2))}
    return result


class EtaPredictor:
    """Learned route-segment + stop-dwell ETA predictor with low-variance countdown smoothing."""

    def __init__(self, model=None):
        self.model = model
        self.reset()

    @classmethod
    def from_file(cls, path):
        try:
            with open(path, encoding='utf-8-sig') as fh:
                data = json.load(fh)
            if isinstance(data, dict) and isinstance(data.get('bin_sec_per_m'), list) and data.get('stop_ids'):
                return cls(data)
        except (OSError, ValueError, TypeError):
            pass
        return cls(None)

    def reset(self):
        self._state = {}
        self._last_t = None
        self._last_s = None
        self._pace = 1.0

    def _compatible(self, route, stops):
        m = self.model
        if not isinstance(m, dict):
            return False
        bins = m.get('bin_sec_per_m')
        sids = m.get('stop_ids')
        rlen = m.get('route_length_m', 0.0)
        return (
            isinstance(bins, list)
            and len(bins) > 0
            and isinstance(sids, list)
            and len(sids) == len(stops)
            and abs(route.length - float(rlen)) <= 30.0
        )

    def _segment_time(self, route_length, s0, dist_m):
        bins = self.model['bin_sec_per_m']
        n = len(bins)
        bin_m = float(self.model.get('bin_size_m', 20.0))
        rem = max(0.0, float(dist_m))
        pos = float(s0) % route_length
        total = 0.0
        while rem > 1e-6:
            idx = min(n - 1, int(pos // bin_m))
            bin_end = route_length if idx == n - 1 else min(route_length, (idx + 1) * bin_m)
            step = min(rem, max(1e-6, bin_end - pos))
            total += step * float(bins[idx])
            rem -= step
            pos = (pos + step) % route_length
            if pos >= route_length - 1e-6:
                pos = 0.0
        return total

    def _update_pace(self, route, s_now, dt, ordered, speed_kmh):
        if self._last_s is None or dt is None or dt <= 0.0 or dt > 5.0:
            return
        # Do not shift pace while dwelling near a stop
        if ordered and ordered[0][0] <= 6.0 and (speed_kmh is None or speed_kmh < 2.0):
            return
        ds = (s_now - self._last_s) % route.length
        if ds > 0.5 and ds < max(20.0, 25.0 * dt):
            exp_dt = self._segment_time(route.length, self._last_s, ds)
            if exp_dt > 0.05:
                ratio = max(0.85, min(1.18, dt / exp_dt))
                alpha = min(0.05, dt / 40.0)
                self._pace = max(0.90, min(1.12, (1.0 - alpha) * self._pace + alpha * ratio))

    def raw_learned_seconds(self, route, s_now, ordered, idx_pos, speed_kmh=None):
        metres, _ = ordered[idx_pos]
        if idx_pos == 0 and metres <= 4.0:
            v_ms = max(1.2, (speed_kmh / 3.6) if (speed_kmh is not None and speed_kmh > 1.2) else 1.5)
            return metres / v_ms
        t_transit = self._segment_time(route.length, s_now, metres) * self._pace
        dwells = self.model.get('stop_dwell_s') or [6.0] * len(ordered)
        t_dwell = 0.0
        for k in range(idx_pos):
            m_k, stop_k = ordered[k]
            if k == 0 and m_k <= 4.0 and (speed_kmh is None or speed_kmh < 1.8):
                t_dwell += 0.5 * float(dwells[stop_k])
            else:
                t_dwell += float(dwells[stop_k])
        return t_transit + t_dwell

    def estimate(self, route, q, stops, options, speed_kmh=None, sim_time=None):
        if not self._compatible(route, stops):
            return estimate(route, q, stops, options, speed_kmh)
        s_now = float(q['s']) % route.length
        ordered = sorted(((s - s_now) % route.length, i) for i, s in enumerate(route.stop_s))
        dt = None
        if sim_time is not None and self._last_t is not None:
            cand_dt = float(sim_time) - self._last_t
            if 0.0 < cand_dt <= 10.0:
                dt = cand_dt
        self._update_pace(route, s_now, dt, ordered, speed_kmh)
        if sim_time is not None:
            self._last_t = float(sim_time)
        self._last_s = s_now

        result = [None] * len(stops)
        for before, (metres, i) in enumerate(ordered):
            tgt = self.raw_learned_seconds(route, s_now, ordered, before, speed_kmh)
            prev = self._state.get(i)
            if prev is None or dt is None or (metres - prev[0]) > 0.5 * route.length:
                val = tgt
            else:
                pred = max(0.0, prev[1] - dt)
                diff = tgt - pred
                if abs(diff) <= 2.0:
                    val = pred
                else:
                    alpha = min(0.25, dt / 8.0)
                    step = max(-1.5 * dt, min(0.4 * dt, alpha * diff))
                    val = max(0.0, pred + step)
            self._state[i] = (metres, val)
            eff_kmh = (metres / max(val, 1.0)) * 3.6 if metres > 1.0 else float(options['reference_speed_kmh'])
            result[i] = {
                'distance_m': round(metres),
                'seconds': round(val),
                'speed_kmh_used': round(min(60.0, max(1.0, eff_kmh)), 1),
                'speed_basis': 'learned_stable',
                'low_seconds': max(0, round(val * 0.92)),
                'high_seconds': max(3, round(val * 1.08)),
            }
        return result
