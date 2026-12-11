"""Train a low-variance route-segment travel-time + stop-dwell ETA model from real CARLA full-lap runs."""
import csv
import json
import math
from pathlib import Path
import sys

APP_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP_ROOT))

from core import Route, EtaPredictor, estimate, validate_config

DEFAULT_RUNS = [
    (
        Path(r"C:\Users\lsy\Downloads\road_vision_r9\road_vision\reports\carla\dump_route9_20261203_083102\frames.csv"),
        Path(r"C:\Users\lsy\Downloads\road_vision_r9\road_vision\reports\carla\bench_r2h_full_lap.json"),
        0.80,
    ),
    (
        Path(r"C:\Users\lsy\Downloads\road_vision_r9\road_vision\reports\carla\dump_route9_20261203_030327\frames.csv"),
        Path(r"C:\Users\lsy\Downloads\road_vision_r9\road_vision\reports\carla\bench_r2h_full_lap.json"),
        0.20,
    ),
]


def _load_anchors(bench_json: Path, app_stop_s):
    d = json.loads(bench_json.read_text(encoding="utf-8"))
    rep = d["reps"][0]
    rv_map = rep["stop_route_s"]
    L_rv = float(rep["route_len_m"])
    L_app = float(app_stop_s[0])
    pairs = [(0.0, 0.0)]
    for i in range(2, 10):
        sid = f"stop{i}"
        pairs.append((float(rv_map[sid]), float(app_stop_s[i - 1])))
    pairs.append((L_rv, L_app))
    pairs.sort(key=lambda x: x[0])
    return pairs, rep.get("stops", [])


def _map_s(s_rv, anchors, L_app):
    if s_rv <= anchors[0][0]:
        return 0.0
    if s_rv >= anchors[-1][0]:
        return L_app
    for (a0, b0), (a1, b1) in zip(anchors, anchors[1:]):
        if a0 <= s_rv <= a1:
            frac = 0.0 if a1 <= a0 else (s_rv - a0) / (a1 - a0)
            return b0 + frac * (b1 - b0)
    return s_rv % L_app


def _smooth_bins(emp_sec_m, weights, prior_sec_m, reg_prior=12.0, reg_smooth=18.0, iters=120):
    n = len(emp_sec_m)
    x = [prior_sec_m[i] if weights[i] <= 0 else emp_sec_m[i] for i in range(n)]
    for _ in range(iters):
        nx = [0.0] * n
        for i in range(n):
            wi = weights[i]
            p_neighbor = 0.5 * (x[(i - 1) % n] + x[(i + 1) % n])
            denom = wi + reg_prior + 2.0 * reg_smooth
            numer = wi * emp_sec_m[i] + reg_prior * prior_sec_m[i] + 2.0 * reg_smooth * p_neighbor
            nx[i] = max(0.11, min(2.00, numer / denom))
        x = nx
    return x


def train(runs=DEFAULT_RUNS, bin_size_m=20.0, out_path=None):
    c = validate_config(json.loads((APP_ROOT / "config.json").read_text(encoding="utf-8-sig")))
    route = Route(c["route"]["points"], c["stops"], "Town10HD_Opt")
    L = route.length
    n_bins = int(math.ceil(L / bin_size_m))
    bin_widths = [bin_size_m if i < n_bins - 1 else (L - (n_bins - 1) * bin_size_m) for i in range(n_bins)]
    stop_ids = [s["id"] for s in c["stops"]]
    app_stop_s_end = list(route.stop_s)  # stop1 is ~L (1813.60), stop2..stop9 in ascending order

    bin_dt = [0.0] * n_bins
    bin_ds = [0.0] * n_bins
    stop_dwell_w = [0.0] * len(stop_ids)
    stop_dwell_sum = [0.0] * len(stop_ids)
    leg_dt = [0.0] * len(stop_ids)
    leg_ds = [0.0] * len(stop_ids)

    # 9 legs: leg 0 = [0..stop2], ..., leg 8 = [stop9..L]
    leg_bounds = [0.0] + app_stop_s_end[1:] + [L]

    def leg_of(s):
        for k in range(len(leg_bounds) - 1):
            if leg_bounds[k] <= s < leg_bounds[k + 1]:
                return k
        return len(leg_bounds) - 2

    eval_records = []
    eval_stop_times = {}

    for run_idx, (csv_path, bench_path, w) in enumerate(runs):
        if not csv_path.is_file() or not bench_path.is_file():
            continue
        anchors, stop_recs = _load_anchors(bench_path, app_stop_s_end)
        with csv_path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        stop_map = {r["id"]: r for r in stop_recs} if run_idx == 0 else {}
        if run_idx == 0 and not eval_records:
            eval_records = rows
            eval_stop_times = {sid: float(stop_map[sid]["t_stop"]) for sid in stop_ids if sid in stop_map}

        run_dwell = [0.0] * len(stop_ids)
        prev_t = None
        prev_s = None
        for row in rows:
            t = float(row["t"])
            s_rv = float(row["route_s"])
            v = float(row["v"])
            s_app = _map_s(s_rv, anchors, L)
            if prev_t is None:
                prev_t, prev_s = t, s_app
                continue
            dt = max(0.0, min(0.5, t - prev_t))
            raw_ds = s_app - prev_s
            if raw_ds < -0.5 * L:
                raw_ds += L
            ds = max(0.0, min(25.0 * max(dt, 0.05), raw_ds))
            prev_t, prev_s = t, s_app

            near_stop_idx = None
            for idx, ss in enumerate(app_stop_s_end):
                d_circ = min((s_app - ss) % L, (ss - s_app) % L)
                if d_circ <= 3.5 and v < 1.8:
                    near_stop_idx = idx
                    break
            if near_stop_idx is not None:
                run_dwell[near_stop_idx] += dt
                continue

            b = min(n_bins - 1, int((s_app % L) // bin_size_m))
            bin_dt[b] += w * dt
            bin_ds[b] += w * ds
            lg = leg_of(s_app % L)
            leg_dt[lg] += w * dt
            leg_ds[lg] += w * ds

        if stop_map:
            for idx, sid in enumerate(stop_ids):
                rec = stop_map.get(sid)
                d_s = max(run_dwell[idx], float(rec.get("dwell_s", 3.05)) if rec else 3.05)
                d_s = max(3.0, min(14.0, d_s))
                stop_dwell_w[idx] += w
                stop_dwell_sum[idx] += w * d_s

    global_sec_m = sum(leg_dt) / max(sum(leg_ds), 1.0)
    leg_sec_m = [
        max(0.12, min(1.50, leg_dt[k] / max(leg_ds[k], 1.0))) if leg_ds[k] > 20.0 else global_sec_m
        for k in range(len(stop_ids))
    ]
    prior_sec_m = []
    emp_sec_m = []
    weights = []
    for b in range(n_bins):
        s_mid = min(L - 0.1, (b + 0.5) * bin_size_m)
        lg = leg_of(s_mid)
        prior_sec_m.append(leg_sec_m[lg])
        if bin_ds[b] > 2.0 and bin_dt[b] > 0.0:
            emp_sec_m.append(max(0.11, min(2.00, bin_dt[b] / bin_ds[b])))
            weights.append(bin_ds[b])
        else:
            emp_sec_m.append(leg_sec_m[lg])
            weights.append(0.0)

    smooth = _smooth_bins(emp_sec_m, weights, prior_sec_m)

    # Calibrate each leg so total transit time along leg bins matches observed empirical weighted leg transit time
    total_w = sum(w for csv_p, _, w in runs if csv_p.is_file())
    for k in range(len(leg_bounds) - 1):
        a, b_end = leg_bounds[k], leg_bounds[k + 1]
        if leg_ds[k] <= 20.0:
            continue
        cur_t = 0.0
        leg_bins = []
        for idx_b in range(n_bins):
            x0 = idx_b * bin_size_m
            x1 = min(L, x0 + bin_widths[idx_b])
            ov = max(0.0, min(b_end, x1) - max(a, x0))
            if ov > 0.0:
                cur_t += ov * smooth[idx_b]
                leg_bins.append((idx_b, ov))
        target_leg_t = leg_dt[k] / max(total_w, 1e-6)
        # Note leg 0 in runs started after pre-roll (~40 m), scale target to full leg length (b_end - a)
        if leg_ds[k] > 0.0:
            avg_ds_per_lap = leg_ds[k] / max(total_w, 1e-6)
            target_leg_t *= min(1.8, (b_end - a) / max(avg_ds_per_lap, 1.0))
        if cur_t > 1.0:
            scale = max(0.5, min(2.5, target_leg_t / cur_t))
            for idx_b, ov in leg_bins:
                frac = ov / bin_widths[idx_b]
                smooth[idx_b] = max(0.11, min(2.00, smooth[idx_b] * (1.0 + frac * (scale - 1.0))))

    stop_dwell_s = [
        round(stop_dwell_sum[i] / max(stop_dwell_w[i], 1e-6), 3) if stop_dwell_w[i] > 0 else 6.0
        for i in range(len(stop_ids))
    ]
    total_transit_s = sum(smooth[i] * bin_widths[i] for i in range(n_bins))
    total_lap_s = total_transit_s + sum(stop_dwell_s)

    model = {
        "version": 1,
        "route_name": c["route_name"],
        "route_length_m": round(L, 3),
        "bin_size_m": float(bin_size_m),
        "n_bins": n_bins,
        "bin_sec_per_m": [round(v, 5) for v in smooth],
        "stop_ids": stop_ids,
        "stop_s": [round(s, 3) for s in app_stop_s_end],
        "stop_dwell_s": stop_dwell_s,
        "leg_mean_kmh": [round(3.6 / v, 2) for v in leg_sec_m],
        "total_lap_seconds": round(total_lap_s, 2),
        "trained_from": [str(p[0].parent.name) for p in runs if p[0].is_file()],
    }

    out = Path(out_path) if out_path else (APP_ROOT / "eta_model.json")
    out.write_text(json.dumps(model, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {out} (length={L:.2f} m, n_bins={n_bins}, total_lap={total_lap_s:.1f} s, leg_kmh={model['leg_mean_kmh']})")

    if eval_records and eval_stop_times:
        anchors, _ = _load_anchors(runs[0][1], app_stop_s_end)
        pred = EtaPredictor(model)
        base1, pred1 = [], []
        base3, pred3 = [], []
        base_jit, pred_jit = [], []
        prev_base, prev_pred, prev_t = None, None, None
        last_sample_t = -10.0

        for row in eval_records:
            t = float(row["t"])
            if t - last_sample_t < 0.999:
                continue
            last_sample_t = t
            s_app = _map_s(float(row["route_s"]), anchors, L) % L
            v_kmh = float(row["v"]) * 3.6
            q = {"s": s_app, "distance": 0.0, "tangent": [1.0, 0.0]}

            b_out = estimate(route, q, c["stops"], c["eta"], speed_kmh=v_kmh)
            p_out = pred.estimate(route, q, c["stops"], c["eta"], speed_kmh=v_kmh, sim_time=t)

            upcoming = sorted(
                ((app_stop_s_end[i] - s_app) % L, i)
                for i in range(len(stop_ids))
                if stop_ids[i] in eval_stop_times
                and eval_stop_times[stop_ids[i]] > t
                and not (i == 0 and t > 400.0 and s_app < 100.0)
            )[:3]
            for pos, (_, idx) in enumerate(upcoming):
                gt_rem = eval_stop_times[stop_ids[idx]] - t
                be = abs(b_out[idx]["seconds"] - gt_rem)
                pe = abs(p_out[idx]["seconds"] - gt_rem)
                base3.append(be); pred3.append(pe)
                if pos == 0:
                    base1.append(be); pred1.append(pe)
            if prev_base is not None and upcoming:
                idx0 = upcoming[0][1]
                if prev_base[idx0]["distance_m"] > b_out[idx0]["distance_m"] and b_out[idx0]["distance_m"] > 8:
                    dt = t - prev_t
                    base_jit.append(abs((b_out[idx0]["seconds"] - prev_base[idx0]["seconds"]) + dt) / dt)
                    pred_jit.append(abs((p_out[idx0]["seconds"] - prev_pred[idx0]["seconds"]) + dt) / dt)
            prev_base, prev_pred, prev_t = b_out, p_out, t

        print(
            f"Upcoming #1 (n={len(base1)}): baseline MAE={sum(base1)/len(base1):.2f}s jitter={sum(base_jit)/len(base_jit):.3f}s/s | "
            f"learned MAE={sum(pred1)/len(pred1):.2f}s jitter={sum(pred_jit)/len(pred_jit):.3f}s/s"
        )
        print(
            f"Upcoming #1..3 (n={len(base3)}): baseline MAE={sum(base3)/len(base3):.2f}s | learned MAE={sum(pred3)/len(pred3):.2f}s"
        )
    return model


if __name__ == "__main__":
    train()
