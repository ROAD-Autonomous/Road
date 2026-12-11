"""R35: re-score CARLA segment runs with the R35 harness rules (offline; no CARLA).
Input: carla_*.json (results list) and/or chain logs (one per-rep JSON line from run_segments `print(T.dumps(r))`).
Rules: launch-artefact static events (t < 2.5 s) do not count as contact; lateral gate per controller state
(eval/carla_segment.LAT_GATE) when the run has max_lat_by_state, else a single gate (--gate, default LAT_FAIL 1.75).
Runs before R35 have no per-state max, so --gate 2.5 / 3.0 is reported as a state-agnostic approximation.
  python -m eval.rescore_segments reports/carla_laptop/r32/data/s2/chain32_s2.txt --gate 1.75 --gate 2.5"""
import argparse, json, math, os, sys
from eval import carla_segment as CS


def load(path):
    """Segment result dicts in file order, each with a `_group` (start_s-end_s, block index in the file)."""
    if path.endswith(".json"):
        res = json.load(open(path, encoding="utf-8"))
        res = res.get("results", res) if isinstance(res, dict) else res
    else:
        res, blk = [], -1                                     # a chain log: "segment <row> A-B rep 1/N" opens a block
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.strip()
            if line.startswith("segment ") and " rep 1/" in line:
                blk += 1
            if line.startswith("{") and '"segment"' in line:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                r["_blk"] = max(blk, 0)
                res.append(r)
    out = [r for r in res if "segment" in r]
    for r in out:
        sg = r["segment"]
        r["_group"] = f"{sg.get('start_s'):g}-{sg.get('end_s'):g}#{r.get('_blk', 0)}" + ("" if r.get("nav") is None else " NH")
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def score(results, gate=None):
    """Rows (rep_row dicts) with a single state-agnostic lateral gate when given."""
    rows = []
    old = CS.LAT_FAIL
    try:
        if gate is not None:
            CS.LAT_FAIL = gate
        groups = {}
        for r in results:
            k = groups.setdefault(r["_group"], 0) + 1; groups[r["_group"]] = k
            row = CS.rescore(r, rep=k)
            row["group"] = r["_group"]
            row["nav"] = r.get("nav")
            rows.append(row)
    finally:
        CS.LAT_FAIL = old
    return rows


def summary(rows):
    out = {}
    for row in rows:
        g = out.setdefault(row["group"], dict(n=0, passed=0, reasons={}))
        g["n"] += 1
        g["passed"] += row["result"] == "pass"
        if row["result"] != "pass":
            why = row["reason"].split(" ")[0] if row["reason"].startswith(("max", "stuck")) else row["reason"]
            g["reasons"][why] = g["reasons"].get(why, 0) + 1
    for g in out.values():
        lo, hi = wilson(g["passed"], g["n"]); g["wilson95"] = (round(lo, 2), round(hi, 2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--gate", type=float, action="append", help="single |gt_lat| gate(s); default LAT_FAIL")
    ap.add_argument("--rows", action="store_true", help="print every rep row")
    a = ap.parse_args(argv)
    for p in a.paths:
        res = load(p)
        for gate in a.gate or [None]:
            rows = score(res, gate)
            print(f"== {os.path.basename(p)}  gate {gate or CS.LAT_FAIL}  ({len(rows)} reps, launch events < {CS.T_LAUNCH} s ignored)")
            for grp, g in summary(rows).items():
                print(f"  {grp}: {g['passed']}/{g['n']} pass  Wilson95 {g['wilson95']}  fails {g['reasons']}")
            if a.rows:
                for row in rows:
                    print(f"    {row['group']} rep {row['rep']}: {row['result']} {row['reason']}  s {row['s_reached']}  "
                          f"lat {row['max_abs_gt_lat_m']}  ignored [{row['contact_ignored']}] counted [{row['contact_detail']}]")


if __name__ == "__main__":
    sys.exit(main())
