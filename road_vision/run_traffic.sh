#!/usr/bin/env bash
# Usage: bash run_traffic.sh [standard|combo|v1|s8|report]
set -euo pipefail
cd "$(dirname "$0")"
python_exe="../.venv310/bin/python"
if [[ ! -x "$python_exe" ]]; then python_exe=python; fi
export PYTHONPATH="$PWD:$HOME/carla/PythonAPI/carla"
mode=${1:-standard}
args=()
case "$mode" in
  standard|report) ;;
  s8) args+=(--start_s 845 --end_s 1040 --reps 1) ;;
  combo) args+=(--s9_brake) ;;
  v1) args+=(--opt merge_ramp=false) ;;
  *) echo "Usage: bash run_traffic.sh [standard|combo|v1|s8|report]"; exit 2 ;;
esac
if [[ "$mode" != report ]]; then
  for file in reports/carla/calib.json reports/carla_laptop/r11_lane_only/calib.json; do
    if [[ -f "$file" ]]; then export ROAD_CARLA_CALIB="$PWD/$file"; break; fi
  done
  out="reports/traffic/${mode}_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$out"
  "$python_exe" -m eval.carla_run --rows route9 --large_map --route9_scen9 --real_signals \
    --stop_det onnx --quad_cam --opt preset=hybrid_c_active --out "$out" "${args[@]}" | tee "$out/run.log"
else
  out=reports
fi
"$python_exe" - "$out" "$mode" <<'PY'
import json, sys
from pathlib import Path
files = sorted(Path(sys.argv[1]).rglob("carla_*.json"), key=lambda p:p.stat().st_mtime, reverse=True)
for f in files:
    for r in json.loads(f.read_text(encoding="utf-8-sig")).get("results", []):
        if sys.argv[2] == "report" and (r.get("segment") or "seg_route9_" in f.name or f.parent.name.startswith("s8_")):
            continue
        if r.get("error"):
            sys.exit(str(f)+" "+str(r["error"]))
        report = r.get("route9_scenarios")
        if report:
            print(f, "stops:", r.get("stops_done"), "passed:", report.get("passed"), "route_complete:", r.get("route_complete"), "collision:", r.get("collision"))
            for code in ("S8", "S9"):
                print(code, report["scenarios"].get(code))
            sys.exit(0)
sys.exit("No completed route9 scenario report found.")
PY
