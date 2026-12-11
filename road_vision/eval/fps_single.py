"""Solo (single process) controller timing per scenario, noise on.  python eval/fps_single.py [OUT.json]
Per-stage ms = mean / p95 over frames (lane, mc diff, free-space+profile, blob detect, tracking)."""
import json, sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sim.scenarios import ALL
from eval.evaluator import run
out = []
for f in ALL:
    r = run(f(True))
    out.append({k: r[k] for k in ("scenario", "ctl_fps_mean", "ctl_ms_p95", "stage_ms")})
    print(json.dumps(out[-1]), flush=True)
if len(sys.argv) > 1:
    json.dump(out, open(sys.argv[1], "w"), indent=1)
