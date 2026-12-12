"""Run from road_vision with python -m eval.traffic_ab. Synthetic images, no CARLA."""
import json
from collections import Counter
import cv2
from sim import scenarios
from eval.evaluator import run
from road_vision.control.planner import Controller


class TraceController(Controller):
    def step(self, *args, **kwargs):
        command = super().step(*args, **kwargs)
        event = self.dbg.get("traffic_event")
        if event:
            self.counts[event] += 1
        return command


def cut_then_brake(noise):
    # Same starting geometry as S9. Merge ends at 9.5 s; brake 0.1 s later.
    sc = scenarios.s9_cut_in(noise)
    sc["name"] = "s9_cut_then_brake"
    sc["cars"][0].phases = [(9.6, 6., 0.), (2.8, 0., 5.5), (100., 6., 0.)]
    return sc


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-v2", action="store_true", help="Compare first and second patches, including compound test")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cases = [scenarios.s8_hard_brake, scenarios.s9_cut_in, scenarios.s9n_side_pass]
    if args.v1_v2:
        cases.append(cut_then_brake)
    for scenario in cases:
        for enabled in (False, True):
            sc = scenario(False)
            sc.setdefault("opts", {}).update(traffic_preview=args.v1_v2 or enabled, merge_ramp=enabled, fsd_smooth=True)
            TraceController.counts = Counter()
            result = run(sc, controller_cls=TraceController)
            keys = ("collision", "min_gap_m", "min_ttc_gt_s", "unnecessary_brakes", "route_complete")
            print(json.dumps(dict(scenario=sc["name"], preview=args.v1_v2 or enabled, merge_ramp=enabled, event_frames=TraceController.counts,
                                  **{k: result.get(k) for k in keys}), default=str), flush=True)


if __name__ == "__main__":
    main()
