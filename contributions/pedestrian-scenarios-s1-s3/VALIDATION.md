# Validation record

## Contributor-reported results (not independently rerun here)

| Scenario | Reported result | Reported collisions |
|---|---:|---:|
| S1 — jaywalking pedestrian | 3/3 PASS | 0 |
| S2 — pedestrian entering crosswalk | 3/3 PASS | 0 |
| S3 — pedestrian occluded by parked vehicle | 3/3 PASS | 0 |

The contributor also reports natural pedestrian animation after applying `WalkerControl`. The earlier local full-Route9 run is reported as 5/9 PASS. A full integration run against the team-lead v17 branch is **NOT VERIFIED**.

These are recorded as user-provided results. No per-run CARLA logs or raw result bundle for these nine scenario repetitions was found in the supplied `road_vision` source tree, so this archive does not independently substantiate the reported counts.

## Checks performed for this contribution package

- Python 3.10.12 `ast.parse`: passed for all five selected original local files and their five archived copies (10/10 parses).
- CARLA: not launched; no CARLA replay or scenario execution was performed.
- Runtime tests: not run during this submission preparation.
- Evaluation criteria: unchanged.
- Source preservation: the complete supplied local source tree was copied before comparison; the copied inventory matched all 399 regular files. Its SHA-256 manifest is outside this repository at `/home/a/ROAD_team_work/snapshots/ped_scenarios_pre_submission_20261215_0915/source-SHA256SUMS.txt`.
- Integration status: **UNINTEGRATED**. Syntax parsing alone does not establish behavior or compatibility with v17.
