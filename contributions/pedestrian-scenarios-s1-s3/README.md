# S1/S2/S3 pedestrian-scenario contribution — UNINTEGRATED

Status: source archive and review package only. No active v17 runtime file was changed.

## Branch base

- Repository: `ROAD-Autonomous/Road`
- Contribution branch: `feature/pedestrian-scenarios-s1-s3`
- Base: `feat/fsd-allweather-live` at `a03850f5d59037e433a04d1c481b5ba0967beb60`
- `main`, the team-lead branch, and `feature/emergency-brake-cutin` were not modified.
- The supplied local source directory is not a Git worktree, so comparison is content-based; there is no local commit ancestry to preserve.

## Why this is not merged into v17

The v17 branch already contains S1/S2/S3 scenario IDs and implementations in `road_vision/carla_bridge/route9_scenarios.py`, with route points S1=478 m, S2=1352 m, S3=1604 m. The supplied local code is a materially different implementation, not a missing-file drop-in:

- Local S1 retains the 478 m crossing but explicitly controls the walker along a route using `WalkerControl`.
- Local S2 uses a spawn band at 1368–1385 m and a crossing path beginning at route s=1405.25 m; it adds finite-path XY projection, endpoint detection, and `WalkerControl` at 1.75 m/s. The v17 branch uses a 1352 m S2 path.
- Local S3 spawns the van at 1565 m and walker at 1570 m from a 1530–1542 m trigger band, with finite-path position checks and `WalkerControl` at 1.55 m/s. The v17 branch uses S3 at 1604 m.
- Local `road_vision/control/planner.py` adds an opt-in `S2YieldGuard`; the v17 planner has no corresponding guard symbol.
- Local `eval/carla_run.py` adds S2/S3 diagnostic sidecars and the guard activation/CLI path. Local `road_vision/perception/dl_detector.py` adds a read-only cached-person diagnostic snapshot. The v17 versions have materially different content and APIs.

Because scenario locations and the scenario-manager, planner, runner, and perception implementations differ, wholesale replacement could discard v17 behavior or make the guard/diagnostics incompatible. This branch therefore archives the provided source and a review-only comparison; it does not claim an integrated or runtime-compatible implementation.

## Package contents

- `local_source/`: exact copies of the five relevant local Python files, including Route9 scenario logic, Planner guard, detector diagnostic, runner diagnostics, and the local scenario-manager test.
- `local-source-SHA256SUMS.txt`: SHA-256 for each copied source file.
- `review-only-v17-delta.patch`: human-review diff from the stated v17 base to the local snapshots. It is deliberately labeled and formatted as review-only; trailing source whitespace is rendered with visible `␠` markers. **Do not apply it** to active v17 files; exact source is preserved separately in `local_source/`.
- `BASE.txt`: immutable base and branch identifiers.
- `VALIDATION.md`: separates contributor-reported CARLA results from checks performed for this archive.
- `APPLICATION-NOTES.md`: suggested manual-port and validation sequence.

A full pre-submission copy of the original local source, with a 399-entry SHA-256 manifest, is preserved outside this repository at `/home/a/ROAD_team_work/snapshots/ped_scenarios_pre_submission_20261215_0915/`.
