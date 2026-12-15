# Manual application notes — no wholesale file replacement

The comparison patch is for review only. Do not run `git apply` on it or copy its snapshots over active v17 modules.

Suggested integration sequence for the code owners:

1. Review the local S1/S2/S3 actor-path and `WalkerControl` helpers in `local_source/carla_bridge/route9_scenarios.py`. Port only the desired movement and actual-position checks into the current v17 manager, preserving the v17 scenario lifecycle and cleanup behavior.
2. Resolve scenario placement explicitly. The local S2/S3 route positions differ from v17; do not silently change either route or the evaluator's criteria.
3. Port the opt-in S2 Yield Guard from `local_source/road_vision/control/planner.py` only after mapping its perception/tracker contracts to the current v17 planner. Preserve fail-closed behavior during unknown perception and confirm the guard affects the actual vehicle-control path.
4. Adapt the S2/S3 diagnostics and CLI wiring from `local_source/eval/carla_run.py`, plus the cached-person diagnostic in `local_source/road_vision/perception/dl_detector.py`, to current v17 APIs. Keep diagnostics isolated from control and ensure failures cannot interrupt the runner.
5. Add/adjust tests against current v17 interfaces for walker spawn, motion, route-plane progress, endpoint completion, pre-trigger movement, cleanup, and collision instrumentation. Treat the contributor's 3/3 reports as supplied evidence, not as proof that this port passes.
6. Only after code review and offline checks, run an explicitly approved v17 integration campaign. That integrated run was not performed for this contribution.

No active source file in the contribution branch is changed by this package; it only adds archival source, comparison, and documentation files under `contributions/`.
