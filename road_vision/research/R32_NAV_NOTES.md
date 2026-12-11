# R32 nav_hints=False — WIP notes (paused 2026-11-29 23:17 KST; nothing here is wired into the runtime)

Scope (SeongYeol 23:10): stop positions known; every other driving decision from vision. Work paused for the
iteration-speed items (segment runner, replay gate, learned lateral head). WIP code is parked, uncommitted, on the box in research/r32_wip/
(r32_runtime_wip.diff = planner/carla_run/config/dump changes, junction_detect.py, nav_r32_eval.py, route_dirs.json,
test_r32.py, r32_nav_eval.txt). Offline / CARLA 미검증.

## 1. Inventory: where the runtime uses route knowledge beyond the stop positions (HEAD ec2298b)
| file:line | what | decides |
|---|---|---|
| eval/carla_run.py:380-384 | `CR.route_turns(route)` + `CR.TurnHints(turns, s_c)` | turn-by-turn hint dict(kind, d_m, deg, len_m) every frame from route geometry + odometry s |
| eval/carla_run.py:385-392 | `route_lane_changes` + `lc_nav_hints` + `TurnHints(geo=False)` | lane-change hint (side, d_m) |
| eval/carla_run.py:458-459 | `ctl.nav_turn`, `ctl.nav_lc` | hand the hints to the controller |
| eval/carla_run.py:401 | `StopManager(stop_route_s(...))` | stop approach / dwell (allowed: stop positions) |
| eval/carla_run.py:425-431 | all other traffic lights held green | harness, not a bus decision (no CARLA light detector) |
| road_vision/control/junction.py:112-128 | hint d_m / new-hint / R22 chaining | when a junction episode starts, joining back-to-back turns |
| junction.py:141-148 | `d <= ENTER_M (40 m)` and invalid fit, or `d <= 0` -> HOLD; `hint["kind"]`, `_geo(hint)` | junction detection and turn direction |
| junction.py:157-171 | `d <= -CAM_FWD + lead` -> TURN; `geo` (deg, len_m) | turn timing, angle and arc length |
| junction.py:172-174 | kind "straight": REACQ at d < -10 | straight-through handling |
| junction.py:201-204 | REACQ -> HOLD on the next hint within 40 m | turn sequences |
| junction.py:318-322 | `_geo`: route deg / len_m | turn geometry |
| road_vision/control/lane_change.py:40,49 | hint d_m, kind | when and which side to shift a lane |
| road_vision/control/planner.py:638-639 | `nav_turn d_m > ENTER_M` | fs_adj (freespace lateral adjust) only away from turns |
| planner.py:826-829 | `nt["d_m"]` -> CurbRef | the 40 m hint exclusion of lat_ref=curb |
| planner.py:846-848 | `nt["d_m"] > ENTER_M` | lane asphalt gate only away from turns |
| planner.py:892, 906 | `lc.update(nav_lc)`, `jn.update(nav_turn)` | lane change and junction controllers |
Not route-based: post_stop_cap (odometry), freespace arcs (image), lat_filter (image + odometry yaw), StopManager hint (stop s).

## 2. Turn direction without a map (offline, Town10HD.xodr junctions + route json; GT/map only for scoring)
- Junction passes found on the routes: route_ppt 3 (S-curve, L, L), route9 18 (13 turns = the 13 route_turns, 5 straight).
- Pure vision cannot choose: at a junction with two open branches nothing in the image says which one is the bus line
  (Town10 has no route signage). Some route knowledge is unavoidable.
- Stop positions alone (bearing from the junction exit to the next stop, true positions, no odometry drift):
  13/21 passes right (turns 12/15, straights 1/6). Not enough; with dead-reckoning drift it would be worse.
- Smallest honest knowledge: one L/S/R entry per junction pass per stop segment (option c, a turn-by-turn list
  without distances or geometry). ppt [[S, L], [], [], [L]]; route9 [[R], [R], [L,R,L], [L,R,L], [], [L], [L,S,R],
  [R,S], [S,S,R,S]] (segment = after stop k). This is prior route knowledge beyond stop positions; SeongYeol to decide.
- Vision junction detector prototype (right edge d_R(10) > 6 m or lane conf < 0.5 in >= 60 % of 1 s): on R27-R30
  logged frames 32/44 passes detected (73 %), precision 62 % (20 false), detection median 3.7 m before the junction
  entry (p10 -9.3, p90 +10.9). Versus the old hint in the same runs: median 20.5 m after its HOLD start and 16.1 m before
  its TURN start. List replay open loop: the right junction got its entry in 31/44 passes (70 %), turns 24/37.
  Closed-loop caveat: the logged runs were driven by the hint controller.
- Open: left-side opening cue (d_L) for left turns, crosswalk / stop-line cue for earlier detection, list robustness
  to misses (per-segment reset at stops limits error spread).

## Superseded (R33, 2026-11-30)
SeongYeol approved a per-route label (stop order + turn order). Implemented as routes/<route>.yaml + nav_hints=False
(reports/R15.md 22). The detector numbers above (73 % / 62 %) used a route9 s anchor 85 m off; corrected open-loop
values on R27-R31 frames: recall 93 %, precision 74 % (reports/r33_nav_eval.txt).
