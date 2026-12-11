# ROAD FSD-Grade Benchmark (iter9)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **85.3/100** | 1 | 0/0 | 8/9 | 9/9 | 1 | 0 | 25 | 0 | 12.96 | 13.9 | 14.98 | 0.385/1.291 | 0.0 | 20.9 |

## Score Breakdown (Latest Rep)

- `safety_30`: **30.0**
- `smoothness_30`: **24.19**
- `stops_boarding_15`: **12.56**
- `lateral_15`: **8.56**
- `scenarios_fps_10`: **10.0**
- `total_100`: **85.3**

- `brake_frames_by_src`: `{'stop_mgr': 605, 'wp_jx_turn': 19, 'tl': 26, 'wp_curve': 36, 'ped': 65, 'lead': 138}`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -1.61 | -0.21 | True | True | 3.05 | 2/2 | PASS |
| stop3 | -0.18 | -0.14 | True | True | 3.05 | 2/2 | PASS |
| stop4 | 1.02 | -0.11 | True | True | 3.05 | 1/1 | PASS |
| stop5 | -0.05 | -0.05 | True | True | 3.05 | 2/2 | PASS |
| stop6 | 0.05 | -0.13 | True | True | 3.05 | 1/1 | PASS |
| stop7 | -3.1 | -0.15 | True | True | 3.05 | 2/2 | ERR>2m |
| stop8 | -1.08 | 0.24 | True | True | 3.05 | 1/1 | PASS |
| stop9 | 0.47 | -0.18 | True | True | 3.05 | 1/1 | PASS |
| stop1 | 0.4 | -0.63 | True | True | 3.05 | 2/2 | PASS |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | PASS | stop_err_m=-1.61, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | PASS | stop_err_m=-0.18, boarded=2/2 |
| S1 | Jaywalking Pedestrian | leg2 | PASS | min_dist_m=4.13, brake_reacted=True, ttc_trigger_s=3.97, stutters=1 |
| S7 | Traffic Congestion / Slow Lead | leg3 | PASS | min_gap_m=14.61, brake_reacted=True |
| S8 | Lead Sudden Braking | leg4 | PASS | min_gap_m=12.13, brake_reacted=True |
| S6 | Blocked Bus Stop | stop6 | PASS | min_gap_m=5.28, stop_err_m=0.05, brake_reacted=True, boarded=1/1 |
| S2 | Late Crosswalk Entry | leg6 | PASS | min_dist_m=3.87, brake_reacted=True, ttc_trigger_s=3.34, stutters=0 |
| S3 | Occluded Pedestrian | leg7 | PASS | min_dist_m=2.86, brake_reacted=True, ttc_trigger_s=2.99, stutters=1 |
| S9 | Adjacent Cut-in | leg8 | PASS | min_gap_m=8.5, brake_reacted=True |
