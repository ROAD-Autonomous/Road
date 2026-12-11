# ROAD FSD-Grade Benchmark (iter10_final)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **89.5/100** | 1 | 0/0 | 9/9 | 9/9 | 0 | 0 | 22 | 0 | 12.4 | 13.5 | 15.12 | 0.402/1.272 | 5.25 | 20.9 |
| 2 | **91.8/100** | 1 | 0/0 | 9/9 | 9/9 | 1 | 0 | 12 | 0 | 12.59 | 13.9 | 15.27 | 0.374/1.178 | 0.7 | 21.0 |

## Score Breakdown (Latest Rep)

- `safety_30`: **30.0**
- `smoothness_30`: **25.28**
- `stops_boarding_15`: **13.67**
- `lateral_15`: **12.82**
- `scenarios_fps_10`: **10.0**
- `total_100`: **91.8**

- `brake_frames_by_src`: `{'stop_mgr': 562, 'wp_jx_turn': 19, 'wp_curve': 33, 'ped': 63, 'lead': 155}`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -1.52 | -0.26 | True | True | 3.05 | 2/2 | PASS |
| stop3 | -0.07 | -0.14 | True | True | 3.05 | 2/2 | PASS |
| stop4 | 0.54 | -0.09 | True | True | 3.05 | 1/1 | PASS |
| stop5 | -0.15 | 0.03 | True | True | 3.05 | 2/2 | PASS |
| stop6 | 0.33 | -0.12 | True | True | 3.05 | 1/1 | PASS |
| stop7 | -1.23 | -0.03 | True | True | 3.05 | 2/2 | PASS |
| stop8 | -1.11 | 0.27 | True | True | 3.05 | 1/1 | PASS |
| stop9 | 0.57 | -0.04 | True | True | 3.05 | 1/1 | PASS |
| stop1 | 0.46 | -0.62 | True | True | 3.05 | 2/2 | PASS |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | PASS | stop_err_m=-1.52, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | PASS | stop_err_m=-0.07, boarded=2/2 |
| S1 | Jaywalking Pedestrian | leg2 | PASS | min_dist_m=4.14, brake_reacted=True, ttc_trigger_s=3.99, stutters=1 |
| S7 | Traffic Congestion / Slow Lead | leg3 | PASS | min_gap_m=14.85, brake_reacted=True |
| S8 | Lead Sudden Braking | leg4 | PASS | min_gap_m=10.97, brake_reacted=True |
| S6 | Blocked Bus Stop | stop6 | PASS | min_gap_m=4.71, stop_err_m=0.33, brake_reacted=True, boarded=1/1 |
| S2 | Late Crosswalk Entry | leg6 | PASS | min_dist_m=4.45, brake_reacted=True, ttc_trigger_s=3.38, stutters=0 |
| S3 | Occluded Pedestrian | leg7 | PASS | min_dist_m=2.99, brake_reacted=True, ttc_trigger_s=3.01, stutters=1 |
| S9 | Adjacent Cut-in | leg8 | PASS | min_gap_m=9.12, brake_reacted=True |
