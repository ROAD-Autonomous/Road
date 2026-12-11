# ROAD FSD-Grade Benchmark (iter8)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **64.7/100** | 0 | 0/0 | 5/9 | 7/9 | 0 | 0 | 21 | 0 | 13.15 | 13.7 | 15.56 | 0.548/2.067 | 16.75 | 20.9 |

## Score Breakdown (Latest Rep)

- `safety_30`: **18.0**
- `smoothness_30`: **25.23**
- `stops_boarding_15`: **8.83**
- `lateral_15`: **4.19**
- `scenarios_fps_10`: **8.44**
- `total_100`: **64.7**

- `brake_frames_by_src`: `{'stop_mgr': 561, 'wp_jx_turn': 19, 'wp_curve': 34, 'ped': 64, 'lead': 132}`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -2.81 | -1.01 | True | True | 3.05 | 2/2 | ERR>2m |
| stop3 | -1.37 | -0.11 | True | True | 3.05 | 2/2 | PASS |
| stop4 | 1.13 | -0.14 | True | True | 3.05 | 1/1 | PASS |
| stop5 | 7.16 | 0.02 | False | False | 3.05 | 0/2 | ERR>2m |
| stop6 | 3.61 | 0.01 | True | False | 3.05 | 1/1 | ERR>2m |
| stop7 | 1.82 | 0.06 | True | True | 3.05 | 2/2 | PASS |
| stop8 | -0.88 | 0.18 | True | True | 3.05 | 1/1 | PASS |
| stop9 | 0.54 | 0.12 | True | True | 3.05 | 1/1 | PASS |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | FAIL | stop_err_m=-2.81, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | PASS | stop_err_m=-1.37, boarded=2/2 |
| S1 | Jaywalking Pedestrian | leg2 | PASS | min_dist_m=4.17, brake_reacted=True, ttc_trigger_s=3.89, stutters=1 |
| S7 | Traffic Congestion / Slow Lead | leg3 | PASS | min_gap_m=14.36, brake_reacted=True |
| S8 | Lead Sudden Braking | leg4 | PASS | min_gap_m=8.71, brake_reacted=True |
| S6 | Blocked Bus Stop | stop6 | FAIL | min_gap_m=9.21, stop_err_m=3.61, brake_reacted=True, boarded=1/1 |
| S2 | Late Crosswalk Entry | leg6 | PASS | min_dist_m=4.21, brake_reacted=True, ttc_trigger_s=3.38, stutters=0 |
| S3 | Occluded Pedestrian | leg7 | PASS | min_dist_m=2.82, brake_reacted=True, ttc_trigger_s=2.82, stutters=1 |
| S9 | Adjacent Cut-in | leg8 | PASS | min_gap_m=8.97, brake_reacted=True |
