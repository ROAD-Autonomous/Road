# ROAD FSD-Grade Benchmark (iter5)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **66.8/100** | 1 | 0/0 | 7/9 | 6/9 | 6 | 7 | 27 | 0 | 13.9 | 12.7 | 14.48 | 0.512/1.777 | 8.9 | 21.3 |

## Score Breakdown (Latest Rep)

- `safety_30`: **30.0**
- `smoothness_30`: **11.07**
- `stops_boarding_15`: **11.5**
- `lateral_15`: **6.59**
- `scenarios_fps_10`: **7.67**
- `total_100`: **66.8**

- `brake_frames_by_src`: `{'tl': 13, 'cruise': 1, 'stop_mgr': 621, 'ped': 147, 'wp_curve': 74, 'wp_jx_turn': 20, 'hold(wp_curve)': 2, 'occlusion': 20, 'lead': 75, 'hold(lead)': 4, 'hold(occlusion)': 1, 'crosswalk': 5}`
- `stutter_samples`: `[{'t': 104.55, 's': 469.7, 'v': 0.0, 'src': 'hold(wp_curve)'}, {'t': 248.85, 's': 1107.8, 'v': 0.01, 'src': 'hold(lead)'}, {'t': 249.0, 's': 1107.8, 'v': 0.01, 'src': 'hold(lead)'}, {'t': 249.2, 's': 1107.8, 'v': 0.0, 'src': 'hold(lead)'}, {'t': 250.3, 's': 1108.1, 'v': 0.02, 'src': 'hold(lead)'}, {'t': 317.6, 's': 1343.8, 'v': 0.0, 'src': 'hold(wp_curve)'}, {'t': 381.25, 's': 1596.8, 'v': 0.0, 'src': 'hold(occlusion)'}]`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -2.9 | -1.34 | True | True | 3.05 | 2/2 | ERR>2m |
| stop3 | 0.97 | -0.2 | True | True | 3.05 | 2/2 | PASS |
| stop4 | 1.17 | 0.06 | True | True | 3.05 | 1/1 | PASS |
| stop5 | -0.22 | 0.16 | True | True | 3.05 | 2/2 | PASS |
| stop6 | 0.02 | -0.04 | True | True | 3.05 | 1/1 | PASS |
| stop7 | -2.65 | 0.08 | True | True | 3.05 | 2/2 | ERR>2m |
| stop8 | -1.21 | 0.33 | True | True | 3.05 | 1/1 | PASS |
| stop9 | 0.27 | 0.13 | True | True | 3.05 | 1/1 | PASS |
| stop1 | 0.35 | -0.7 | True | True | 3.05 | 2/2 | PASS |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | FAIL | stop_err_m=-2.9, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | PASS | stop_err_m=0.97, boarded=2/2 |
| S1 | Jaywalking Pedestrian | leg2 | PASS | min_dist_m=4.12, brake_reacted=True, ttc_trigger_s=4.1, stutters=1 |
| S7 | Traffic Congestion / Slow Lead | leg3 | FAIL | min_gap_m=25.63, brake_reacted=False |
| S8 | Lead Sudden Braking | leg4 | FAIL | min_gap_m=37.97, brake_reacted=False |
| S6 | Blocked Bus Stop | stop6 | PASS | min_gap_m=9.04, stop_err_m=0.02, brake_reacted=True, boarded=1/1 |
| S2 | Late Crosswalk Entry | leg6 | PASS | min_dist_m=4.52, brake_reacted=True, ttc_trigger_s=3.39, stutters=0 |
| S3 | Occluded Pedestrian | leg7 | PASS | min_dist_m=3.76, brake_reacted=True, ttc_trigger_s=3.07, stutters=1 |
| S9 | Adjacent Cut-in | leg8 | PASS | min_gap_m=9.2, brake_reacted=True |
