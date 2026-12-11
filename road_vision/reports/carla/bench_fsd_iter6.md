# ROAD FSD-Grade Benchmark (iter6)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **76.8/100** | 1 | 0/0 | 7/9 | 8/9 | 1 | 3 | 16 | 0 | 14.53 | 15.6 | 15.6 | 0.471/1.936 | 17.45 | 21.1 |

## Score Breakdown (Latest Rep)

- `safety_30`: **30.0**
- `smoothness_30`: **20.87**
- `stops_boarding_15`: **11.26**
- `lateral_15`: **5.47**
- `scenarios_fps_10`: **9.22**
- `total_100`: **76.8**

- `brake_frames_by_src`: `{'stop_mgr': 624, 'wp_jx_turn': 17, 'ped': 63, 'hold(wp_curve)': 2, 'lead': 104, 'hold(lead)': 2, 'wp_curve': 26, 'hold(tl)': 1, 'occlusion': 6, 'hold(occlusion)': 1}`
- `stutter_samples`: `[{'t': 201.7, 's': 932.4, 'v': 0.0, 'src': 'hold(lead)'}, {'t': 233.3, 's': 1108.5, 'v': 2.59, 'src': 'lead'}, {'t': 234.65, 's': 1110.0, 'v': 0.01, 'src': 'hold(lead)'}]`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -0.73 | -0.58 | True | True | 3.05 | 2/2 | PASS |
| stop3 | -0.16 | 0.11 | True | True | 3.05 | 2/2 | PASS |
| stop4 | 1.72 | -0.18 | True | True | 3.05 | 1/1 | PASS |
| stop5 | 3.56 | -0.02 | True | False | 3.05 | 2/2 | ERR>2m |
| stop6 | 2.47 | 0.04 | True | True | 3.05 | 1/1 | ERR>2m |
| stop7 | 0.72 | 0.07 | True | True | 3.05 | 2/2 | PASS |
| stop8 | -0.47 | 0.15 | True | True | 3.05 | 1/1 | PASS |
| stop9 | 0.52 | 0.13 | True | True | 3.05 | 1/1 | PASS |
| stop1 | 0.48 | -0.49 | True | True | 3.05 | 2/2 | PASS |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | PASS | stop_err_m=-0.73, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | PASS | stop_err_m=-0.16, boarded=2/2 |
| S1 | Jaywalking Pedestrian | leg2 | PASS | min_dist_m=4.21, brake_reacted=True, ttc_trigger_s=3.78, stutters=1 |
| S7 | Traffic Congestion / Slow Lead | leg3 | PASS | min_gap_m=14.44, brake_reacted=True |
| S8 | Lead Sudden Braking | leg4 | PASS | min_gap_m=9.97, brake_reacted=True |
| S6 | Blocked Bus Stop | stop6 | FAIL | min_gap_m=8.01, stop_err_m=2.47, brake_reacted=True, boarded=1/1 |
| S2 | Late Crosswalk Entry | leg6 | PASS | min_dist_m=4.14, brake_reacted=True, ttc_trigger_s=3.27, stutters=0 |
| S3 | Occluded Pedestrian | leg7 | PASS | min_dist_m=4.01, brake_reacted=True, ttc_trigger_s=2.69, stutters=1 |
| S9 | Adjacent Cut-in | leg8 | PASS | min_gap_m=9.36, brake_reacted=True |
