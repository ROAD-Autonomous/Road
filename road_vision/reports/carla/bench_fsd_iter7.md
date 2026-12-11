# ROAD FSD-Grade Benchmark (iter7)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **44.5/100** | 0 | 0/0 | 4/9 | 5/9 | 4 | 40 | 79 | 0 | 13.39 | 13.3 | 13.72 | 0.581/2.276 | 17.65 | 21.2 |

## Score Breakdown (Latest Rep)

- `safety_30`: **18.0**
- `smoothness_30`: **8.34**
- `stops_boarding_15`: **8.12**
- `lateral_15`: **3.14**
- `scenarios_fps_10`: **6.89**
- `total_100`: **44.5**

- `brake_frames_by_src`: `{'stop_mgr': 488, 'wp_curve': 60, 'wp_jx_turn': 46, 'hold(wp_jx_turn)': 12, 'hold(cruise)': 2, 'ped': 60, 'hold(wp_curve)': 24, 'hold(occlusion)': 8, 'lead': 168, 'hold(lead)': 1, 'hold(crosswalk)': 1, 'crosswalk': 1}`
- `stutter_samples`: `[{'t': 23.4, 's': 172.0, 'v': 0.01, 'src': 'hold(wp_jx_turn)'}, {'t': 24.05, 's': 172.1, 'v': 0.01, 'src': 'hold(wp_jx_turn)'}, {'t': 24.7, 's': 172.2, 'v': 0.01, 'src': 'hold(wp_jx_turn)'}, {'t': 25.4, 's': 172.2, 'v': 0.01, 'src': 'hold(wp_jx_turn)'}, {'t': 26.0, 's': 172.3, 'v': 0.0, 'src': 'hold(wp_jx_turn)'}, {'t': 26.6, 's': 172.3, 'v': 0.0, 'src': 'hold(wp_jx_turn)'}, {'t': 31.15, 's': 172.4, 'v': 0.0, 'src': 'hold(wp_jx_turn)'}, {'t': 116.65, 's': 508.3, 'v': 0.01, 'src': 'hold(occlusion)'}, {'t': 117.3, 's': 508.4, 'v': 0.0, 'src': 'hold(occlusion)'}, {'t': 117.9, 's': 508.4, 'v': 0.0, 'src': 'hold(occlusion)'}, {'t': 118.45, 's': 508.5, 'v': 0.0, 'src': 'hold(occlusion)'}, {'t': 119.1, 's': 508.5, 'v': 0.01, 'src': 'hold(occlusion)'}, {'t': 119.7, 's': 508.6, 'v': 0.0, 'src': 'hold(occlusion)'}, {'t': 123.05, 's': 508.6, 'v': 0.0, 'src': 'hold(occlusion)'}, {'t': 188.65, 's': 802.6, 'v': 0.01, 'src': 'hold(wp_curve)'}]`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -1.56 | -0.43 | True | True | 3.05 | 2/2 | PASS |
| stop3 | 4.51 | -0.27 | True | True | 3.05 | 2/2 | ERR>2m |
| stop4 | 1.66 | -0.03 | True | True | 3.05 | 1/1 | PASS |
| stop5 | 0.12 | -0.06 | True | True | 3.05 | 2/2 | PASS |
| stop6 | 6.21 | -0.14 | True | True | 3.05 | 0/1 | ERR>2m |
| stop7 | -0.2 | -0.01 | True | True | 3.05 | 2/2 | PASS |
| stop8 | 6.34 | 0.36 | True | True | 3.05 | 0/1 | ERR>2m |
| stop9 | - | - | False | False | - | - | INCOMPLETE |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | PASS | stop_err_m=-1.56, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | FAIL | stop_err_m=4.51, boarded=2/2 |
| S1 | Jaywalking Pedestrian | leg2 | PASS | min_dist_m=4.16, brake_reacted=True, ttc_trigger_s=3.97, stutters=1 |
| S7 | Traffic Congestion / Slow Lead | leg3 | PASS | min_gap_m=14.74, brake_reacted=True |
| S8 | Lead Sudden Braking | leg4 | PASS | min_gap_m=9.04, brake_reacted=True |
| S6 | Blocked Bus Stop | stop6 | FAIL | min_gap_m=6.95, stop_err_m=6.21, brake_reacted=True, boarded=0/1 |
| S2 | Late Crosswalk Entry | leg6 | PASS | min_dist_m=4.56, brake_reacted=True, ttc_trigger_s=3.38, stutters=0 |
| S3 | Occluded Pedestrian | leg7 | NOT_REACHED | - |
| S9 | Adjacent Cut-in | leg8 | NOT_REACHED | - |
