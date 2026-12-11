# ROAD FSD-Grade Benchmark (iter2)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **53.9/100** | 0 | 0/0 | 1/9 | 1/9 | 1 | 0 | 2 | 0 | 16.85 | 13.3 | 17.21 | 1.275/5.082 | 4.65 | 21.2 |

## Score Breakdown (Latest Rep)

- `safety_30`: **18.0**
- `smoothness_30`: **23.87**
- `stops_boarding_15`: **5.75**
- `lateral_15`: **2.45**
- `scenarios_fps_10`: **3.78**
- `total_100`: **53.9**

- `brake_frames_by_src`: `{'wp_curve': 9, 'stop_mgr': 69}`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -1.21 | -0.44 | True | True | 3.05 | 2/2 | PASS |
| stop3 | - | - | True | False | - | 0/2 | INCOMPLETE |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | PASS | stop_err_m=-1.21, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | NOT_REACHED | - |
| S1 | Jaywalking Pedestrian | leg2 | NOT_REACHED | - |
| S7 | Traffic Congestion / Slow Lead | leg3 | NOT_REACHED | - |
| S8 | Lead Sudden Braking | leg4 | NOT_REACHED | - |
| S6 | Blocked Bus Stop | stop6 | NOT_REACHED | - |
| S2 | Late Crosswalk Entry | leg6 | NOT_REACHED | - |
| S3 | Occluded Pedestrian | leg7 | NOT_REACHED | - |
| S9 | Adjacent Cut-in | leg8 | NOT_REACHED | - |
