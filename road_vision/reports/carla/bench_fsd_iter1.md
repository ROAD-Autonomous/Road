# ROAD FSD-Grade Benchmark (iter1)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **51.4/100** | 0 | 0/0 | 1/9 | 0/9 | 1 | 0 | 0 | 0 | 48.99 | 15.3 | 16.43 | 1.029/4.652 | 4.35 | 21.7 |

## Score Breakdown (Latest Rep)

- `safety_30`: **18.0**
- `smoothness_30`: **24.23**
- `stops_boarding_15`: **3.64**
- `lateral_15`: **2.55**
- `scenarios_fps_10`: **3.0**
- `total_100`: **51.4**

- `brake_frames_by_src`: `{'stop_mgr': 61}`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -1.14 | 0.14 | True | True | 3.0 | 1/2 | PASS |
| stop3 | - | - | True | False | - | 0/2 | INCOMPLETE |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | FAIL | stop_err_m=-1.14, boarded=1/2 |
| S5 | Boarding & Safe Departure | stop3 | NOT_REACHED | - |
| S1 | Jaywalking Pedestrian | leg2 | NOT_REACHED | - |
| S7 | Traffic Congestion / Slow Lead | leg3 | NOT_REACHED | - |
| S8 | Lead Sudden Braking | leg4 | NOT_REACHED | - |
| S6 | Blocked Bus Stop | stop6 | NOT_REACHED | - |
| S2 | Late Crosswalk Entry | leg6 | NOT_REACHED | - |
| S3 | Occluded Pedestrian | leg7 | NOT_REACHED | - |
| S9 | Adjacent Cut-in | leg8 | NOT_REACHED | - |
