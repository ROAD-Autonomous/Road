# ROAD FSD-Grade Benchmark (iter3)

| rep | FSD Score | complete | coll/stat | stops<=2m | scen PASS | unb | stutter | chatter | preStopPed | RMS jerk | corner km/h | avg km/h | mean/p95 lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **37.0/100** | 0 | 1/1 | 0/9 | 0/9 | 1 | 0 | 1 | 0 | 34.33 | 12.9 | 10.1 | 1.95/3.556 | 5.45 | 22.1 |

## Score Breakdown (Latest Rep)

- `safety_30`: **3.0**
- `smoothness_30`: **22.86**
- `stops_boarding_15`: **6.0**
- `lateral_15`: **2.18**
- `scenarios_fps_10`: **3.0**
- `total_100`: **37.0**

- `brake_frames_by_src`: `{'stop_mgr': 113}`

## Latest Rep — 9 Bus Stops

| stop | err_m | gt_lat_m | vision | right_cam | dwell_s | boarded | status |
|---|---|---|---|---|---|---|---|
| stop2 | -2.06 | -1.11 | True | True | 3.05 | 2/2 | ERR>2m |

## Latest Rep — 9 Scenarios

| code | scenario | loc | status | metric |
|---|---|---|---|---|
| S4 | Normal Bus Stop | stop2 | FAIL | stop_err_m=-2.06, boarded=2/2 |
| S5 | Boarding & Safe Departure | stop3 | NOT_REACHED | - |
| S1 | Jaywalking Pedestrian | leg2 | NOT_REACHED | - |
| S7 | Traffic Congestion / Slow Lead | leg3 | NOT_REACHED | - |
| S8 | Lead Sudden Braking | leg4 | NOT_REACHED | - |
| S6 | Blocked Bus Stop | stop6 | NOT_REACHED | - |
| S2 | Late Crosswalk Entry | leg6 | NOT_REACHED | - |
| S3 | Occluded Pedestrian | leg7 | NOT_REACHED | - |
| S9 | Adjacent Cut-in | leg8 | NOT_REACHED | - |
