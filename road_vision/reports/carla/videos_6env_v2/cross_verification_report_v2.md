# ROAD FSD v17 (3-Camera + v4/v17 Models + 2026 Strict Korean RTOR) 3-Panel Video Cross-Verification Report (`videos_6env_v2`)

> 1:1 provenance verified directly from each recorded `<env>.mp4`, `<env>.json`, `<env>_frames.csv`, and `<env>_video_sync.json` using immutable `eval.benchmark_fsd.{compute_fsd_score, compute_fsd_strict_score}`.

| Video | Weather | MP4 (res / dur / size) | FSD | fsd_v2_strict | compl | coll/stat | tl_red (S/R) | RTOR (ok/xveh) | stops<=2m (MAE) | scen | pre_stop / unb | mean/p95 lat | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `01_day_clear_ClearNoon.mp4` | ClearNoon (일반 낮 (맑음)) | 1920x1080 / 09:54 / 317.2MB | **95.2** | **95.2 (PASS)** | 1 | 0/0 | 7/0 | 0/0 | 9/9 (0.32m) | 9/9 | 0 / 0 | 0.408/1.42 | 17.0 |
| `02_night_clear_ClearNight.mp4` | ClearNight (야간 (맑음 · 조명 ON)) | 1920x1080 / 09:56 / 236.2MB | **95.3** | **95.3 (PASS)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.22m) | 9/9 | 0 / 0 | 0.316/1.29 | 17.2 |
| `03_day_rain_MidRainyNoon.mp4` | MidRainyNoon (주간 우천 (중간 비)) | 1920x1080 / 09:58 / 301.7MB | **95.6** | **95.6 (PASS)** | 1 | 0/0 | 6/0 | 0/0 | 9/9 (0.19m) | 9/9 | 0 / 0 | 0.434/1.334 | 17.0 |
| `04_night_rain_MidRainyNight.mp4` | MidRainyNight (야간 우천 (중간 비 · 조명 ON)) | 1920x1080 / 09:56 / 266.1MB | **94.3** | **94.3 (PASS)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.35m) | 9/9 | 0 / 0 | 0.383/1.318 | 17.0 |
| `05_day_heavyrain_HardRainNoon.mp4` | HardRainNoon (주간 폭우 (강한 비)) | 1920x1080 / 09:53 / 345.5MB | **94.9** | **94.9 (PASS)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.21m) | 9/9 | 0 / 0 | 0.406/1.28 | 17.5 |
| `06_night_heavyrain_HardRainNight.mp4` | HardRainNight (야간 폭우 (극한 · 조명 ON)) | 1920x1080 / 09:58 / 320.9MB | **90.2** | **90.2 (FAIL)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.46m) | 9/9 | 0 / 2 | 0.341/1.192 | 17.0 |

## Key Event Timestamps for Visual Cross-Check (mm:ss in MP4)

### `01_day_clear_ClearNoon.mp4` — ClearNoon (일반 낮 (맑음))

- **9 Bus Stops (3-cam 118-deg wide right-cam lock)**: stop2@00:22(err=0.5m,rcam=True), stop3@00:46(err=0.22m,rcam=True), stop4@02:23(err=-0.18m,rcam=True), stop5@04:00(err=-0.16m,rcam=True), stop6@05:04(err=-0.31m,rcam=True), stop7@05:46(err=-0.51m,rcam=True), stop8@07:47(err=0.13m,rcam=True), stop9@08:57(err=0.0m,rcam=True), stop1@09:50(err=0.83m,rcam=True)
- **2026 Strict Korean RTOR Passes**: None (signals green on arrival)
- **Right-Turn Hotspots Max |lat|**: `s=650..700m` = **1.09m**, `s=1750..1850m` = **1.6m**

### `02_night_clear_ClearNight.mp4` — ClearNight (야간 (맑음 · 조명 ON))

- **9 Bus Stops (3-cam 118-deg wide right-cam lock)**: stop2@00:32(err=0.15m,rcam=True), stop3@00:55(err=0.18m,rcam=True), stop4@02:24(err=-0.1m,rcam=True), stop5@04:02(err=-0.19m,rcam=True), stop6@05:12(err=0.16m,rcam=True), stop7@05:46(err=-0.5m,rcam=True), stop8@07:49(err=-0.12m,rcam=True), stop9@08:58(err=0.02m,rcam=True), stop1@09:52(err=0.53m,rcam=True)
- **2026 Strict Korean RTOR Passes**: None (signals green on arrival)
- **Right-Turn Hotspots Max |lat|**: `s=650..700m` = **1.67m**, `s=1750..1850m` = **2.05m**

### `03_day_rain_MidRainyNoon.mp4` — MidRainyNoon (주간 우천 (중간 비))

- **9 Bus Stops (3-cam 118-deg wide right-cam lock)**: stop2@00:22(err=0.15m,rcam=True), stop3@00:44(err=0.05m,rcam=True), stop4@02:22(err=-0.13m,rcam=True), stop5@04:00(err=-0.22m,rcam=True), stop6@05:01(err=-0.05m,rcam=True), stop7@05:46(err=-0.52m,rcam=True), stop8@07:48(err=0.0m,rcam=True), stop9@08:58(err=-0.16m,rcam=True), stop1@09:53(err=0.41m,rcam=True)
- **2026 Strict Korean RTOR Passes**: None (signals green on arrival)
- **Right-Turn Hotspots Max |lat|**: `s=650..700m` = **1.26m**, `s=1750..1850m` = **1.7m**

### `04_night_rain_MidRainyNight.mp4` — MidRainyNight (야간 우천 (중간 비 · 조명 ON))

- **9 Bus Stops (3-cam 118-deg wide right-cam lock)**: stop2@00:22(err=-0.45m,rcam=True), stop3@00:45(err=0.71m,rcam=True), stop4@02:23(err=-0.22m,rcam=True), stop5@04:02(err=-0.25m,rcam=True), stop6@05:09(err=0.06m,rcam=True), stop7@05:45(err=0.36m,rcam=True), stop8@07:57(err=0.04m,rcam=True), stop9@08:57(err=-0.26m,rcam=True), stop1@09:53(err=0.76m,rcam=True)
- **2026 Strict Korean RTOR Passes**: None (signals green on arrival)
- **Right-Turn Hotspots Max |lat|**: `s=650..700m` = **1.47m**, `s=1750..1850m` = **1.33m**

### `05_day_heavyrain_HardRainNoon.mp4` — HardRainNoon (주간 폭우 (강한 비))

- **9 Bus Stops (3-cam 118-deg wide right-cam lock)**: stop2@00:22(err=0.16m,rcam=True), stop3@00:44(err=0.2m,rcam=True), stop4@02:21(err=-0.13m,rcam=True), stop5@04:00(err=-0.06m,rcam=True), stop6@05:03(err=-0.02m,rcam=True), stop7@05:45(err=-0.35m,rcam=True), stop8@07:45(err=-0.12m,rcam=True), stop9@08:55(err=-0.23m,rcam=True), stop1@09:50(err=0.61m,rcam=True)
- **2026 Strict Korean RTOR Passes**: None (signals green on arrival)
- **Right-Turn Hotspots Max |lat|**: `s=650..700m` = **1.13m**, `s=1750..1850m` = **2.41m**

### `06_night_heavyrain_HardRainNight.mp4` — HardRainNight (야간 폭우 (극한 · 조명 ON))

- **9 Bus Stops (3-cam 118-deg wide right-cam lock)**: stop2@00:31(err=0.06m,rcam=True), stop3@00:55(err=0.45m,rcam=True), stop4@02:24(err=0.3m,rcam=True), stop5@04:00(err=-0.82m,rcam=True), stop6@05:07(err=0.13m,rcam=True), stop7@05:46(err=-0.11m,rcam=True), stop8@07:56(err=0.31m,rcam=True), stop9@08:58(err=-0.25m,rcam=True), stop1@09:55(err=1.73m,rcam=True)
- **2026 Strict Korean RTOR Passes**: None (signals green on arrival)
- **Right-Turn Hotspots Max |lat|**: `s=650..700m` = **1.7m**, `s=1750..1850m` = **1.41m**
