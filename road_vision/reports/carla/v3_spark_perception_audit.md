# v3 All-Weather & Night-Rain Perception Audit (DGX Spark GB10)

**Generated**: `2026-12-13 21:37:37` | **Offline Eval Host**: DGX Spark GB10 (`~/rv35/runs_v15/`) | **Canonical JSON**: `v3_spark_perception_audit.json`

Three-way offline comparison of **Baseline** (Clear-day-only `*_baseline_backup.onnx`) vs **v2** (`*_v2_backup.onnx`) vs **v3** (deployed `road_vision/models/*.onnx`) on identical unseen multi-weather validation sets covering all 6 CARLA Town10HD weather/night environments (`ClearNoon`/`Clear`, `ClearNight`, `WetNoon`/`MidRainyNoon`, `MidRainyNight`, `HardRainNoon`, `HardRainNight`).

> **Fairness Note**: Baseline models were trained on Clear-day only (all 5 adverse weathers 100% unseen). v3 uses staggered contiguous holdout blocks per weather so **100% of evaluated frames are strictly unseen by v3**; `MidRainyNight`, `MidRainyNight_rcv`, `HardRainNight_rcv`, and `HardRainNight_scen9` are 100% unseen by both v2 and v3 (while earlier v2 models saw mid-lap slices of `ClearNight`/`WetNoon`/`HardRainNoon` during v2 training).

## 0. Deployed v3 ONNX Models & Laptop CPU Budget

| Model | Bytes | SHA256 (prefix) | Laptop CPU Med (ms) | Contract |
|---|---:|---|---:|---|
| `wp_head_aux.onnx` | 46,916,898 | `7c7a35ca69d7d16e` | **8.40** | `[img,v,cmd,t_stop] -> [mu,b,lat_mu,lat_b,aux_seg(1,3,36,112)]` |
| `yolo11n_384x640.onnx` | 10,634,800 | `a0cfda278aea889b` | **39.28** | `(1,3,384,640) -> (1,84,5040)` (`cls 9=VEH_TL`, `cls 10=PED_TL`) |
| `yolo11n_192x320.onnx` | 10,559,188 | `0360f0fc61d6a021` | **11.47** | `(1,3,192,320) -> (1,84,1260)` (fovea zoom) |
| `light_cls.onnx` | 743,825 | `25eb4d8f36abda30` | **0.27** | `(N,3,32,16) -> (N,4)` (`red,yellow,green,off`) |
| `busstop_det.onnx` | 723,629 | `68fc698f64095791` | **1.65** | `(N,3,128,192) -> (N,2)` (front shelter) |
| `busstop_right_det.onnx` | 723,629 | `5d68c9ed3094551f` | **1.65** | `(N,3,128,192) -> (N,2)` (right-curb shelter) |

- **Estimated DNN Tick Cap**: `29.96 ms` (`33.4 FPS`); **Live E2E `Controller.step` CPU**: `19.0 FPS` (`hybrid_c_allweather`) / `19.66 FPS` (`hybrid_c_active`, Gate 4 independent check).

## 1. YOLO11n (`yolo11n_384x640.onnx`) — Strict `VEH_TL` (cls 9) vs `PED_TL` (cls 10) & Leakage (`n_val=8,577`)

| Environment | VEH_TL F1 (Base → v2 → **v3**) | v3 VEH_TL P / R | Far 6–12px TL R (Base → v2 → **v3**) | PED_TL cls 10 F1 (v2 → **v3**, P/R) | Pole→cls9 Leak (Base → v2 → **v3**) | PedTL→cls9 Leak (v2 → **v3**) |
|---|---|---|---|---|---|---|
| **ALL (8,577)** | 0.108 → 0.735 → **0.932** | 0.933 / 0.930 | 1.37% → 75.90% → **91.33%** | 0.000 → **0.880** (0.931/0.834) | 4.79% → 15.44% → **0.00%** | 3.46% → **0.00%** |
| ClearNoon / Clear | 0.264 → 0.703 → **0.968** | 0.984 / 0.953 | 1.18% → 95.29% → **89.41%** | 0.000 → **0.953** (0.974/0.933) | 6.35% → 26.10% → **0.00%** | 0.00% → **0.00%** |
| ClearNight | 0.043 → 0.689 → **0.980** | 0.981 / 0.979 | 0.00% → 96.20% → **97.60%** | 0.000 → **0.970** (0.978/0.963) | 0.30% → 28.07% → **0.00%** | 0.00% → **0.00%** |
| WetNoon (MidRainyNoon) | 0.139 → 0.855 → **0.973** | 0.980 / 0.966 | 0.25% → 96.91% → **95.06%** | 0.000 → **0.952** (0.940/0.965) | 1.72% → 14.64% → **0.00%** | 0.00% → **0.00%** |
| MidRainyNight | 0.179 → 0.728 → **0.897** | 0.930 / 0.866 | 0.00% → 81.90% → **77.45%** | 0.000 → **0.853** (0.914/0.799) | 4.62% → 18.02% → **0.00%** | 0.00% → **0.00%** |
| HardRainNoon | 0.100 → 0.793 → **0.895** | 0.896 / 0.895 | 0.34% → 85.31% → **84.87%** | 0.000 → **0.837** (0.808/0.868) | 10.90% → 11.38% → **0.00%** | 26.47% → **0.00%** |
| HardRainNight | 0.042 → 0.689 → **0.930** | 0.922 / 0.937 | 0.00% → 64.79% → **93.14%** | 0.000 → **0.601** (0.849/0.465) | 2.73% → 10.52% → **0.00%** | 13.38% → **0.00%** |
| **Night-Rain Combined** | 0.076 → 0.698 → **0.924** | 0.924 / 0.924 | 0.00% → 67.09% → **91.03%** | 0.000 → **0.784** (0.900/0.695) | 3.29% → 12.74% → **0.00%** | 4.16% → **0.00%** |

- **Zero Cross-Class Leakage**: Across all `15,366` unseen `vehicle_pole` boxes and `1,127` unseen `ped_crosswalk` boxes, v3 achieves **`0/15,366` (`0.00%`)** pole-to-cls9 leakage (down from v2's `2,373/15,366` = `15.44%`) and **`0/1,127` (`0.00%`)** ped_tl-to-cls9 leakage (down from v2's `39/1,127` = `3.46%`).
- **Far Night-Rain Overhead TLs (`6–12px`)**: Baseline `0.00%` → v2 `67.10%` → **v3 `91.03%`** (`HardRainNight`: `0.00%` → `64.79%` → **`93.14%`**).

## 2. YOLO11n — Vehicle (`<=40m`), Pedestrian (`<=30m`) & Road-Sign/Pole `person`-FP Audit (`n_zero_person=4,387`)

| Environment | Veh `<=40m` R (Base → v2 → **v3**) | Veh All F1 (Base → v2 → **v3**) | Ped `<=30m` R (Base → v2 → **v3**) | All-Img Ped FP/100 (Base → v2 → **v3**) | 0-Person Bg FP/100 (Base → v2 → **v3**) |
|---|---|---|---|---|---|
| **ALL (8,577)** | 57.21% → 85.24% → **91.66%** | 0.408 → 0.773 → **0.851** | 51.49% → 84.91% → **90.18%** | 5.90 → 6.81 → **7.56** | 5.27 → 3.31 → **7.07** |
| ClearNoon / Clear | 93.72% → 100.00% → **100.00%** | 0.485 → 0.949 → **0.905** | 53.82% → 99.36% → **97.77%** | 8.64 → 6.02 → **7.72** | 10.03 → 3.11 → **5.19** |
| ClearNight | 59.79% → 93.81% → **93.30%** | 0.293 → 0.939 → **0.892** | 56.99% → 94.99% → **93.93%** | 5.25 → 14.62 → **7.22** | 4.25 → 4.25 → **2.83** |
| WetNoon (MidRainyNoon) | 65.81% → 94.87% → **93.59%** | 0.389 → 0.918 → **0.862** | 58.33% → 100.00% → **97.62%** | 9.65 → 7.03 → **12.71** | 2.42 → 4.62 → **20.88** |
| MidRainyNight | 30.99% → 58.46% → **92.31%** | 0.283 → 0.665 → **0.844** | 31.82% → 40.91% → **57.58%** | 5.72 → 1.84 → **3.26** | 5.37 → 1.45 → **2.25** |
| HardRainNoon | 59.28% → 99.77% → **97.80%** | 0.512 → 0.961 → **0.930** | 62.77% → 94.81% → **80.52%** | 6.30 → 7.85 → **10.31** | 4.47 → 2.32 → **10.43** |
| HardRainNight | 57.75% → 80.07% → **86.80%** | 0.408 → 0.617 → **0.803** | 41.80% → 70.90% → **90.08%** | 4.20 → 6.14 → **7.25** | 6.16 → 5.14 → **7.96** |
| **Night-Rain Combined** | 52.71% → 76.00% → **87.84%** | 0.376 → 0.627 → **0.811** | 40.32% → 66.44% → **85.25%** | 4.76 → 4.56 → **5.78** | 5.74 → 3.14 → **4.87** |

- **Close-Range Night-Rain Actor Gains**: `MidRainyNight` `vehicle <=40m` recall jumped `31.0% (base) → 58.5% (v2) → 92.3% (v3)` (`+33.8%` vs v2), `HardRainNight` `person <=30m` recall jumped `41.8% (base) → 70.9% (v2) → 90.1% (v3)` (`+19.2%` vs v2), and `MidRainyNight` `person <=30m` jumped `31.8% → 40.9% → 57.6%` (`+16.7%` vs v2).
- **Road-Sign / Background `person`-FP Audit (`conf>=0.25`, pre-runtime-corridor)**: On 0-person background frames, v3 cuts raw FPs vs baseline by **-48.3%** on `Clear` (`10.03 → 5.19/100`), **-33.4%** on `ClearNight` (`4.25 → 2.83/100`, all-img `-50.6%` vs v2 `14.62 → 7.22`), **-58.1%** on `MidRainyNight` (`5.37 → 2.25/100`), and **-15.2%** on `Night-Rain` combined (`5.74 → 4.87/100`). Raw off-corridor `conf>=0.25` detections increased on unseen `WetNoon`/`HardRainNoon` mid-lap slices (previously in-train for v2), which runtime corridor/aspect/multi-frame gating cleanly suppresses (`0` unprovoked brakes in closed-loop `HardRainNoon` `89.7/100 STRICT PASS`).

## 3. Unified Waypoint + Lateral + Aux-Seg Head (`wp_head_aux.onnx`, `n_val=9,524`, `n_seg=7,720`)

| Environment | `mv_fde2` m (Base → v2 → **v3**) | `lat_e` MAE m (Base → v2 → **v3**) | `lat_e` p95 m (Base → v2 → **v3**) | `lat_e` p99 m (Base → v2 → **v3**) | `>0.50m` % (Base → v2 → **v3**) | `lat_b z_med` (Base → v2 → **v3**) | `aux_seg` Driv / Lane / Yel IoU (v2 → **v3**) |
|---|---|---|---|---|---|---|---|
| **ALL (9,524)** | 2.398 → 0.473 → **0.324** | 0.299 → 0.092 → **0.048** | 1.289 → 0.379 → **0.159** | 1.721 → 0.966 → **0.347** | 20.21% → 2.88% → **0.47%** | 1.56 → 1.20 → **0.85** | 0.943/0.570/0.768 → **0.976/0.697/0.753** |
| Clear (r9/r34) | 0.817 → 0.571 → **0.582** | 0.041 → 0.040 → **0.050** | 0.164 → 0.160 → **0.159** | 0.336 → 0.328 → **0.354** | 0.06% → 0.11% → **0.11%** | 1.16 → 1.13 → **1.17** | 0.990/0.873/0.815 → **0.989/0.863/0.809** |
| ClearNoon rcv | 2.069 → 0.176 → **0.465** | 0.256 → 0.010 → **0.059** | 0.529 → 0.035 → **0.185** | 0.567 → 0.061 → **0.198** | 13.09% → 0.00% → **0.00%** | 3.45 → 0.36 → **1.02** | 0.990/0.873/0.815 → **0.989/0.863/0.809** |
| ClearNight | 2.175 → 0.255 → **0.220** | 0.168 → 0.021 → **0.036** | 0.719 → 0.077 → **0.112** | 1.182 → 0.127 → **0.197** | 10.30% → 0.00% → **0.00%** | 1.45 → 0.65 → **0.67** | 0.980/0.761/— → **0.981/0.761/—** |
| WetNoon | 0.633 → 0.182 → **0.196** | 0.059 → 0.012 → **0.044** | 0.276 → 0.039 → **0.121** | 0.385 → 0.088 → **0.219** | 0.11% → 0.00% → **0.11%** | 0.74 → 0.48 → **1.00** | 0.986/0.883/0.707 → **0.984/0.867/0.707** |
| MidRainyNight | 5.507 → 1.720 → **0.393** | 0.689 → 0.248 → **0.086** | 1.667 → 0.967 → **0.341** | 2.416 → 1.706 → **0.735** | 55.99% → 13.83% → **2.77%** | 2.70 → 4.03 → **0.86** | 0.885/0.401/— → **0.978/0.643/—** |
| HardRainNoon | 2.154 → 0.208 → **0.240** | 0.164 → 0.013 → **0.032** | 0.655 → 0.046 → **0.112** | 1.349 → 0.094 → **0.202** | 10.61% → 0.00% → **0.00%** | 1.33 → 0.50 → **0.61** | 0.979/0.804/0.780 → **0.975/0.790/0.756** |
| HardRainNight | 4.579 → 2.438 → **0.424** | 0.513 → 0.167 → **0.039** | 1.523 → 0.410 → **0.120** | 1.695 → 0.927 → **0.181** | 33.77% → 2.83% → **0.00%** | 1.94 → 5.74 → **0.78** | 0.922/0.470/— → **0.968/0.634/—** |
| **Night-Rain Combined** | 5.107 → 2.009 → **0.406** | 0.585 → 0.200 → **0.058** | 1.538 → 0.663 → **0.211** | 2.274 → 1.406 → **0.542** | 42.87% → 7.33% → **1.13%** | 2.17 → 4.78 → **0.82** | 0.907/0.443/— → **0.972/0.638/—** |

- **Wet-Night Specular Glare Elimination**: On `Night-Rain Combined` (`n=3,709`), v3 slashes `mv_fde2` by **-92.1% vs baseline / -79.8% vs v2** (`5.107 → 2.009 → 0.406m`), `lat_e p99` by **-76.2% vs baseline / -61.5% vs v2** (`2.274 → 1.406 → 0.542m`), `>0.50m` outlier rate from `42.87% → 7.33% → 1.13%` (**`0.00%` on `HardRainNight` `n=2,191`!**), calibrates `lat_b z_med` from severe under-confidence `4.78` (`HardRainNight 5.74`) right down to **`0.82`** (ideal Laplace `ln(2) = 0.693`), and boosts night-rain `aux_seg` lane IoU by **+19.5%** (`0.4426 → 0.6377`; `MidRainyNight +24.3%`).

## 4. Traffic-Light State Classifier (`light_cls.onnx`, `n_val=31,886`)

| Environment | n | Baseline Acc | v2 Acc | **v3 Acc** | v3 Per-Class (`R / Y / G / Off`) |
|---|---:|---:|---:|---:|---|
| **ALL (31,886)** | 31,886 | 92.57% | 97.91% | **98.54%** | 98.68% / 93.92% / 98.29% / 98.69% |
| Clear | 1,828 | 97.70% | 96.77% | **97.32%** | 99.20% / 68.97% / 99.60% / 97.45% |
| ClearNight | 4,136 | 97.78% | 99.47% | **99.64%** | 99.37% / 100.00% / 100.00% / 99.67% |
| WetNoon | 3,008 | 89.53% | 97.74% | **97.54%** | 95.98% / 100.00% / 94.55% / 99.08% |
| MidRainyNight | 3,390 | 91.18% | 98.50% | **99.00%** | 99.62% / — / 98.81% / 98.69% |
| HardRainNoon | 4,171 | 95.76% | 98.56% | **98.15%** | 98.83% / 95.52% / 96.60% / 98.37% |
| HardRainNight | 13,321 | 89.30% | 97.31% | **98.72%** | 98.60% / 96.07% / 98.87% / 98.86% |
| **Adverse Combined** | 28,414 | 91.86% | 98.02% | **98.69%** | 98.55% / 96.27% / 98.08% / 98.93% |
| **Night-Rain Combined** | 16,711 | 89.68% | 97.55% | **98.78%** | 98.85% / 96.07% / 98.86% / 98.83% |

## 5a. Front Bus-Stop Detector (`busstop_det.onnx`, `n_val=2,695`)

| Environment | n | F1@0.75 (Base → v2 → **v3**) | MAE m (Base → v2 → **v3**) | Close MAE m (Base → v2 → **v3**) |
|---|---:|---|---|---|
| **ALL** | 2,695 | 0.7280 → 0.9890 → **0.9976** | 6.122 → 1.104 → **0.620** | 3.701 → 0.698 → **0.465** |
| ClearNoon | 222 | 0.9697 → 0.9935 → **0.9935** | 2.332 → 0.550 → **0.547** | 1.778 → 0.412 → **0.395** |
| ClearNight | 584 | 0.5009 → 0.9926 → **0.9975** | 8.114 → 0.751 → **0.637** | 4.955 → 0.515 → **0.462** |
| WetNoon | 287 | 0.9536 → 0.9975 → **1.0000** | 2.134 → 0.612 → **0.616** | 1.742 → 0.378 → **0.397** |
| MidRainyNight | 287 | 0.6101 → 0.9541 → **0.9975** | 9.659 → 3.933 → **0.590** | 5.368 → 2.040 → **0.505** |
| HardRainNoon | 287 | 0.6667 → 1.0000 → **0.9975** | 5.147 → 0.723 → **0.703** | 2.986 → 0.543 → **0.540** |
| HardRainNight | 584 | 0.5515 → 0.9852 → **0.9988** | 8.710 → 1.035 → **0.644** | 5.464 → 0.797 → **0.538** |
| **Night-Rain Combined** | 871 | 0.5717 → 0.9750 → **0.9983** | 9.021 → 1.987 → **0.627** | 5.432 → 1.212 → **0.527** |

## 5b. Right-Curb Bus-Stop Detector (`busstop_right_det.onnx`, `n_val=2,130`)

| Environment | n | F1@0.75 (Base → v2 → **v3**) | MAE m (Base → v2 → **v3**) | Close MAE m (Base → v2 → **v3**) |
|---|---:|---|---|---|
| **ALL** | 2,130 | 0.6952 → 0.9900 → **0.9954** | 3.264 → 0.565 → **0.388** | 2.741 → 0.447 → **0.329** |
| ClearNoon | 193 | 0.9836 → 0.9960 → **0.9960** | 0.924 → 0.446 → **0.374** | 0.518 → 0.375 → **0.310** |
| ClearNight | 444 | 0.4260 → 0.9868 → **0.9962** | 4.213 → 0.508 → **0.356** | 3.290 → 0.418 → **0.313** |
| WetNoon | 221 | 0.9425 → 0.9888 → **0.9888** | 1.359 → 0.369 → **0.309** | 0.607 → 0.351 → **0.271** |
| MidRainyNight | 221 | 0.4000 → 0.9850 → **1.0000** | 4.898 → 1.179 → **0.401** | 4.163 → 0.662 → **0.330** |
| HardRainNoon | 221 | 0.8898 → 0.9888 → **0.9925** | 2.021 → 0.426 → **0.407** | 0.922 → 0.369 → **0.372** |
| HardRainNight | 444 | 0.0224 → 0.9887 → **0.9962** | 6.281 → 0.646 → **0.445** | 6.673 → 0.545 → **0.359** |
| **Night-Rain Combined** | 665 | 0.1663 → 0.9875 → **0.9975** | 5.821 → 0.824 → **0.430** | 5.840 → 0.584 → **0.349** |

