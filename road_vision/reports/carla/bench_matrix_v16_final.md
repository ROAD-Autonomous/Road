# ROAD FSD V15 Multi-Weather & Night Benchmark Matrix (v16_final)

> Reference baseline: **OLD iter10_final (ClearNoon GW)** — FSD **91.8/100**, mean_lat `0.374m`, p95 `1.178m`, stops `9/9` (MAE `0.62m`), CPU `21.0 FPS`

| condition | weather | signals | FSD | fsd_v2_strict | compl | coll/stat | tl_red (S/R) | tl_false (n/s/tmo) | stops<=2m (MAE) | scen | rms/p95 jerk | hardSpk | stRMS/rev | mean/p95/str lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clear_gw | ClearNoon | GreenWave | **91.3/100** | **91.3/100 (PASS)** | 1 | 0/0 | N/A | N/A | 9/9 (0.29m) | 9/9 | 12.41/17.47 | 20 | 0.163/36.9 | 0.359/1.162/0.277 | 0.2 | 19.7 |
| clear_rs | ClearNoon | Real | **93.7/100** | **93.7/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.29m) | 9/9 | 12.46/18.67 | 31 | 0.158/30.5 | 0.363/1.202/0.279 | 0.35 | 19.3 |
| clearnight_rs | ClearNight | Real | **91.5/100** | **91.5/100 (PASS)** | 1 | 0/0 | 3/0 | 0/0.0s/0 | 9/9 (0.29m) | 9/9 | 12.37/22.67 | 26 | 0.18/36.4 | 0.353/1.402/0.279 | 0.0 | 19.8 |
| midrain_rs | MidRainyNoon | Real | **93.1/100** | **93.1/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.33m) | 9/9 | 11.81/16.8 | 26 | 0.166/31.5 | 0.375/1.226/0.288 | 1.8 | 20.3 |
| midrainnight_rs | MidRainyNight | Real | **92.4/100** | **92.4/100 (PASS)** | 1 | 0/0 | 4/0 | 0/0.0s/0 | 9/9 (0.33m) | 9/9 | 11.45/16.8 | 22 | 0.196/40.0 | 0.347/1.302/0.265 | 0.0 | 20.1 |
| hardrain_rs | HardRainNoon | Real | **92.9/100** | **92.9/100 (PASS)** | 1 | 0/0 | 4/0 | 0/0.0s/0 | 9/9 (0.33m) | 9/9 | 12.58/25.87 | 31 | 0.17/38.4 | 0.372/1.162/0.319 | 1.2 | 19.6 |
| hardrainnight_rs | HardRainNight | Real | **91.6/100** | **91.6/100 (PASS)** | 1 | 0/0 | 4/0 | 0/0.0s/0 | 9/9 (0.54m) | 9/9 | 11.94/15.73 | 21 | 0.216/59.5 | 0.358/1.213/0.275 | 0.0 | 19.4 |
