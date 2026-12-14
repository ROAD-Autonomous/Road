# ROAD FSD V15 Multi-Weather & Night Benchmark Matrix (v17_final)

> Reference baseline: **OLD iter10_final (ClearNoon GW)** — FSD **91.8/100**, mean_lat `0.374m`, p95 `1.178m`, stops `9/9` (MAE `0.62m`), CPU `21.0 FPS`

| condition | weather | signals | FSD | fsd_v2_strict | compl | coll/stat | tl_red (S/R) | tl_false (n/s/tmo) | stops<=2m (MAE) | scen | rms/p95 jerk | hardSpk | stRMS/rev | mean/p95/str lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clear_gw | ClearNoon | GreenWave | **92.2/100** | **92.2/100 (PASS)** | 1 | 0/0 | N/A | N/A | 9/9 (0.31m) | 9/9 | 8.85/21.9 | 20 | 0.173/39.5 | 0.401/1.288/0.248 | 0.7 | 19.5 |
| clear_rs | ClearNoon | Real | **91.2/100** | **91.2/100 (PASS)** | 1 | 0/0 | 8/0 | 0/0.0s/0 | 9/9 (0.31m) | 9/9 | 8.88/17.87 | 27 | 0.165/28.4 | 0.388/1.391/0.271 | 16.7 | 19.1 |
| clearnight_rs | ClearNight | Real | **95.5/100** | **95.5/100 (PASS)** | 1 | 0/0 | 4/0 | 0/0.0s/0 | 9/9 (0.21m) | 9/9 | 7.43/16.67 | 17 | 0.194/40.4 | 0.345/1.375/0.272 | 0.0 | 19.4 |
| midrain_rs | MidRainyNoon | Real | **95.3/100** | **95.3/100 (PASS)** | 1 | 0/0 | 6/0 | 0/0.0s/0 | 9/9 (0.22m) | 9/9 | 7.44/15.6 | 25 | 0.186/37.7 | 0.419/1.386/0.286 | 0.8 | 19.0 |
| midrainnight_rs | MidRainyNight | Real | **94.5/100** | **94.5/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.31m) | 9/9 | 12.16/22.13 | 23 | 0.19/45.9 | 0.357/1.209/0.235 | 0.0 | 19.1 |
| hardrain_rs | HardRainNoon | Real | **95.4/100** | **95.4/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.27m) | 9/9 | 6.36/11.42 | 21 | 0.189/38.4 | 0.424/1.279/0.281 | 1.6 | 19.1 |
| hardrainnight_rs | HardRainNight | Real | **91.3/100** | **91.3/100 (PASS)** | 1 | 0/0 | 6/0 | 0/0.0s/0 | 9/9 (0.36m) | 9/9 | 7.47/15.73 | 21 | 0.239/69.6 | 0.336/1.173/0.261 | 0.0 | 19.1 |
