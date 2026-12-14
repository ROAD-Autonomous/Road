# ROAD FSD V15 Multi-Weather & Night Benchmark Matrix (v15_perfected)

> Reference baseline: **OLD iter10_final (ClearNoon GW)** — FSD **91.8/100**, mean_lat `0.374m`, p95 `1.178m`, stops `9/9` (MAE `0.62m`), CPU `21.0 FPS`

| condition | weather | signals | FSD | fsd_v2_strict | compl | coll/stat | tl_red (S/R) | tl_false (n/s/tmo) | stops<=2m (MAE) | scen | rms/p95 jerk | hardSpk | stRMS/rev | mean/p95/str lat | ww s | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clear_gw | ClearNoon | GreenWave | **90.2/100** | **90.2/100 (PASS)** | 1 | 0/0 | N/A | N/A | 9/9 (0.45m) | 9/9 | 11.91/17.87 | 21 | 0.155/33.8 | 0.361/1.289/0.262 | 0.8 | 19.6 |
| clear_rs | ClearNoon | Real | **89.4/100** | **89.4/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.44m) | 9/9 | 11.66/19.2 | 26 | 0.154/32.1 | 0.437/1.98/0.308 | 0.0 | 20.0 |
| clearnight_rs | ClearNight | Real | **89.7/100** | **89.7/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.29m) | 9/9 | 11.22/20.0 | 26 | 0.144/29.6 | 0.366/1.564/0.319 | 0.0 | 19.8 |
| midrain_rs | MidRainyNoon | Real | **90.4/100** | **90.4/100 (PASS)** | 1 | 0/0 | 6/0 | 0/0.0s/0 | 9/9 (0.48m) | 9/9 | 11.52/16.93 | 29 | 0.162/33.9 | 0.401/1.314/0.349 | 0.0 | 18.8 |
| midrainnight_rs | MidRainyNight | Real | **91.2/100** | **91.2/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.39m) | 9/9 | 11.86/20.13 | 25 | 0.163/39.8 | 0.368/1.333/0.219 | 0.0 | 19.3 |
| hardrain_rs | HardRainNoon | Real | **89.7/100** | **89.7/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.26m) | 9/9 | 12.01/21.52 | 31 | 0.162/33.4 | 0.426/1.655/0.379 | 0.9 | 19.3 |
| hardrainnight_rs | HardRainNight | Real | **89.3/100** | **89.3/100 (PASS)** | 1 | 0/0 | 5/0 | 0/0.0s/0 | 9/9 (0.61m) | 9/9 | 11.1/16.53 | 23 | 0.183/51.2 | 0.412/1.744/0.32 | 0.0 | 20.3 |

## Aggregate Summary (7/7 FULL-LOOP STRICT PASS)

- **Strict Pass**: **7/7** (100%)
- **FSD V15 Score**: mean **89.99/100**, range **89.3–91.2/100** (every condition matches `fsd_v2_strict` 1:1 with `strict_pass=True`)
- **Safety & Signals**: `0` collisions, `0` static contacts, `0` red-light runs, `0` false TL stops, `9` legal Korean RTOR passes
- **Stops & Scenarios**: **63/63** stops (63/63 right-cam vision-docked), **63/63** PPT scenarios (98/98 passengers boarded)
- **Night+Rain Transformation**: `midrainnight_rs` `48.0 (strict 3.1 FAIL) -> 91.2 (strict 91.2 PASS)` (+88.1 strict pts); `hardrainnight_rs` `33.7 (strict 5.8 FAIL) -> 89.3 (strict 89.3 PASS)` (+83.5 strict pts)
- **CPU Performance**: **18.8–20.3 FPS** (all >= 18.0 FPS)

## 1:1 Provenance & Recompute Verification (`0.00`-pt Delta)

| condition | raw_json | dump_dir | right_cam | boarded | RTOR | strict_pass | delta |
|---|---|---|---|---|---|---|---|
| clear_gw | `carla_20261213_224136.json` | `dump_route9_20261213_223112` | 9/9 | 14/14 | N/A | True | 0.00 |
| clear_rs | `carla_20261213_220146.json` | `dump_route9_20261213_214857` | 9/9 | 14/14 | 3 | True | 0.00 |
| clearnight_rs | `carla_20261213_221630.json` | `dump_route9_20261213_220157` | 9/9 | 14/14 | 0 | True | 0.00 |
| midrain_rs | `carla_20261213_223102.json` | `dump_route9_20261213_221657` | 9/9 | 14/14 | 2 | True | 0.00 |
| midrainnight_rs | `carla_20261213_212257.json` | `dump_route9_20261213_210616` | 9/9 | 14/14 | 2 | True | 0.00 |
| hardrain_rs | `carla_20261213_210225.json` | `dump_route9_20261213_204506` | 9/9 | 14/14 | 2 | True | 0.00 |
| hardrainnight_rs | `carla_20261213_202849.json` | `dump_route9_20261213_201116` | 9/9 | 14/14 | 0 | True | 0.00 |
