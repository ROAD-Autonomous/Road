# ROAD FSD Track D Stress Benchmark (v17_final)

## 1. Mid-Drive Live Weather Transition 1-Lap Stress Test

- **Overall**: **PASS**
- **Score**: FSD **90.5/100**, `fsd_v2_strict` **90.5/100** (`strict_pass=True`)
- **Safety**: complete=`1`, coll=`0`, static=`0`, tl_red=`5/0`, stops=`9/9`, stray=`0`
- **Steering Stability**: `max_1tick_jump=0.045 rad`, `max_steer_rate=0.9 rad/s`, `zero_steering_spike=True`
- **CPU FPS**: mean `19.1 FPS`, p05 `21.1 FPS`, min `20.5 FPS`
- **Gate Checks**: `{"all_transitions_applied": true, "night_lights_verified": true, "zero_crash": true, "full_completion_strict_pass": true, "zero_steering_spike": true, "stable_fps": true, "zero_stray_actors": true}`

| trigger s (m) | preset | applied s (m) | night / lights | verified | max 1-tick dSteer (rad) | max lat (m) | spike |
|---|---|---|---|---|---|---|---|
| 0.0 | ClearNoon | None | False/False | True | - | - | False |
| 450.0 | WetNoon | 453.3 | False/False | True | 0.045 | 0.564 | False |
| 900.0 | HardRainNoon | 902.1 | False/False | True | 0.045 | 0.282 | False |
| 1300.0 | ClearNight | 1302.1 | True/True | True | 0.045 | 1.753 | False |
| 1600.0 | HardRainNight | 1601.0 | True/True | True | 0.0179 | 0.642 | False |

## 2. Multi-Seed + Random Dynamic NPC Stress Matrix

> Config: weathers=`['ClearNoon', 'ClearNight', 'MidRainyNight', 'HardRainNight']`, seeds=`[101, 202]`, NPC vehicles=`12`, NPC walkers=`24`

- **Strict Pass Rate**: **6/8** (75.0%) | **Safety Pass Rate** (complete + 0 coll + 0 red): **7/8** (87.5%)
- **`fsd_v2_strict`**: mean **85.28**, min **54.50**, max **94.20**
- **Safety Totals**: collisions=`1`, static=`2`, red_stops=`35`, red_runs=`1`, tl_false=`3`
- **Korean RTOR**: legal RTOR=`0`, `HOLD_CROSS_VEH` yields=`0`
- **Lateral & FPS**: mean_lat=`0.377m`, worst p95_lat=`1.557m`, mean FPS=`19.3` (min `19.2`)

### Per-Weather Summary

| weather | strict pass | safety pass | mean/min fsd_v2_strict | coll/stat | tl_red (S/R) | RTOR / HOLD_CROSS_VEH | mean lat / max p95 | mean FPS |
|---|---|---|---|---|---|---|---|---|
| ClearNoon | 2/2 | 2/2 | **92.1** / 90.0 | 0/0 | 9/0 | 0 / 0 | 0.383 / 1.391 | 19.2 |
| ClearNight | 2/2 | 2/2 | **89.8** / 89.4 | 0/0 | 8/0 | 0 / 0 | 0.371 / 1.557 | 19.4 |
| MidRainyNight | 0/2 | 1/2 | **68.1** / 54.5 | 1/2 | 8/1 | 0 / 0 | 0.388 / 1.353 | 19.2 |
| HardRainNight | 2/2 | 2/2 | **91.1** / 91.0 | 0/0 | 10/0 | 0 / 0 | 0.368 / 1.417 | 19.4 |

### Per-Run Breakdown

| weather | seed | FSD | fsd_v2_strict | compl | coll/stat | tl_red (S/R) | RTOR (ok/xveh) | stops<=2m (MAE) | scen | mean/p95 lat | FPS | wall s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ClearNoon | 101 | 94.2 | **94.2 (PASS)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.26m) | 9/9 | 0.376/1.391 | 19.2 | 992.9 |
| ClearNoon | 202 | 90.0 | **90.0 (PASS)** | 1 | 0/0 | 4/0 | 0/0 | 9/9 (0.36m) | 9/9 | 0.389/1.187 | 19.2 | 990.6 |
| ClearNight | 101 | 90.2 | **90.2 (PASS)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.20m) | 9/9 | 0.354/1.557 | 19.4 | 1025.3 |
| ClearNight | 202 | 89.4 | **89.4 (PASS)** | 1 | 0/0 | 3/0 | 0/0 | 9/9 (0.23m) | 9/9 | 0.388/1.438 | 19.3 | 1030.9 |
| MidRainyNight | 101 | 58.7 | **54.5 (FAIL)** | 0 | 1/2 | 4/1 | 0/0 | 8/9 (0.23m) | 8/9 | 0.354/1.196 | 19.2 | 970.7 |
| MidRainyNight | 202 | 81.7 | **81.7 (FAIL)** | 1 | 0/0 | 4/0 | 0/0 | 9/9 (0.23m) | 9/9 | 0.422/1.353 | 19.2 | 1038.4 |
| HardRainNight | 101 | 91.2 | **91.2 (PASS)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.42m) | 9/9 | 0.346/1.263 | 19.4 | 1048.2 |
| HardRainNight | 202 | 91.0 | **91.0 (PASS)** | 1 | 0/0 | 5/0 | 0/0 | 9/9 (0.49m) | 8/9 | 0.39/1.417 | 19.4 | 1036.0 |

