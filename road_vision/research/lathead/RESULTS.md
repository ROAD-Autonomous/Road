# R33-E tiny CNN lateral head — prototype (offline, box CPU; CARLA 미검증)

Camera image only -> (e, psi) + Laplace scale per output (confidence). 93,956 parameters, 128x72 RGB input, 250 epochs,
26 s per run of both folds on 7 CPU threads. Scripts: `build_index.py` (auto-label), `train_tiny.py` (train + score).
Data and weights live in /workspace/lathead_data (not in git). Raw numbers: `results_r33.json`.

## Data
- Auto-labels from each run's frames.csv at the frame time: e = gt_lat_cam_m; psi = (gt_lat_cam_m - gt_lat_m) / 7.755 m
  (small angle, exact on straight lanes); W: **no GT in these logs** (not trained; `carla_run --record` writes W_m now).
- Only 248 raw (un-annotated) frames exist: r14_route_ppt/r14_pack.zip (186, two R14 runs) and R28 win raw frames (62,
  7 runs). The win/ overlays have lines drawn on them and cannot be used. About 900 other raw PNGs under
  reports/carla_laptop (r18_raw, r20-r23c raw windows, R24-R27 win) were present at 01:24 KST and gone at 01:29 KST
  (directories touched 01:29:00; nothing in this repo deletes PNGs). The 248 used here are copied to
  /workspace/lathead_data/raw.

## Results (split by run, never by frame)
| fold | test frames | CNN e: median / >1.5 m | logged est (est_lat_m) | predict 0 | CNN psi median err | predict-0 psi | sigma vs |err| (Spearman) |
|---|---|---|---|---|---|---|---|
| train R14 (186) -> test R28 7 runs | 62 | 1.27 m / 39% | 2.91 m / 71% | 1.84 m / 61% | 4.8 deg | 4.7 deg | -0.09 |
| train R14 noridge + R28 -> test R14 route_ppt | 83 | 0.01 m / 0% | 0.43 m / 39% | 0.02 m / 39% | 0.06 deg | 0.12 deg | 0.54 |

Read with care:
- Fold 2 is **not independent**: R14 route_ppt and route_ppt_noridge start at the same place on the same route in a
  deterministic sim, so many test frames have near-duplicates in training. Do not quote it as generalisation.
- Fold 1 is the honest one. The CNN beats the logged estimate and the zero guess on e, but R28 windows were picked at
  failure moments (hard frames) and R28's est_lat_m is the curb reference when lat_ref=curb ran, not the raw fit.
  psi is no better than predicting 0, and the sigma output does not rank errors (-0.09).
- 62 test frames from one round. This shows the pipeline works end to end (auto-label -> train on CPU -> camera-only
  inference -> score against the current estimate on held-out runs). It does not show the head is ready.

## Next (what would make this real)
1. Collect with `carla_run --record` (R33-A): 10 Hz raw JPEG + labels incl. W_m, on the segment runner with jitter
   (recovery data), several weathers. Thousands of frames per segment instead of 248 total.
2. Hold out by segment and by round; add the s 340-405 bus-stop frames as their own table (plan P2).
3. Bigger encoder (ResNet-18, ImageNet init) on the DGX per COCO_BRIEF_P2; keep this tiny model as the CPU baseline.
