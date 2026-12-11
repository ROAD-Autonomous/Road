# train/lathead — R35 learned lateral head (offline; CARLA 미검증)

Camera image only -> lateral offset e (m, LEFT +), heading psi (rad, LEFT +) and W (lane centre -> right road edge, m),
each with a Laplace scale. At runtime (`CARLA_OPTS lat_head=cnn`, default `off`, needs `lat_filter=True`) the ONNX model
runs on the CPU with onnxruntime (`road_vision/perception/lathead.py`) and feeds the lat_filter as one more measurement
with R = max(`lat_head_r`, head sd). GT is used only for labels here (recorder dumps); the runtime never sees it.

| file | what |
|---|---|
| dataset.py | recorder dumps (labels.jsonl + rgb/*.jpg) -> frames; split by segment / run (stable sha1), `--test` globs |
| model.py | `tiny` (0.23 M params, CPU baseline) and `r18` (ResNet-18 trunk, 11.4 M) with a positional head; Laplace NLL |
| train.py | AdamW + OneCycle, bf16 autocast on CUDA; writes best.pt, split.json, history.jsonl, lathead.onnx/.json, eval_test.json |
| export_onnx.py | checkpoint -> ONNX (mu, b in physical units) + spec JSON; checks onnxruntime vs torch |
| eval_images.py | image-level gate on held-out runs: e / psi / W vs baselines, per junction state, route_ppt s 401-406 and 330-420 |
| bench.py | ms per frame on this CPU (runtime path incl. preprocess) |
| env_check.py | DGX / any box: torch CUDA build, GPU, bf16 matmul, onnx/onnxruntime, data dir |
| from_index.py | re-pack the R33 prototype frames as recorder dumps (E2E proof before rec_r34 arrives) |

Commands: docs/CARLA_RUN.md 3-25 (laptop pack, DGX Spark setup / train / export, laptop install of the weights).
