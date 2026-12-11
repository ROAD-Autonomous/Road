"""R35 per-frame cost of the learned lateral head on THIS machine's CPU (onnxruntime, the runtime path incl. preprocess),
for the laptop fps budget check (ctl_fps_mean 21-24 in CARLA R32 = 42-48 ms per control frame, sim at 20 Hz).
  python -m train.lathead.bench models/lathead.onnx [--threads 1 2] [--n 300]"""
import argparse, json, os, platform, sys
import numpy as np


def bench(model, threads=(1, 2), n=300, warm=20):
    from road_vision.perception.lathead import LatHead
    img = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    out = dict(model=os.path.abspath(model), cpu=platform.processor() or platform.machine(), cpu_count=os.cpu_count())
    for th in threads:
        h = LatHead(model, threads=th)
        for _ in range(warm):
            h(img)
        ms = []
        for _ in range(n):
            h(img); ms.append(h.ms)
        out[f"threads{th}"] = dict(median_ms=round(float(np.median(ms)), 2), p90_ms=round(float(np.percentile(ms, 90)), 2),
                                   p99_ms=round(float(np.percentile(ms, 99)), 2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    print(json.dumps(bench(a.model, a.threads, a.n), indent=1))
