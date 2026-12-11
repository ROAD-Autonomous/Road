"""HYBRID latency: onnxruntime CPU time per ONNX model (batch 1, random inputs with the session's shapes; dynamic dims
= 1) at several thread counts, all models in one process run back to back so they share the same machine load.
Offline, CARLA 미검증.
  python -m eval.bench_onnx models/yolo11n_384x640.onnx runs/hybrid/A_aux_s0/wp_head.onnx --threads 1,2,4 --json out.json"""
import argparse, json, os, sys, time
import numpy as np


def feed_for(sess):
    out = {}
    for i in sess.get_inputs():
        shp = [d if isinstance(d, int) else 1 for d in i.shape]
        dt = np.float32 if "float" in i.type else np.int64
        out[i.name] = (np.random.rand(*shp) if dt is np.float32 else np.zeros(shp)).astype(dt)
    return out


def bench(path, threads, n=200, warm=20):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1
    s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    f = feed_for(s)
    for _ in range(warm):
        s.run(None, f)
    ms = []
    for _ in range(n):
        t0 = time.perf_counter(); s.run(None, f); ms.append((time.perf_counter() - t0) * 1e3)
    return dict(threads=threads, n=n, median_ms=round(float(np.median(ms)), 2), p90_ms=round(float(np.percentile(ms, 90)), 2))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("models", nargs="+"); ap.add_argument("--threads", default="1,2,4")
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--json", required=True)
    a = ap.parse_args(argv)
    res = dict(cpu=os.uname().machine, cpu_count=os.cpu_count(), load_before=os.getloadavg(), models={})
    for p in a.models:
        res["models"][p] = [bench(p, int(t), a.n) for t in a.threads.split(",")]
        print(p, res["models"][p], flush=True)
    res["load_after"] = os.getloadavg()
    json.dump(res, open(a.json, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
