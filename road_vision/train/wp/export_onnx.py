"""M1 ONNX export of the waypoint head + onnxruntime CPU latency. Inputs: img N x 3 x 72 x 224 (lathead preprocess),
v N (m/s), cmd N x 3 one-hot (L, S, R), t_stop N (s stopped). Outputs: mu N x 8 x 2 (forward, LEFT m), b N x 8 x 2.
Offline, CARLA 미검증.
  python -m train.wp.export_onnx runs/m1_waypoint/C_cvres_s0 --out runs/m1_waypoint/C_cvres_s0/wp_head.onnx"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch
from train.wp import model as M


class Export(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, img, v, cmd, t_stop):
        mu, b, _ = self.net(img, v, cmd, t_stop)
        if self.net.aux_seg:                     # HYBRID: aux probabilities [drivable, lane line] N x 2 x 36 x 112
            return mu, b, torch.sigmoid(self.net.seg_logits)
        return mu, b


def load(run):
    ck = torch.load(os.path.join(run, "best.pt"), map_location="cpu")
    net = M.WPHead(ck["spec"]["input_hw"], False, stop_input=ck.get("stop_input", False),
                   cv_residual=ck.get("cv_residual", False), speed_head=ck.get("speed_head", False),
                   aux_seg=ck.get("aux_seg", False))
    net.load_state_dict(ck["state"], strict=False)
    return net.eval(), ck


def latency(path, threads, n=200, warm=20):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads
    s = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    feed = dict(img=np.random.randn(1, 3, 72, 224).astype(np.float32), v=np.array([5.0], np.float32),
                cmd=np.eye(3, dtype=np.float32)[[0]], t_stop=np.zeros(1, np.float32))
    names = {i.name for i in s.get_inputs()}               # unused inputs (t_stop without stop_input) are pruned
    feed = {k: v for k, v in feed.items() if k in names}
    for _ in range(warm):
        s.run(None, feed)
    ms = []
    for _ in range(n):
        t0 = time.perf_counter(); s.run(None, feed); ms.append((time.perf_counter() - t0) * 1e3)
    return dict(threads=threads, n=n, median_ms=round(float(np.median(ms)), 2), p90_ms=round(float(np.percentile(ms, 90)), 2))


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--out", required=True)
    ap.add_argument("--threads", default="1,4")
    a = ap.parse_args(argv)
    net, ck = load(a.run)
    ex = Export(net).eval()
    args = (torch.randn(1, 3, 72, 224), torch.tensor([5.0]), torch.eye(3)[[0]], torch.zeros(1))
    outs = ["mu", "b"] + (["seg"] if net.aux_seg else [])
    torch.onnx.export(ex, args, a.out, input_names=["img", "v", "cmd", "t_stop"], output_names=outs,
                      dynamic_axes={k: {0: "n"} for k in ["img", "v", "cmd", "t_stop"] + outs}, opset_version=17,
                      dynamo=False)
    import onnxruntime as ort
    s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = [t.numpy() for t in ex(*args)]
    names = {i.name for i in s.get_inputs()}
    feed = dict(img=args[0].numpy(), v=args[1].numpy(), cmd=args[2].numpy(), t_stop=args[3].numpy())
    got = s.run(None, {k: v for k, v in feed.items() if k in names})
    diff = max(float(np.abs(r - g).max()) for r, g in zip(ref, got))
    info = dict(onnx=os.path.abspath(a.out), sha256=hashlib.sha256(open(a.out, "rb").read()).hexdigest(),
                bytes=os.path.getsize(a.out), max_abs_diff_vs_torch=diff, epoch=ck["epoch"],
                stop_input=ck.get("stop_input", False), cv_residual=ck.get("cv_residual", False), speed_head=ck.get("speed_head", False), seed=ck.get("seed"),
                aux_seg=bool(ck.get("aux_seg", False)), outputs=outs,
                inputs=sorted(names), spec=ck["spec"], cpu=os.uname().machine, cpu_count=os.cpu_count(),
                latency=[latency(a.out, int(t)) for t in a.threads.split(",")])
    json.dump(info, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    print(json.dumps(info, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
