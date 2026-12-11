"""R35 export a train/lathead checkpoint to ONNX (input 'img' N x 3 x H x W, outputs 'mu', 'b' in physical units) plus
the sidecar spec JSON the runtime reads (road_vision/perception/lathead.py); checks onnxruntime CPU vs torch.
  python -m train.lathead.export_onnx runs/lathead_r18/best.pt runs/lathead_r18/lathead.onnx"""
import json, os, subprocess, sys
import numpy as np
import torch
from train.lathead import model as M


def export(ckpt, out, opset=17):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = M.build(ck["model"], input_hw=ck["spec"]["input_hw"]); net.load_state_dict(ck["state"]); net.eval()
    phys = M.Physical(net).eval()
    H, W = ck["spec"]["input_hw"]
    x = torch.randn(2, 3, H, W)
    torch.onnx.export(phys, (x,), out, input_names=["img"], output_names=["mu", "b"], opset_version=opset,
                      dynamic_axes={"img": {0: "n"}, "mu": {0: "n"}, "b": {0: "n"}}, dynamo=False)
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except Exception:
        commit = ""
    spec = dict(ck["spec"], epoch=ck.get("epoch"), val=ck.get("val"), commit=commit, outputs=["e", "psi", "W"])
    json.dump(spec, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    import onnxruntime as ort
    s = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    mu, b = s.run(["mu", "b"], {"img": x.numpy()})
    with torch.no_grad():
        tm, tb = phys(x)
    d = max(float(np.abs(mu - tm.numpy()).max()), float(np.abs(b - tb.numpy()).max()))
    print(f"exported {out} ({os.path.getsize(out) / 1e6:.2f} MB), onnxruntime vs torch max |diff| {d:.2e}")
    if d > 1e-3:
        raise SystemExit("ONNX output differs from torch")
    return out


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
