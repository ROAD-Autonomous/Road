"""HYBRID2: train the light-state CNN and export ONNX (models/light_cls.onnx + .json by default).
  python -m train.light_cls.train --lights DIR/lights.jsonl --out runs/light_cls      # CARLA --rec_actors labels
  python -m train.light_cls.train --synthetic 4000 --out runs/light_cls_synth         # pipeline check only
The json records the data source; a synthetic model must never be used as a real light classifier."""
import argparse, json, os, time
import numpy as np
import torch
from torch import nn
from road_vision.perception import light_cls as LC
from train.light_cls import data as D
from train.light_cls.model import LightNet


def tensors(samples):
    x = torch.from_numpy(LC.to_input([s[0] for s in samples])); y = torch.tensor([s[1] for s in samples])
    return x, y


def accuracy(model, x, y):
    model.eval()
    with torch.no_grad():
        p = model(x).argmax(1)
    cm = np.zeros((4, 4), int)
    for a, b in zip(y.tolist(), p.tolist()):
        cm[a, b] += 1
    return float((p == y).float().mean()) if len(y) else None, cm.tolist()


def run(train_s, val_s, out, epochs=15, bs=128, lr=3e-3, seed=0, source="?"):
    torch.manual_seed(seed); np.random.seed(seed)
    xt, yt = tensors(train_s); xv, yv = tensors(val_s)
    m = LightNet(len(LC.CLASSES))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    cnt = torch.bincount(yt, minlength=4).float().clamp(min=1)
    lossf = nn.CrossEntropyLoss(weight=(cnt.sum() / cnt) / (cnt.sum() / cnt).mean())
    hist, best, best_sd = [], -1.0, None
    for ep in range(1, epochs + 1):
        m.train(); perm = torch.randperm(len(yt)); tot = 0.0
        for i in range(0, len(perm), bs):
            j = perm[i:i + bs]; xb = xt[j]
            if torch.rand(1) < 0.5:                             # brightness jitter
                xb = (xb * torch.empty(len(j), 1, 1, 1).uniform_(0.7, 1.3)).clamp(0, 1)
            loss = lossf(m(xb), yt[j]); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(j)
        va, _ = accuracy(m, xv, yv)
        hist.append(dict(epoch=ep, loss=round(tot / len(yt), 4), val_acc=None if va is None else round(va, 4)))
        print(json.dumps(hist[-1]), flush=True)
        if va is not None and va > best:
            best, best_sd = va, {k: v.clone() for k, v in m.state_dict().items()}
    if best_sd is not None:
        m.load_state_dict(best_sd)
    va, cm = accuracy(m, xv, yv)
    os.makedirs(out, exist_ok=True)
    onnx_p = os.path.join(out, "light_cls.onnx")
    m.eval()
    torch.onnx.export(m, torch.zeros(1, 3, LC.IN_H, LC.IN_W), onnx_p, input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=17, dynamo=False)
    meta = dict(classes=list(LC.CLASSES), in_hw=[LC.IN_H, LC.IN_W], pad=LC.PAD, source=source, n_train=len(yt),
                n_val=len(yv), val_acc=None if va is None else round(va, 4), val_confusion=cm, epochs=epochs, seed=seed,
                params=sum(p.numel() for p in m.parameters()), time=time.strftime("%Y-%m-%d %H:%M:%S"),
                note="synthetic = pipeline check only, not a light classifier" if source.startswith("synthetic") else
                     "CARLA --rec_actors labels; CARLA closed loop 미검증")
    json.dump(dict(meta, history=hist), open(os.path.join(out, "light_cls.json"), "w"), indent=1)
    print(json.dumps({k: meta[k] for k in ("source", "n_train", "n_val", "val_acc", "params")}))
    return onnx_p, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lights", default=None); ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--out", required=True); ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=128); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nonego_as_off", action="store_true")
    a = ap.parse_args()
    if bool(a.lights) == bool(a.synthetic):
        raise SystemExit("exactly one of --lights / --synthetic")
    if a.lights:
        s = D.from_lights(a.lights, nonego_as_off=a.nonego_as_off)
        if not s["train"] or not s["val"]:
            raise SystemExit(f"light samples train {len(s['train'])} / val {len(s['val'])}: need both (record with --rec_actors)")
        run(s["train"], s["val"], a.out, a.epochs, a.bs, seed=a.seed, source=f"lights:{os.path.abspath(a.lights)}")
    else:
        run(D.synthetic(a.synthetic, a.seed), D.synthetic(max(400, a.synthetic // 5), a.seed + 1), a.out, a.epochs,
            a.bs, seed=a.seed, source=f"synthetic:{a.synthetic}")


if __name__ == "__main__":
    main()
