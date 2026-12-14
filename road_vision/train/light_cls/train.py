"""HYBRID2 / V15: All-Weather & Night Traffic-Light State CNN Trainer & ONNX Exporter (models/light_cls.onnx).

Supports:
  - --actors_root DIR [DIR ...] : direct multi-weather/night --rec_actors loader with hard-negative 'off' mining
  - --lights DIR/lights.jsonl   : legacy single lights.jsonl loader (backward-compatible)
  - --synthetic N               : pipeline smoke check only

Includes wet-lens halo/bloom, dark-night housing dimming, rain streaks, class-balanced + 50/50 Clear+Adverse
WeightedRandomSampler, CosineAnnealingLR, EMA, and per-weather/per-class recall verification!
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from road_vision.perception import light_cls as LC
from train.light_cls import data as D
from train.light_cls.model import LightNet
from train.weather_aug import augment_tl_crop_bgr, is_night_rain_tag


def _to_item_dicts(samples):
    out = []
    for s in samples:
        if isinstance(s, dict):
            out.append(s)
        else:
            out.append(dict(crop=s[0], y=int(s[1]), weather="clear", is_adverse=False, run="legacy"))
    return out


class LightCropDataset(Dataset):
    def __init__(self, items, aug=False):
        self.items = items
        self.aug = bool(aug)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        c = it["crop"]
        y = int(it["y"])
        if self.aug:
            rng = np.random.default_rng()
            c = augment_tl_crop_bgr(c, rng, is_lit=(y != 3), is_already_adverse=bool(it.get("is_adverse", False)))
        x = (c[..., ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1).copy()
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def _build_sampler(items, target_adv_frac=0.58):
    n = len(items)
    ys = np.array([int(it["y"]) for it in items], dtype=np.int64)
    is_adv = np.array([bool(it.get("is_adverse", False)) for it in items], dtype=bool)
    is_nr = np.array([is_night_rain_tag(it.get("weather", "")) for it in items], dtype=bool)
    counts = np.bincount(ys, minlength=4).astype(np.float64)
    # Soft inverse-sqrt class balance (gives rare yellow strong recall without destabilizing off/red precision)
    cls_w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    w = cls_w[ys]
    # Extra emphasis on night-rain traffic light crops (MidRainyNight + HardRainNight wet-halo clarity!)
    if is_nr.any():
        w[is_nr] *= 1.55
    if is_adv.any() and (~is_adv).any():
        w[is_adv] *= target_adv_frac / max(w[is_adv].sum(), 1e-9)
        w[~is_adv] *= (1.0 - target_adv_frac) / max(w[~is_adv].sum(), 1e-9)
    w /= w.sum()
    return WeightedRandomSampler(torch.from_numpy(w), num_samples=max(n, 2000), replacement=True)


@torch.no_grad()
def evaluate_items(model, items, device, bs=256):
    if not items:
        return None, [[0] * 4 for _ in range(4)], {}, {}
    model.eval()
    dl = DataLoader(LightCropDataset(items, aug=False), batch_size=bs, shuffle=False)
    preds, gts = [], []
    for xb, yb in dl:
        preds.append(model(xb.to(device)).argmax(1).cpu().numpy())
        gts.append(yb.numpy())
    p = np.concatenate(preds)
    y = np.concatenate(gts)

    def _stats(mask):
        if not mask.any():
            return {}
        pm, ym = p[mask], y[mask]
        acc = float((pm == ym).mean())
        rec = {}
        for k, name in enumerate(LC.CLASSES):
            mk = (ym == k)
            rec[name] = round(float((pm[mk] == k).mean()), 4) if mk.any() else None
        return dict(n=int(mask.sum()), acc=round(acc, 4), recall=rec)

    cm = np.zeros((4, 4), int)
    for a, b in zip(y.tolist(), p.tolist()):
        cm[a, b] += 1
    acc = float((p == y).mean())
    weathers = np.array([it.get("weather", "clear") for it in items])
    is_adv = np.array([bool(it.get("is_adverse", False)) for it in items])
    by_w = {str(w): _stats(weathers == w) for w in sorted(set(weathers.tolist()))}
    by_dom = dict(clear=_stats(~is_adv), adverse=_stats(is_adv), all=_stats(np.ones(len(y), dtype=bool)))
    return acc, cm.tolist(), by_w, by_dom


def run(train_s, val_s, out, epochs=30, bs=128, lr=2.5e-3, seed=0, source="?"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_items = _to_item_dicts(train_s)
    va_items = _to_item_dicts(val_s)

    m = LightNet(len(LC.CLASSES)).to(device)
    ema = copy.deepcopy(m).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    dl_tr = DataLoader(LightCropDataset(tr_items, aug=True), batch_size=bs, sampler=_build_sampler(tr_items), num_workers=4)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(1, epochs * len(dl_tr)), pct_start=0.1)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.01)

    hist, best_sc, best_sd = [], -1.0, None
    for ep in range(1, epochs + 1):
        m.train()
        tot, n = 0.0, 0
        for xb, yb in dl_tr:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            loss = lossf(m(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), m.parameters()):
                    pe.mul_(0.985).add_(p, alpha=0.015)
                for be, b_ in zip(ema.buffers(), m.buffers()):
                    be.copy_(b_)
            tot += float(loss.detach()) * len(yb)
            n += len(yb)
        em = ema if ep >= 5 else m
        va, _, _, by_dom = evaluate_items(em, va_items, device)
        adv_acc = (by_dom.get("adverse") or {}).get("acc")
        sc = (0.5 * va + 0.5 * adv_acc) if (va is not None and adv_acc is not None) else (va or 0.0)
        row = dict(epoch=ep, loss=round(tot / max(n, 1), 4), val_acc=None if va is None else round(va, 4), adv_acc=adv_acc)
        hist.append(row)
        print(json.dumps(row), flush=True)
        if va is not None and sc >= best_sc:
            best_sc = sc
            best_sd = {k: v.cpu().clone() for k, v in em.state_dict().items()}

    if best_sd is not None:
        m.load_state_dict(best_sd)
    m_cpu = m.cpu().eval()
    va, cm, by_w, by_dom = evaluate_items(m_cpu, va_items, torch.device("cpu"))

    os.makedirs(out, exist_ok=True)
    onnx_p = os.path.join(out, "light_cls.onnx")
    dummy = torch.zeros(1, 3, LC.IN_H, LC.IN_W)
    torch.onnx.export(
        m_cpu, dummy, onnx_p,
        input_names=["x"], output_names=["logits"],
        dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}},
        opset_version=17, dynamo=False,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = m_cpu(dummy).numpy()
    got = sess.run(None, {"x": dummy.numpy()})[0]
    diff = float(np.abs(ref - got).max())

    meta = dict(
        classes=list(LC.CLASSES),
        in_hw=[LC.IN_H, LC.IN_W],
        pad=LC.PAD,
        source=source,
        all_weather=True,
        n_train=len(tr_items),
        n_val=len(va_items),
        val_acc=None if va is None else round(va, 4),
        val_by_domain=by_dom,
        val_by_weather=by_w,
        val_confusion=cm,
        max_abs_diff_vs_torch=diff,
        sha256=hashlib.sha256(open(onnx_p, "rb").read()).hexdigest(),
        epochs=epochs,
        seed=seed,
        params=sum(p.numel() for p in m_cpu.parameters()),
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    json.dump(dict(meta, history=hist), open(os.path.join(out, "light_cls.json"), "w", encoding="utf-8"), indent=1)
    print("EXPORTED:", json.dumps({k: meta[k] for k in ("source", "n_train", "n_val", "val_acc", "val_by_domain", "params")}), flush=True)
    return onnx_p, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actors_root", action="append", default=[], help="CARLA --rec_actors root(s) across clear/rain/night")
    ap.add_argument("--tl_split_json", default=None, help="Optional town10_tl_split.json for exact vehicle vs ped_tl split")
    ap.add_argument("--lights", default=None)
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nonego_as_off", action="store_true")
    a = ap.parse_args()

    if a.actors_root:
        s = D.from_actors_roots(a.actors_root, seed=a.seed, tl_split_json=a.tl_split_json)
        if not s["train"] or not s["val"]:
            raise SystemExit(f"light samples train {len(s['train'])} / val {len(s['val'])} empty!")
        run(s["train"], s["val"], a.out, a.epochs, a.bs, a.lr, seed=a.seed, source="actors:" + ",".join(a.actors_root))
    elif a.lights:
        s = D.from_lights(a.lights, nonego_as_off=a.nonego_as_off)
        run(s["train"], s["val"], a.out, a.epochs, a.bs, a.lr, seed=a.seed, source=f"lights:{os.path.abspath(a.lights)}")
    elif a.synthetic:
        run(D.synthetic(a.synthetic, a.seed), D.synthetic(max(400, a.synthetic // 5), a.seed + 1), a.out, a.epochs, a.bs, a.lr, seed=a.seed, source=f"synthetic:{a.synthetic}")
    else:
        raise SystemExit("Provide --actors_root, --lights, or --synthetic")


if __name__ == "__main__":
    main()
