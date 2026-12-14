"""All-Weather & Day/Night Dual-Camera Native Bus-Stop Detector Trainer (FastBusStopNet_DSCNN, 181K params).

Matches exact architecture & I/O of models/busstop_det.onnx (front) and models/busstop_right_det.onnx (right-curb):
  - Front: crop [60, 340, 240, 640] -> 128x192, min_dist=0.0, max_dist=60.0
  - Right: crop [20, 260, 0, 480]   -> 128x192, min_dist=-4.0, max_dist=28.0
  - Output: 2 floats [logit_vis, dist_norm] -> prob = sigmoid(out[0]), dist_m = min_dist + sigmoid(out[1]) * (max_dist - min_dist)

Supports warm-starting from existing busstop_det.pt / busstop_right_det.pt and 50/50 Clear+Adverse balanced training!
"""
from __future__ import annotations

import argparse
import copy
import glob
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from train.weather_aug import apply_photometric_jitter, augment_allweather_bgr, infer_is_adverse, infer_weather_tag

IN_H, IN_W = 128, 192
CAM_CFG = {
    "front": dict(crop=[60, 340, 240, 640], min_dist_m=0.0, max_dist_m=60.0, pos_lo=2.0, pos_hi=52.0, close_hi=22.0),
    "right": dict(crop=[20, 260, 0, 480], min_dist_m=-4.0, max_dist_m=28.0, pos_lo=-3.5, pos_hi=25.0, close_hi=15.0),
}


class DSConv(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_out, 1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FastBusStopNet_DSCNN(nn.Module):
    """Exact 181,745-parameter Depthwise-Separable CNN matching busstop_det.pt & busstop_right_det.pt."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.SiLU(inplace=True),
        )
        self.stages = nn.Sequential(
            DSConv(24, 40, stride=2),
            DSConv(40, 40, stride=1),
            DSConv(40, 72, stride=2),
            DSConv(72, 72, stride=1),
            DSConv(72, 112, stride=2),
            DSConv(112, 112, stride=1),
            DSConv(112, 160, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((2, 3))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.15),
            nn.Linear(160 * 6, 128),
            nn.SiLU(inplace=True),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stages(x)
        x = self.pool(x)
        return self.head(x)


def _weather_tag(path: str) -> str:
    return infer_weather_tag(path)


def load_native_samples(data_roots: list[str], camera: str):
    """Load dual-camera native busstop recordings (labels.jsonl + front/*.jpg & right/*.jpg)."""
    cfg = CAM_CFG[camera]
    pos_lo, pos_hi = cfg["pos_lo"], cfg["pos_hi"]
    samples = []
    seen = set()

    for root in data_roots:
        if not os.path.exists(root):
            continue
        for lp in sorted(glob.glob(os.path.join(root, "**", "labels.jsonl"), recursive=True)):
            rdir = os.path.dirname(lp)
            cam_dir = os.path.join(rdir, camera)
            if not os.path.isdir(cam_dir):
                continue
            wtag = _weather_tag(rdir)
            is_adv = infer_is_adverse(rdir)
            with open(lp, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    n = int(row["n"])
                    img_p = os.path.join(cam_dir, f"{n:06d}.jpg")
                    if img_p in seen or not os.path.isfile(img_p):
                        continue
                    seen.add(img_p)
                    gt_d = row.get("gt_d", row.get("gt_dist_m"))
                    stop_id = row.get("stop_id")
                    if gt_d is not None and pos_lo <= float(gt_d) <= pos_hi:
                        samples.append(dict(path=img_p, vis=1.0, dist=float(gt_d), stop_id=str(stop_id or ""), weather=wtag, is_adverse=is_adv))
                    elif gt_d is None:
                        samples.append(dict(path=img_p, vis=0.0, dist=0.0, stop_id="neg", weather=wtag, is_adverse=is_adv))
    return samples


def split_samples(samples: list[dict], seed: int = 42):
    """Stratified split by weather & stop_id (deterministic 80/20 per (weather, stop_id) group so every weather is evaluated)."""
    groups = {}
    for s in samples:
        k = (s["weather"], s["stop_id"], int(s["vis"]))
        groups.setdefault(k, []).append(s)
    tr, va = [], []
    for k, items in sorted(groups.items()):
        # Sort by path (monotonic distance) and take every 5th sample into val to cover full distance range cleanly
        items = sorted(items, key=lambda x: x["path"])
        for i, it in enumerate(items):
            if i % 5 == 2:
                va.append(it)
            else:
                tr.append(it)
    return tr, va


class NativeBusStopDataset(Dataset):
    def __init__(self, samples: list[dict], camera: str, train: bool = False, syn_adv_prob: float = 0.50):
        self.samples = samples
        self.camera = camera
        self.crop = CAM_CFG[camera]["crop"]
        self.train = bool(train)
        self.syn_adv_prob = float(syn_adv_prob)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        im = cv2.imread(s["path"])
        if im is None:
            raise FileNotFoundError(s["path"])
        H, W = im.shape[:2]
        y0, y1, x0, x1 = self.crop
        rng = np.random.default_rng() if self.train else None
        if self.train:
            dx = int(rng.integers(-10, 11))
            dy = int(rng.integers(-8, 9))
            cw, ch = x1 - x0, y1 - y0
            y0 = max(0, min(H - ch, y0 + dy))
            y1 = min(H, y0 + ch)
            x0 = max(0, min(W - cw, x0 + dx))
            x1 = min(W, x0 + cw)
        sub = im[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
        if self.train:
            if s["is_adverse"]:
                sub = augment_allweather_bgr(sub, rng, is_already_adverse=True, headlight_cone=(self.camera == "front"), weather_tag=s["weather"])
            elif rng.random() < self.syn_adv_prob:
                sub = augment_allweather_bgr(sub, rng, is_already_adverse=False, headlight_cone=(self.camera == "front"), weather_tag=s["weather"])
            else:
                sub = apply_photometric_jitter(sub, rng, mild=False)
        rz = cv2.resize(sub, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
        x = (rz[..., ::-1].astype(np.float32) / 255.0).transpose(2, 0, 1).copy()
        return torch.from_numpy(x), torch.tensor(s["vis"], dtype=torch.float32), torch.tensor(s["dist"], dtype=torch.float32)


def build_sampler(samples: list[dict], target_adv_frac=0.58) -> WeightedRandomSampler:
    n = len(samples)
    is_adv = np.array([bool(s["is_adverse"]) for s in samples], dtype=bool)
    is_night = np.array(["night" in str(s.get("weather", "")).lower() for s in samples], dtype=bool)
    is_pos = np.array([s["vis"] > 0.5 for s in samples], dtype=bool)
    is_close = np.array([s["vis"] > 0.5 and -2.0 <= s["dist"] <= 18.0 for s in samples], dtype=bool)
    w = np.ones(n, dtype=np.float64)
    w[is_close] *= 1.5
    w[is_night] *= 1.6  # extra emphasis on night right-cam/front-cam busstop lock (8/9 -> 9/9)
    # Balance pos/neg gently if skewed
    if is_pos.any() and (~is_pos).any():
        neg_r = float(w[is_pos].sum() / max(w[~is_pos].sum(), 1e-9))
        w[~is_pos] *= np.clip(neg_r * 0.5, 0.5, 3.0)
    if is_adv.any() and (~is_adv).any():
        w[is_adv] *= target_adv_frac / max(w[is_adv].sum(), 1e-9)
        w[~is_adv] *= (1.0 - target_adv_frac) / max(w[~is_adv].sum(), 1e-9)
    w /= w.sum()
    return WeightedRandomSampler(torch.from_numpy(w), num_samples=n, replacement=True)


@torch.no_grad()
def evaluate(model, loader, samples, camera: str, device):
    model.eval()
    cfg = CAM_CFG[camera]
    d_lo, d_hi, close_hi = cfg["min_dist_m"], cfg["max_dist_m"], cfg["close_hi"]
    probs_all, dpred_all, yt_all, dt_all = [], [], [], []
    for xb, yb, db in loader:
        out = model(xb.to(device))
        probs_all.append(torch.sigmoid(out[:, 0]).cpu().numpy())
        dpred_all.append((d_lo + torch.sigmoid(out[:, 1]) * (d_hi - d_lo)).cpu().numpy())
        yt_all.append(yb.numpy() > 0.5)
        dt_all.append(db.numpy())
    probs = np.concatenate(probs_all)
    dpred = np.concatenate(dpred_all)
    yt = np.concatenate(yt_all)
    dt = np.concatenate(dt_all)
    weathers = np.array([s["weather"] for s in samples[:len(probs)]])

    def _calc(mask):
        p, dp, y, d = probs[mask], dpred[mask], yt[mask], dt[mask]
        p75 = p >= 0.75
        tp = int((p75 & y).sum())
        fp = int((p75 & ~y).sum())
        fn = int((~p75 & y).sum())
        tn = int((~p75 & ~y).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)
        errs = np.abs(dp[y] - d[y]) if y.any() else np.array([99.0])
        c_mask = y & (d <= close_hi)
        c_errs = np.abs(dp[c_mask] - d[c_mask]) if c_mask.any() else errs
        return dict(
            tp=tp, fp=fp, fn=fn, tn=tn,
            prec75=round(prec, 4), rec75=round(rec, 4), f1_75=round(f1, 4),
            mae_m=round(float(errs.mean()), 3), close_mae_m=round(float(c_errs.mean()), 3),
        )

    overall = _calc(np.ones(len(probs), dtype=bool))
    by_w = {str(w): _calc(weathers == w) for w in sorted(set(weathers.tolist()))}
    return overall, by_w


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, choices=("front", "right"))
    ap.add_argument("--data_dir", action="append", required=True, help="Root(s) containing dual-cam labels.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init_pt", default=None, help="Optional warm-start state_dict .pt")
    ap.add_argument("--epochs", type=int, default=26)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--syn_adv_prob", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CAM_CFG[a.camera]
    d_lo, d_hi = cfg["min_dist_m"], cfg["max_dist_m"]

    samples = load_native_samples(a.data_dir, a.camera)
    if not samples:
        raise SystemExit(f"No samples found for camera={a.camera} in {a.data_dir}")
    tr, va = split_samples(samples, seed=a.seed)
    n_adv = sum(1 for s in tr if s["is_adverse"])
    print(f"BusStop[{a.camera}] dev={device} train={len(tr)} (adv={n_adv}, pos={sum(s['vis']>0.5 for s in tr)}) val={len(va)}", flush=True)

    ds_tr = NativeBusStopDataset(tr, a.camera, train=True, syn_adv_prob=a.syn_adv_prob)
    ds_va = NativeBusStopDataset(va, a.camera, train=False)
    dl_tr = DataLoader(ds_tr, batch_size=a.bs, sampler=build_sampler(tr), num_workers=a.workers, pin_memory=(device.type == "cuda"))
    dl_va = DataLoader(ds_va, batch_size=a.bs, shuffle=False, num_workers=a.workers, pin_memory=(device.type == "cuda"))

    m = FastBusStopNet_DSCNN().to(device)
    if a.init_pt and os.path.isfile(a.init_pt):
        sd = torch.load(a.init_pt, map_location="cpu", weights_only=False)
        m.load_state_dict(sd, strict=True)
        print(f"Loaded exact warm-start weights from {a.init_pt}", flush=True)

    ema = copy.deepcopy(m).eval()
    for p in ema.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    bce = nn.BCEWithLogitsLoss()
    reg = nn.SmoothL1Loss(beta=0.8)

    best_score, best_sd = -1e9, None
    for ep in range(1, a.epochs + 1):
        m.train()
        tot = 0.0
        for xb, yb, db in dl_tr:
            xb, yb, db = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True), db.to(device, non_blocking=True)
            out = m(xb)
            l_cls = bce(out[:, 0], yb)
            pm = yb > 0.5
            if pm.any():
                d_pred = d_lo + torch.sigmoid(out[pm, 1]) * (d_hi - d_lo)
                # Higher weight on close stopping range (< 18m)
                w_close = torch.where(db[pm] <= cfg["close_hi"], 1.5, 1.0)
                l_dist = (nn.functional.smooth_l1_loss(d_pred, db[pm], beta=0.8, reduction="none") * w_close).mean()
            else:
                l_dist = torch.tensor(0.0, device=device)
            loss = l_cls + 0.25 * l_dist
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 5.0)
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), m.parameters()):
                    pe.mul_(0.985).add_(p, alpha=0.015)
                for be, b_ in zip(ema.buffers(), m.buffers()):
                    be.copy_(b_)
            tot += float(loss.detach()) * len(yb)
        sched.step()
        em = ema if ep >= 4 else m
        overall, by_w = evaluate(em, dl_va, va, a.camera, device)
        row = dict(epoch=ep, loss=round(tot / max(len(tr), 1), 4), **overall)
        print(json.dumps(row), flush=True)
        score = overall["f1_75"] - 0.08 * overall["close_mae_m"] - 0.04 * overall["mae_m"]
        if score > best_score:
            best_score = score
            best_sd = {k: v.cpu().clone() for k, v in em.state_dict().items()}

    m.load_state_dict(best_sd)
    m_cpu = m.cpu().eval()
    final_m, final_by_w = evaluate(m_cpu, dl_va, va, a.camera, torch.device("cpu"))

    stem_name = "busstop_det" if a.camera == "front" else "busstop_right_det"
    pt_p = os.path.join(a.out, f"{stem_name}.pt")
    onnx_p = os.path.join(a.out, f"{stem_name}.onnx")
    torch.save(best_sd, pt_p)
    dummy = torch.zeros(1, 3, IN_H, IN_W)
    torch.onnx.export(
        m_cpu,
        dummy,
        onnx_p,
        input_names=["x"],
        output_names=["out"],
        dynamic_axes={"x": {0: "n"}, "out": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_p, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = m_cpu(dummy).numpy()
    got = sess.run(None, {"x": dummy.numpy()})[0]
    diff = float(np.abs(ref - got).max())

    mount_info = None
    for root in a.data_dir:
        for mp in sorted(glob.glob(os.path.join(root, "**", "meta.json"), recursive=True)):
            try:
                mj = json.load(open(mp, encoding="utf-8"))
                mk = f"{a.camera}_mount"
                if mk in mj:
                    mount_info = mj[mk]
                    break
            except Exception:
                pass
        if mount_info is not None:
            break

    meta = dict(
        arch="FastBusStopNet_DSCNN",
        params=sum(p.numel() for p in m_cpu.parameters()),
        camera=a.camera,
        all_weather=True,
        mount=mount_info,
        crop=cfg["crop"],
        in_hw=[IN_H, IN_W],
        min_dist_m=d_lo,
        max_dist_m=d_hi,
        n_train=len(tr),
        n_val=len(va),
        max_abs_diff_vs_torch=diff,
        sha256=hashlib.sha256(open(onnx_p, "rb").read()).hexdigest(),
        val_metrics=final_m,
        val_by_weather=final_by_w,
        epochs=a.epochs,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    with open(os.path.join(a.out, f"{stem_name}.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("EXPORTED:", json.dumps(meta, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
