"""Train a lightweight vision-only bus-stop detector & range estimator (models/busstop_det.onnx).

Input: right/center-right front-camera crop (y: 60..340, x: 240..640) resized to 128x192 (H x W), RGB / 255.0, NCHW.
Output: 2 floats [logit_vis, dist_norm] where prob = sigmoid(logit_vis) and dist_m = sigmoid(dist_norm) * 60.0.
Training targets come exclusively from CARLA harness recordings (busstops.jsonl) on DGX Spark; never used in road_vision/.
"""
import argparse
import fnmatch
import glob
import json
import os
import time
import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small


CROP_Y0, CROP_Y1 = 60, 340
CROP_X0, CROP_X1 = 240, 640
IN_H, IN_W = 128, 192
MAX_DIST_M = 60.0


def crop_preprocess(img_bgr, dx=0, dy=0):
    H, W = img_bgr.shape[:2]
    y0 = max(0, min(H - (CROP_Y1 - CROP_Y0), CROP_Y0 + dy))
    y1 = min(H, y0 + (CROP_Y1 - CROP_Y0))
    x0 = max(0, min(W - (CROP_X1 - CROP_X0), CROP_X0 + dx))
    x1 = min(W, x0 + (CROP_X1 - CROP_X0))
    crop = img_bgr[y0:y1, x0:x1]
    rz = cv2.resize(crop, (IN_W, IN_H), interpolation=cv2.INTER_AREA)
    return rz


class BusStopDataset(Dataset):
    def __init__(self, samples, train=False, seed=0):
        self.samples = samples
        self.train = train
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_p, y_vis, y_dist = self.samples[idx]
        im = cv2.imread(img_p)
        if im is None:
            raise FileNotFoundError(img_p)
        dx = int(self.rng.integers(-12, 13)) if self.train else 0
        dy = int(self.rng.integers(-8, 9)) if self.train else 0
        crop_u8 = crop_preprocess(im, dx=dx, dy=dy)
        if self.train:
            from train.weather_aug import augment_allweather_bgr, infer_is_adverse
            crop_u8 = augment_allweather_bgr(crop_u8, self.rng, is_already_adverse=infer_is_adverse(img_p))
        crop = crop_u8.astype(np.float32)
        x = (crop[..., ::-1].copy().transpose(2, 0, 1)) / 255.0
        return torch.from_numpy(x), torch.tensor(y_vis, dtype=torch.float32), torch.tensor(y_dist, dtype=torch.float32)


def load_samples(data_root, val_pat="*cloudy*", stops_dirs=()):
    import csv

    files = sorted(glob.glob(os.path.join(data_root, "**", "busstops.jsonl"), recursive=True))
    if not files and not stops_dirs:
        raise SystemExit(f"No busstops.jsonl found under {data_root}")
    train_s, val_s = [], []
    for f in files:
        rdir = os.path.dirname(f)
        norm_p = rdir.replace("\\", "/")
        is_val = fnmatch.fnmatch(norm_p, f"*{val_pat.strip('*')}*") if val_pat else False
        dst = val_s if is_val else train_s
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                img_p = os.path.join(rdir, "rgb", f"{int(row['n']):06d}.jpg")
                if not os.path.isfile(img_p):
                    continue
                stops = [s for s in row.get("stops", []) if 3.5 <= float(s.get("gt_route_d", -1.0)) <= 55.0]
                if stops:
                    near = min(stops, key=lambda s: float(s["gt_route_d"]))
                    dst.append((img_p, 1.0, float(near["gt_route_d"])))
                else:
                    dst.append((img_p, 0.0, 0.0))
    for sdir in stops_dirs or ():
        csv_p = os.path.join(sdir, "stops_frames.csv")
        if not os.path.isfile(csv_p):
            raise FileNotFoundError(f"stops_frames.csv not found in {sdir}")
        with open(csv_p, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                gt = float(row.get("gt_dist_m", -1.0))
                if gt < 0.0 or not (4.0 <= gt <= 45.0):
                    continue
                img_p = os.path.join(sdir, row["file"])
                if os.path.isfile(img_p):
                    train_s.append((img_p, 1.0, gt))
    if not val_s and len(train_s) > 20:
        # Fallback deterministic split if no cloudy run present
        val_s = [s for i, s in enumerate(train_s) if i % 5 == 0]
        train_s = [s for i, s in enumerate(train_s) if i % 5 != 0]
    return train_s, val_s


def build_model():
    m = mobilenet_v3_small(weights=None)
    in_f = m.classifier[-1].in_features
    m.classifier[-1] = nn.Linear(in_f, 2)
    return m


def evaluate(model, loader, device):
    model.eval()
    tp = fp = fn = tn = 0
    tp75 = fp75 = fn75 = 0
    abs_errs = []
    with torch.no_grad():
        for xb, yb, db in loader:
            xb = xb.to(device)
            out = model(xb)
            probs = torch.sigmoid(out[:, 0]).cpu().numpy()
            d_pred = (torch.sigmoid(out[:, 1]) * MAX_DIST_M).cpu().numpy()
            yt = yb.numpy() > 0.5
            dt = db.numpy()
            for p, dp, y_pos, d_gt in zip(probs, d_pred, yt, dt):
                p5 = p >= 0.5
                if p5 and y_pos:
                    tp += 1
                elif p5 and not y_pos:
                    fp += 1
                elif not p5 and y_pos:
                    fn += 1
                else:
                    tn += 1
                p75 = p >= 0.75
                if p75 and y_pos:
                    tp75 += 1
                elif p75 and not y_pos:
                    fp75 += 1
                elif not p75 and y_pos:
                    fn75 += 1
                if y_pos:
                    abs_errs.append(abs(float(dp) - float(d_gt)))
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    prec75 = tp75 / max(tp75 + fp75, 1)
    rec75 = tp75 / max(tp75 + fn75, 1)
    f1_75 = 2 * prec75 * rec75 / max(prec75 + rec75, 1e-6)
    mae = float(np.mean(abs_errs)) if abs_errs else 99.0
    return dict(
        tp=tp, fp=fp, fn=fn, tn=tn,
        prec=round(prec, 4), rec=round(rec, 4), f1=round(f1, 4),
        prec75=round(prec75, 4), rec75=round(rec75, 4), f1_75=round(f1_75, 4),
        mae_m=round(mae, 3),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--stops_dir", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--val_pat", default="*cloudy*")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_s, val_s = load_samples(a.data, a.val_pat, stops_dirs=a.stops_dir)
    n_pos = sum(1 for s in train_s if s[1] > 0.5)
    n_neg = len(train_s) - n_pos
    print(f"Loaded train={len(train_s)} (pos={n_pos}, neg={n_neg}), val={len(val_s)}", flush=True)

    dl_tr = DataLoader(BusStopDataset(train_s, train=True, seed=a.seed), batch_size=a.bs, shuffle=True, num_workers=2)
    dl_va = DataLoader(BusStopDataset(val_s, train=False), batch_size=a.bs, shuffle=False, num_workers=2)

    m = build_model().to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    pos_w = torch.tensor([min(5.0, max(1.0, n_neg / max(n_pos, 1)))], device=device)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    reg_loss = nn.SmoothL1Loss(beta=1.5)

    best_score, best_sd = -1e9, None
    hist = []
    for ep in range(1, a.epochs + 1):
        m.train()
        tot = 0.0
        for xb, yb, db in dl_tr:
            xb, yb, db = xb.to(device), yb.to(device), db.to(device)
            out = m(xb)
            l_cls = bce(out[:, 0], yb)
            pos_mask = yb > 0.5
            if pos_mask.any():
                d_pred = torch.sigmoid(out[pos_mask, 1]) * MAX_DIST_M
                l_dist = reg_loss(d_pred, db[pos_mask])
            else:
                l_dist = torch.tensor(0.0, device=device)
            loss = l_cls + 0.15 * l_dist
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * len(yb)
        sched.step()
        metrics = evaluate(m, dl_va, device)
        row = dict(epoch=ep, loss=round(tot / max(len(train_s), 1), 4), **metrics)
        hist.append(row)
        print(json.dumps(row), flush=True)
        score = metrics["f1"] - 0.03 * metrics["mae_m"]
        if score > best_score:
            best_score = score
            best_sd = {k: v.cpu().clone() for k, v in m.state_dict().items()}

    if best_sd is not None:
        m.load_state_dict(best_sd)
    m_cpu = m.cpu().eval()
    final_m = evaluate(m_cpu, dl_va, torch.device("cpu"))

    os.makedirs(a.out, exist_ok=True)
    onnx_p = os.path.join(a.out, "busstop_det.onnx")
    torch.onnx.export(
        m_cpu,
        torch.zeros(1, 3, IN_H, IN_W),
        onnx_p,
        input_names=["x"],
        output_names=["out"],
        dynamic_axes={"x": {0: "n"}, "out": {0: "n"}},
        opset_version=17,
        dynamo=False,
    )
    meta = dict(
        crop=[CROP_Y0, CROP_Y1, CROP_X0, CROP_X1],
        in_hw=[IN_H, IN_W],
        max_dist_m=MAX_DIST_M,
        n_train=len(train_s),
        n_val=len(val_s),
        val_metrics=final_m,
        epochs=a.epochs,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    with open(os.path.join(a.out, "busstop_det.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(meta, history=hist), fh, indent=1)
    print("FINAL", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
