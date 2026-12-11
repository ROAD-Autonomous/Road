"""Unified Multi-Task Command-Conditioned Waypoint + Lateral Head Trainer & ONNX Exporter.

Single shared visual backbone ->
  1. Command-conditioned 8-step future waypoints (mu: Nx8x2, b: Nx8x2) via speed_head + stop_input
  2. Ego-lane lateral pose (lat_mu: Nx3 [e, psi, W], lat_b: Nx3) replacing separate lathead ONNX
  3. Auxiliary speed prediction (v_hat) for CIL representation regularization

Designed for:
  - Fast CPU inference (supports resnet18, mobilenet_v3_large, regnet_y_400mf)
  - Strong cross-town generalization via domain-randomization photometric/shadow/pitch augmentation
  - Sharp cornering & off-center recovery via horizon & sample weighting + EMA weights

Usage:
  python -m train.wp.train_unified INDEX.json --out runs/wp_unified_r18 --arch resnet18 --pretrained --epochs 25
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

from road_vision.perception.lathead import SPEC_DEFAULT, preprocess
from train.lathead import dataset as LD

CMDS = ("L", "S", "R")
DT_WP, K, STOP_V = 0.5, 8, 0.3

WP_SCALE = 10.0
SP_BETA = 5.0
V_SCALE = 10.0
LAT_SCALE = (1.0, 0.2, 2.0)  # normalisation scales for (e m, psi rad, W m)
H2 = 3  # t + 2.0 s waypoint index


def _build_backbone(arch, pretrained, input_hw):
    if arch == "resnet18":
        w = "IMAGENET1K_V1" if pretrained else None
        m = torchvision.models.resnet18(weights=w)
        feat = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1, m.layer2, m.layer3, m.layer4)
    elif arch == "mobilenet_v3_large":
        w = "IMAGENET1K_V2" if pretrained else None
        m = torchvision.models.mobilenet_v3_large(weights=w)
        feat = m.features
    elif arch == "regnet_y_400mf":
        w = "IMAGENET1K_V2" if pretrained else None
        m = torchvision.models.regnet_y_400mf(weights=w)
        feat = nn.Sequential(m.stem, m.trunk_output)
    else:
        raise ValueError(f"unsupported arch {arch!r}")
    with torch.no_grad():
        dummy = torch.zeros(1, 3, int(input_hw[0]), int(input_hw[1]))
        out = feat(dummy)
        _, c, fh, fw = out.shape
    return feat, int(c), int(fh), int(fw)


class WPUnified(nn.Module):
    """Unified command-conditioned waypoint + lateral pose network."""

    def __init__(self, arch="resnet18", input_hw=(72, 224), pretrained=False, k=K, n_cmd=len(CMDS), hidden=256):
        super().__init__()
        self.arch = arch
        self.input_hw = tuple(int(x) for x in input_hw)
        self.k = int(k)
        self.n_cmd = int(n_cmd)
        self.f, c, fh, fw = _build_backbone(arch, pretrained, self.input_hw)
        self.red = nn.Sequential(
            nn.Conv2d(c, 32, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * fh * fw, hidden),
            nn.ReLU(inplace=True),
        )
        self.v_in = nn.Sequential(nn.Linear(3, 32), nn.ReLU(inplace=True))
        self.br = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden + 32, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 4 * self.k))
            for _ in range(self.n_cmd)
        )
        self.lat_head = nn.Sequential(
            nn.Linear(hidden, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6),  # [e, psi, W, b_e, b_psi, b_W]
        )
        self.v_aux = nn.Linear(hidden, 1)
        self.register_buffer("lat_s", torch.tensor(LAT_SCALE, dtype=torch.float32), persistent=False)

    def forward(self, img, v, cmd_onehot, t_stop):
        z = self.red(self.f(img))
        sv = torch.stack([v / V_SCALE, (v < STOP_V).float(), t_stop / 10.0], dim=1)
        zz = torch.cat([z, self.v_in(sv)], dim=1)
        o = torch.stack([b(zz) for b in self.br], dim=1)
        o = (o * cmd_onehot[:, :, None]).sum(dim=1).view(-1, self.k, 4)

        vt = v[:, None].to(o.dtype) * DT_WP
        dd = nn.functional.softplus(SP_BETA * (vt + o[..., 0] * 5.0)) / SP_BETA
        th = o[..., 1]
        mu = torch.stack([torch.cumsum(dd * torch.cos(th), dim=1), torch.cumsum(dd * torch.sin(th), dim=1)], dim=-1)
        b = (nn.functional.softplus(o[..., 2:]) + 1e-3) * WP_SCALE

        lo = self.lat_head(z)
        lat_s = self.lat_s.to(lo.dtype)
        lat_mu = lo[:, :3] * lat_s
        lat_b = (nn.functional.softplus(lo[:, 3:]) + 1e-2) * lat_s
        v_hat = self.v_aux(z)[:, 0] * V_SCALE
        return mu, b, lat_mu, lat_b, v_hat


class ExportUnified(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, img, v, cmd, t_stop):
        mu, b, lat_mu, lat_b, _ = self.net(img, v, cmd, t_stop)
        return mu, b, lat_mu, lat_b


def augment_image(img_bgr, rng):
    """Cross-town photometric + shadow + blur domain randomization (no horizontal flip!)."""
    out = img_bgr.astype(np.float32)
    # 1. Brightness, contrast, and per-channel color gain
    alpha = rng.uniform(0.68, 1.32)
    beta = rng.uniform(-22.0, 22.0, size=(1, 1, 3)).astype(np.float32)
    cgain = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
    out = np.clip(out * alpha * cgain + beta, 0.0, 255.0)

    # 2. Gamma shift (45%)
    if rng.random() < 0.45:
        gamma = rng.uniform(0.75, 1.30)
        out = 255.0 * np.power(out / 255.0, gamma)

    # 3. HSV hue/saturation shift (50%) - road asphalt & vegetation invariance across CARLA towns
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.50:
        hsv = cv2.cvtColor(out_u8, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-8.0, 8.0)) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.65, 1.35), 0.0, 255.0)
        out_u8 = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 4. Random synthetic tree/building shadow polygon across lower half (40%)
    if rng.random() < 0.40:
        h, w = out_u8.shape[:2]
        x1, x2 = int(rng.integers(0, w)), int(rng.integers(0, w))
        y1, y2 = int(rng.integers(int(0.35 * h), h)), int(rng.integers(int(0.45 * h), h))
        pts = np.array([[x1, y1], [x2, y1], [int(rng.integers(0, w)), y2], [int(rng.integers(0, w)), y2]], np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        shade = rng.uniform(0.48, 0.80)
        out_f = out_u8.astype(np.float32)
        out_f[mask > 0] *= shade
        out_u8 = np.clip(out_f, 0, 255).astype(np.uint8)

    # 5. Occasional blur or sensor noise (25%)
    if rng.random() < 0.25:
        out_u8 = cv2.GaussianBlur(out_u8, (3, 3), 0)
    return out_u8


class UnifiedDataset(torch.utils.data.Dataset):
    def __init__(self, frames, spec, aug=False):
        self.frames = frames
        self.spec = dict(spec)
        self.aug = bool(aug)
        self.weights = np.array([self._sample_weight(f) for f in frames], dtype=np.float32)

    @staticmethod
    def _sample_weight(f):
        w = 1.0
        wp = np.asarray(f["wp"], float)
        y2 = float(wp[3, 1]) if np.isfinite(wp[3, 1]) else 0.0
        if abs(y2) > 1.5 or int(f["cmd"]) != 1:
            w += 1.2
        if abs(y2) > 3.5:
            w += 0.8
        e = f.get("e")
        if e is not None and np.isfinite(e) and abs(float(e)) > 0.5:
            w += 1.5
        if e is not None and np.isfinite(e) and abs(float(e)) > 1.2:
            w += 1.0
        return w

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        fr = self.frames[i]
        img = cv2.imread(fr["path"])
        if img is None:
            raise FileNotFoundError(fr["path"])
        spec = self.spec
        if self.aug:
            rng = np.random.default_rng()
            img = augment_image(img, rng)
            if rng.random() < 0.50:
                spec = dict(self.spec, crop_top=float(np.clip(self.spec["crop_top"] + rng.uniform(-0.015, 0.015), 0.40, 0.50)))
        x = torch.from_numpy(preprocess(img, spec))
        e = float(fr["e"]) if fr.get("e") is not None and np.isfinite(fr["e"]) else float("nan")
        psi = float(fr["psi"]) if fr.get("psi") is not None and np.isfinite(fr["psi"]) else float("nan")
        W = float(fr["W"]) if fr.get("W") is not None and np.isfinite(fr["W"]) else float("nan")
        lat_y = torch.tensor([e, psi, W], dtype=torch.float32)
        return (
            x,
            torch.tensor(float(fr["v"]), dtype=torch.float32),
            torch.tensor(int(fr["cmd"]), dtype=torch.long),
            torch.tensor(np.asarray(fr["wp"], np.float32)),
            torch.tensor(float(fr.get("t_stop") or 0.0), dtype=torch.float32),
            lat_y,
            torch.tensor(float(self.weights[i]), dtype=torch.float32),
        )


HORIZON_W = torch.tensor([1.6, 1.5, 1.4, 1.3, 1.0, 0.9, 0.8, 0.7], dtype=torch.float32)


def unified_loss(mu, b, lat_mu, lat_b, v_hat, y_wp, y_lat, v, sw, w_lat=0.35, w_v=0.10):
    hw = HORIZON_W.to(mu.device)[None, :, None]
    m_wp = ~torch.isnan(y_wp)
    yy = torch.where(m_wp, y_wp, mu.detach())
    l_wp = (torch.abs(yy - mu) / b + torch.log(b / WP_SCALE)) * m_wp * hw * sw[:, None, None]
    denom_wp = (m_wp * hw * sw[:, None, None]).sum().clamp(min=1.0)
    loss_wp = l_wp.sum() / denom_wp

    ls = torch.tensor(LAT_SCALE, device=lat_mu.device, dtype=lat_mu.dtype)[None, :]
    m_lat = ~torch.isnan(y_lat)
    yl = torch.where(m_lat, y_lat, lat_mu.detach())
    l_lat = (torch.abs(yl - lat_mu) / lat_b + torch.log(lat_b / ls)) * m_lat * sw[:, None]
    denom_lat = (m_lat * sw[:, None]).sum().clamp(min=1.0)
    loss_lat = l_lat.sum() / denom_lat

    loss_v = torch.abs(v_hat - v).mean() / V_SCALE
    return loss_wp + w_lat * loss_lat + w_v * loss_v


def split_frames(frames, val_frac, seed, split_file=None):
    runs = sorted({f["run"] for f in frames})
    if split_file and os.path.isfile(split_file):
        sf = json.load(open(split_file))
        val_set = set(sf.get("val", []))
        test_set = set(sf.get("test", []))
        return dict(
            train=[r for r in runs if r not in val_set and r not in test_set],
            val=[r for r in runs if r in val_set],
            test=[r for r in runs if r in test_set],
        )
    # Keep route_ppt runs as test only if present alongside route9; otherwise split all runs by segment
    sp = LD.split_runs(runs, key="segment", val=val_frac, test=0.0, seed=seed)
    return dict(train=sp["train"], val=sp["val"], test=[])


@torch.no_grad()
def evaluate_loader(net, loader, dev, amp):
    net.eval()
    P, LP, Y, LY, V = [], [], [], [], []
    for x, v, c, y, ts, ly, _ in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            mu, _, lmu, _, _ = net(x.to(dev), v.to(dev), nn.functional.one_hot(c.to(dev), len(CMDS)).float(), ts.to(dev))
        P.append(mu.float().cpu().numpy())
        LP.append(lmu.float().cpu().numpy())
        Y.append(y.numpy())
        LY.append(ly.numpy())
        V.append(v.numpy())
    if not P:
        return {}
    P, LP, Y, LY, V = np.concatenate(P), np.concatenate(LP), np.concatenate(Y), np.concatenate(LY), np.concatenate(V)
    m2 = np.isfinite(Y[:, H2]).all(-1)
    e2 = np.hypot(*(P[m2, H2] - Y[m2, H2]).T)
    mv = m2 & (V > 0.5)
    e2m = np.hypot(*(P[mv, H2] - Y[mv, H2]).T) if mv.any() else e2
    turn = mv & (np.abs(Y[:, H2, 1]) > 1.5)
    e2t = np.hypot(*(P[turn, H2] - Y[turn, H2]).T) if turn.any() else e2m
    me = np.isfinite(LY[:, 0])
    mp = np.isfinite(LY[:, 1])
    lat_e_mae = float(np.abs(LP[me, 0] - LY[me, 0]).mean()) if me.any() else None
    lat_psi_mae = float(np.abs(LP[mp, 1] - LY[mp, 1]).mean()) if mp.any() else None
    return dict(
        val_fde2_med=round(float(np.median(e2)), 3),
        val_fde2_p90=round(float(np.percentile(e2, 90)), 3),
        val_mv_fde2_med=round(float(np.median(e2m)), 3),
        val_mv_fde2_p90=round(float(np.percentile(e2m, 90)), 3),
        val_turn_fde2_med=round(float(np.median(e2t)), 3),
        val_lat_e_mae=round(lat_e_mae, 3) if lat_e_mae is not None else None,
        val_lat_psi_deg=round(math.degrees(lat_psi_mae), 2) if lat_psi_mae is not None else None,
    )


def export_onnx(net, spec, out_onnx, extra_meta):
    net = copy.deepcopy(net).cpu().eval()
    ex = ExportUnified(net).eval()
    H, W = int(spec["input_hw"][0]), int(spec["input_hw"][1])
    args = (torch.randn(1, 3, H, W), torch.tensor([5.0]), torch.eye(3)[[0]], torch.zeros(1))
    outs = ["mu", "b", "lat_mu", "lat_b"]
    torch.onnx.export(
        ex,
        args,
        out_onnx,
        input_names=["img", "v", "cmd", "t_stop"],
        output_names=outs,
        dynamic_axes={k: {0: "n"} for k in ["img", "v", "cmd", "t_stop"] + outs},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort
    sess = ort.InferenceSession(out_onnx, providers=["CPUExecutionProvider"])
    with torch.no_grad():
        ref = [t.numpy() for t in ex(*args)]
    got = sess.run(None, dict(img=args[0].numpy(), v=args[1].numpy(), cmd=args[2].numpy(), t_stop=args[3].numpy()))
    diff = max(float(np.abs(r - g).max()) for r, g in zip(ref, got))
    meta = dict(
        onnx=os.path.abspath(out_onnx),
        sha256=hashlib.sha256(open(out_onnx, "rb").read()).hexdigest(),
        bytes=os.path.getsize(out_onnx),
        max_abs_diff_vs_torch=diff,
        outputs=outs,
        inputs=["img", "v", "cmd", "t_stop"],
        spec=spec,
        stop_input=True,
        speed_head=True,
        unified_lat=True,
        **extra_meta,
    )
    json.dump(meta, open(os.path.splitext(out_onnx)[0] + ".json", "w"), indent=1)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("index", help="Path to index.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="resnet18", choices=("resnet18", "mobilenet_v3_large", "regnet_y_400mf"))
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--val", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--onnx_name", default="wp_unified.onnx")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"

    raw = json.load(open(a.index))["rec"]
    frames = [f for f in raw if np.isfinite(np.asarray(f["wp"], float)).all(-1).any()]
    sp = split_frames(frames, a.val, a.seed, a.split_file)
    by = {k: set(v) for k, v in sp.items()}
    tr = [f for i, f in enumerate([f for f in frames if f["run"] in by["train"]]) if i % a.every == 0]
    va = [f for i, f in enumerate([f for f in frames if f["run"] in by["val"]]) if i % max(1, a.every) == 0]
    spec = dict(SPEC_DEFAULT)
    json.dump(dict(sp, arch=a.arch, seed=a.seed, every=a.every, n_train=len(tr), n_val=len(va)),
              open(os.path.join(a.out, "split.json"), "w"), indent=1)
    print(f"arch={a.arch} dev={dev} runs={len(sp['train'])}/{len(sp['val'])} frames={len(tr)}/{len(va)}", flush=True)

    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    L_tr = torch.utils.data.DataLoader(UnifiedDataset(tr, spec, aug=True), a.bs, shuffle=True, drop_last=True, **kw)
    L_va = torch.utils.data.DataLoader(UnifiedDataset(va, spec, aug=False), a.bs, **kw)

    net = WPUnified(a.arch, spec["input_hw"], pretrained=a.pretrained).to(dev)
    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(1, a.epochs * len(L_tr)), pct_start=0.1)

    best = None
    hist = open(os.path.join(a.out, "history.jsonl"), "w")
    for ep in range(a.epochs):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, v, c, y, ts, ly, sw in L_tr:
            x = x.to(dev, non_blocking=True)
            v = v.to(dev, non_blocking=True)
            c = c.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            ts = ts.to(dev, non_blocking=True)
            ly = ly.to(dev, non_blocking=True)
            sw = sw.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                mu, b, lmu, lb, vh = net(x, v, nn.functional.one_hot(c, len(CMDS)).float(), ts)
            loss = unified_loss(mu.float(), b.float(), lmu.float(), lb.float(), vh.float(), y, ly, v, sw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                d = a.ema
                for pe, p in zip(ema_net.parameters(), net.parameters()):
                    pe.mul_(d).add_(p, alpha=1.0 - d)
                for be, b_ in zip(ema_net.buffers(), net.buffers()):
                    be.copy_(b_)
            tot += float(loss.detach()) * len(x)
            n += len(x)

        eval_model = ema_net if ep >= 3 else net
        val_m = evaluate_loader(eval_model, L_va, dev, amp)
        rec = dict(epoch=ep + 1, loss=round(tot / max(n, 1), 4), **val_m, s=round(time.time() - t0, 1))
        hist.write(json.dumps(rec) + "\n")
        hist.flush()
        print(json.dumps(rec), flush=True)

        score = float(rec["val_mv_fde2_med"]) + 0.25 * float(rec["val_turn_fde2_med"]) + 0.5 * float(rec["val_lat_e_mae"] or 0.0)
        if best is None or score < best:
            best = score
            torch.save(dict(state=eval_model.state_dict(), arch=a.arch, spec=spec, epoch=ep + 1, val=rec, score=round(score, 4)),
                       os.path.join(a.out, "best.pt"))
    hist.close()

    ck = torch.load(os.path.join(a.out, "best.pt"), map_location="cpu")
    net.load_state_dict(ck["state"])
    out_onnx = os.path.join(a.out, a.onnx_name)
    meta = export_onnx(net, spec, out_onnx, dict(arch=a.arch, epoch=ck["epoch"], val=ck["val"], seed=a.seed))
    print("EXPORTED:", json.dumps(meta, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
