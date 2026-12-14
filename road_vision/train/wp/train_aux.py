"""V15 All-Weather & Day/Night Unified Multi-Task Waypoint + Lateral + 3-ch AuxSeg Trainer & ONNX Exporter.

Model: WPUnifiedAux (ResNet-18 shared backbone ->)
  1. Command-conditioned 8-step future waypoints: mu (N, 8, 2), b (N, 8, 2) [speed_head + stop_input]
  2. Unified ego-lane lateral pose: lat_mu (N, 3) [e, psi, W], lat_b (N, 3)
  3. 3-ch semantic segmentation aux head: aux_seg (N, 3, 36, 112) sigmoid probs [drivable, lane_line, yellow_center]
     FPN decoder fusing ResNet-18 layer2 (stride 8, 9x28) + layer1 skip (stride 4, 18x56) -> 36x112 (~1.5 ms CPU).

Trained on 50% Clear + 50% Adverse (Rain/Wet/Night) mixed data with exact CARLA 0.9.15 semantic GT (1=Road, 24=RoadLine),
targeted s=170~245m right-turn recovery upweighting, and physics-inspired all-weather/night domain randomization.

ONNX I/O Contract (matched to road_vision/perception/wphead.py):
  Inputs:  img (N,3,72,224), v (N,), cmd (N,3), t_stop (N,)
  Outputs: mu (N,8,2), b (N,8,2), lat_mu (N,3), lat_b (N,3), aux_seg (N,3,36,112)
"""
from __future__ import annotations

import argparse
import copy
import glob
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
from train.weather_aug import (
    apply_photometric_jitter,
    augment_allweather_bgr,
    infer_is_adverse,
    infer_weather_tag,
    is_night_rain_tag,
)
from train.wp import cmd_labels as CL
from train.wp import traj as TJ
from train.wp.dataset import carla_seg_targets

CMDS = ("L", "S", "R")
DT_WP, K, STOP_V = 0.5, 8, 0.3
WP_SCALE = 10.0
SP_BETA = 5.0
V_SCALE = 10.0
LAT_SCALE = (1.0, 0.2, 2.0)
SEG_HW = (36, 112)
SEG_CHANNELS = ["drivable", "lane_line", "yellow_center"]
H2 = 3

# Verified route9 switch_table from m2_waypoint_v3 clear-day detector cues (used to label adverse/night route9 runs)
DEFAULT_ROUTE9_SWITCH_TABLE = {
    (0, 0): 169.7,
    (1, 0): 210.8,
    (2, 0): 295.0,
    (2, 1): 325.9,
    (2, 2): 387.1,
    (3, 0): 579.1,
    (3, 1): 653.6,
    (3, 2): 713.3,
    (5, 0): 1182.9,
    (6, 2): 1502.8,
    (7, 0): 1570.3,
}


def _infer_weather_tag(path_or_run: str) -> str:
    return infer_weather_tag(path_or_run)


def _seg_path_for(rgb_path: str) -> str | None:
    cand = rgb_path.replace("/rgb/", "/seg/").replace("\\rgb\\", "\\seg\\")
    cand = os.path.splitext(cand)[0] + ".png"
    return cand if os.path.isfile(cand) else None


def _enrich_run_W_map(run_dir: str) -> dict[int, float]:
    lp = os.path.join(run_dir, "labels.jsonl")
    if not os.path.isfile(lp):
        return {}
    out = {}
    try:
        with open(lp, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                w_m = r.get("W_m")
                if w_m is not None and math.isfinite(float(w_m)):
                    out[int(r["n"])] = float(w_m)
    except Exception:
        pass
    return out


def reconstruct_extra_roots(extra_roots: list[str], switch_table: dict, repo: str = TJ.REPO) -> list[dict]:
    """Reconstruct frame records from newly recorded CARLA runs (Set A multi-weather/night + Set B recovery)."""
    run_dirs = []
    for root in extra_roots:
        if not os.path.exists(root):
            continue
        for lp in sorted(glob.glob(os.path.join(root, "**", "labels.jsonl"), recursive=True)):
            run_dirs.append(os.path.dirname(lp))
    if not run_dirs:
        return []

    rf_cache, legs_cache = {}, {}
    frames = []
    for d in sorted(set(run_dirs)):
        row = TJ.run_row(d)
        if row not in TJ.ROUTES:
            # Default to route9 if folder/meta indicates route9
            if "route9" in d.lower() or "r9" in d.lower():
                row = "route9"
            else:
                continue
        if row not in rf_cache:
            rf_cache[row] = TJ.route_frame(row, repo)[0]
            legs_cache[row] = TJ.route_legs(row, repo)
        rf = rf_cache[row]
        legs = legs_cache[row]
        labs = TJ.load_labels(d)
        if len(labs) < 5:
            continue
        labs.sort(key=lambda L: L["t"])
        w_map = _enrich_run_W_map(d)
        # Assign commands from the verified route9 switch table (weather-invariant!)
        cmd_of = {}
        for L in labs:
            s = L.get("route_s")
            if s is None:
                continue
            if row == "route9":
                c = CL.cmd_from_table(legs, switch_table, float(s))
            else:
                c = CL.cmd_from_table(legs, {}, float(s))
            if c is not None:
                cmd_of[int(L["n"])] = int(c)
        recs = TJ.reconstruct_run(d, rf, cmd_of)
        # Disambiguate run name with parent weather folder so runs from different weathers stay distinct in splits!
        parent = os.path.basename(os.path.dirname(os.path.normpath(d)))
        base_run = os.path.basename(os.path.normpath(d))
        unique_run = f"{parent}__{base_run}" if parent and parent not in ("data", "incoming", "rec_r34", "rec_r36_rcv") else base_run
        wtag = _infer_weather_tag(d)
        is_adv = infer_is_adverse(d)
        is_night = "night" in d.lower()
        for r in recs:
            fn = int(os.path.splitext(os.path.basename(r["path"]))[0])
            r["run"] = unique_run
            r["W"] = w_map.get(fn)
            r["seg_path"] = _seg_path_for(r["path"])
            r["weather"] = wtag
            r["is_adverse"] = is_adv
            r["is_night"] = is_night
            if os.path.isfile(r["path"]):
                frames.append(r)
    return frames


def load_all_frames(base_index: str | None, extra_roots: list[str], repo: str = TJ.REPO) -> list[dict]:
    """Load base index frames (enriched with W_m & seg_path) + reconstruct any extra CARLA roots, deduplicated by path."""
    frames = []
    seen_paths = set()
    switch_table = dict(DEFAULT_ROUTE9_SWITCH_TABLE)

    if base_index and os.path.isfile(base_index):
        raw_json = json.load(open(base_index, encoding="utf-8"))
        st_raw = raw_json.get("info", {}).get("rec", {}).get("rows", {}).get("route9", {}).get("switch_table")
        if st_raw:
            switch_table = {tuple(int(x) for x in k.split(".")): float(v) for k, v in st_raw.items()}
        w_cache: dict[str, dict[int, float]] = {}
        for f in raw_json.get("rec", []):
            p = os.path.realpath(f["path"])
            if p in seen_paths or not os.path.isfile(p):
                continue
            if not np.isfinite(np.asarray(f["wp"], float)).all(-1).any():
                continue
            rdir = os.path.dirname(os.path.dirname(p))
            if rdir not in w_cache:
                w_cache[rdir] = _enrich_run_W_map(rdir)
            try:
                fn = int(os.path.splitext(os.path.basename(p))[0])
            except ValueError:
                fn = -1
            f = dict(f, path=p)
            if f.get("W") is None:
                f["W"] = w_cache[rdir].get(fn)
            f["seg_path"] = _seg_path_for(p)
            f["weather"] = _infer_weather_tag(p)
            f["is_adverse"] = infer_is_adverse(p)
            f["is_night"] = "night" in p.lower()
            seen_paths.add(p)
            frames.append(f)

    extra = reconstruct_extra_roots(extra_roots, switch_table, repo=repo)
    for f in extra:
        rp = os.path.realpath(f["path"])
        if rp not in seen_paths and np.isfinite(np.asarray(f["wp"], float)).all(-1).any():
            f = dict(f, path=rp)
            seen_paths.add(rp)
            frames.append(f)

    return frames


class WPUnifiedAux(nn.Module):
    """ResNet-18 unified waypoint + lateral pose + 3-ch FPN aux_seg network."""

    def __init__(self, input_hw=(72, 224), pretrained=False, k=K, n_cmd=len(CMDS), hidden=256, seg_ch=3):
        super().__init__()
        self.input_hw = tuple(int(x) for x in input_hw)
        self.k = int(k)
        self.n_cmd = int(n_cmd)
        self.seg_ch = int(seg_ch)

        w = "IMAGENET1K_V1" if pretrained else None
        m = torchvision.models.resnet18(weights=w)
        # Split stages explicitly so FPN aux_seg taps both layer1 (stride 4, 18x56) and layer2 (stride 8, 9x28)
        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3
        self.layer4 = m.layer4

        with torch.no_grad():
            d = torch.zeros(1, 3, self.input_hw[0], self.input_hw[1])
            d4 = self.layer4(self.layer3(self.layer2(self.layer1(self.stem(d)))))
            _, c4, fh, fw = d4.shape

        self.red = nn.Sequential(
            nn.Conv2d(c4, 32, 1),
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

        # Fast FPN aux_seg decoder (~1.5 ms on 4-thread CPU)
        self.seg_p2 = nn.Sequential(
            nn.Conv2d(128, 48, 3, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.seg_p1 = nn.Sequential(
            nn.Conv2d(64, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.seg_fuse = nn.Sequential(
            nn.Conv2d(64, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 24, 3, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, self.seg_ch, 1),
        )

    def forward(self, img, v, cmd_onehot, t_stop):
        x0 = self.stem(img)
        x1 = self.layer1(x0)       # (N, 64, 18, 56)
        x2 = self.layer2(x1)       # (N, 128, 9, 28)
        x4 = self.layer4(self.layer3(x2))
        z = self.red(x4)

        # AuxSeg FPN decoder -> (N, 3, 36, 112)
        p2 = nn.functional.interpolate(self.seg_p2(x2), size=x1.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.seg_p1(x1)
        seg_logits = self.seg_fuse(torch.cat([p2, p1], dim=1))

        # Waypoints (speed_head + stop_input)
        sv = torch.stack([v / V_SCALE, (v < STOP_V).float(), t_stop / 10.0], dim=1)
        zz = torch.cat([z, self.v_in(sv)], dim=1)
        o = torch.stack([b(zz) for b in self.br], dim=1)
        o = (o * cmd_onehot[:, :, None]).sum(dim=1).view(-1, self.k, 4)

        vt = v[:, None].to(o.dtype) * DT_WP
        dd = nn.functional.softplus(SP_BETA * (vt + o[..., 0] * 5.0)) / SP_BETA
        th = o[..., 1]
        mu = torch.stack([torch.cumsum(dd * torch.cos(th), dim=1), torch.cumsum(dd * torch.sin(th), dim=1)], dim=-1)
        b = (nn.functional.softplus(o[..., 2:]) + 1e-3) * WP_SCALE

        # Unified lateral head [e, psi, W] — 0.018 floor prevents lat_b overconfidence collapse (min sd_e ~ 0.025m)
        lo = self.lat_head(z)
        lat_s = self.lat_s.to(lo.dtype)
        lat_mu = lo[:, :3] * lat_s
        lat_b = (nn.functional.softplus(lo[:, 3:]) + 1.8e-2) * lat_s
        v_hat = self.v_aux(z)[:, 0] * V_SCALE
        return mu, b, lat_mu, lat_b, seg_logits, v_hat


class ExportUnifiedAux(nn.Module):
    def __init__(self, net: WPUnifiedAux):
        super().__init__()
        self.net = net

    def forward(self, img, v, cmd, t_stop):
        mu, b, lat_mu, lat_b, seg_logits, _ = self.net(img, v, cmd, t_stop)
        return mu, b, lat_mu, lat_b, torch.sigmoid(seg_logits)


class AllWeatherWPDataset(torch.utils.data.Dataset):
    def __init__(self, frames, spec, aug=False, synthetic_adverse_prob=0.55, v4_recipe=False):
        self.frames = frames
        self.spec = dict(spec)
        self.aug = bool(aug)
        self.synthetic_adverse_prob = float(synthetic_adverse_prob)
        self.v4_recipe = bool(v4_recipe)
        self.loss_weights = np.array([self._loss_weight(f, v4_recipe=self.v4_recipe) for f in frames], dtype=np.float32)

    @staticmethod
    def _loss_weight(f, v4_recipe: bool = False):
        w = 1.0
        vf = float(f.get("v") or 0.0)
        is_mov = vf >= 0.5
        wp = np.asarray(f["wp"], float)
        y2 = float(wp[3, 1]) if np.isfinite(wp[3, 1]) else 0.0
        if is_mov and (abs(y2) > 1.5 or int(f["cmd"]) != 1):
            w += 1.2
        if is_mov and abs(y2) > 3.5:
            w += 0.8
        e = f.get("e")
        wtag = str(f.get("weather", "")).lower()
        is_nr = is_night_rain_tag(wtag)
        is_mrn = "midrain" in wtag and "night" in wtag
        if is_mov and e is not None and np.isfinite(e):
            ef = float(e)
            if abs(ef) > 0.35:
                w += 1.4 if is_nr else 1.0
            if abs(ef) > 0.9:
                w += 1.4 if is_nr else 1.0
            if v4_recipe:
                if 1.25 < abs(ef) <= 2.35:
                    w += 1.6 if is_nr else 1.2
                if ef < -0.90:
                    # Rare right-curb swerve recovery (underrepresented in adverse training runs)
                    w += 2.6 if is_nr else 2.0
        # Extra focus on s=85~255m (covers MidRainyNight s=124m glare/Mini-Cooper, HardRainNight s=156m bend, stop2->s=208m->stop3!)
        s = f.get("s")
        if is_mov and s is not None and np.isfinite(s):
            sf = float(s)
            if 85.0 <= sf <= 255.0:
                w += 2.2 if is_nr else 1.2
            if v4_recipe and (325.0 <= sf <= 375.0):
                # Protect left-lane intersection approach (s=325..375m) against right-lane exit prior drift
                w += 1.5 if is_nr else 0.9
            if v4_recipe and ((630.0 <= sf <= 715.0) or (1730.0 <= sf <= 1865.0)):
                # Track C v4 right-turn exit outer-lane fidelity hotspots (tl_id=17 & tl_id=10 exits)
                w += 1.7 if is_nr else 1.2
                if e is not None and np.isfinite(e) and 0.40 < abs(float(e)) <= 2.25:
                    w += 1.0
        if is_nr and is_mov:
            w += 1.1 if (v4_recipe and is_mrn) else 0.8
        return w

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        fr = self.frames[i]
        img_clean = cv2.imread(fr["path"])
        if img_clean is None:
            raise FileNotFoundError(fr["path"])
        spec = self.spec
        rng = np.random.default_rng() if self.aug else None

        # Keep crop_top aligned between RGB and seg GT!
        if self.aug and rng.random() < 0.45:
            spec = dict(self.spec, crop_top=float(np.clip(self.spec["crop_top"] + rng.uniform(-0.015, 0.015), 0.41, 0.49)))

        # Compute exact CARLA seg GT from ORIGINAL clean RGB + seg PNG BEFORE synthetic weather/night augmentation!
        seg_t, ok_seg, ok_yel = carla_seg_targets(
            fr.get("seg_path"),
            img_clean,
            spec,
            out_hw=SEG_HW,
            is_night=bool(fr.get("is_night", False)),
        )

        img = img_clean
        if self.aug:
            is_adv = bool(fr.get("is_adverse", False))
            wtag = fr.get("weather", "clear")
            if is_adv:
                img = augment_allweather_bgr(img, rng, is_already_adverse=True, weather_tag=wtag)
            else:
                if rng.random() < self.synthetic_adverse_prob:
                    img = augment_allweather_bgr(img, rng, is_already_adverse=False, weather_tag=wtag)
                else:
                    # Mild clear-day photometric jitter to preserve crisp clear-day performance
                    img = apply_photometric_jitter(img, rng, mild=False)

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
            torch.from_numpy(seg_t),
            torch.tensor(float(ok_seg), dtype=torch.float32),
            torch.tensor(float(ok_yel), dtype=torch.float32),
            torch.tensor(float(self.loss_weights[i]), dtype=torch.float32),
        )


def build_balanced_sampler(
    frames: list[dict],
    target_adverse_frac=0.58,
    target_seg_min_frac=0.45,
    max_upsample=8.0,
    v4_recipe: bool = False,
) -> torch.utils.data.WeightedRandomSampler:
    """Balances weather regimes with focus on wet-night recovery, extreme lateral offsets, and right-turn exits."""
    n = len(frames)
    weathers = [str(f.get("weather", "clear")).lower() for f in frames]
    is_adv = np.array([bool(f.get("is_adverse", False)) for f in frames], dtype=bool)
    is_nr = np.array([is_night_rain_tag(wt) for wt in weathers], dtype=bool)
    is_mrn = np.array([("midrain" in wt and "night" in wt) for wt in weathers], dtype=bool)
    is_hrn = is_nr & (~is_mrn)
    is_cn = np.array([("night" in wt) and (not is_night_rain_tag(wt)) for wt in weathers], dtype=bool)
    is_dr = is_adv & (~is_nr) & (~is_cn)
    is_clr = ~is_adv
    has_seg = np.array([bool(f.get("seg_path")) for f in frames], dtype=bool)
    is_mov = np.array([float(f.get("v") or 0.0) >= 0.5 for f in frames], dtype=bool)
    is_s85_255 = np.array([f.get("s") is not None and 85.0 <= float(f["s"]) <= 255.0 for f in frames], dtype=bool)
    is_lt_app = np.array([f.get("s") is not None and 325.0 <= float(f["s"]) <= 375.0 for f in frames], dtype=bool)
    is_rt_exit = np.array(
        [f.get("s") is not None and ((630.0 <= float(f["s"]) <= 715.0) or (1730.0 <= float(f["s"]) <= 1865.0)) for f in frames],
        dtype=bool,
    )
    is_turn_or_rcv = np.array(
        [int(f["cmd"]) != 1 or (f.get("e") is not None and abs(float(f["e"])) > 0.35) for f in frames], dtype=bool
    )
    is_ext_lat = np.array(
        [f.get("e") is not None and np.isfinite(f["e"]) and 1.15 < abs(float(f["e"])) <= 2.35 for f in frames], dtype=bool
    )
    is_neg_lat = np.array(
        [f.get("e") is not None and np.isfinite(f["e"]) and float(f["e"]) < -0.90 for f in frames], dtype=bool
    )

    w = np.ones(n, dtype=np.float64)
    if v4_recipe:
        w[~is_mov] *= 0.55        # prevent 300-frame red-light stops from hijacking lat_head priors
        w[is_turn_or_rcv & is_mov] *= 1.6
        w[is_s85_255 & is_mov] *= 2.0
        w[is_nr & is_s85_255 & is_mov] *= 1.6
        w[is_lt_app & is_mov] *= 1.45   # protect left-lane approach (s=325..375m)
        w[is_rt_exit & is_mov] *= 1.45  # right-turn exit fidelity without overpowering left-lane prior
        w[is_ext_lat & is_mov] *= 1.50  # crush |e|>1.15m underprediction on moving in-bounds frames
        w[is_neg_lat & is_mov] *= 2.30  # upsample rare right-curb swerve (e < -0.9m)
    else:
        w[is_turn_or_rcv] *= 1.6
        w[is_s85_255] *= 2.0
        w[is_nr & is_s85_255] *= 1.6  # extra emphasis on wet-night s=85~255m recovery!

    # Domain budget (v4 splits MidRainyNight and HardRainNight equally while preserving Clear 42% & Day-Rain 14%)
    if v4_recipe:
        buckets = [
            (is_clr, 1.0 - target_adverse_frac),  # 0.42 Clear (zero regression on Clear mv_fde2!)
            (is_dr, 0.14),                        # 0.14 Day-Rain (zero regression on WetNoon/HardRainNoon!)
            (is_cn, 0.10),                        # 0.10 ClearNight
            (is_mrn, 0.19),                       # 0.19 MidRainyNight
            (is_hrn, 0.15),                       # 0.15 HardRainNight
        ]
    else:
        buckets = [
            (is_clr, 1.0 - target_adverse_frac),
            (is_dr, 0.14),
            (is_cn, 0.12),
            (is_nr, 0.32),
        ]
    present = [(m, frac) for m, frac in buckets if m.any()]
    if len(present) >= 2:
        tot_frac = sum(frac for _, frac in present)
        base_sum = float(w.sum())
        for m, frac in present:
            tgt_w = (frac / tot_frac) * base_sum
            cur_w = float(w[m].sum())
            mult = float(np.clip(tgt_w / max(cur_w, 1e-9), 1.0 / max_upsample, max_upsample))
            w[m] *= mult

    if has_seg.any() and (~has_seg).any():
        cur_seg = float(w[has_seg].sum() / w.sum())
        if cur_seg < target_seg_min_frac:
            desired_boost = (target_seg_min_frac / (1.0 - target_seg_min_frac)) * float(w[~has_seg].sum() / max(w[has_seg].sum(), 1e-9))
            w[has_seg] *= float(np.clip(desired_boost, 1.0, max_upsample))

    w = w / w.sum()
    return torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), num_samples=n, replacement=True)


HORIZON_W = torch.tensor([1.6, 1.5, 1.4, 1.3, 1.0, 0.9, 0.8, 0.7], dtype=torch.float32)


def _soft_dice_loss(logits: torch.Tensor, target: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    m = sample_mask[:, None, None]
    inter = (probs * target * m).sum(dim=(1, 2))
    denom = ((probs + target) * m).sum(dim=(1, 2)) + 1.0
    valid = (sample_mask > 0.5) & (target.sum(dim=(1, 2)) > 0.5)
    if not valid.any():
        return torch.tensor(0.0, device=logits.device)
    return (1.0 - (2.0 * inter[valid] + 1.0) / denom[valid]).mean()


def multitask_loss(mu, b, lat_mu, lat_b, seg_logits, v_hat, y_wp, y_lat, y_seg, ok_seg, ok_yel, v, sw, w_lat=0.70, w_seg=0.85, w_v=0.10, v4_recipe=False):
    hw = HORIZON_W.to(mu.device)[None, :, None]
    m_wp = ~torch.isnan(y_wp)
    yy = torch.where(m_wp, y_wp, mu.detach())
    wp_norm = (m_wp * hw * sw[:, None, None]).sum().clamp(min=1.0)
    l_wp_nll = (torch.abs(yy - mu) / b + torch.log(b / WP_SCALE)) * m_wp * hw * sw[:, None, None]
    # Direct Huber term on wp mu prevents hiding curve-cutting errors behind inflated wp_b!
    l_wp_huber = nn.functional.smooth_l1_loss(mu, yy, beta=0.45, reduction="none") * m_wp * hw * sw[:, None, None]
    loss_wp = l_wp_nll.sum() / wp_norm + (0.35 if v4_recipe else 0.25) * (l_wp_huber.sum() / wp_norm)

    # Tail-robust + honestly calibrated lateral pose loss:
    #   1) Direct Huber + quadratic outlier-tail hinge on lat_mu (un-attenuated by lat_b -> crushes +0.5m..1.3m spikes!)
    #   2) Detached-residual Laplace NLL on lat_b (exact conditional E[|y-mu|] calibration without weakening lat_mu gradients!)
    ls = torch.tensor(LAT_SCALE, device=lat_mu.device, dtype=lat_mu.dtype)[None, :]
    m_lat = ~torch.isnan(y_lat)
    yl = torch.where(m_lat, y_lat, lat_mu.detach())
    lat_w = m_lat * sw[:, None]
    lat_norm = lat_w.sum().clamp(min=1.0)
    err_norm = torch.abs(yl - lat_mu) / ls
    l_lat_huber = nn.functional.smooth_l1_loss(lat_mu / ls, yl / ls, beta=(0.10 if v4_recipe else 0.12), reduction="none")
    tail_thr = 0.15 if v4_recipe else 0.20
    tail_w = 1.25 if v4_recipe else 0.85
    l_lat_tail = nn.functional.relu(err_norm - tail_thr).pow(2)
    loss_lat_pt = ((l_lat_huber + tail_w * l_lat_tail) * lat_w).sum() / lat_norm
    res_det = torch.abs(yl - lat_mu.detach()).clamp(min=0.018 * ls)
    l_lat_cal = (res_det / lat_b + torch.log(lat_b / ls)) * lat_w
    loss_lat_cal = l_lat_cal.sum() / lat_norm
    loss_lat = (1.70 if v4_recipe else 1.65) * loss_lat_pt + 0.45 * loss_lat_cal

    loss_v = torch.abs(v_hat - v).mean() / V_SCALE

    # 3-ch AuxSeg BCE + SoftDice
    bce = nn.functional.binary_cross_entropy_with_logits
    n_px = float(y_seg.shape[-2] * y_seg.shape[-1])
    w0 = ok_seg[:, None, None]
    d0 = (ok_seg.sum() * n_px).clamp(min=1.0)
    l_da = (bce(seg_logits[:, 0], y_seg[:, 0], reduction="none") * w0).sum() / d0 + 0.5 * _soft_dice_loss(seg_logits[:, 0], y_seg[:, 0], ok_seg)

    pw_ll = torch.tensor(5.0, device=seg_logits.device)
    l_ll = (bce(seg_logits[:, 1], y_seg[:, 1], reduction="none", pos_weight=pw_ll) * w0).sum() / d0 + 0.7 * _soft_dice_loss(seg_logits[:, 1], y_seg[:, 1], ok_seg)

    ok_y = ok_seg * ok_yel
    wy = ok_y[:, None, None]
    dy = (ok_y.sum() * n_px).clamp(min=1.0)
    pw_yl = torch.tensor(8.0, device=seg_logits.device)
    l_yl = (bce(seg_logits[:, 2], y_seg[:, 2], reduction="none", pos_weight=pw_yl) * wy).sum() / dy + 0.7 * _soft_dice_loss(seg_logits[:, 2], y_seg[:, 2], ok_y)

    loss_seg = (l_da + 0.8 * l_ll + 0.8 * l_yl) if float(ok_seg.sum()) > 0.5 else torch.tensor(0.0, device=mu.device)
    return loss_wp + w_lat * loss_lat + w_seg * loss_seg + w_v * loss_v


def split_runs_stratified(frames: list[dict], split_file: str | None, val_frac=0.14, seed=42):
    """Hold out whole runs across BOTH clear and adverse weathers (respecting m2_route9_holdout when present)."""
    by_run = {}
    for f in frames:
        r = f["run"]
        if r not in by_run:
            by_run[r] = dict(is_adv=bool(f.get("is_adverse")), has_seg=bool(f.get("seg_path")), weather=f.get("weather", "clear"), n=0)
        by_run[r]["n"] += 1
        by_run[r]["has_seg"] |= bool(f.get("seg_path"))

    val_runs, test_runs = set(), set()
    if split_file and os.path.isfile(split_file):
        sf = json.load(open(split_file, encoding="utf-8"))
        val_runs.update(r for r in sf.get("val", []) if r in by_run)
        test_runs.update(r for r in sf.get("test", []) if r in by_run)

    # Also ensure every extra/adverse weather group (and seg-bearing group) has >=1 val run if >=2 runs exist,
    # OR frame-block holdout when only 1 run exists for a weather!
    rem_runs = [r for r in sorted(by_run) if r not in val_runs and r not in test_runs]
    by_weather = {}
    for r in rem_runs:
        by_weather.setdefault(by_run[r]["weather"], []).append(r)

    rng = np.random.default_rng(seed)
    single_run_weathers = []
    for wtag, rlist in sorted(by_weather.items()):
        if wtag == "clear" and val_runs:
            # Make sure clear seg runs have a val slice without starving train of clear seg frames!
            seg_clr = [r for r in rlist if by_run[r]["has_seg"]]
            if seg_clr and not any(by_run[r]["has_seg"] for r in val_runs):
                if len(seg_clr) >= 2:
                    val_runs.add(seg_clr[-1])
                else:
                    single_run_weathers.append(seg_clr[0])
            continue
        if len(rlist) >= 2:
            tot_w = sum(by_run[r]["n"] for r in rlist)
            # NEVER put the main full-lap run (>35% of weather frames) wholly into val!
            small_cands = [r for r in rlist if by_run[r]["n"] <= 0.35 * tot_w]
            big_runs = [r for r in rlist if by_run[r]["n"] > 0.35 * tot_w]
            if small_cands and not big_runs:
                n_val = max(1, int(round(len(small_cands) * val_frac)))
                pick = rng.choice(small_cands, size=min(n_val, len(small_cands) - 1), replace=False).tolist()
                val_runs.update(pick)
            else:
                # Hold out 1 small recovery run ONLY if >=2 small runs exist (never starve training of sole recovery run!),
                # AND hold out 15% contiguous tail of any full-lap run (or sole recovery run).
                if len(small_cands) >= 2:
                    val_runs.add(small_cands[-1])
                elif len(small_cands) == 1:
                    single_run_weathers.append(small_cands[0])
                for br in big_runs:
                    single_run_weathers.append(br)
        elif len(rlist) == 1:
            single_run_weathers.append(rlist[0])

    train_f, val_f = [], []
    # Stagger the 15% contiguous validation block per weather/run so all 5 adverse weathers NEVER hold out
    # the exact same route_s tail (e.g. s=1620..1868m) simultaneously, while keeping every held-out block
    # strictly contiguous & temporally disjoint!
    stagger_starts = {
        "clearnight": 0.85,
        "hardrainnoon": 0.68,
        "wetnoon": 0.50,
        "midrainynight": 0.32,
        "hardrainnight": 0.72,
    }
    single_split = {}
    run_idx_by_w = {}
    for r in sorted(single_run_weathers):
        rf = [f for f in frames if f["run"] == r]
        wt = by_run[r]["weather"]
        k = run_idx_by_w.get(wt, 0)
        run_idx_by_w[wt] = k + 1
        base_f = stagger_starts.get(wt, 0.85)
        # If a weather has >=2 big laps (e.g. HardRainNight + HardRainNight_scen9), stagger their val blocks 35% apart
        f0 = (base_f - 0.35 * k) % 0.85
        i0 = int(round(f0 * len(rf)))
        i1 = min(len(rf), i0 + max(1, int(round(0.15 * len(rf)))))
        single_split[r] = set(id(x) for x in rf[i0:i1])

    for f in frames:
        r = f["run"]
        if r in test_runs:
            continue
        if r in val_runs or (r in single_split and id(f) in single_split[r]):
            val_f.append(f)
        else:
            train_f.append(f)
    return train_f, val_f, dict(val_runs=sorted(val_runs), test_runs=sorted(test_runs), tail_val_runs=sorted(single_run_weathers))


@torch.no_grad()
def evaluate_loader(net, loader, frames_meta, dev, amp):
    net.eval()
    P, LP, LB, Y, LY, V = [], [], [], [], [], []
    inter = np.zeros(3, dtype=np.float64)
    union = np.zeros(3, dtype=np.float64)
    seg_cnt = np.zeros(3, dtype=np.int64)

    for x, v, c, y, ts, ly, yseg, ok_s, ok_y, _ in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            mu, _, lmu, lb, slog, _ = net(x.to(dev), v.to(dev), nn.functional.one_hot(c.to(dev), len(CMDS)).float(), ts.to(dev))
        P.append(mu.float().cpu().numpy())
        LP.append(lmu.float().cpu().numpy())
        LB.append(lb.float().cpu().numpy())
        Y.append(y.numpy())
        LY.append(ly.numpy())
        V.append(v.numpy())

        sp = (torch.sigmoid(slog.float()).cpu().numpy() >= 0.5)
        gt = (yseg.numpy() >= 0.5)
        oks = ok_s.numpy() > 0.5
        oky = (ok_s.numpy() * ok_y.numpy()) > 0.5
        for ch, mask in ((0, oks), (1, oks), (2, oky)):
            if mask.any():
                p_c = sp[mask, ch]
                g_c = gt[mask, ch]
                inter[ch] += float((p_c & g_c).sum())
                union[ch] += float((p_c | g_c).sum())
                seg_cnt[ch] += int(mask.sum())

    if not P:
        return {}
    P = np.concatenate(P)
    LP = np.concatenate(LP)
    LB = np.concatenate(LB)
    Y = np.concatenate(Y)
    LY = np.concatenate(LY)
    V = np.concatenate(V)
    meta_n = frames_meta[:len(P)]
    is_adv = np.array([bool(f.get("is_adverse", False)) for f in meta_n], dtype=bool)
    weathers = np.array([str(f.get("weather", "clear")).lower() for f in meta_n])
    is_nr = np.array([is_night_rain_tag(w) for w in weathers], dtype=bool)

    def _subset_metrics(mask_dom):
        if not mask_dom.any():
            return {}
        m2 = mask_dom & np.isfinite(Y[:, H2]).all(-1)
        if not m2.any():
            return {}
        e2 = np.hypot(*(P[m2, H2] - Y[m2, H2]).T)
        mv = m2 & (V > 0.5)
        e2m = np.hypot(*(P[mv, H2] - Y[mv, H2]).T) if mv.any() else e2
        turn = mv & (np.abs(Y[:, H2, 1]) > 1.5)
        e2t = np.hypot(*(P[turn, H2] - Y[turn, H2]).T) if turn.any() else e2m
        ade_pts = np.hypot(P[mv, :, 0] - Y[mv, :, 0], P[mv, :, 1] - Y[mv, :, 1]) if mv.any() else np.array([[0.0]])
        ade_fin = ade_pts[np.isfinite(ade_pts)]
        me = mask_dom & np.isfinite(LY[:, 0])
        mp = mask_dom & np.isfinite(LY[:, 1])
        lat_extra = {}
        if me.any():
            ae = np.abs(LP[me, 0] - LY[me, 0])
            b_e = np.maximum(LB[me, 0], 1e-4)
            sd_e = math.sqrt(2.0) * b_e
            lat_extra = dict(
                lat_e_mae=round(float(ae.mean()), 3),
                lat_e_p95=round(float(np.percentile(ae, 95)), 3),
                lat_e_p99=round(float(np.percentile(ae, 99)), 3),
                lat_e_max=round(float(ae.max()), 3),
                lat_e_gt025_pct=round(float((ae > 0.25).mean() * 100.0), 2),
                lat_e_gt050_pct=round(float((ae > 0.50).mean() * 100.0), 2),
                lat_sd_med=round(float(np.median(sd_e)), 3),
                lat_b_zmed=round(float(np.median(ae / b_e)), 2),
                lat_b_cov1s=round(float((ae <= sd_e).mean() * 100.0), 1),
            )
        else:
            lat_extra = dict(lat_e_mae=None, lat_e_p95=None, lat_e_p99=None, lat_e_max=None)
        return dict(
            n=int(mask_dom.sum()),
            ade_med=round(float(np.median(ade_fin)), 3) if ade_fin.size else None,
            fde2_med=round(float(np.median(e2)), 3),
            mv_fde2_med=round(float(np.median(e2m)), 3),
            mv_fde2_p90=round(float(np.percentile(e2m, 90)), 3),
            turn_fde2_med=round(float(np.median(e2t)), 3),
            lat_psi_deg=round(math.degrees(float(np.abs(LP[mp, 1] - LY[mp, 1]).mean())), 2) if mp.any() else None,
            **lat_extra,
        )

    all_m = _subset_metrics(np.ones(len(P), dtype=bool))
    clr_m = _subset_metrics(~is_adv)
    adv_m = _subset_metrics(is_adv)
    nr_m = _subset_metrics(is_nr)
    by_w = {str(w): _subset_metrics(weathers == w) for w in sorted(set(weathers.tolist()))}
    ious = {
        "drivable_iou": round(float(inter[0] / max(union[0], 1.0)), 4) if seg_cnt[0] else None,
        "lane_iou": round(float(inter[1] / max(union[1], 1.0)), 4) if seg_cnt[1] else None,
        "yellow_iou": round(float(inter[2] / max(union[2], 1.0)), 4) if seg_cnt[2] else None,
        "seg_val_n": int(seg_cnt[0]),
    }
    return dict(all=all_m, clear=clr_m, adverse=adv_m, night_rain=nr_m, by_weather=by_w, seg=ious)


def latency_bench(onnx_path: str, threads: int, n=120, warm=15):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    s = ort.InferenceSession(onnx_path, o, providers=["CPUExecutionProvider"])
    feed = dict(
        img=np.random.randn(1, 3, 72, 224).astype(np.float32),
        v=np.array([5.0], np.float32),
        cmd=np.eye(3, dtype=np.float32)[[0]],
        t_stop=np.zeros(1, np.float32),
    )
    for _ in range(warm):
        s.run(None, feed)
    ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.run(None, feed)
        ms.append((time.perf_counter() - t0) * 1e3)
    return dict(threads=threads, n=n, median_ms=round(float(np.median(ms)), 2), p90_ms=round(float(np.percentile(ms, 90)), 2))


def export_onnx(net: WPUnifiedAux, spec: dict, out_onnx: str, extra_meta: dict):
    net_cpu = copy.deepcopy(net).cpu().eval()
    ex = ExportUnifiedAux(net_cpu).eval()
    H, W = int(spec["input_hw"][0]), int(spec["input_hw"][1])
    args = (torch.randn(1, 3, H, W), torch.tensor([5.0]), torch.eye(3)[[0]], torch.zeros(1))
    outs = ["mu", "b", "lat_mu", "lat_b", "aux_seg"]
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
        inputs=["img", "v", "cmd", "t_stop"],
        outputs=outs,
        spec=spec,
        stop_input=True,
        speed_head=True,
        unified_lat=True,
        aux_seg=True,
        seg_channels=SEG_CHANNELS,
        seg_hw=list(SEG_HW),
        seg_is_logits=False,
        latency=[latency_bench(out_onnx, t) for t in (1, 4)],
        **extra_meta,
    )
    json.dump(meta, open(os.path.splitext(out_onnx)[0] + ".json", "w", encoding="utf-8"), indent=1)
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_index", default=None, help="Existing index.json (e.g. runs/m2_waypoint_v3/index.json)")
    ap.add_argument("--extra_root", action="append", default=[], help="Extra CARLA recording root(s) with labels.jsonl + seg/")
    ap.add_argument("--split_file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init_ckpt", default=None, help="Optional warm-start best.pt")
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--w_lat", type=float, default=0.60)
    ap.add_argument("--w_seg", type=float, default=1.05)
    ap.add_argument("--syn_adv_prob", type=float, default=0.52, help="Prob of synthetic weather/night aug on clear frames")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--onnx_name", default="wp_head_aux.onnx")
    ap.add_argument("--v4_recipe", action="store_true", help="Enable v4 MidRainyNight tail-crushing + right-turn exit fidelity + balanced MRN/HRN recipe")
    ap.add_argument("--v4_clean_rcv", action="store_true", help="Filter stopped red-light & straight wrong-lane cruising frames from setB_trackC recovery runs")
    ap.add_argument("--pin_val_paths_json", default=None, help="Optional JSON list of exact frame paths forced into val (zero v3->v4 leakage when adding Track C runs)")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"

    frames = load_all_frames(a.base_index, a.extra_root)
    if not frames:
        raise SystemExit("No valid training frames found!")
    if a.pin_val_paths_json and os.path.isfile(a.pin_val_paths_json):
        pin_info = json.load(open(a.pin_val_paths_json, encoding="utf-8"))
        pin_val_set = set(os.path.realpath(p) for p in pin_info.get("val_paths", []))
        pin_test_set = set(os.path.realpath(p) for p in pin_info.get("test_paths", []))
        known_runs = set(pin_info.get("known_runs", []))
        # Existing runs follow pinned v3 split identically; any brand-new Track C runs get 15% contiguous tail holdout!
        new_frames = [f for f in frames if f["run"] not in known_runs]
        new_by_run = {}
        for f in new_frames:
            new_by_run.setdefault(f["run"], []).append(f)
        new_val_ids = set()
        for rn, rfs in sorted(new_by_run.items()):
            i0 = int(round(0.85 * len(rfs)))
            for xf in rfs[i0:]:
                new_val_ids.add(id(xf))
        tr, va = [], []
        for f in frames:
            rp = os.path.realpath(f["path"])
            if rp in pin_test_set:
                continue
            if rp in pin_val_set or id(f) in new_val_ids:
                va.append(f)
            else:
                tr.append(f)
        sp_info = dict(
            pinned_from=a.pin_val_paths_json,
            n_pinned_val=sum(1 for f in va if os.path.realpath(f["path"]) in pin_val_set),
            new_runs=sorted(new_by_run.keys()),
        )
    else:
        tr, va, sp_info = split_runs_stratified(frames, a.split_file, seed=a.seed)

    if a.v4_clean_rcv:
        # Remove poisoned stopped-at-red-light & straight adjacent-left-lane cruising frames from setB_trackC recovery runs
        # (prevents teaching unconditioned lat_head a +2.0m bias whenever approaching an intersection next to the yellow line)
        n_before = len(tr)
        n_drop_stop = n_drop_off = n_drop_adj = 0
        tr_clean = []
        for f in tr:
            p = str(f.get("path", ""))
            if "setB_trackC" in p:
                vf = float(f.get("v") or 0.0)
                ef = float(f["e"]) if (f.get("e") is not None and np.isfinite(f["e"])) else 0.0
                pf = float(f["psi"]) if (f.get("psi") is not None and np.isfinite(f["psi"])) else 0.0
                if vf < 0.5:
                    n_drop_stop += 1
                    continue
                if abs(ef) > 2.25:
                    n_drop_off += 1
                    continue
                if ef > 1.20 and abs(pf) < 0.22:
                    n_drop_adj += 1
                    continue
            tr_clean.append(f)
        tr = tr_clean
        print(
            f"[v4_clean_rcv] train {n_before} -> {len(tr)} "
            f"(dropped setB_trackC: stop={n_drop_stop}, |e|>2.25={n_drop_off}, straight_adj_lane={n_drop_adj})",
            flush=True,
        )
    spec = dict(SPEC_DEFAULT)

    n_clr = sum(1 for f in tr if not f.get("is_adverse"))
    n_adv = sum(1 for f in tr if f.get("is_adverse"))
    n_nr = sum(1 for f in tr if is_night_rain_tag(f.get("weather", "")))
    n_seg = sum(1 for f in tr if f.get("seg_path"))
    n_s85_255 = sum(1 for f in tr if f.get("s") is not None and 85.0 <= float(f["s"]) <= 255.0)
    print(
        f"WPUnifiedAux {'v4' if a.v4_recipe else 'v3'} dev={dev} train={len(tr)} (clear={n_clr}, adv={n_adv}, night_rain={n_nr}, with_seg={n_seg}, s85_255={n_s85_255}) "
        f"val={len(va)} (va_adv={sum(1 for f in va if f.get('is_adverse'))}, va_nr={sum(1 for f in va if is_night_rain_tag(f.get('weather', '')))}, va_seg={sum(1 for f in va if f.get('seg_path'))})",
        flush=True,
    )
    json.dump(dict(sp_info, n_train=len(tr), n_val=len(va), n_clr=n_clr, n_adv=n_adv, n_nr=n_nr, n_seg=n_seg, n_s85_255=n_s85_255),
              open(os.path.join(a.out, "split.json"), "w", encoding="utf-8"), indent=1)

    ds_tr = AllWeatherWPDataset(tr, spec, aug=True, synthetic_adverse_prob=a.syn_adv_prob, v4_recipe=a.v4_recipe)
    ds_va = AllWeatherWPDataset(va, spec, aug=False, v4_recipe=a.v4_recipe)
    sampler = build_balanced_sampler(tr, target_adverse_frac=0.58, target_seg_min_frac=0.45, v4_recipe=a.v4_recipe)
    kw = dict(num_workers=a.workers, pin_memory=amp, persistent_workers=a.workers > 0)
    L_tr = torch.utils.data.DataLoader(ds_tr, a.bs, sampler=sampler, drop_last=True, **kw)
    L_va = torch.utils.data.DataLoader(ds_va, a.bs, shuffle=False, **kw)

    net = WPUnifiedAux(spec["input_hw"], pretrained=a.pretrained).to(dev)
    if a.init_ckpt and os.path.isfile(a.init_ckpt):
        ck0 = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        sd0 = ck0["state"] if isinstance(ck0, dict) and "state" in ck0 else ck0
        cur_sd = net.state_dict()
        compat = {k: v for k, v in sd0.items() if k in cur_sd and tuple(v.shape) == tuple(cur_sd[k].shape)}
        missing, unexp = net.load_state_dict(compat, strict=False)
        print(f"Warm-started from {a.init_ckpt} (loaded={len(compat)}/{len(cur_sd)}, missing={len(missing)})", flush=True)

    ema_net = copy.deepcopy(net).eval()
    for p in ema_net.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(1, a.epochs * len(L_tr)), pct_start=0.10)

    best_score = None
    hist = open(os.path.join(a.out, "history.jsonl"), "w", encoding="utf-8")
    for ep in range(a.epochs):
        net.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, v, c, y, ts, ly, yseg, ok_s, ok_y, sw in L_tr:
            x = x.to(dev, non_blocking=True)
            v = v.to(dev, non_blocking=True)
            c = c.to(dev, non_blocking=True)
            y = y.to(dev, non_blocking=True)
            ts = ts.to(dev, non_blocking=True)
            ly = ly.to(dev, non_blocking=True)
            yseg = yseg.to(dev, non_blocking=True)
            ok_s = ok_s.to(dev, non_blocking=True)
            ok_y = ok_y.to(dev, non_blocking=True)
            sw = sw.to(dev, non_blocking=True)

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                mu, b, lmu, lb, slog, vh = net(x, v, nn.functional.one_hot(c, len(CMDS)).float(), ts)
            loss = multitask_loss(mu.float(), b.float(), lmu.float(), lb.float(), slog.float(), vh.float(),
                                  y, ly, yseg, ok_s, ok_y, v, sw, w_lat=a.w_lat, w_seg=a.w_seg, v4_recipe=a.v4_recipe)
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
        vm = evaluate_loader(eval_model, L_va, va, dev, amp)
        rec = dict(epoch=ep + 1, loss=round(tot / max(n, 1), 4), s=round(time.time() - t0, 1), **vm)
        hist.write(json.dumps(rec) + "\n")
        hist.flush()
        print(json.dumps(rec), flush=True)

        # Balanced v3 selection score: Clear WP + Adverse Turn + Night-Rain lat_e MAE & p99 tail + AuxSeg IoU!
        all_m = vm.get("all", {})
        clr_m = vm.get("clear", {}) or all_m
        adv_m = vm.get("adverse", {})
        nr_m = vm.get("night_rain", {})
        seg_m = vm.get("seg", {})
        sc_wp = float(clr_m.get("mv_fde2_med", 1.0)) + 0.35 * float(clr_m.get("turn_fde2_med", 1.0))
        if adv_m:
            sc_wp = 0.6 * sc_wp + 0.4 * (0.4 * float(adv_m.get("mv_fde2_med", 1.0)) + 0.6 * float(adv_m.get("turn_fde2_med", 1.0)))
        sc_lat = 0.8 * float(all_m.get("lat_e_mae") or 0.0) + 0.25 * float(all_m.get("lat_e_p99") or 0.0)
        if nr_m and nr_m.get("lat_e_mae") is not None:
            sc_lat += 1.2 * float(nr_m["lat_e_mae"]) + 0.55 * float(nr_m.get("lat_e_p99") or 0.0)
        mrn_m = vm.get("by_weather", {}).get("midrainynight", {})
        if a.v4_recipe and mrn_m and mrn_m.get("lat_e_p99") is not None:
            sc_lat += 0.90 * float(mrn_m["lat_e_p99"]) + 0.10 * float(mrn_m.get("lat_e_gt050_pct") or 0.0)
        diou = float(seg_m.get("drivable_iou") or 0.0)
        liou = float(seg_m.get("lane_iou") or 0.0)
        yiou = float(seg_m.get("yellow_iou") or 0.0)
        sc_seg = 1.0 * ((1.0 - diou) + 0.9 * (1.0 - liou) + 0.6 * (1.0 - yiou)) if seg_m.get("seg_val_n") else 0.0
        score = sc_wp + sc_lat + sc_seg
        if best_score is None or score < best_score:
            best_score = score
            torch.save(
                dict(state=eval_model.state_dict(), spec=spec, epoch=ep + 1, val=rec, score=round(score, 4)),
                os.path.join(a.out, "best.pt"),
            )
    hist.close()
    torch.save(dict(state=(ema_net if a.epochs >= 4 else net).state_dict(), spec=spec, epoch=a.epochs, val=rec),
               os.path.join(a.out, "last.pt"))

    ck = torch.load(os.path.join(a.out, "best.pt"), map_location="cpu", weights_only=False)
    net.load_state_dict(ck["state"])
    out_onnx = os.path.join(a.out, a.onnx_name)
    meta = export_onnx(net, spec, out_onnx, dict(arch="resnet18_fpn_aux", epoch=ck["epoch"], val=ck["val"], seed=a.seed))
    print("EXPORTED:", json.dumps(meta, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
