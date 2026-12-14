"""M0/V15 torch dataset over train/wp/data.py frame dicts (lazy JPEG decode, runtime preprocess, all-weather aug)."""
import os
import numpy as np


def carla_seg_targets(seg_path, img_bgr, spec, out_hw=(36, 112), is_night=False):
    """Build 3-ch CARLA 0.9.15 semantic seg GT [drivable, lane_line, yellow_center] aligned to lathead.preprocess crop.

    CARLA 0.9.15 verified tags:
      - 1  = Roads
      - 24 = RoadLine (both white and yellow markings)
    Channel order:
      0: drivable      = (seg == 1) | (seg == 24)
      1: lane_line     = (seg == 24)
      2: yellow_center = (seg == 24) & HLS-yellow (masked ok_yellow=0 on dark night frames where color is ambiguous)
    Returns (mask_3ch float32 (3, H_out, W_out), ok_seg float32, ok_yellow float32).
    """
    import cv2

    H_out, W_out = int(out_hw[0]), int(out_hw[1])
    if not seg_path or not os.path.isfile(seg_path):
        return np.zeros((3, H_out, W_out), dtype=np.float32), 0.0, 0.0
    seg = cv2.imread(seg_path, cv2.IMREAD_UNCHANGED)
    if seg is None:
        return np.zeros((3, H_out, W_out), dtype=np.float32), 0.0, 0.0
    if seg.ndim == 3:
        seg = seg[:, :, 2]

    h = seg.shape[0]
    y0 = int(round(h * float(spec["crop_top"])))
    seg_c = seg[y0:]
    driv = ((seg_c == 1) | (seg_c == 24)).astype(np.float32)
    lane = (seg_c == 24).astype(np.float32)

    # Yellow center line = RoadLine pixels with brightness-invariant yellow RGB chromaticity
    # Verified empirically across Town10 ClearNoon (10.2%), CloudyNoon (10.4%), SetB Clear (18.5%), SetB HardRain (21.9%)!
    # Masked out (ok_yel=0) on real night frames where warm sodium streetlights tint white paint yellow.
    ok_yel = 1.0
    if img_bgr is not None and not is_night:
        rgb_c = img_bgr[y0:]
        if rgb_c.shape[:2] != seg_c.shape[:2]:
            rgb_c = cv2.resize(rgb_c, (seg_c.shape[1], seg_c.shape[0]), interpolation=cv2.INTER_NEAREST)
        b_c = rgb_c[:, :, 0].astype(np.float32)
        g_c = rgb_c[:, :, 1].astype(np.float32)
        r_c = rgb_c[:, :, 2].astype(np.float32)
        yel_mask = (r_c >= 40.0) & (((r_c - b_c) / (r_c + 1.0)) >= 0.22) & (((g_c - b_c) / (g_c + 1.0)) >= 0.14) & (r_c >= 0.85 * g_c)
        yel = ((seg_c == 24) & yel_mask).astype(np.float32)
    else:
        yel = np.zeros_like(lane)
        ok_yel = 0.0

    # Resize masks to exact aux_seg resolution (36, 112); use AREA then binarize/keep soft-clipped edges for thin lines
    da_r = cv2.resize(driv, (W_out, H_out), interpolation=cv2.INTER_AREA)
    ll_r = cv2.resize(lane, (W_out, H_out), interpolation=cv2.INTER_AREA)
    yl_r = cv2.resize(yel, (W_out, H_out), interpolation=cv2.INTER_AREA)
    # Preserve thin lane & yellow lines under downsampling (any line overlap > 0.15 counts as positive!)
    da_b = (da_r >= 0.5).astype(np.float32)
    ll_b = (ll_r >= 0.15).astype(np.float32)
    yl_b = (yl_r >= 0.15).astype(np.float32)
    return np.stack([da_b, ll_b, yl_b], axis=0), 1.0, ok_yel


class WPFrames:
    def __init__(self, frames, spec, aug=False, aux_dir=None, weather_aug=True):
        self.frames, self.spec, self.aug, self.aux_dir, self._aux = frames, spec, aug, aux_dir, {}
        self.weather_aug = bool(weather_aug)

    def aux(self, fr):
        """HYBRID: (da, ll, ok) YOLOP targets of this frame (train/wp/yolop_targets.py); zeros + ok 0 when missing."""
        import torch
        from train.wp import yolop_targets as YT
        if fr["run"] not in self._aux:
            p = os.path.join(self.aux_dir, fr["run"] + ".npz")
            self._aux[fr["run"]] = YT.load(self.aux_dir, fr["run"]) if os.path.exists(p) else ({}, None, None)
        idx, da, ll = self._aux[fr["run"]]
        i = idx.get(YT.frame_n(fr["path"]))
        if i is None:
            z = torch.zeros(YT.AUX_HW, dtype=torch.uint8)
            return z, z, torch.tensor(0)
        return torch.from_numpy(da[i]), torch.from_numpy(ll[i]), torch.tensor(1)

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        import cv2, torch
        from road_vision.perception.lathead import preprocess
        fr = self.frames[i]
        img = cv2.imread(fr["path"])
        if img is None:
            raise FileNotFoundError(fr["path"])
        if self.aug:
            rng = np.random.default_rng()
            if self.weather_aug:
                from train.weather_aug import augment_allweather_bgr, infer_is_adverse
                img = augment_allweather_bgr(img, rng, is_already_adverse=infer_is_adverse(fr["path"]))
            else:
                img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20, 3), 0, 255).astype(np.uint8)
                if rng.random() < 0.3:
                    img = cv2.GaussianBlur(img, (3, 3), 0)
        x = torch.from_numpy(preprocess(img, self.spec))
        out = (x, torch.tensor(fr["v"], dtype=torch.float32), torch.tensor(fr["cmd"]),
               torch.tensor(np.asarray(fr["wp"], np.float32)), torch.tensor(float(fr.get("t_stop") or 0.0)))
        return out + self.aux(fr) if self.aux_dir else out
