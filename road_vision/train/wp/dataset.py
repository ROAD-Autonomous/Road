"""M0 torch dataset over train/wp/data.py frame dicts (lazy JPEG decode, runtime preprocess)."""
import numpy as np


class WPFrames:
    def __init__(self, frames, spec, aug=False, aux_dir=None):
        self.frames, self.spec, self.aug, self.aux_dir, self._aux = frames, spec, aug, aux_dir, {}

    def aux(self, fr):
        """HYBRID: (da, ll, ok) YOLOP targets of this frame (train/wp/yolop_targets.py); zeros + ok 0 when missing."""
        import os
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
            img = np.clip(img.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20, 3), 0, 255).astype(np.uint8)
            if rng.random() < 0.3:
                img = cv2.GaussianBlur(img, (3, 3), 0)
        x = torch.from_numpy(preprocess(img, self.spec))
        out = (x, torch.tensor(fr["v"], dtype=torch.float32), torch.tensor(fr["cmd"]),
               torch.tensor(np.asarray(fr["wp"], np.float32)), torch.tensor(float(fr.get("t_stop") or 0.0)))
        return out + self.aux(fr) if self.aux_dir else out
