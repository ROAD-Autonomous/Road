"""R33-E prototype: tiny CNN lateral head, camera image only -> (e, psi) + per-output sigma (confidence), trained on box
CPU from /workspace/lathead_data/index.csv (build_index.py). Heteroscedastic Laplace loss |y - mu| / b + log b.
Split by run (never by frame). W is not trained: these logs have no W ground truth. Weights and data stay out of git.
  /workspace/venv_torch/bin/python research/lathead/train_tiny.py"""
import csv, json, os, sys
import cv2
import numpy as np
import torch
import torch.nn as nn

DATA = "/workspace/lathead_data"
H, W_ = 72, 128
torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(max(1, os.cpu_count() - 1))


def load():
    rows = list(csv.DictReader(open(os.path.join(DATA, "index.csv"))))
    X = np.stack([cv2.resize(cv2.imread(r["path"]), (W_, H), interpolation=cv2.INTER_AREA) for r in rows]).astype(np.float32) / 255.0
    Y = np.array([[float(r["e"]), float(r["psi"])] for r in rows], np.float32)
    return rows, X.transpose(0, 3, 1, 2), Y


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 2, 1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(c(3, 16), c(16, 32), c(32, 64), c(64, 64), nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten())
        self.h = nn.Sequential(nn.Dropout(0.3), nn.Linear(64 * 8, 64), nn.ReLU(), nn.Linear(64, 4))

    def forward(self, x):
        o = self.h(self.f(x))
        return o[:, :2], nn.functional.softplus(o[:, 2:]) + 1e-3     # mu (e, psi), b (Laplace scale)


SCALE = torch.tensor([1.0, 0.05])                                      # psi in rad is ~20x smaller than e in m


def aug(x):
    x = x * (0.7 + 0.6 * torch.rand(x.shape[0], 1, 1, 1)) + 0.1 * (torch.rand(x.shape[0], 3, 1, 1) - 0.5)
    dy = np.random.randint(-3, 4)
    return torch.roll(x, dy, dims=2).clamp(0, 1)


def train(Xtr, Ytr, epochs=250):
    m = Tiny(); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X, Y = torch.tensor(Xtr), torch.tensor(Ytr) / SCALE
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(X))
        for i in range(0, len(X), 32):
            b = perm[i:i + 32]
            mu, s = m(aug(X[b]))
            loss = (torch.abs(Y[b] - mu) / s + torch.log(s)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return m


def predict(m, X):
    m.eval()
    with torch.no_grad():
        mu, s = m(torch.tensor(X))
    return (mu * SCALE).numpy(), (s * SCALE).numpy()


def stat(err):
    a = np.abs(np.asarray(err, float))
    return dict(n=int(len(a)), med=round(float(np.median(a)), 3), wrong=round(float(np.mean(a > 1.5)), 3))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return round(float(np.corrcoef(ra, rb)[0, 1]), 2)


def fold(rows, X, Y, test_runs, name):
    te = np.array([r["run"] in test_runs for r in rows]); tr = ~te
    m = train(X[tr], Y[tr])
    mu, s = predict(m, X[te])
    R = [r for r, k in zip(rows, te) if k]
    est = np.array([float(r["est"]) if r["est"] != "" else np.nan for r in R])
    ok = ~np.isnan(est)
    e_err = mu[:, 0] - Y[te, 0]
    out = dict(fold=name, train_frames=int(tr.sum()), test_frames=int(te.sum()), test_runs=sorted(test_runs),
               cnn_e=stat(e_err), logged_est_e=stat(est[ok] - Y[te][ok, 0]), cnn_e_same_frames=stat(e_err[ok]),
               est_src=sorted({r["est_src"] for r in R}),
               cnn_psi_deg_med=round(float(np.degrees(np.median(np.abs(mu[:, 1] - Y[te, 1])))), 2),
               zero_psi_deg_med=round(float(np.degrees(np.median(np.abs(Y[te, 1])))), 2),
               sigma_vs_abs_err_spearman=spearman(s[:, 0], np.abs(e_err)),
               lane_frames_cnn_e=stat(e_err[[r["junction"] == "LANE" for r in R]]))
    torch.save(m.state_dict(), os.path.join(DATA, f"tiny_{name}.pt"))
    return out


if __name__ == "__main__":
    rows, X, Y = load()
    runs = sorted({r["run"] for r in rows})
    res = [fold(rows, X, Y, {r for r in runs if r.startswith("r28/")}, "train_r14_test_r28"),
           fold(rows, X, Y, {"r14z/dump_route_ppt"}, "train_r14noridge_r28_test_r14ppt")]
    params = sum(p.numel() for p in Tiny().parameters())
    print(json.dumps(dict(frames=len(rows), runs=runs, params=params, folds=res), indent=1))
