"""M0 train the command-conditioned waypoint head on train/wp/data.py output. Whole runs are held out: every run of the
--test_rows rows (default route_ppt: the scene of the holdout_r36 junction frames) is test; the rest is split by
segment group (train/lathead/dataset.split_runs) into train / val. bf16 autocast on CUDA. Offline, CARLA 미검증.
  python -m train.wp.train runs/m0_waypoint/index.json --out runs/m0_waypoint/r18 --pretrained --bs 64 --workers 4"""
import argparse, json, os, sys, time
import numpy as np
import torch
from train.lathead import dataset as LD
from train.wp import model as M
from train.wp.dataset import WPFrames
from road_vision.perception.lathead import SPEC_DEFAULT

H2 = 3          # waypoint index of t + 2.0 s


def split(frames, test_rows, val, seed, split_file=None):
    runs = sorted({f["run"] for f in frames})
    if split_file:                      # M2: explicit whole-run test / val lists; train = every other run
        sf = json.load(open(split_file))
        miss = [r for r in sf["test"] + sf["val"] if r not in runs]
        if miss:
            raise SystemExit(f"split file runs without frames: {miss}")
        return dict(train=[r for r in runs if r not in sf["test"] and r not in sf["val"]], val=list(sf["val"]), test=list(sf["test"]))
    test = [r for r in runs if any(r.startswith(t + "_") for t in test_rows)]
    sp = LD.split_runs([r for r in runs if r not in test], key="segment", val=val, test=0.0, seed=seed)
    return dict(train=sp["train"], val=sp["val"], test=test)


def fde(mu, y, k=H2):
    m = np.isfinite(y[:, k]).all(-1)
    return np.hypot(*(mu[m, k] - y[m, k]).T), m


@torch.no_grad()
def predict(net, loader, dev, amp):
    net.eval(); P, B = [], []
    for x, v, c, _, ts, *_r in loader:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            mu, b, _ = net(x.to(dev), v.to(dev), M.onehot(c.to(dev)), ts.to(dev))
        P.append(mu.float().cpu().numpy()); B.append(b.float().cpu().numpy())
    return (np.concatenate(P), np.concatenate(B)) if P else (np.zeros((0, M.K, 2)), np.zeros((0, M.K, 2)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("index"); ap.add_argument("--out", required=True)
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--val", type=float, default=0.2); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_seed", type=int, default=0, help="run split hash seed (kept fixed across --seed repeats)")
    ap.add_argument("--test_rows", default="route_ppt"); ap.add_argument("--device", default="auto")
    ap.add_argument("--stop_input", action="store_true", help="M1: + stopped flag and seconds stopped as head inputs")
    ap.add_argument("--cv_residual", action="store_true", help="M1: predict the residual to constant-velocity straight")
    ap.add_argument("--speed_head", action="store_true", help="M1: separate step-distance (speed) and heading outputs")
    ap.add_argument("--aux_seg", default=None, help="HYBRID: YOLOP target dir (train/wp/yolop_targets.py) -> aux drivable/lane heads")
    ap.add_argument("--w_seg", type=float, default=1.0, help="HYBRID: weight of the aux distillation loss")
    ap.add_argument("--split_file", default=None, help="M2: json with whole-run test and val lists (train/wp/splits/)")
    ap.add_argument("--select", default="all", choices=("all", "moving"),
                    help="best.pt by the val FDE@2s median of all val frames or (M2) of moving val frames (v > 0.5)")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device)
    amp = dev.type == "cuda"
    frames = [f for f in json.load(open(a.index))["rec"] if np.isfinite(np.asarray(f["wp"], float)).all(-1).any()]
    sp = split(frames, a.test_rows.split(","), a.val, a.split_seed, a.split_file)
    by = {k: set(v) for k, v in sp.items()}
    pick = lambda side, ev: [f for i, f in enumerate([f for f in frames if f["run"] in by[side]]) if i % ev == 0]
    tr, va = pick("train", a.every), pick("val", a.every)
    spec = dict(SPEC_DEFAULT)
    json.dump(dict(sp, index=os.path.abspath(a.index), seed=a.seed, split_seed=a.split_seed, every=a.every, test_rows=a.test_rows,
                   split_file=a.split_file and os.path.abspath(a.split_file), select=a.select),
              open(os.path.join(a.out, "split.json"), "w"), indent=1)
    print(f"device {dev} amp {amp}; runs train {len(sp['train'])} val {len(sp['val'])} test {len(sp['test'])}; "
          f"frames train {len(tr)} val {len(va)} (every {a.every})", flush=True)
    kw = dict(num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    L_tr = torch.utils.data.DataLoader(WPFrames(tr, spec, aug=True, aux_dir=a.aux_seg), a.bs, shuffle=True, drop_last=True, **kw)
    L_va = torch.utils.data.DataLoader(WPFrames(va, spec), a.bs, **kw)
    net = M.WPHead(spec["input_hw"], a.pretrained, stop_input=a.stop_input, cv_residual=a.cv_residual, speed_head=a.speed_head,
                  aux_seg=bool(a.aux_seg)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(1, a.epochs * len(L_tr)), pct_start=0.1)
    y_va = np.array([f["wp"] for f in va], np.float32)
    mv_va = np.array([f["v"] > 0.5 for f in va], bool)
    best, hist = None, open(os.path.join(a.out, "history.jsonl"), "w")
    for ep in range(a.epochs):
        net.train(); t0, tot, n = time.time(), 0.0, 0
        for batch in L_tr:
            x, v, c, y, ts = (t.to(dev, non_blocking=True) for t in batch[:5])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                mu, b, vh = net(x, v, M.onehot(c), ts)
            loss = M.loss_fn(mu.float(), b.float(), vh.float(), y, v)
            if a.aux_seg:
                da, ll, ok = (t.to(dev) for t in batch[5:])
                loss = loss + a.w_seg * M.seg_loss(net.seg_logits.float(), da, ll, ok)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(x); n += len(x)
        mu_va, _ = predict(net, L_va, dev, amp)
        e2, _ = fde(mu_va, y_va)
        e2m, _ = fde(mu_va[mv_va], y_va[mv_va])
        rec = dict(epoch=ep + 1, loss=round(tot / max(n, 1), 4), val_fde2_median=round(float(np.median(e2)), 3),
                   val_fde2_p90=round(float(np.percentile(e2, 90)), 3),
                   val_moving_fde2_median=round(float(np.median(e2m)), 3) if len(e2m) else None,
                   val_moving_fde2_p90=round(float(np.percentile(e2m, 90)), 3) if len(e2m) else None, s=round(time.time() - t0, 1),
                   gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if amp else None)
        hist.write(json.dumps(rec) + "\n"); hist.flush(); print(json.dumps(rec), flush=True)
        key = rec["val_moving_fde2_median"] if a.select == "moving" else rec["val_fde2_median"]
        if best is None or key < best:
            best = key
            torch.save(dict(state=net.state_dict(), spec=spec, epoch=ep + 1, val=rec, stop_input=a.stop_input, cv_residual=a.cv_residual,
                            speed_head=a.speed_head, seed=a.seed, select=a.select, aux_seg=bool(a.aux_seg),
                            aux_dir=a.aux_seg and os.path.abspath(a.aux_seg), w_seg=a.w_seg),
                       os.path.join(a.out, "best.pt"))
    hist.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
