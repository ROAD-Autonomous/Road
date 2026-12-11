"""R35 train the learned lateral head on carla_bridge/recorder.py dumps (rec_r34 ...); offline, CARLA 미검증.
Split by segment / run (train/lathead/dataset.py), masked heteroscedastic Laplace loss on (e, psi, W), AdamW + cosine,
bf16 autocast on CUDA. Writes OUT/best.pt, OUT/split.json, OUT/history.jsonl, then (unless --no_export) OUT/lathead.onnx +
OUT/lathead.json (train/lathead/export_onnx.py) and OUT/eval_test.json (train/lathead/eval_images.py on the test runs).
  python -m train.lathead.train data/rec_r34 --out runs/lathead_r18 --model r18 --pretrained --epochs 30"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
from train.lathead import dataset as D, model as M
from road_vision.perception.lathead import SPEC_DEFAULT


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate(net, loader, dev, amp):
    net.eval(); P, Y = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                o = net(x)
            mu, _ = M.split_out(o.float())
            P.append((mu.cpu() * torch.tensor(M.SCALE) + torch.tensor(M.OFFSET)).numpy()); Y.append(y.numpy())
    if not P:
        return {}
    P, Y = np.concatenate(P), np.concatenate(Y)
    out = {}
    for k, name in enumerate(("e_m", "psi_deg", "W_m")):
        m = ~np.isnan(Y[:, k])
        err = np.abs(P[m, k] - Y[m, k]) * (180 / math.pi if k == 1 else 1.0)
        out[name] = round(float(np.median(err)), 4) if m.any() else None
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="tiny", choices=("tiny", "r18"))
    ap.add_argument("--pretrained", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--key", default="segment", choices=("segment", "run"))
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test_frac", type=float, default=0.15)
    ap.add_argument("--test", action="append", default=[], help="run-dir glob forced into test (repeatable)")
    ap.add_argument("--every", type=int, default=1, help="use every k-th frame (10 Hz dumps are highly redundant)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--input_hw", default=None, help="H,W (default %s)" % SPEC_DEFAULT["input_hw"])
    ap.add_argument("--no_export", action="store_true")
    ap.add_argument("--no_clean", action="store_true", help="keep |e| > 5 m / |psi| > 0.8 rad labels (R35 behaviour)")
    ap.add_argument("--junction_mask", action="store_true",
                    help="M0: zero the lane loss on GT in_junction train frames (default off = R36 behaviour)")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = pick_device(a.device); amp = dev.type == "cuda"
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    spec = dict(SPEC_DEFAULT)
    if a.input_hw:
        spec["input_hw"] = [int(v) for v in a.input_hw.split(",")]
    cst = {}
    frames, sp = D.load(a.roots, clean_labels=not a.no_clean, stats=cst, key=a.key, val=a.val, test=a.test_frac, seed=a.seed,
                        test_globs=a.test)
    print(D.stats_line(cst), flush=True)                  # R36: label counts before / after cleaning
    for r, v in sorted(cst["per_run"].items()):
        print(f"  cleaned {r}: {v}", flush=True)
    if not sp["train"]:
        raise SystemExit(f"no training runs under {a.roots} (split {({k: len(v) for k, v in sp.items()})})")
    pick = lambda side: [f for r in sp[side] for i, f in enumerate(frames[r]) if i % a.every == 0]
    tr, va = pick("train"), pick("val")                  # no val runs -> keep the LAST epoch (never select on test)
    n_jm = 0
    if a.junction_mask:                                  # M0: train loss only; val / test scoring unchanged
        tr, n_jm = D.junction_mask(tr)
        print(f"junction_mask: {n_jm} of {len(tr)} train frames carry no lane loss", flush=True)
    W_tr = [f["y"][2] for f in tr if f["y"][2] is not None]
    spec.update(clean={k: cst.get(k) for k in ("before", "after", "drop_e", "drop_psi", "w_masked")}, model=a.model, w_train_mean=float(np.mean(W_tr)) if W_tr else None, key=a.key, seed=a.seed,
                train_frames=len(tr), val_frames=len(va), junction_mask=bool(a.junction_mask), junction_masked=n_jm)
    json.dump(dict(sp, roots=[os.path.abspath(r) for r in a.roots], key=a.key, seed=a.seed, test_globs=a.test),
              open(os.path.join(a.out, "split.json"), "w"), indent=1)
    print(f"device {dev} amp {amp}; runs train {len(sp['train'])} val {len(sp['val'])} test {len(sp['test'])}; "
          f"frames train {len(tr)} val {len(va)}", flush=True)
    kw = dict(num_workers=a.workers, pin_memory=dev.type == "cuda", persistent_workers=a.workers > 0)
    L_tr = torch.utils.data.DataLoader(D.TorchFrames(tr, spec, aug=True), a.bs, shuffle=True, drop_last=len(tr) > a.bs, **kw)
    L_va = torch.utils.data.DataLoader(D.TorchFrames(va, spec), a.bs, **kw) if va else []
    net = M.build(a.model, a.pretrained, spec["input_hw"]).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(1, a.epochs * len(L_tr)), pct_start=0.1)
    best, hist = None, open(os.path.join(a.out, "history.jsonl"), "w")
    for ep in range(a.epochs):
        net.train(); t0, tot, n = time.time(), 0.0, 0
        for x, y in L_tr:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last); y = M.normalise(y.to(dev))
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                o = net(x)
            loss = M.nll(o.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); opt.step(); sched.step()
            tot += float(loss.detach()) * len(x); n += len(x)
        ev = evaluate(net, L_va, dev, amp)
        rec = dict(epoch=ep + 1, loss=round(tot / max(n, 1), 4), val=ev, s=round(time.time() - t0, 1))
        hist.write(json.dumps(rec) + "\n"); hist.flush(); print(json.dumps(rec), flush=True)
        score = ev.get("e_m")
        if not va or best is None or (score is not None and score < best):
            best = score if score is not None else best
            torch.save(dict(model=a.model, state=net.state_dict(), spec=spec, epoch=ep + 1, val=ev),
                       os.path.join(a.out, "best.pt"))
    hist.close()
    if a.no_export:
        return 0
    from train.lathead import export_onnx, eval_images
    onnx_p = export_onnx.export(os.path.join(a.out, "best.pt"), os.path.join(a.out, "lathead.onnx"))
    if sp["test"]:
        eval_images.main([onnx_p, "--split", os.path.join(a.out, "split.json"), "--side", "test",
                          "--json", os.path.join(a.out, "eval_test.json")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
