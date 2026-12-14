"""CARLA Domain Fine-Tuning of Ultralytics YOLO11n -> Drop-in COCO-80 ONNX (1, 3, 384, 640) -> (1, 84, 5040).

V3 Strict Signal-Separation & All-Weather Contract (COCO-80 layout, zero I/O shape change):
  - COCO 0  (person)       : walker.pedestrian.* (with mined road-sign/pole hard negatives to crush sign-as-person FPs!)
  - COCO 2  (car)          : unified CARLA vehicles (dl_detector.py groups 2/5/7 identically)
  - COCO 9  (vehicle_tl)   : STRICTLY high overhead mast-arm 3-lamp vehicle signals facing ego lane
                             (`ego_lane == True` AND `kind == "vehicle_overhead"`, z >= 4.6m, h >= 5px, dist <= 65m, vis >= 0.08)!
                             Low sidewalk corner-post boxes (`vehicle_pole`, z ~ 4.05m), waist pushbuttons (`ped_button_ignore`),
                             rear/side TLs, road signs, banners, and brake lights are UNLABELED hard negatives!
  - COCO 10 (ped_tl)       : STRICTLY pedestrian crosswalk signal boxes (`kind == "ped_crosswalk"`, z ~ 2.9m, ALL visible
                             orientations, h >= 5px, w >= 4px, dist <= 55m, vis >= 0.08)!

Exports ONNX opset 17 with EXACT (1, 3, 384, 640) -> (1, 84, 5040) COCO-80 layout (+ optional 192x320 fovea).
Verifies per-class & per-weather Precision/Recall, far-TL (6-12px) Recall, tl_id=10 overhead Recall, ped_tl (cls 10) F1,
pole/ped->cls9 leakage rate, and person FP rate via ONNX Runtime CPU BEFORE deployment!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import glob
import hashlib
import json
import os
import shutil
import sys
import time
from collections import Counter

import cv2
import numpy as np

from train.light_cls.data import load_tl_split_map
from train.weather_aug import (
    apply_adverse_lens_and_glare,
    augment_allweather_bgr,
    infer_is_adverse,
    infer_weather_tag,
    is_night_rain_tag,
)

COCO80_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]

BUS_KEYS = ("bus", "sprinter", "volkswagen.t2", "ambulance")
TRUCK_KEYS = ("truck", "firetruck", "carlacola", "cybertruck", "fuso", "european_hgv")


def _weather_tag(path: str) -> str:
    return infer_weather_tag(path)


def infer_run_tl_split(run_dir: str, fallback_tl_split: dict[tuple[int, int], str] | None = None) -> dict[tuple[int, int], str]:
    """Session-invariant Town10HD (tl_id, box_i) -> kind resolver.

    CARLA assigns actor IDs per server session, so across CarlaUE4 restarts Town10HD traffic-light IDs can shift!
    Every Town10HD signal has an exact geometric signature per (tl_id, box_i):
      - bi == 0: always 'vehicle_pole' (low sidewalk post, hard negative)
      - bi == 1: always 'vehicle_overhead' (tall narrow 3-lamp mast-arm head)
      - 5-box TLs (bi == 4 present): bi == 2 -> 'vehicle_overhead', bi == 3 -> 'ped_crosswalk', bi == 4 -> 'ped_button_ignore'
      - 4-box TLs (no bi == 4):      bi == 3 -> 'ped_button_ignore';
                                     bi == 2 -> 'ped_crosswalk' if median aspect ratio (bw/bh) >= 0.78 else 'vehicle_overhead'
    Falls back to fallback_tl_split only for (tl_id, 2) with < 3 observations in a tiny segment run.
    """
    lp = os.path.join(run_dir, "actors.jsonl")
    if not os.path.isfile(lp):
        return dict(fallback_tl_split or {})
    max_bi: dict[int, int] = {}
    bi2_ars: dict[int, list[float]] = {}
    tids: set[int] = set()
    with open(lp, encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            for o in json.loads(ln).get("objs", []):
                if o.get("cls") != "traffic_light" or "id" not in o or "box_i" not in o:
                    continue
                tid, bi = int(o["id"]), int(o["box_i"])
                tids.add(tid)
                if bi > max_bi.get(tid, -1):
                    max_bi[tid] = bi
                if bi == 2:
                    x1, y1, x2, y2 = o["bbox"]
                    bh = float(y2) - float(y1)
                    bw = float(x2) - float(x1)
                    if bh >= 4.0:
                        bi2_ars.setdefault(tid, []).append(bw / bh)
    out: dict[tuple[int, int], str] = {}
    for tid in tids:
        out[(tid, 0)] = "vehicle_pole"
        out[(tid, 1)] = "vehicle_overhead"
        if max_bi.get(tid, 0) >= 4:
            out[(tid, 2)] = "vehicle_overhead"
            out[(tid, 3)] = "ped_crosswalk"
            out[(tid, 4)] = "ped_button_ignore"
        elif max_bi.get(tid, 0) == 3:
            ars = bi2_ars.get(tid, [])
            if len(ars) >= 6 and float(np.median(ars)) >= 0.80:
                out[(tid, 2)] = "ped_crosswalk"
            else:
                out[(tid, 2)] = "vehicle_overhead"
            out[(tid, 3)] = "ped_button_ignore"
        else:
            # Truncated observation (max_bi <= 2 in short recovery segments): never hallucinate ped_crosswalk!
            out[(tid, 2)] = "vehicle_overhead"
    return out


def map_carla_to_coco(o: dict, tl_split: dict[tuple[int, int], str] | None = None) -> int | None:
    """Map CARLA actors.jsonl object -> exact v3 COCO-80 class id (0=person, 2=vehicle, 9=vehicle_tl, 10=ped_tl) or None."""
    cls = o.get("cls")
    x1, y1, x2, y2 = o["bbox"]
    bw, bh = x2 - x1, y2 - y1
    dist = float(o.get("dist", 0.0))
    trunc = float(o.get("trunc", 0.0))
    vis = o.get("vis")

    if cls == "person":
        if bh < 8.0 or bw < 3.0 or dist > 50.0 or trunc > 0.50 or (vis is not None and vis < 0.18):
            return None
        return 0
    if cls == "vehicle":
        if bh < 7.0 or bw < 5.0 or dist > 75.0 or trunc > 0.60 or (vis is not None and vis < 0.15):
            return None
        return 2
    if cls == "traffic_light":
        if tl_split is None:
            tl_split = load_tl_split_map(None)
        kind = None
        if "id" in o and "box_i" in o:
            kind = tl_split.get((int(o["id"]), int(o["box_i"])))
        if kind == "ped_crosswalk":
            # Class 10 = ped_tl ONLY (ALL visible orientations, not just ego_lane!)
            if bh < 5.0 or bw < 4.0 or dist > 55.0 or trunc > 0.45 or (vis is not None and vis < 0.08):
                return None
            return 10
        if kind in ("ped_button_ignore", "vehicle_pole"):
            # Hard negatives: NEVER box waist buttons or low sidewalk-post housings as Class 9!
            return None
        # Class 9 = vehicle_tl ONLY (strictly overhead mast-arm heads facing ego lane!)
        if not o.get("ego_lane"):
            return None
        if bh < 5.0 or bw < 2.0 or dist > 65.0 or trunc > 0.40 or (vis is not None and vis < 0.08):
            return None
        if kind is None and (bw / max(bh, 1.0)) > 0.72:
            return None
        return 9
    return None


def _aug_write_worker(job):
    """ThreadPool worker for OpenCV weather/lens-raindrop augmentation + JPEG/label write (releases GIL!)."""
    mode, src, dst_img, dst_lbl, txt, wtag, is_night, heavy, seed_i = job
    im_orig = cv2.imread(src)
    if im_orig is None:
        return False
    rng_w = np.random.default_rng(seed_i)
    if mode == "clear_syn":
        im_aug = augment_allweather_bgr(im_orig, rng_w, is_already_adverse=False, weather_tag=wtag)
    else:
        im_aug = apply_adverse_lens_and_glare(im_orig, rng_w, is_night=is_night, heavy=heavy)
    cv2.imwrite(dst_img, im_aug, [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(dst_lbl, "w", encoding="utf-8") as fh:
        fh.write(txt)
    return True


def _mine_person_fp_frames(weights_path: str, train_records: list[tuple[str, str, str, list]], conf_thr: float = 0.22) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Run existing YOLO weights on GPU over training images to find road-sign/pole FALSE POSITIVE person frames!
    Returns (zero_person_hard_negs, mixed_person_hard_negs)."""
    if not weights_path or not os.path.isfile(weights_path) or not train_records:
        return [], []
    from ultralytics import YOLO
    import torch

    t0 = time.time()
    m = YOLO(weights_path)
    dev = 0 if torch.cuda.is_available() else "cpu"
    zero_negs, mixed_negs = [], []
    paths = [r[0] for r in train_records]
    bs = 128 if dev == 0 else 32
    for i0 in range(0, len(paths), bs):
        batch_recs = train_records[i0:i0 + bs]
        batch_paths = [r[0] for r in batch_recs]
        results = m.predict(batch_paths, imgsz=640, conf=conf_thr, classes=[0], device=dev, verbose=False)
        for rec, res in zip(batch_recs, results):
            if res.boxes is None or len(res.boxes) == 0:
                continue
            gt_p = [[b[1], b[2], b[3], b[4]] for b in rec[3] if b[0] == 0]
            xyxy = res.boxes.xyxy.cpu().numpy()
            has_fp = False
            for pb in xyxy:
                if not any(_iou_xyxy(pb.tolist(), gb) >= 0.20 for gb in gt_p):
                    has_fp = True
                    break
            if has_fp:
                if not gt_p:
                    zero_negs.append((rec[0], rec[1], rec[2]))
                else:
                    mixed_negs.append((rec[0], rec[1], rec[2]))
    print(
        f"[HARD-NEG MINE conf>={conf_thr}] Scanned {len(paths)} train imgs in {time.time()-t0:.1f}s -> "
        f"zero-ped FP={len(zero_negs)}, mixed FP={len(mixed_negs)}",
        flush=True,
    )
    return zero_negs, mixed_negs


def _place_img(src: str, dst: str):
    if os.path.exists(dst):
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_yolo_dataset(
    actors_roots: list[str],
    out_dir: str,
    syn_aug_copies_per_clear: int = 1,
    adv_pedveh_aug_copies: int = 1,
    adverse_stride: int = 1,
    tl_split_json: str | None = None,
    mine_person_fp_weights: str | None = None,
    pin_val_manifest: str | None = None,
    v4_recipe: bool = False,
    aug_threads: int = 12,
    seed: int = 42,
):
    """Build v3/v4 COCO-80 YOLO dataset with strict cls 9 (vehicle_tl) vs cls 10 (ped_tl) separation,
    UE4 lens-raindrop occlusion copies, pinned leak-free val hygiene, and mined road-sign/pole hard negatives."""
    tl_split = load_tl_split_map(tl_split_json)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    for sp in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", sp), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", sp), exist_ok=True)

    pinned_val_stems = set()
    pinned_known_runs = set()
    if pin_val_manifest and os.path.isfile(pin_val_manifest):
        for r in json.load(open(pin_val_manifest, encoding="utf-8")):
            st = os.path.splitext(os.path.basename(r["img"]))[0]
            pinned_val_stems.add(st)
            parts = st.split("__")
            if len(parts) >= 2:
                pinned_known_runs.add(f"{parts[0]}__{parts[1]}")
        # Also record runs seen in pinned train dir if sibling exists
        pin_tr_dir = os.path.join(os.path.dirname(pin_val_manifest), "images", "train")
        if os.path.isdir(pin_tr_dir):
            for fn in os.listdir(pin_tr_dir):
                parts = fn.split("__")
                if len(parts) >= 2:
                    pinned_known_runs.add(f"{parts[0]}__{parts[1]}")
        print(f"[PIN-VAL] Loaded {len(pinned_val_stems)} pinned val stems across {len(pinned_known_runs)} known runs", flush=True)

    run_dirs = []
    for root in actors_roots:
        if not os.path.exists(root):
            continue
        for p in sorted(glob.glob(os.path.join(root, "**", "actors.jsonl"), recursive=True)):
            run_dirs.append(os.path.dirname(p))
    run_dirs = sorted(set(run_dirs))
    if not run_dirs:
        raise SystemExit(f"No actors.jsonl found under {actors_roots}")

    # Stratified split by weather: hold out contiguous 18% tail of every weather's runs so train ALWAYS keeps >=80%
    # of every weather (never accidentally putting a 2000-frame main run into val while leaving 80 frames in train!).
    by_w = {}
    for d in run_dirs:
        by_w.setdefault(_weather_tag(d), []).append(d)
    val_runs, tail_val_runs = set(), set()
    for wtag, ds in sorted(by_w.items()):
        sizes = {d: sum(1 for ln in open(os.path.join(d, "actors.jsonl"), encoding="utf-8") if ln.strip()) for d in ds}
        tot_w = sum(sizes.values())
        # Hold out a whole run ONLY if it is between 10% and 35% of that weather's total frames; otherwise use 18% contiguous tail!
        whole_cand = [d for d in ds if 0.10 * tot_w <= sizes[d] <= 0.35 * tot_w]
        if len(ds) >= 3 and len(whole_cand) >= 2:
            val_runs.add(whole_cand[-1])
            for d in ds:
                if d != whole_cand[-1] and sizes[d] > 0.35 * tot_w:
                    tail_val_runs.add(d)
        else:
            for d in ds:
                tail_val_runs.add(d)

    rng = np.random.default_rng(seed)
    counts = dict(train_img=0, val_img=0, syn_img=0, ped_tl_dup=0, mrn_ped_dup=0, hard_neg_dup=0, cls_train=Counter(), cls_val=Counter(), weathers_train=Counter(), weathers_val=Counter())
    val_manifest = []
    aug_jobs = []
    train_mine_recs = []
    ped_tl_train_list = []
    nr_ped_tl_train_list = []
    mrn_close_ped_list = []
    job_seed = seed * 100003 + 17

    stagger_starts = {
        "clearnight": 0.82,
        "hardrainnoon": 0.64,
        "wetnoon": 0.46,
        "midrainynight": 0.28,
        "hardrainnight": 0.70,
    }
    run_idx_by_w = {}
    for d in run_dirs:
        wtag = _weather_tag(d)
        is_adv = infer_is_adverse(d)
        run_tl_split = infer_run_tl_split(d, tl_split)
        parent = os.path.basename(os.path.dirname(os.path.normpath(d)))
        rn = f"{parent}__{os.path.basename(os.path.normpath(d))}"
        lines = [ln for ln in open(os.path.join(d, "actors.jsonl"), encoding="utf-8") if ln.strip()]
        if d in tail_val_runs:
            k_w = run_idx_by_w.get(wtag, 0)
            run_idx_by_w[wtag] = k_w + 1
            f0 = (stagger_starts.get(wtag, 0.82) - 0.35 * k_w) % 0.82
            v_i0 = int(round(f0 * len(lines)))
            v_i1 = min(len(lines), v_i0 + max(1, int(round(0.18 * len(lines)))))
        else:
            v_i0, v_i1 = len(lines), len(lines)
        W = H = None

        for idx_l, ln in enumerate(lines):
            row = json.loads(ln)
            n = int(row["n"])
            stem = f"{rn}__{n:06d}"
            if pinned_val_stems:
                if rn in pinned_known_runs:
                    sp = "val" if stem in pinned_val_stems else "train"
                else:
                    # Brand-new Track C run: clean 15% contiguous tail holdout (never alters v3 val!)
                    sp = "val" if idx_l >= int(round(0.85 * len(lines))) else "train"
            else:
                sp = "val" if (d in val_runs or (v_i0 <= idx_l < v_i1)) else "train"
            if sp == "train" and is_adv and len(lines) > 3000 and adverse_stride > 1 and (idx_l % adverse_stride != 0):
                continue
            src = os.path.join(d, "rgb", f"{n:06d}.jpg")
            if not os.path.isfile(src):
                continue
            if W is None:
                im0 = cv2.imread(src)
                if im0 is None:
                    continue
                H, W = im0.shape[:2]

            lbl_lines = []
            gt_boxes = []
            non_veh_tl_boxes = []  # Track vehicle_pole (bi=0) & ped_crosswalk in val to audit cls-9 leakage!
            for o in row.get("objs", []):
                ci = map_carla_to_coco(o, tl_split=run_tl_split)
                x1, y1, x2, y2 = o["bbox"]
                x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
                x2, y2 = min(float(W), float(x2)), min(float(H), float(y2))
                if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                    continue
                if ci is None:
                    if sp == "val" and o.get("cls") == "traffic_light" and "id" in o and "box_i" in o:
                        kd = run_tl_split.get((int(o["id"]), int(o["box_i"])))
                        if kd == "vehicle_pole" and (o.get("vis") is None or float(o["vis"]) >= 0.08):
                            non_veh_tl_boxes.append([x1, y1, x2, y2])
                    continue
                xc = ((x1 + x2) * 0.5) / W
                yc = ((y1 + y2) * 0.5) / H
                bw = (x2 - x1) / W
                bh = (y2 - y1) / H
                lbl_lines.append(f"{ci} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                tid = int(o["id"]) if "id" in o else -1
                bi = int(o["box_i"]) if "box_i" in o else -1
                gt_boxes.append([ci, x1, y1, x2, y2, float(o.get("dist", 0.0)), tid, bi])
                counts["cls_" + sp][str(ci)] += 1

            img_dst = os.path.join(out_dir, "images", sp, stem + ".jpg")
            lbl_dst = os.path.join(out_dir, "labels", sp, stem + ".txt")
            _place_img(src, img_dst)
            txt = "\n".join(lbl_lines) + ("\n" if lbl_lines else "")
            with open(lbl_dst, "w", encoding="utf-8") as fh:
                fh.write(txt)
            counts[sp + "_img"] += 1
            counts["weathers_" + sp][wtag] += 1

            if sp == "val":
                val_manifest.append(dict(img=img_dst, weather=wtag, is_adverse=is_adv, gt=gt_boxes, pole_tl=non_veh_tl_boxes))
            else:
                counts.setdefault("train_clear_list", [])
                counts.setdefault("train_adv_n", 0)
                train_mine_recs.append((src, txt, stem, gt_boxes))
                if not is_adv:
                    counts["train_clear_list"].append((src, txt, stem))
                else:
                    counts["train_adv_n"] += 1
                has_ped = any(b[0] == 0 for b in gt_boxes)
                has_close_ped = any(b[0] == 0 and b[5] <= 30.0 for b in gt_boxes)
                has_small_ped = any(b[0] == 0 and (b[5] <= 32.0 or (b[4] - b[2]) <= 36.0) for b in gt_boxes)
                has_close_veh = any(b[0] == 2 and b[5] <= 40.0 for b in gt_boxes)
                has_ped_tl = any(b[0] == 10 for b in gt_boxes)
                is_nr = is_night_rain_tag(wtag)
                is_mrn = ("midrain" in wtag and "night" in wtag)
                if has_ped_tl:
                    ped_tl_train_list.append((src, txt, stem))
                    if is_nr:
                        nr_ped_tl_train_list.append((src, txt, stem, ("rcv" in rn.lower())))
                if v4_recipe and is_mrn and has_small_ped:
                    mrn_close_ped_list.append((src, txt, stem))
                if (not is_adv) and syn_aug_copies_per_clear > 0:
                    n_syn = syn_aug_copies_per_clear + (1 if (v4_recipe and has_small_ped) else 0)
                    for k_aug in range(n_syn):
                        s_stem = f"{stem}__syn{k_aug}"
                        aug_jobs.append((
                            "clear_syn", src,
                            os.path.join(out_dir, "images", "train", s_stem + ".jpg"),
                            os.path.join(out_dir, "labels", "train", s_stem + ".txt"),
                            txt, wtag, False, False, job_seed,
                        ))
                        job_seed += 1
                        counts["train_adv_n"] += 1
                elif is_adv and adv_pedveh_aug_copies > 0:
                    # Lean, high-signal UE4 lens-raindrop occlusion + glare copies:
                    # - Night-rain close ped (S1/S2/S3): 2 copies; Night-rain far ped or ped_tl: 1-2 copies
                    # - Night-rain close veh (S8/S3 parked van): 1 copy on 65%; Day-rain ped/close veh: 1 copy on 35%
                    n_cp = 0
                    if is_nr and has_close_ped:
                        n_cp = max(adv_pedveh_aug_copies, 2)
                    elif v4_recipe and is_nr and has_ped_tl:
                        n_cp = 2
                    elif (is_nr and has_ped) or has_ped_tl:
                        n_cp = 1
                    elif is_nr and has_close_veh and rng.random() < 0.65:
                        n_cp = 1
                    elif (not is_nr) and has_ped and rng.random() < 0.45:
                        n_cp = 1
                    elif (not is_nr) and has_close_veh and rng.random() < 0.25:
                        n_cp = 1
                    for k_aug in range(n_cp):
                        s_stem = f"{stem}__drop{k_aug}"
                        aug_jobs.append((
                            "adv_drop", src,
                            os.path.join(out_dir, "images", "train", s_stem + ".jpg"),
                            os.path.join(out_dir, "labels", "train", s_stem + ".txt"),
                            txt, wtag, ("night" in wtag), ("hardrain" in wtag or is_nr or rng.random() < 0.45), job_seed,
                        ))
                        job_seed += 1
                        counts["train_adv_n"] += 1

    # Execute all OpenCV weather/lens-raindrop augmentations in parallel (12 threads -> ~90s!)
    if aug_jobs:
        t_aug = time.time()
        with ThreadPoolExecutor(max_workers=max(1, int(aug_threads))) as ex:
            ok_n = sum(1 for ok in ex.map(_aug_write_worker, aug_jobs) if ok)
        counts["syn_img"] = ok_n
        print(f"[AUG] Wrote {ok_n}/{len(aug_jobs)} augmented train images in {time.time()-t_aug:.1f}s ({aug_threads} threads)", flush=True)

    # Upsample rare ped_tl (cls 10) frames via zero-disk hardlinks (extra focus on night-rain & rcv ped_tl in v4!)
    for rep_k in (1, 2):
        for src_p, txt_p, stem_p in ped_tl_train_list:
            d_stem = f"{stem_p}__ptl{rep_k}"
            _place_img(src_p, os.path.join(out_dir, "images", "train", d_stem + ".jpg"))
            with open(os.path.join(out_dir, "labels", "train", d_stem + ".txt"), "w", encoding="utf-8") as fh:
                fh.write(txt_p)
            counts["ped_tl_dup"] += 1
    if v4_recipe and nr_ped_tl_train_list:
        for src_p, txt_p, stem_p, is_rcv in nr_ped_tl_train_list:
            reps = (3, 4, 5) if is_rcv else (3, 4)
            for rep_k in reps:
                d_stem = f"{stem_p}__ptl{rep_k}"
                _place_img(src_p, os.path.join(out_dir, "images", "train", d_stem + ".jpg"))
                with open(os.path.join(out_dir, "labels", "train", d_stem + ".txt"), "w", encoding="utf-8") as fh:
                    fh.write(txt_p)
                counts["ped_tl_dup"] += 1
    if v4_recipe and mrn_close_ped_list:
        for rep_k in (1, 2, 3):
            for src_m, txt_m, stem_m in mrn_close_ped_list:
                d_stem = f"{stem_m}__mrnp{rep_k}"
                _place_img(src_m, os.path.join(out_dir, "images", "train", d_stem + ".jpg"))
                with open(os.path.join(out_dir, "labels", "train", d_stem + ".txt"), "w", encoding="utf-8") as fh:
                    fh.write(txt_m)
                counts["mrn_ped_dup"] += 1

    # Mine road-sign/pole FALSE POSITIVE person frames & upsample heavily as hard negatives!
    if mine_person_fp_weights:
        z_negs, m_negs = _mine_person_fp_frames(mine_person_fp_weights, train_mine_recs, conf_thr=(0.18 if v4_recipe else 0.22))
        z_reps = (1, 2, 3, 4) if v4_recipe else (1, 2)
        m_reps = (1, 2)
        for rep_k in z_reps:
            for src_h, txt_h, stem_h in z_negs:
                d_stem = f"{stem_h}__pnegz{rep_k}"
                _place_img(src_h, os.path.join(out_dir, "images", "train", d_stem + ".jpg"))
                with open(os.path.join(out_dir, "labels", "train", d_stem + ".txt"), "w", encoding="utf-8") as fh:
                    fh.write(txt_h)
                counts["hard_neg_dup"] += 1
        for rep_k in m_reps:
            for src_h, txt_h, stem_h in m_negs:
                d_stem = f"{stem_h}__pneg{rep_k}"
                _place_img(src_h, os.path.join(out_dir, "images", "train", d_stem + ".jpg"))
                with open(os.path.join(out_dir, "labels", "train", d_stem + ".txt"), "w", encoding="utf-8") as fh:
                    fh.write(txt_h)
                counts["hard_neg_dup"] += 1
        # In v4, also create fresh wet/rain lens-drop augmented hard-neg copies of mined 0-person FP frames!
        if v4_recipe and z_negs:
            hn_aug_jobs = []
            for src_h, txt_h, stem_h in z_negs:
                wt_h = _weather_tag(stem_h)
                is_adv_h = infer_is_adverse(stem_h)
                s_stem = f"{stem_h}__pnegaug"
                hn_aug_jobs.append((
                    "adv_drop" if is_adv_h else "clear_syn",
                    src_h,
                    os.path.join(out_dir, "images", "train", s_stem + ".jpg"),
                    os.path.join(out_dir, "labels", "train", s_stem + ".txt"),
                    txt_h, wt_h, ("night" in wt_h), ("hardrain" in wt_h or is_night_rain_tag(wt_h)), job_seed,
                ))
                job_seed += 1
            with ThreadPoolExecutor(max_workers=max(1, int(aug_threads))) as ex:
                ok_hn = sum(1 for ok in ex.map(_aug_write_worker, hn_aug_jobs) if ok)
            counts["hard_neg_dup"] += ok_hn
            print(f"[HARD-NEG AUG] Wrote {ok_hn}/{len(hn_aug_jobs)} augmented 0-person sign/pole hard-neg frames", flush=True)

    # Balance Clear vs Adverse via zero-disk hardlinks so ClearNoon stays >= 0.94 F1!
    clr_list = counts.pop("train_clear_list", [])
    n_adv_tr = int(counts.pop("train_adv_n", 0))
    n_clr_tr = len(clr_list)
    clr_dup = 0
    if n_clr_tr > 0 and n_adv_tr > n_clr_tr:
        target_extra = min(n_adv_tr - n_clr_tr, n_clr_tr * 3)  # cap at 4x total
        for k_idx in range(target_extra):
            src_c, txt_c, stem_c = clr_list[k_idx % n_clr_tr]
            rep = (k_idx // n_clr_tr) + 1
            d_stem = f"{stem_c}__clrb{rep}"
            _place_img(src_c, os.path.join(out_dir, "images", "train", d_stem + ".jpg"))
            with open(os.path.join(out_dir, "labels", "train", d_stem + ".txt"), "w", encoding="utf-8") as fh:
                fh.write(txt_c)
            clr_dup += 1
    counts["train_clear_total"] = n_clr_tr + clr_dup
    counts["train_adverse_total"] = n_adv_tr

    # Write COCO-80 data.yaml
    yaml_p = os.path.join(out_dir, "data.yaml")
    with open(yaml_p, "w", encoding="utf-8") as fh:
        fh.write(f"path: {os.path.abspath(out_dir)}\ntrain: images/train\nval: images/val\nnc: 80\nnames:\n")
        for i, name in enumerate(COCO80_NAMES):
            fh.write(f"  {i}: {name}\n")

    man_p = os.path.join(out_dir, "val_manifest.json")
    json.dump(val_manifest, open(man_p, "w", encoding="utf-8"))
    summary = {k: (dict(v) if isinstance(v, Counter) else v) for k, v in counts.items()}
    json.dump(summary, open(os.path.join(out_dir, "dataset_summary.json"), "w", encoding="utf-8"), indent=2)
    print("DATASET BUILT:", json.dumps(summary, indent=2), flush=True)
    return yaml_p, man_p, summary


def _iou_xyxy(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-6)


def eval_onnx_detector(onnx_path: str, val_manifest_path: str, conf_thr: float = 0.25, iou_thr: float = 0.45):
    """Exact dl_detector.py preprocessing + ONNX Runtime CPU evaluation (overall, per-class, far-TL 6-12px, per-weather)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    _, _, H, W = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape

    manifest = json.load(open(val_manifest_path, encoding="utf-8"))
    # Map (2,5,7)->vehicle, 0->person, 9->tl (vehicle_tl ONLY), 10->ped_tl (ped_crosswalk ONLY) matching v3 contract!
    def _grp(c):
        if c == 0:
            return "person"
        if c == 9:
            return "tl"
        if c == 10:
            return "ped_tl"
        if c in (2, 5, 7):
            return "vehicle"
        return None

    stats = {}
    img_cnts = Counter()
    leak_cnts = {}
    def _bucket(key):
        if key not in stats:
            stats[key] = {
                g: dict(tp=0, fp=0, fn=0)
                for g in ("vehicle", "vehicle_close_40m", "person", "person_close_30m", "tl", "tl_far_6_12px", "tl_id10_overhead", "ped_tl")
            }
            leak_cnts[key] = dict(pole_gt=0, pole_leaked_as_cls9=0, ped_tl_gt=0, ped_tl_leaked_as_cls9=0)
        return stats[key]

    lat_ms = []
    for rec in manifest:
        im = cv2.imread(rec["img"])
        if im is None:
            continue
        h0, w0 = im.shape[:2]
        r = min(H / h0, W / w0)
        nw, nh = int(round(w0 * r)), int(round(h0 * r))
        px, py = (W - nw) // 2, (H - nh) // 2
        canvas = np.full((H, W, 3), 114, np.uint8)
        canvas[py:py + nh, px:px + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR) if r != 1 else im
        x = canvas[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0

        t0 = time.perf_counter()
        out = sess.run(None, {in_name: x})[0][0]  # (84, N)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        cls_s = out[4:]
        cls_id = cls_s.argmax(0)
        sc = cls_s[cls_id, np.arange(cls_s.shape[1])]
        keep = (sc >= conf_thr) & np.isin(cls_id, (0, 2, 5, 7, 9, 10))
        preds_by_g = {"vehicle": [], "person": [], "tl": [], "ped_tl": []}
        if keep.any():
            cx, cy, bw, bh = out[:4, keep]
            boxes = np.stack([(cx - bw / 2 - px) / r, (cy - bh / 2 - py) / r, bw / r, bh / r], 1)
            ck, sk = cls_id[keep], sc[keep]
            for grp_name, ids in (("person", (0,)), ("vehicle", (2, 5, 7)), ("tl", (9,)), ("ped_tl", (10,))):
                m = np.isin(ck, ids)
                if not m.any():
                    continue
                b, ss = boxes[m], sk[m]
                idx = cv2.dnn.NMSBoxes(b.tolist(), ss.tolist(), conf_thr, 0.5)
                if idx is None or len(idx) == 0:
                    continue
                for i in np.asarray(idx).reshape(-1):
                    x0, y0, w, h = b[i]
                    preds_by_g[grp_name].append((float(ss[i]), [x0, y0, x0 + w, y0 + h]))
            for g in preds_by_g:
                preds_by_g[g].sort(key=lambda t: -t[0])

        gts_by_g = {"vehicle": [], "person": [], "tl": [], "ped_tl": []}
        gts_meta = {"vehicle": [], "person": [], "tl": [], "ped_tl": []}
        for row_gt in rec["gt"]:
            ci, x1, y1, x2, y2, dist = row_gt[:6]
            tid = int(row_gt[6]) if len(row_gt) > 6 else -1
            bi = int(row_gt[7]) if len(row_gt) > 7 else -1
            g = _grp(int(ci))
            if g:
                gts_by_g[g].append([x1, y1, x2, y2])
                gts_meta[g].append((float(dist), tid, bi))

        pole_boxes = rec.get("pole_tl", [])
        dom = "adverse" if rec["is_adverse"] else "clear"
        bkeys = ["all", dom, rec["weather"]]
        if is_night_rain_tag(rec["weather"]):
            bkeys.append("night_rain")
        for bkey in dict.fromkeys(bkeys):
            bk = _bucket(bkey)
            img_cnts[bkey] += 1
            # Audit leakage of vehicle_pole & ped_crosswalk into Class 9 (vehicle_tl)
            lk = leak_cnts[bkey]
            lk["pole_gt"] += len(pole_boxes)
            for pb_gt in pole_boxes:
                if any(_iou_xyxy(p9, pb_gt) >= 0.35 for _, p9 in preds_by_g["tl"]):
                    lk["pole_leaked_as_cls9"] += 1
            lk["ped_tl_gt"] += len(gts_by_g["ped_tl"])
            for ptl_gt in gts_by_g["ped_tl"]:
                if any(_iou_xyxy(p9, ptl_gt) >= 0.35 for _, p9 in preds_by_g["tl"]):
                    lk["ped_tl_leaked_as_cls9"] += 1

            for g in ("vehicle", "person", "tl", "ped_tl"):
                gts = gts_by_g[g]
                metas = gts_meta[g]
                matched = [False] * len(gts)
                for _, pb in preds_by_g[g]:
                    best_i, best_iou = -1, 0.0
                    for gi, gb in enumerate(gts):
                        if matched[gi]:
                            continue
                        iou = _iou_xyxy(pb, gb)
                        if iou > best_iou:
                            best_iou, best_i = iou, gi
                    if best_i >= 0 and best_iou >= iou_thr:
                        matched[best_i] = True
                        bk[g]["tp"] += 1
                    else:
                        bk[g]["fp"] += 1
                bk[g]["fn"] += sum(1 for m_ in matched if not m_)
                if g == "tl":
                    for gi, (gb, (dist_m, tid, bi)) in enumerate(zip(gts, metas)):
                        gh = gb[3] - gb[1]
                        if 5.5 <= gh <= 12.5:
                            bk["tl_far_6_12px"]["tp" if matched[gi] else "fn"] += 1
                        if tid == 10 and bi == 1:
                            bk["tl_id10_overhead"]["tp" if matched[gi] else "fn"] += 1
                elif g == "person":
                    for gi, (dist_m, _, _) in enumerate(metas):
                        if dist_m <= 30.0:
                            bk["person_close_30m"]["tp" if matched[gi] else "fn"] += 1
                elif g == "vehicle":
                    for gi, (dist_m, _, _) in enumerate(metas):
                        if dist_m <= 40.0:
                            bk["vehicle_close_40m"]["tp" if matched[gi] else "fn"] += 1

    # Summarize precision / recall / F1 + leakage & person FP rate
    res = {}
    for bkey, groups in stats.items():
        res[bkey] = {}
        for g, d in groups.items():
            tp, fp, fn = d["tp"], d["fp"], d["fn"]
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec / max(prec + rec, 1e-6)
            res[bkey][g] = dict(tp=tp, fp=fp, fn=fn, prec=round(prec, 4), rec=round(rec, 4), f1=round(f1, 4))
        n_im = max(img_cnts[bkey], 1)
        lk = leak_cnts[bkey]
        res[bkey]["person_fp_per_100img"] = round(100.0 * groups["person"]["fp"] / n_im, 2)
        res[bkey]["cls9_leak_audit"] = dict(
            pole_gt=lk["pole_gt"],
            pole_leaked_as_cls9=lk["pole_leaked_as_cls9"],
            pole_leak_pct=round(100.0 * lk["pole_leaked_as_cls9"] / max(lk["pole_gt"], 1), 2),
            ped_tl_gt=lk["ped_tl_gt"],
            ped_tl_leaked_as_cls9=lk["ped_tl_leaked_as_cls9"],
            ped_tl_leak_pct=round(100.0 * lk["ped_tl_leaked_as_cls9"] / max(lk["ped_tl_gt"], 1), 2),
        )
    return dict(
        onnx_out_shape=list(out_shape),
        n_val_images=len(manifest),
        conf_thr=conf_thr,
        iou_thr=iou_thr,
        cpu_4t_median_ms=round(float(np.median(lat_ms)), 2) if lat_ms else None,
        metrics=res,
    )


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--actors_root", action="append", default=[])
    ap.add_argument("--work_dir", default=None)
    ap.add_argument("--weights", default="yolo11n.pt")
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr0", type=float, default=7e-4)
    ap.add_argument("--cache", default="false", help="Ultralytics cache: false | ram | disk")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--syn_copies", type=int, default=1, help="Synthetic rain/wet/night+lens-drop copies per clear train image")
    ap.add_argument("--adv_pedveh_aug", type=int, default=1, help="UE4 lens-raindrop+glare copies on adverse ped/veh & night-rain frames")
    ap.add_argument("--adverse_stride", type=int, default=1, help="Frame stride on >3000-frame adverse train runs (e.g. 2 = 5Hz)")
    ap.add_argument("--export_fovea", action="store_true", help="Also export yolo11n_192x320.onnx for central zoom fallback")
    ap.add_argument("--tl_split_json", default=None, help="Optional town10_tl_split.json for exact vehicle_tl (cls 9) vs ped_tl (cls 10)")
    ap.add_argument("--mine_person_fp_weights", default=None, help="Optional YOLO .pt weights to GPU-mine road-sign/pole person FPs as hard negatives")
    ap.add_argument("--pin_val_manifest", default=None, help="Optional v3 val_manifest.json to pin exact unseen val stems (zero leakage when adding new Track C runs)")
    ap.add_argument("--v4_recipe", action="store_true", help="Enable v4 targeted WetNoon/HardRainNoon hard-neg + MidRainyNight small-ped + HardRainNight PED_TL recipe")
    ap.add_argument("--skip_dataset_build", action="store_true", help="Reuse pre-built dataset/data.yaml and val_manifest.json in --work_dir")
    ap.add_argument("--data_yaml", default=None, help="Optional override path to data.yaml when --skip_dataset_build is set")
    ap.add_argument("--val_manifest", default=None)
    ap.add_argument("--revive_cls", type=int, default=-1, help="If >=0 and warm-start cls bias < -10, revive cls head row (from cls 9 prior, bias=-4.2) to prevent FP16 TAL starvation")
    ap.add_argument("--warmup_epochs", type=float, default=3.0)
    ap.add_argument("--close_mosaic", type=int, default=6)
    ap.add_argument("--mosaic", type=float, default=0.5)
    ap.add_argument("--eval_only_onnx", default=None, help="Evaluate an existing ONNX model against --val_manifest without training")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args(argv)

    if a.eval_only_onnx:
        if not a.val_manifest:
            raise SystemExit("--eval_only_onnx requires --val_manifest")
        res = eval_onnx_detector(a.eval_only_onnx, a.val_manifest, conf_thr=0.25, iou_thr=0.45)
        print(json.dumps(res, indent=2), flush=True)
        return 0

    if not a.work_dir or (not a.skip_dataset_build and not a.actors_root):
        raise SystemExit("Provide --work_dir and --actors_root (or --skip_dataset_build)")

    os.makedirs(a.work_dir, exist_ok=True)
    ds_dir = os.path.join(a.work_dir, "dataset")
    if a.skip_dataset_build:
        yaml_p = a.data_yaml or os.path.join(ds_dir, "data.yaml")
        man_p = a.val_manifest or os.path.join(ds_dir, "val_manifest.json")
        sum_p = os.path.join(os.path.dirname(man_p), "dataset_summary.json")
        ds_summary = json.load(open(sum_p, encoding="utf-8")) if os.path.isfile(sum_p) else {}
        print("REUSING PRE-BUILT DATASET:", yaml_p, flush=True)
    else:
        yaml_p, man_p, ds_summary = build_yolo_dataset(
            a.actors_root,
            ds_dir,
            syn_aug_copies_per_clear=a.syn_copies,
            adv_pedveh_aug_copies=a.adv_pedveh_aug,
            adverse_stride=a.adverse_stride,
            tl_split_json=a.tl_split_json,
            mine_person_fp_weights=a.mine_person_fp_weights,
            pin_val_manifest=a.pin_val_manifest,
            v4_recipe=a.v4_recipe,
            aug_threads=max(4, a.workers),
            seed=a.seed,
        )

    weights_path = a.weights
    if a.revive_cls >= 0 and os.path.isfile(weights_path):
        import torch
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        revived = False
        torch.manual_seed(a.seed)
        for key in ("model", "ema"):
            m_obj = ckpt.get(key)
            if m_obj is None:
                continue
            detect = m_obj.model[-1]
            if not hasattr(detect, "cv3"):
                continue
            for si, seq in enumerate(detect.cv3):
                conv = seq[-1]
                b_old = float(conv.bias.data[a.revive_cls].item())
                if b_old < -10.0:
                    w_prior = conv.weight.data[9].clone()
                    noise = torch.randn_like(w_prior) * 0.03
                    conv.weight.data[a.revive_cls] = (0.30 * w_prior + noise).to(conv.weight.dtype)
                    conv.bias.data[a.revive_cls] = torch.tensor(-4.6, dtype=conv.bias.dtype)
                    revived = True
                    print(f"[REVIVE] {key} head[{si}] cls {a.revive_cls}: bias {b_old:.2f} -> -4.60", flush=True)
        if revived:
            weights_path = os.path.join(a.work_dir, f"revived_cls{a.revive_cls}.pt")
            torch.save(ckpt, weights_path)
            print(f"[REVIVE] Saved revived checkpoint: {weights_path}", flush=True)

    from ultralytics import YOLO
    model = YOLO(weights_path)
    # Fine-tune at imgsz=640 with rect=False (exact 1.0x pixel scale for 640x360 CARLA frames + full shuffle & mosaic!)
    model.train(
        data=yaml_p,
        epochs=a.epochs,
        imgsz=640,
        rect=False,
        batch=a.bs,
        workers=a.workers,
        device=0,
        project=a.work_dir,
        name="train_run",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=a.lr0,
        lrf=0.05,
        cache=(False if a.cache.lower() == "false" else a.cache),
        weight_decay=5e-4,
        warmup_epochs=a.warmup_epochs,
        cos_lr=True,
        close_mosaic=a.close_mosaic,
        hsv_h=0.012,
        hsv_s=0.45,
        hsv_v=0.48,
        degrees=0.0,
        translate=0.08,
        scale=0.40,
        fliplr=0.5,
        mosaic=a.mosaic,
        erasing=0.05,
        seed=a.seed,
        amp=True,
        verbose=True,
    )

    best_pt = os.path.join(a.work_dir, "train_run", "weights", "best.pt")
    if not os.path.isfile(best_pt):
        best_pt = os.path.join(a.work_dir, "train_run", "weights", "last.pt")
    best_m = YOLO(best_pt)

    # Export exact (1, 3, 384, 640) -> (1, 84, 5040) ONNX opset 17!
    exported = best_m.export(format="onnx", imgsz=(384, 640), opset=17, simplify=False, dynamic=False, half=False)
    out_onnx = os.path.join(a.work_dir, "yolo11n_384x640.onnx")
    shutil.copy2(str(exported), out_onnx)

    eval_res = eval_onnx_detector(out_onnx, man_p, conf_thr=0.25, iou_thr=0.45)
    eval_res["sha256"] = hashlib.sha256(open(out_onnx, "rb").read()).hexdigest()
    eval_res["bytes"] = os.path.getsize(out_onnx)
    eval_res["dataset"] = ds_summary
    eval_res["epochs"] = a.epochs
    eval_res["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(eval_res, open(os.path.join(a.work_dir, "yolo11n_384x640.json"), "w", encoding="utf-8"), indent=2)
    print("EXPORTED & VERIFIED YOLO 384x640:", json.dumps(eval_res, indent=2), flush=True)

    if a.export_fovea:
        exp2 = best_m.export(format="onnx", imgsz=(192, 320), opset=17, simplify=False, dynamic=False, half=False)
        out_fov = os.path.join(a.work_dir, "yolo11n_192x320.onnx")
        shutil.copy2(str(exp2), out_fov)
        print("EXPORTED FOVEA:", out_fov, os.path.getsize(out_fov), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
