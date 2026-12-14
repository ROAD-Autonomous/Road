"""Laptop CPU ONNX verification, SHA256 integrity & latency gate for all V15/V16 all-weather + day/night models.

Checks:
  1. wp_head_aux.onnx     : inputs [img, v, cmd, t_stop], outputs [mu, b, lat_mu, lat_b, aux_seg(1,3,36,112) in [0,1]], <= 15 ms (4T)
  2. yolo11n_384x640.onnx : input images (1,3,384,640), output output0 (1,84,5040) COCO-80 drop-in parity
  3. yolo11n_192x320.onnx : input images (1,3,192,320), output output0 (1,84,1260) side/fovea COCO-80 parity
  4. light_cls.onnx       : input x (N,3,32,16), output logits (N,4)
  5. busstop_det.onnx     : input x (N,3,128,192), output out (N,2)
  6. busstop_right_det.onnx: input x (N,3,128,192), output out (N,2)

Optional integrity check:
  --check-sha256      : verify all entries in models/SHA256SUMS.txt AND require all 6 active ONNX models to match
  --sha256-only       : fast (<1s) SHA256-only integrity check (skip ONNXRuntime latency benchmark)
  --write-sha256      : regenerate models/SHA256SUMS.txt for the 6 deployed ONNX models + companion JSON/README metadata
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

ACTIVE_ONNX_MODELS = (
    "wp_head_aux.onnx",
    "yolo11n_384x640.onnx",
    "yolo11n_192x320.onnx",
    "light_cls.onnx",
    "busstop_det.onnx",
    "busstop_right_det.onnx",
)

ACTIVE_METADATA_FILES = (
    "wp_head_aux.json",
    "yolo11n_384x640.json",
    "light_cls.json",
    "busstop_det.json",
    "busstop_right_det.json",
    "README.md",
)


def sha256_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def parse_sha256sums(sums_path: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    with open(sums_path, encoding="utf-8") as fh:
        for ln_no, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise ValueError(f"Malformed SHA256SUMS line {ln_no}: {raw!r}")
            digest, fname = parts[0].lower(), parts[1].strip().lstrip("*")
            if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError(f"Invalid SHA256 digest on line {ln_no}: {digest!r}")
            entries[fname] = digest
    return entries


def verify_sha256sums(models_dir: str, sums_path: str, required_models: tuple[str, ...] = ACTIVE_ONNX_MODELS) -> tuple[bool, dict]:
    if not os.path.isfile(sums_path):
        return False, dict(status="FAIL", sums_file=sums_path, error="SHA256SUMS file missing")
    try:
        expected = parse_sha256sums(sums_path)
    except ValueError as exc:
        return False, dict(status="FAIL", sums_file=sums_path, error=str(exc))
    if not expected:
        return False, dict(status="FAIL", sums_file=sums_path, error="SHA256SUMS file is empty")

    checked = {}
    mismatches = []
    missing_files = []
    missing_required = [m for m in required_models if m not in expected]

    for fname, exp_hash in expected.items():
        p = os.path.join(models_dir, fname)
        if not os.path.isfile(p):
            missing_files.append(fname)
            checked[fname] = dict(status="MISSING", expected=exp_hash)
            continue
        got_hash = sha256_file(p)
        ok = got_hash == exp_hash
        if not ok:
            mismatches.append(fname)
        checked[fname] = dict(status="PASS" if ok else "MISMATCH", expected=exp_hash, actual=got_hash)

    passed = (not mismatches) and (not missing_files) and (not missing_required)
    return passed, dict(
        status="PASS" if passed else "FAIL",
        sums_file=sums_path,
        n_checked=len(expected),
        missing_required_models=missing_required,
        missing_files=missing_files,
        mismatches=mismatches,
        files=checked,
    )


def write_sha256sums(models_dir: str, sums_path: str) -> dict:
    lines = []
    written = {}
    for fname in ACTIVE_ONNX_MODELS + ACTIVE_METADATA_FILES:
        p = os.path.join(models_dir, fname)
        if not os.path.isfile(p):
            if fname in ACTIVE_ONNX_MODELS:
                raise FileNotFoundError(f"Required active ONNX model missing: {p}")
            continue
        digest = sha256_file(p)
        lines.append(f"{digest}  {fname}\n")
        written[fname] = digest
    with open(sums_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(lines)
    return dict(sums_file=sums_path, n_written=len(written), files=written)


def bench_sess(path: str, feed: dict, threads: int, n: int = 80, warm: int = 12):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    outs = None
    for _ in range(warm):
        outs = sess.run(None, feed)
    ms = []
    for _ in range(n):
        t0 = time.perf_counter()
        outs = sess.run(None, feed)
        ms.append((time.perf_counter() - t0) * 1000.0)
    return sess, outs, round(float(np.median(ms)), 2), round(float(np.percentile(ms, 90)), 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models_dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models"))
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--check-sha256", "--check_sha256", dest="check_sha256", action="store_true",
                    help="Verify deployed models & metadata against SHA256SUMS.txt")
    ap.add_argument("--sha256-only", "--sha256_only", dest="sha256_only", action="store_true",
                    help="Run fast SHA256SUMS verification only (skip ONNXRuntime latency benchmark)")
    ap.add_argument("--write-sha256", "--write_sha256", dest="write_sha256", action="store_true",
                    help="Regenerate SHA256SUMS.txt for the 6 active ONNX models + metadata")
    ap.add_argument("--sha256-file", "--sha256_file", dest="sha256_file", default=None,
                    help="Path to SHA256SUMS.txt (default: <models_dir>/SHA256SUMS.txt)")
    a = ap.parse_args(argv)

    sums_path = a.sha256_file or os.path.join(a.models_dir, "SHA256SUMS.txt")
    if a.write_sha256:
        res = write_sha256sums(a.models_dir, sums_path)
        print(json.dumps(res, indent=2))
        return 0

    if a.sha256_only:
        sha_ok, sha_rep = verify_sha256sums(a.models_dir, sums_path)
        print(json.dumps({"sha256_verification": sha_rep}, indent=2))
        return 0 if sha_ok else 1

    rng = np.random.default_rng(42)
    report = {}
    ok_all = True

    specs = [
        (
            "wp_head_aux.onnx",
            dict(
                img=rng.standard_normal((1, 3, 72, 224)).astype(np.float32),
                v=np.array([5.0], np.float32),
                cmd=np.array([[0.0, 1.0, 0.0]], np.float32),
                t_stop=np.array([0.0], np.float32),
            ),
            4,
        ),
        ("yolo11n_384x640.onnx", dict(images=rng.random((1, 3, 384, 640)).astype(np.float32)), 4),
        ("yolo11n_192x320.onnx", dict(images=rng.random((1, 3, 192, 320)).astype(np.float32)), 4),
        ("light_cls.onnx", dict(x=rng.random((1, 3, 32, 16)).astype(np.float32)), 1),
        ("busstop_det.onnx", dict(x=rng.random((1, 3, 128, 192)).astype(np.float32)), 1),
        ("busstop_right_det.onnx", dict(x=rng.random((1, 3, 128, 192)).astype(np.float32)), 1),
    ]

    for fname, feed, thr in specs:
        p = os.path.join(a.models_dir, fname)
        if not os.path.isfile(p):
            report[fname] = dict(status="MISSING")
            ok_all = False
            continue
        sess, outs, med_ms, p90_ms = bench_sess(p, feed, threads=thr, n=a.n)
        in_info = [(i.name, list(i.shape)) for i in sess.get_inputs()]
        out_info = [(o.name, list(arr.shape)) for o, arr in zip(sess.get_outputs(), outs)]
        checks = {}
        if fname == "wp_head_aux.onnx":
            by_name = {o.name: arr for o, arr in zip(sess.get_outputs(), outs)}
            seg = by_name.get("aux_seg")
            checks["has_mu_b_lat_auxseg"] = all(k in by_name for k in ("mu", "b", "lat_mu", "lat_b", "aux_seg"))
            checks["aux_seg_shape_ok"] = seg is not None and tuple(seg.shape) == (1, 3, 36, 112)
            checks["aux_seg_prob_range_ok"] = seg is not None and float(seg.min()) >= -1e-5 and float(seg.max()) <= 1.0 + 1e-5
            checks["latency_le_15ms"] = med_ms <= 15.0
        elif fname == "yolo11n_384x640.onnx":
            checks["coco80_shape_ok"] = tuple(outs[0].shape) == (1, 84, 5040)
            checks["latency_le_48ms"] = med_ms <= 48.0
        elif fname == "yolo11n_192x320.onnx":
            checks["coco80_fovea_shape_ok"] = tuple(outs[0].shape) == (1, 84, 1260)
        elif fname == "light_cls.onnx":
            checks["logits_shape_ok"] = tuple(outs[0].shape) == (1, 4)
        else:
            checks["out_shape_ok"] = tuple(outs[0].shape) == (1, 2)
        finite_ok = all(bool(np.isfinite(arr).all()) for arr in outs)
        checks["all_finite"] = finite_ok
        passed = all(checks.values())
        ok_all &= passed
        report[fname] = dict(
            status="PASS" if passed else "FAIL",
            sha256=sha256_file(p),
            bytes=os.path.getsize(p),
            threads=thr,
            median_ms=med_ms,
            p90_ms=p90_ms,
            inputs=in_info,
            outputs=out_info,
            checks=checks,
        )

    if a.check_sha256:
        sha_ok, sha_rep = verify_sha256sums(a.models_dir, sums_path)
        report["sha256_verification"] = sha_rep
        for fname in ACTIVE_ONNX_MODELS:
            if fname in report and isinstance(report[fname], dict) and "checks" in report[fname]:
                f_ok = sha_rep.get("files", {}).get(fname, {}).get("status") == "PASS"
                report[fname]["checks"]["sha256_ok"] = f_ok
                if not f_ok:
                    report[fname]["status"] = "FAIL"
        ok_all &= sha_ok

    # Effective per-tick CPU budget (wp_head every tick; yolo every 2 ticks; busstop front+right when near stop)
    if all(report.get(k, {}).get("median_ms") is not None for k in ("wp_head_aux.onnx", "yolo11n_384x640.onnx", "light_cls.onnx", "busstop_det.onnx", "busstop_right_det.onnx")):
        tick_ms = (
            report["wp_head_aux.onnx"]["median_ms"]
            + 0.5 * report["yolo11n_384x640.onnx"]["median_ms"]
            + report["light_cls.onnx"]["median_ms"]
            + 0.5 * (report["busstop_det.onnx"]["median_ms"] + report["busstop_right_det.onnx"]["median_ms"])
        )
        report["estimated_dnn_tick_ms"] = round(tick_ms, 2)
        report["estimated_dnn_fps_cap"] = round(1000.0 / max(tick_ms, 0.1), 1)

    print(json.dumps(report, indent=2))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
