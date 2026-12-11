"""R35 E2E helper: write the R33 lathead prototype frames (index.csv of raw PNGs + auto-labels, research/lathead/
build_index.py) as recorder-format run dirs (rgb/NNNNNN.jpg q90 + labels.jsonl + meta.json), so the R35 loader / train
/ export / eval pipeline can be proven on real CARLA pixels before rec_r34 arrives. Reads the PNGs, never moves or
deletes them. W_m is null (those logs have no W GT); route_s is null.
  python -m train.lathead.from_index /workspace/lathead_data/index.csv /workspace/lathead_data/rec_from_index"""
import csv, json, os, sys
import cv2


def convert(index_csv, out_root):
    rows = list(csv.DictReader(open(index_csv)))
    runs = {}
    for r in rows:
        runs.setdefault(r["run"], []).append(r)
    made = []
    for run, rs in sorted(runs.items()):
        d = os.path.join(out_root, run.replace("/", "-") + "_20260101_000000")
        os.makedirs(os.path.join(d, "rgb"), exist_ok=True)
        with open(os.path.join(d, "labels.jsonl"), "w", encoding="utf-8") as fh:
            for n, r in enumerate(sorted(rs, key=lambda x: float(x["t"]))):
                img = cv2.imread(r["path"])
                if img is None:
                    continue
                cv2.imwrite(os.path.join(d, "rgb", f"{n:06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                fh.write(json.dumps(dict(n=n, t=float(r["t"]), route_s=None, v=float(r["v"] or 0), e_cam_m=float(r["e"]),
                                         psi_rad=float(r["psi"]), W_m=None, ctl_junction=r["junction"], src=r["path"])) + "\n")
        json.dump(dict(source=index_csv, run=run, note="R33 prototype frames re-packed (R35 E2E proof)"),
                  open(os.path.join(d, "meta.json"), "w"), indent=1)
        made.append(d)
    return made


if __name__ == "__main__":
    for d in convert(sys.argv[1], sys.argv[2]):
        print(d)
