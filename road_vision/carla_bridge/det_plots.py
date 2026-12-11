"""R8-31: figures from a det_compare results JSON (CARLA 미검증 until run on CARLA frames).
  <stem>_pr.png         precision-recall per class (blob vs YOLO11n), all distance bands pooled + one panel per band
  <stem>_confusion.png  confusion matrix (rows GT person / vehicle / bg, cols detection person / vehicle / bg) per backend x band
PR uses each detection's score. YOLO11n detections carry the network score (>= det_conf, default 0.25, so the curve starts
there); blob detections have no score, so blob is one operating point (marked as a dot). Usage:
  python -m carla_bridge.det_plots reports/carla/detcmp_<stamp>.json"""
import json, os, sys
import numpy as np

COL = {"blob": "#6b7280", "yolo": "#2563eb"}
NAME = {"blob": "blob (고전 CV)", "yolo": "YOLO11n"}

def pr_curve(records, cls, n_gt, band=None):
    """records [cls, band, score, tp] -> (recall[], precision[], kind) with kind "curve" | "point" (no scores) | "none"
    (no detections). Ties in score are one threshold step."""
    r = [x for x in records if x[0] == cls and (band is None or x[1] == band)]
    if n_gt == 0:
        return [], [], "none"
    if not r:
        return [0.0], [0.0], "none"
    scored = all(x[2] is not None for x in r)
    if not scored:
        tp = sum(x[3] for x in r)
        return [tp / n_gt], [tp / len(r)], "point"
    r.sort(key=lambda x: -x[2])
    sc = np.array([x[2] for x in r]); tp = np.cumsum([x[3] for x in r]); fp = np.cumsum([1 - x[3] for x in r])
    last = np.r_[sc[1:] != sc[:-1], True]                         # evaluate only after the last detection of each score
    return list(tp[last] / n_gt), list(tp[last] / (tp[last] + fp[last])), "curve"

def _font():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", r"C:\Windows\Fonts\malgun.ttf"):
        if os.path.exists(f):
            fm.fontManager.addfont(f); plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name(); break
    plt.rcParams["axes.unicode_minus"] = False

def plot(json_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _font()
    d = json.load(open(json_path, encoding="utf-8")); res = d["results"]
    stem = os.path.splitext(json_path)[0]
    bands = next(iter(res.values()))["confusion"]["bands"]
    # PR: rows = class, cols = pooled + bands
    fig, axs = plt.subplots(2, 1 + len(bands), figsize=(19.2, 10.8), dpi=100, squeeze=False)
    for ci, cls in enumerate(("person", "vehicle")):
        for bi, b in enumerate([None] + list(range(len(bands)))):
            ax = axs[ci][bi]
            for be, r in res.items():
                n = sum(r["n_gt"][cls]) if b is None else r["n_gt"][cls][b]
                rc, pc, kind = pr_curve(r["pr_records"], cls, n, b)
                if not rc:
                    continue
                if kind == "none":
                    ax.plot(rc, pc, "x", ms=14, mew=3, color=COL.get(be), label=f"{NAME.get(be, be)} (검출 없음, recall 0)")
                elif kind == "point":
                    ax.plot(rc, pc, "o", ms=11, color=COL.get(be), label=f"{NAME.get(be, be)} (점수 없음: 1점)")
                else:
                    ax.plot(rc, pc, "-", lw=2.5, color=COL.get(be), label=NAME.get(be, be))
            ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
            ax.set_title(f"{'보행자' if cls == 'person' else '차량'} · {'전체 거리' if b is None else bands[b]}", fontsize=15)
            ax.set_xlabel("recall"); ax.set_ylabel("precision")
            if bi == 0 and ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=11, loc="lower left")
            elif not ax.lines:
                ax.text(0.5, 0.5, "GT 없음", ha="center", va="center", fontsize=14, color="#9ca3af", transform=ax.transAxes)
    fig.suptitle(f"PR 곡선: blob vs YOLO11n (같은 프레임·같은 GT, IoU ≥ {d.get('iou_min')})", fontsize=20)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); p1 = stem + "_pr.png"; fig.savefig(p1); plt.close(fig)
    # confusion
    fig, axs = plt.subplots(len(res), len(bands), figsize=(19.2, 10.8), dpi=100, squeeze=False)
    lab = ["보행자", "차량", "배경"]
    for ri, (be, r) in enumerate(res.items()):
        for bi, b in enumerate(bands):
            m = np.array(r["confusion"]["m"][bi]); ax = axs[ri][bi]
            ax.imshow(m, cmap="Blues", vmin=0, vmax=max(1, m[:2].max()))
            for i in range(3):
                for j in range(3):
                    if i == 2 and j == 2:
                        continue
                    ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=16,
                            color="white" if m[i, j] > 0.5 * max(1, m[:2].max()) else "black")
            ax.set_xticks(range(3)); ax.set_yticks(range(3)); ax.set_xticklabels(lab); ax.set_yticklabels(lab)
            ax.set_xlabel("검출"); ax.set_ylabel("GT"); ax.set_title(f"{NAME.get(be, be)} · {b}", fontsize=15)
    fig.suptitle("혼동 행렬 (클래스 무관 IoU 매칭; 배경 행 = 오검출, 배경 열 = 미검출)", fontsize=20)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); p2 = stem + "_confusion.png"; fig.savefig(p2); plt.close(fig)
    return [p1, p2]

if __name__ == "__main__":
    from carla_bridge import textio as T
    T.utf8_stdio()
    print(*plot(sys.argv[1]))
