"""R8 PPT figures (1920x1080 PNG, Korean). All numbers: synthetic sim (합성 시뮬), CARLA 미검증. Sources: docs/figs/SOURCES.md.
Run: python docs/figs/make_figs.py  (PASS counts are recomputed from the reports/r8 json files with reports/r8/cmp.py's judge)."""
import os, re, sys, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_B = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
for f in (FONT, FONT_B):
    if os.path.exists(f): fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "Noto Sans CJK JP"     # same .ttc covers Hangul
INK, MUTED, ACC, OK, BAD, LINE = "#1f2937", "#6b7280", "#2563eb", "#15803d", "#b91c1c", "#d1d5db"
TAG = "합성 시뮬레이터 결과 · CARLA 미검증"

def canvas():
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100); fig.patch.set_facecolor("white"); return fig

def title(fig, t, sub=None):
    fig.text(0.04, 0.93, t, fontsize=34, color=INK, weight="bold", va="center")
    if sub: fig.text(0.04, 0.885, sub, fontsize=17, color=MUTED, va="center")
    fig.text(0.96, 0.03, TAG, fontsize=15, color=MUTED, ha="right")

# ---------------------------------------------------------------- 1) block diagram
def fig_blocks():
    fig = canvas(); title(fig, "시스템 구성: 단안 카메라 → 인식 → 판단 → 제어", "고전 영상처리만 사용 (딥러닝 검출기 없음), 20 Hz 폐루프")
    ax = fig.add_axes([0, 0.06, 1, 0.80]); ax.set_xlim(0, 100); ax.set_ylim(-2, 60); ax.axis("off")
    def box(x, y, w, h, head, lines, color=ACC):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc="white", ec=color, lw=2.2))
        ax.text(x + w / 2, y + h - 2.6, head, ha="center", va="center", fontsize=19, weight="bold", color=color)
        for i, l in enumerate(lines):
            ax.text(x + w / 2, y + h - 6.4 - i * 3.3, l, ha="center", va="center", fontsize=14.5, color=INK)
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2.2, color=MUTED, mutation_scale=22))
    box(2, 22, 13, 20, "카메라", ["640×360, HFOV 90°", "높이 3.0 m", "앞 범퍼", "20 Hz"], INK)
    box(19, 22, 15, 20, "자세·지면", ["소실점 기반 피치 y_h", "움직임 보상", "지면 차분(mc)", "보도 ROI"])
    box(38, 30, 17, 25, "인식", ["차선", "차량 blob (세로 에지)", "보행자 blob", "신호등 · 정지선", "정류장 박스 · 횡단보도"])
    box(38, 3, 17, 22, "추적", ["칼만 필터 (Z, Y, dY)", "TTC", "옆 차 폭 변화율", "M-of-N 확정"])
    box(59, 18, 19, 30, "판단 (planner)", ["ACC 시간 간격", "보행자 양보 · 정지 유지", "가림체 시야거리 속도 제한",
                                         "끼어들기 감지", "정밀 정차 · 신호 정지"])
    box(82, 22, 15, 20, "제어", ["Pure Pursuit 조향", "PID 가감속", "→ 합성 시뮬 버스", "→ CARLA (어댑터)"], INK)
    arrow(15.6, 32, 18.4, 32); arrow(34.6, 36, 37.4, 41); arrow(46.5, 29.4, 46.5, 25.6); arrow(55.6, 41, 58.4, 37)
    arrow(55.6, 14, 58.4, 25); arrow(78.6, 32, 81.4, 32)
    ax.text(50, -1.0, "CARLA 경로: carla_bridge/adapter.py (BGRA→BGR, 조향 부호·정규화, 페달 표) · eval/carla_doctor → carla_calib → carla_run",
            ha="center", fontsize=14, color=MUTED)
    fig.savefig(os.path.join(OUT, "fig1_system.png")); plt.close(fig)

# ---------------------------------------------------------------- 2) PASS progression
POINTS = [  # (label, file used for the count, note)
    ("R8 시작\n41e325b", "reports/r7/results_r75b.json", "26행"),
    ("R8-2\n가짜 가림체 제거", "reports/r8/abl_full_a1.json", "26행"),
    ("R8-3\n끼어들기", "reports/r8/abl_full_k.json", "26행"),
    ("R8-5\n신호등(s10)·옆차 폭", "reports/r8/abl_full_r85.json", "28행"),
    ("R8-6\n앞차 세로 에지", "reports/r8/abl_full_r86c.json", "28행"),
    ("R8-7\n앞차 잔차 홀드", "reports/r8/abl_full_r87.json", "28행"),
    ("R8-14\n잘린 앞차 무시", "reports/r8/abl_full_r814.json", "28행"),
    ("R8-15\n정지 목표 평균", "reports/r8/abl_full_r815.json", "28행"),
    ("R8-18\n보행자 2종 ON", "reports/r8/abl_full_r818.json", "28행"),
]

def pass_counts(path):
    src = open(os.path.join(ROOT, "reports/r8/cmp.py")).read().split("import os")[0]
    ns = {}; argv = sys.argv; sys.argv = ["cmp"]; exec(src, ns); sys.argv = argv
    g = ns["load"](os.path.join(ROOT, path))
    rows = [ns["row"](v) for k, v in g.items() if len(v) == 5]          # full 5-seed rows only
    return len(rows), sum(r["strict"] == "PASS" for r in rows), sum(r["m2"] == "PASS" for r in rows)

def fig_pass():
    data = [(l, *pass_counts(f), f) for l, f, _ in POINTS]
    fig = canvas(); title(fig, "PASS 추이 (R8 라운드별, 채택된 상태만)", "5시드 × 노이즈 OFF/ON 최악값 기준 · 행 수: 26 → 28 (R8-4b에서 s10 신호등 2행 추가)")
    ax = fig.add_axes([0.07, 0.17, 0.88, 0.66])
    x = range(len(data))
    st = [d[2] for d in data]; m2 = [d[3] for d in data]; n = [d[1] for d in data]
    ax.plot(x, m2, "-o", color=MUTED, lw=3, ms=11, label="PASS (정지 오차 ≤ 2 m)")
    ax.plot(x, st, "-o", color=ACC, lw=3.5, ms=13, label="PASS 엄격 (정지 오차 ≤ 0.5 m)")
    for i in x:
        ax.text(i, st[i] - 0.55, f"{st[i]}/{n[i]}", ha="center", va="top", fontsize=17, color=ACC, weight="bold")
        ax.text(i, m2[i] + 0.35, f"{m2[i]}/{n[i]}", ha="center", va="bottom", fontsize=15, color=MUTED)
    ax.set_xticks(list(x)); ax.set_xticklabels([d[0] for d in data], fontsize=14)
    ax.set_ylim(12.5, 22); ax.set_ylabel("PASS 행 수", fontsize=17); ax.tick_params(axis="y", labelsize=14)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=LINE, lw=0.8); ax.legend(loc="upper left", fontsize=16, frameon=False)
    fig.text(0.07, 0.07, "충돌 0 (R8 전 라운드 전체 회귀) · 출처: docs/figs/SOURCES.md · 판정식: reports/r8/cmp.py", fontsize=14, color=MUTED)
    fig.savefig(os.path.join(OUT, "fig2_pass_progress.png")); plt.close(fig)
    return data

# ---------------------------------------------------------------- 3) accepted vs rejected
def tn_table(head):
    t = open(os.path.join(ROOT, "docs/TECH_NOTES.md"), encoding="utf-8").read()
    sec = t.split(head, 1)[1].split("\n## ", 1)[0]
    rows = [l for l in sec.splitlines() if l.startswith("| ") and not l.startswith("| 기법") and not l.startswith("| 시도")]
    out = []
    for l in rows:
        c = [x.strip() for x in l.strip("|").split("|")]
        out.append((re.sub(r"`", "", c[0]), re.sub(r"`", "", c[1])))
    return out

def fig_table():
    acc = tn_table("## R8-A."); rej = tn_table("## R8-B.")
    fig = canvas(); title(fig, "채택 vs 기각 (R8)", "채택: 측정 효과 · 기각: 한 줄 이유 (스위치는 코드에 OFF로 남김) · 출처 docs/TECH_NOTES.md R8-A/B, reports/R8.md")
    def col(x0, items, head, color):
        fig.text(x0, 0.835, f"{head} ({len(items)})", fontsize=22, weight="bold", color=color)
        rows = [(textwrap.shorten(n.split(":")[0], 62, placeholder="…"), textwrap.wrap(e, 56)) for n, e in items]
        NAME_H, LINE_H, GAP = 0.024, 0.0195, 0.012             # figure fractions; row height = name + lines + gap
        need = sum(NAME_H + len(ef) * LINE_H + GAP for _, ef in rows)
        k = min(1.0, 0.75 / need)                               # shrink spacing and font together only if it would not fit
        y = 0.80
        for nm, ef in rows:
            fig.text(x0, y, nm, fontsize=13.5 * max(k, 0.85), weight="bold", color=INK, va="top")
            for j, l in enumerate(ef):
                fig.text(x0 + 0.012, y - (NAME_H + j * LINE_H) * k, l, fontsize=12.5 * max(k, 0.85),
                         color=INK if color == OK else "#374151", va="top")
            y -= (NAME_H + len(ef) * LINE_H + GAP) * k
            fig.add_artist(plt.Line2D([x0, x0 + 0.44], [y + GAP * k * 0.5] * 2, color=LINE, lw=0.8))
    col(0.04, acc, "채택", OK); col(0.52, rej, "기각", BAD)
    fig.savefig(os.path.join(OUT, "fig3_accept_reject.png")); plt.close(fig)
    return acc, rej

if __name__ == "__main__":
    fig_blocks(); d = fig_pass(); a, r = fig_table()
    for row in d: print(row)
    print(len(a), "accepted,", len(r), "rejected")
