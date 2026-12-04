"""Hai hình mới cho quyển đồ án (số liệu giai đoạn 3, bộ 277 câu). Chỉ đọc results/, không gọi LLM.
Cùng kiểu chữ / bảng màu với report/make_figures_y*.py."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "report"))
from stat_utils import boot  # noqa: E402
sys.stdout.reconfigure(encoding="utf-8")

OUT = ROOT / "thesis" / "hinh"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
C = {"vector_rag": "#2a78d6", "graphrag": "#eb6834"}
NAME = {"vector_rag": "Vector RAG", "graphrag": "GraphRAG"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "figure.facecolor": SURF, "axes.facecolor": SURF,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
})

# ---- Hình Y3: GraphRAG và Vector RAG theo k, 254 câu có đáp án ----
pq = pd.read_csv(ROOT / "results/kg_scale/per_question.csv")
meta = pq[pq.k == 30].set_index("id")
ans = [i for i in meta.index if meta.loc[i, "type"] != "unanswerable"]

def load(k, s):
    p = ROOT / f"results/kg_scale/k{k}/scores_{s}.jsonl"
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, (m, title, pct) in zip(axes, [("answer_correctness", "(a) Answer correctness ↑", True),
                                      ("context_precision", "(b) Retrieval precision ↑", False)]):
    for j, s in enumerate(["vector_rag", "graphrag"]):
        xs, ys, lo, hi = [], [], [], []
        for k in (10, 20, 30):
            sc = load(k, s)
            mu, l, h = boot([sc[i].get(m) for i in ans])
            f = 100 if pct else 1
            xs.append(k + (j - 0.5) * 0.9); ys.append(mu * f); lo.append((mu - l) * f); hi.append((h - mu) * f)
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt="-o", color=C[s], lw=2, elinewidth=1.4, ms=8, capsize=3,
                    mec=SURF, mew=2, label=NAME[s], zorder=3)
        ax.annotate(f"{ys[-1]:.0f}%" if pct else f"{ys[-1]:.2f}", (xs[-1], ys[-1]),
                    xytext=(14, 4 if j == 0 else -4), textcoords="offset points", va="center", color=INK2, fontsize=9)
    ax.set_title(title, loc="left")
    ax.set_xticks([10, 20, 30]); ax.set_xticklabels(["KG10 / 10 bài", "KG20 / 20 bài", "KG30 / 30 bài"])
    ax.set_xlim(6, 34)
    ax.set_ylim(0, 100) if pct else ax.set_ylim(0, 0.7)
    ax.set_ylabel("% câu hỏi" if pct else "tỉ lệ passage hữu ích")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0].legend(frameon=False, loc="lower right")
fig.text(0.5, -0.02, "254 câu có đáp án; thanh lỗi: CI 95% bootstrap; hai hệ chỉ truy xuất trong cùng k bài",
         ha="center", color=MUTED, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "s3_y3_graph_vs_vector.png", bbox_inches="tight", facecolor=SURF); plt.close(fig)

# ---- Hình Y4: chênh lệch nén − gốc của 3 chế độ chính ----
pdiff = pd.read_csv(ROOT / "results/compression/paired_diff.csv")
summ = pd.read_csv(ROOT / "results/compression/summary.csv").set_index("mode")
modes = [("kg", "Nén KG"), ("text", "Nén passage"), ("both", "Nén cả hai")]
mets = [("faithfulness", "Faithfulness", 1, 0.05), ("answer_correctness", "Answer correctness (điểm %)", 100, None),
        ("context_recall", "Context recall (điểm %)", 100, None), ("refusal", "Refusal ở câu có đáp án (điểm %)", 100, None)]
fig, axes = plt.subplots(1, 4, figsize=(12, 3.0), sharey=True)
ylab = [f"{lab}\n(−{summ.loc[m, 'token_reduction'] * 100:.1f}% token)".replace(".", ",") + "" for m, lab in modes]
for ax, (m, title, f, margin) in zip(axes, mets):
    for y, (mode, _) in enumerate(modes):
        r = pdiff[(pdiff["mode"] == mode) & (pdiff["metric"] == m)].iloc[0]
        lo_, hi_ = [float(v) for v in str(r["ci95"]).strip("[]").split(",")]
        sig = bool(r["significant_holm"])
        ax.plot([lo_ * f, hi_ * f], [y, y], color=INK2, lw=2, solid_capstyle="round")
        ax.plot(r["diff"] * f, y, "o", ms=8, color=INK if sig else SURF, mec=INK, mew=1.8, zorder=3)
    ax.axvline(0, color=BASE, lw=1)
    if margin:
        ax.axvline(-margin, color="#eb6834", lw=1.2, ls="--")
        ax.text(-margin, -0.45, "biên −0,05", color=INK2, fontsize=8, ha="center")
    ax.set_title(title, loc="left", fontsize=9.5)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0].set_yticks(range(3)); axes[0].set_yticklabels(ylab); axes[0].set_ylim(-0.6, 2.7); axes[0].invert_yaxis()
fig.text(0.5, -0.04, "Chênh lệch nén − gốc trên 254 câu có đáp án, CI 95% bootstrap ghép cặp; "
         "chấm đặc = còn ý nghĩa sau hiệu chỉnh Holm (21 so sánh), chấm rỗng = không", ha="center", color=MUTED, fontsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "s3_y4_compression.png", bbox_inches="tight", facecolor=SURF); plt.close(fig)
# pdfLaTeX nhúng PNG RGB nhanh hơn nhiều so với RGBA
from PIL import Image
for f in ("s3_y3_graph_vs_vector.png", "s3_y4_compression.png"):
    Image.open(OUT / f).convert("RGB").save(OUT / f, optimize=True)
print("ok")
