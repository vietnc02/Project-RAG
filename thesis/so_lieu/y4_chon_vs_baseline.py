"""Y4: cách chọn theo độ liên quan so với xoá ngẫu nhiên / cắt đầu ở CÙNG ngân sách token (ghép cặp theo câu hỏi).

Đọc results/compression/per_question.csv (do evaluate_compression.py --report-only tạo), chỉ câu có đáp án.
Một họ so sánh: 6 cặp chế độ x 4 chỉ số, hiệu chỉnh Holm. Ghi y4_chon_vs_baseline.csv cạnh file này.
Chạy: python thesis/so_lieu/y4_chon_vs_baseline.py
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from report.stat_utils import holm, paired_boot  # noqa: E402

PAIRS = [("kg", "rand_kg"), ("kg", "head_kg"), ("text", "rand_text"), ("text", "head_text"),
         ("both", "rand_both"), ("both", "head_both")]
METRICS = ["answer_correctness", "context_recall", "faithfulness", "refusal"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = pd.read_csv(ROOT / "results/compression/per_question.csv")
    df = df[df.type != "unanswerable"]
    rows = []
    for a, b in PAIRS:
        for m in METRICS:
            p = df.pivot(index="id", columns="mode", values=m)[[a, b]].dropna()
            e = paired_boot((p[a] - p[b]).to_numpy(float))
            rows.append({"chon": a, "baseline": b, "metric": m, "n": len(p),
                         "mean_chon": p[a].mean(), "mean_baseline": p[b].mean(), **e})
    holm(rows)
    out = pd.DataFrame(rows).drop(columns=["n"]).round(4)
    out.to_csv(Path(__file__).with_name("y4_chon_vs_baseline.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
