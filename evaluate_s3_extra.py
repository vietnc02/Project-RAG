"""Chấm bổ sung các câu duyệt sau đợt chạy chính (nhóm cầu thực thể, nhóm ngoài kho gần chủ đề, câu chuyển loại).

    python evaluate_s3_extra.py               # trả lời + chấm -> results/s3_extra/
    python evaluate_s3_extra.py --report-only

Các kết quả chính của giai đoạn 3 (ý 3, ý 4) tính trên 277 câu, chạy xong trước khi duyệt hai nhóm câu bổ sung. Script này
lấy đúng các câu của bộ đã duyệt (30 bài) chưa có trong 277 câu đó, chạy Vector RAG và GraphRAG trên KG30 bằng cùng hàm
run_k của evaluate_kg_scale (cùng truy xuất, prompt, cách chấm) và ghi vào thư mục riêng, không ghi vào results/kg_scale/.
Một lượt chấm (JUDGE_PASS = 0), temperature 0.
"""
import argparse
import json
import os
import sys

os.environ["RESULTS_DIR"] = "results/s3_extra"   # phải đặt trước khi nạp config

import numpy as np
import pandas as pd

import config
import evaluate_kg_scale as ks
from evaluate import load_jsonl
from report.stat_utils import paired_boot

MAIN_K30 = config.PROJECT_DIR / "results" / "kg_scale" / "k30" / "scores_vector_rag.jsonl"
OUT = config.RESULTS_DIR / "kg_scale" / "k30"
METRICS = ("context_precision", "gold_chunk_recall", "faithfulness", "hallucination", "answer_correctness", "refusal")


def group(t: dict) -> str:
    if t.get("converted_from"):
        return "chuyển thành câu có đáp án"
    if t["type"] == "unanswerable":
        return "ngoài kho gần chủ đề"
    if t["type"] == "multihop":
        return "cầu thực thể"
    return t["type"]


def new_items() -> list[dict]:
    old = set(load_jsonl(MAIN_K30))
    items = [t for t in ks.load_items() if t["id"] not in old]
    return items


def report(items: list[dict]):
    rows = []
    for system in ("vector_rag", "graphrag"):
        sc = load_jsonl(config.pass_path(OUT / f"scores_{system}.jsonl"))
        for t in items:
            if t["id"] in sc:
                rows.append({"id": t["id"], "group": group(t), "system": system,
                             **{m: sc[t["id"]].get(m, np.nan) for m in METRICS}})
    df = pd.DataFrame(rows)
    lines = ["# Chấm bổ sung các câu duyệt sau đợt chạy chính (KG30, 1 lượt chấm)", "",
             f"Số câu: {len(items)}; số dòng điểm: {len(df)}", "",
             "| Nhóm | Hệ thống | n | Retrieval precision | Gold chunk recall | Faithfulness | Hallucination | Correctness | Từ chối |",
             "|---|---|---|---|---|---|---|---|---|"]
    for (g, s), d in df.groupby(["group", "system"], sort=False):
        lines.append(f"| {g} | {s} | {len(d)} | " + " | ".join(
            f"{d[m].mean():.3f}" if d[m].notna().any() else "–" for m in METRICS) + " |")
    lines += ["", "## Chênh lệch ghép cặp GraphRAG − Vector RAG (CI 95% bootstrap)", "",
              "| Nhóm | Chỉ số | n cặp | Chênh lệch | CI 95% | p |", "|---|---|---|---|---|---|"]
    wide = df.pivot_table(index=["id", "group"], columns="system", values=list(METRICS)).reset_index()
    for g in df["group"].unique():
        w = wide[wide["group"] == g]
        for m in METRICS:
            if (m, "graphrag") not in w.columns:
                continue
            d = (w[(m, "graphrag")] - w[(m, "vector_rag")]).dropna()
            r = paired_boot(d.values)
            if r is None:
                continue
            lines.append(f"| {g} | {m} | {len(d)} | {r['delta']:+.3f} | [{r['lo']:+.3f}; {r['hi']:+.3f}] | {r['p']:.3f} |")
    (config.RESULTS_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(config.RESULTS_DIR / "per_question.csv", index=False, encoding="utf-8")
    print("\n".join(lines))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    items = new_items()
    print(f"{len(items)} câu mới:", json.dumps({g: sum(group(t) == g for t in items) for g in {group(t) for t in items}},
                                              ensure_ascii=False))
    if not args.report_only:
        for system in ("vector_rag", "graphrag"):
            ks.run_k(30, items, system)
    report(items)


if __name__ == "__main__":
    main()
