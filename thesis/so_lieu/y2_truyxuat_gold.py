"""Y2: chỉ số truy xuất theo gold chunk (không qua judge) của Vector RAG và GraphRAG trên 254 câu có đáp án của bộ 277 câu.

Dùng lại hàm metrics() của retrieval_metrics.py (hit@k, recall@k, MRR, nDCG@k) trên danh sách đoạn đưa vào LLM, k = 4.
Chênh lệch GraphRAG − Vector RAG được tính ghép cặp theo câu hỏi, CI 95% bootstrap (report.stat_utils.paired_boot).
Đọc results/kg_scale/k30/ (câu trả lời; danh sách 277 câu lấy từ scores_vector_rag.jsonl).
Chạy: python thesis/so_lieu/y2_truyxuat_gold.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import evaluate_kg_scale as ks  # noqa: E402
from evaluate import load_jsonl  # noqa: E402
from report.stat_utils import paired_boot  # noqa: E402
from retrieval_metrics import metrics  # noqa: E402

METRICS = ("hit", "recall", "mrr", "ndcg")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    run = ROOT / "results/kg_scale/k30"
    ids = list(load_jsonl(run / "scores_vector_rag.jsonl"))            # 277 câu của kết quả chính
    items = {t["id"]: t for t in ks.load_items()}
    ans = {s: load_jsonl(run / f"answers_{s}.jsonl") for s in ("vector_rag", "graphrag")}
    qs = [i for i in ids if items[i]["type"] != "unanswerable"]
    m = {s: {i: metrics(ans[s][i]["contexts"], items[i]) for i in qs} for s in ans}
    out = {"n": len(qs), "k": sorted({m[s][i]["k"] for s in m for i in qs})}
    for name in METRICS:
        v = [m["vector_rag"][i][name] for i in qs]
        g = [m["graphrag"][i][name] for i in qs]
        pb = paired_boot([b - a for a, b in zip(v, g)])
        out[name] = {"vector_rag": round(float(np.mean(v)), 3), "graphrag": round(float(np.mean(g)), 3),
                     "delta": round(pb["delta"], 3), "ci": [round(pb["lo"], 3), round(pb["hi"], 3)], "p": pb["p"]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
