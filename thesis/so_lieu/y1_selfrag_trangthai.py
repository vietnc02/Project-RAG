"""Y1: Self-RAG từ chối ở bước nào (top-k = 4, 144 câu).

Đọc trace của từng câu trong results/k4/answers_langgraph_selfrag.jsonl và phân loại trạng thái kết thúc:
  qua kiểm tra   : grade_generation(useful) ở bước cuối
  bộ sinh từ chối: grade_generation(refusal) (mô hình sinh trả lời "không tìm thấy")
  vòng lặp từ chối: abstain sau grade_documents (không còn đoạn liên quan khi hết lượt viết lại)
                    hoặc sau grade_generation(not_grounded) (hết lượt sinh lại)
Kèm số đoạn còn lại sau lần chấm đoạn đầu tiên, và tỉ lệ câu multi-hop mà ngữ cảnh đưa vào bộ sinh còn đủ hai
bài nguồn (so với RAG thuần, cùng top-k = 4).
Chạy: python thesis/so_lieu/y1_selfrag_trangthai.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from evaluate import load_jsonl, load_testset  # noqa: E402
from evaluate_graphrag import gold_sources  # noqa: E402


def state(trace: list[str]) -> str:
    last, prev = trace[-1], trace[-2] if len(trace) > 1 else ""
    if last == "grade_generation(useful)":
        return "qua kiểm tra"
    if last == "grade_generation(refusal)":
        return "bộ sinh từ chối"
    if last == "abstain" and prev.startswith("grade_documents"):
        return "vòng lặp từ chối (không còn đoạn liên quan)"
    if last == "abstain":
        return "vòng lặp từ chối (không có căn cứ)"
    return "khác: " + last


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    items = {t["id"]: t for t in load_testset(config.TESTSET_FILES)}
    sr = load_jsonl(ROOT / "results/k4/answers_langgraph_selfrag.jsonl")
    va = load_jsonl(ROOT / "results/k4/answers_langchain_rag.jsonl")
    out = {}
    for qt in ("single", "multihop", "unanswerable"):
        ids = [i for i in sr if items[i]["type"] == qt]
        kept = [int(re.search(r"\((\d+)/\d+\)", next(x for x in sr[i]["trace"] if x.startswith("grade_documents"))).group(1))
                for i in ids]
        o = {"n": len(ids), "trang_thai": dict(Counter(state(sr[i]["trace"]) for i in ids).most_common()),
             "doan_con_lai_sau_cham_dau": round(float(np.mean(kept)), 2)}
        if qt == "multihop":
            def both(run, i):
                return set(gold_sources(items[i])) <= {c["source"] for c in run[i]["contexts"]}
            o["du_hai_bai_nguon"] = {"selfrag": round(float(np.mean([both(sr, i) for i in ids])), 3),
                                     "rag_thuan": round(float(np.mean([both(va, i) for i in ids])), 3)}
        out[qt] = o
    print(json.dumps(out, ensure_ascii=False, indent=1))
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
