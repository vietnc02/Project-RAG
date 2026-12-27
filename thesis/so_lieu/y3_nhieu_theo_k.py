"""Y3: kho lớn dần thì truy xuất thay đổi thế nào với CÙNG câu hỏi có nguồn nằm sẵn trong kho.

S10 (mọi bài nguồn thuộc 10 bài đầu) được trả lời với chỉ mục 10 bài và 30 bài; S20 với 20 bài và 30 bài.
Bài thêm vào không chứa đáp án của các câu này, nên chênh lệch đo tác động của tài liệu gây nhiễu khi kho
lớn hơn. Chỉ số: retrieval precision (judge, gộp ba lượt), hit@4 và recall@4 theo gold chunk (không qua judge).
Chênh lệch kho lớn − kho nhỏ, ghép cặp theo câu hỏi, CI 95% bootstrap (report.stat_utils.paired_boot).
Holm cho một họ 8 so sánh (precision và recall × 2 hệ × 2 tập câu, như bảng trong quyển); hit@4 chỉ để tham khảo.
Đọc results/kg_scale/k10, k20, k30 (thứ tự bài gốc). Chạy: python thesis/so_lieu/y3_nhieu_theo_k.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import evaluate_kg_scale as ks  # noqa: E402
from evaluate import load_jsonl  # noqa: E402
from report.stat_utils import holm, paired_boot  # noqa: E402
from retrieval_metrics import metrics  # noqa: E402

SYSTEMS = ("vector_rag", "graphrag")
HOLM_METRICS = ("precision", "recall")
CASES = (("S10", 10, 10, 30), ("S20", 20, 20, 30))   # tập câu, scope tối đa, kho nhỏ, kho lớn


def ok_val(x) -> bool:
    return x is not None and not (isinstance(x, float) and np.isnan(x))


def sorted_holm(family: list[dict]) -> list[float]:
    """p đã hiệu chỉnh Holm theo đúng thứ tự của family (cùng công thức report.stat_utils.holm)."""
    es = [{"p": e["p"], "lo": e["ci"][0], "hi": e["ci"][1]} for e in family]
    holm(es)
    return [round(e["p_holm"], 4) for e in es]


def per_question(k: int, system: str, qs: list[str], items: dict) -> dict:
    run = ROOT / f"results/kg_scale/k{k}"
    ans = load_jsonl(run / f"answers_{system}.jsonl")
    sc = load_jsonl(run / f"scores_{system}.jsonl")
    out = {}
    for i in qs:
        g = metrics(ans[i]["contexts"], items[i])
        out[i] = {"precision": sc[i]["context_precision"], "hit": g["hit"], "recall": g["recall"]}
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    items = {t["id"]: t for t in ks.load_items()}
    ids = list(load_jsonl(ROOT / "results/kg_scale/k30/scores_vector_rag.jsonl"))
    res = {}
    for name, scope, k_small, k_big in CASES:
        qs = [i for i in ids if items[i]["type"] != "unanswerable" and 0 < items[i]["scope"] <= scope]
        res[name] = {"n": len(qs), "k": [k_small, k_big]}
        for s in SYSTEMS:
            a, b = per_question(k_small, s, qs, items), per_question(k_big, s, qs, items)
            res[name][s] = {}
            for m in ("precision", "hit", "recall"):
                ok = [i for i in qs if ok_val(a[i][m]) and ok_val(b[i][m])]   # bỏ câu judge thiếu kết luận
                va, vb = [a[i][m] for i in ok], [b[i][m] for i in ok]
                pb = paired_boot([y - x for x, y in zip(va, vb)])
                res[name][s][m] = {"small": round(float(np.mean(va)), 3), "big": round(float(np.mean(vb)), 3),
                                   "delta": round(pb["delta"], 3), "ci": [round(pb["lo"], 3), round(pb["hi"], 3)],
                                   "p": pb["p"], "n": len(va)}
    family = [res[c][s][m] for c, *_ in CASES for s in SYSTEMS for m in HOLM_METRICS]
    for e, h in zip(family, sorted_holm(family)):
        e["p_holm"] = h
    print(json.dumps(res, ensure_ascii=False, indent=1))
    Path(__file__).with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
