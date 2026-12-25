"""Y2: kiểm tra giả thuyết "thực thể quá phổ biến lấn át bước chọn đoạn" của GraphRAG trên KG30 (bộ 277 câu).

Câu hỏi có đáp án được chia theo việc có seed entity nào gắn với >= 50 đoạn hay không; so sánh gold chunk recall
của GraphRAG giữa hai nhóm (và của Vector RAG trên cùng các câu để làm mốc). Cùng định nghĩa với
report/make_figures_y2.py. Đọc results/kg_scale/k30/ (câu trả lời, điểm đã gộp ba lượt) và data/kg/k30/graph.json.
Chạy: python thesis/so_lieu/y2_thucthe_pho_bien.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402
from evaluate import load_jsonl  # noqa: E402
from report.stat_utils import boot  # noqa: E402

THRESHOLD = 50


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    run = ROOT / "results/kg_scale/k30"
    ids = list(load_jsonl(run / "scores_vector_rag.jsonl"))            # 277 câu của kết quả chính
    ans = load_jsonl(run / "answers_graphrag.jsonl")
    sc = {s: load_jsonl(run / f"scores_{s}.jsonl") for s in ("graphrag", "vector_rag")}
    g = json.loads((config.kg_dir(30) / "graph.json").read_text(encoding="utf-8"))
    cnt = {e["name"]: len(e["chunk_ids"]) for e in g["entities"]}
    groups = {True: [], False: []}
    for i in ids:
        r = sc["graphrag"][i].get("gold_chunk_recall")
        if r is None or r != r:   # câu ngoài kho
            continue
        groups[max((cnt.get(n, 0) for n in ans[i].get("kg_entities", [])), default=0) >= THRESHOLD].append(i)
    out = {"threshold": THRESHOLD, "median_chunks_per_entity": float(np.median(list(cnt.values()))),
           "top": [(e["name"], len(e["chunk_ids"])) for e in sorted(g["entities"], key=lambda e: -len(e["chunk_ids"]))[:4]]}
    for has, qs in groups.items():
        key = "co_thuc_the_pho_bien" if has else "khong"
        out[key] = {"n": len(qs)}
        for s in ("graphrag", "vector_rag"):
            m, lo, hi = boot([sc[s][i]["gold_chunk_recall"] for i in qs])
            out[key][s] = {"gold_chunk_recall": round(m, 3), "ci": [round(lo, 3), round(hi, 3)]}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (Path(__file__).with_suffix(".json")).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()


def did():
    """Khoảng cách GraphRAG − Vector RAG (ghép cặp) trong từng nhóm và hiệu của hai khoảng cách (bootstrap)."""
    from report.stat_utils import N_BOOT, paired_boot, rng
    run = ROOT / "results/kg_scale/k30"
    ids = list(load_jsonl(run / "scores_vector_rag.jsonl"))
    ans = load_jsonl(run / "answers_graphrag.jsonl")
    sc = {s: load_jsonl(run / f"scores_{s}.jsonl") for s in ("graphrag", "vector_rag")}
    g = json.loads((config.kg_dir(30) / "graph.json").read_text(encoding="utf-8"))
    cnt = {e["name"]: len(e["chunk_ids"]) for e in g["entities"]}
    d = {True: [], False: []}
    for i in ids:
        r = sc["graphrag"][i].get("gold_chunk_recall")
        if r is None or r != r:
            continue
        has = max((cnt.get(n, 0) for n in ans[i].get("kg_entities", [])), default=0) >= THRESHOLD
        d[has].append(r - sc["vector_rag"][i]["gold_chunk_recall"])
    res = {("co" if k else "khong"): paired_boot(v) for k, v in d.items()}
    a, b = np.asarray(d[True]), np.asarray(d[False])
    r = rng()
    bs = r.choice(a, (N_BOOT, len(a))).mean(1) - r.choice(b, (N_BOOT, len(b))).mean(1)
    res["hieu"] = {"delta": float(a.mean() - b.mean()), "lo": float(np.percentile(bs, 2.5)),
                   "hi": float(np.percentile(bs, 97.5))}
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


if __name__ == "__main__" and "--did" in sys.argv:
    did()
