"""GraphRAG − Vector RAG theo k trên bộ 277 câu (254 có đáp án), điểm gộp 3 lượt chấm của giai đoạn 3.
Chỉ đọc results/kg_scale/k*/scores_*.jsonl, không gọi LLM. Một họ Holm cho cả bảng."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "report"))
from stat_utils import boot, paired_boot, holm, isnan  # noqa: E402

pq = pd.read_csv(ROOT / "results/kg_scale/per_question.csv")
meta = pq[pq.k == 30].set_index("id")
ans = [i for i in meta.index if meta.loc[i, "type"] != "unanswerable"]
METRICS = ["context_precision", "faithfulness", "hallucination", "answer_correctness", "refusal"]

def load(k, system):
    p = ROOT / f"results/kg_scale/k{k}/scores_{system}.jsonl"
    return {r["id"]: r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines())}

rows, diffs = [], []
for k in (10, 20, 30):
    g, v = load(k, "graphrag"), load(k, "vector_rag")
    for m in METRICS:
        gx = [g[i].get(m) for i in ans]
        vx = [v[i].get(m) for i in ans]
        pairs = [(a, b) for a, b in zip(gx, vx) if not isnan(a) and not isnan(b)]
        e = paired_boot([a - b for a, b in pairs])
        e.update(k=k, metric=m, graphrag=boot(gx)[0], vector_rag=boot(vx)[0])
        diffs.append(e)
holm(diffs)
df = pd.DataFrame(diffs)[["k", "metric", "n", "graphrag", "vector_rag", "delta", "lo", "hi", "p", "p_holm", "significant_holm"]]
out = Path(__file__).with_suffix(".csv")
df.to_csv(out, index=False, float_format="%.4f")
print(f"n câu có đáp án = {len(ans)}")
print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
