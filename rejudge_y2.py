"""Judge thứ hai (khác họ) trên đúng 80 câu trả lời Y2 đã có nhãn người chấm -> results/judge2_<tên>/

    python rejudge_y2.py                                   # judge mặc định: Mistral 7B
    python rejudge_y2.py --judge mistral:7b-instruct-v0.3-q4_K_M --name mistral
    python rejudge_y2.py --report-only                     # chỉ tổng hợp lại

Câu hỏi: kết luận của đồ án có phụ thuộc vào judge Llama 3.1 8B không? Chấm lại CÙNG câu trả lời (results/kg30, không
sinh lại), CÙNG prompt và cách tính của evaluate_graphrag (useful_flags, extract_claims + verify, answer_correctness),
chỉ đổi mô hình judge. Một lượt chấm (temperature 0: các lượt lặp lại của judge gốc gần như trùng nhau). Chạy tiếp được:
câu đã chấm trong scores.jsonl được bỏ qua.

Nhãn so sánh ở cùng mức với results/human_judge_all: đoạn hữu ích (từng đoạn), câu trả lời đúng (từng câu trả lời),
có ý không được hỗ trợ (từng câu trả lời không bị từ chối). Báo cáo % đồng ý + Cohen's κ (CI 95% bootstrap theo câu
trả lời) cho ba cặp người – Llama, người – judge 2, Llama – judge 2, và chênh lệch GraphRAG − Vector RAG theo từng nguồn
nhãn trên cùng 40 câu hỏi.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("--judge", default="mistral:7b-instruct-v0.3-q4_K_M")
ap.add_argument("--name", default="mistral")
ap.add_argument("--report-only", action="store_true")
ap.add_argument("--limit", type=int, default=0)
ARGS = ap.parse_args()
os.environ["JUDGE_MODEL"] = ARGS.judge  # config đọc JUDGE_MODEL lúc import

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm import tqdm  # noqa: E402

import config  # noqa: E402
from common import env_info, is_refusal  # noqa: E402
from evaluate import append_jsonl, flush_judge_log, load_jsonl, load_testset, ratio, verify  # noqa: E402
from evaluate_graphrag import TESTSET_FILES, answer_correctness, extract_claims, mean_judged, useful_flags  # noqa: E402
from human_judge import cohen_kappa, landis_koch  # noqa: E402

sys.path.insert(0, str(config.PROJECT_DIR / "report"))
from stat_utils import holm, paired_boot, rng  # noqa: E402

SRC = config.RESULTS_DIR / "kg30"
HUMAN = config.RESULTS_DIR / "human_judge_all"
OUT = config.RESULTS_DIR / f"judge2_{ARGS.name}"


def score(item: dict, run: dict) -> dict:
    """Phần của evaluate_graphrag.score mà người chấm cũng gán nhãn (không tính relevancy, context recall)."""
    ans, texts = run["answer"], run["contexts"]
    full = texts + ([{"text": run["kg_context"]}] if run.get("kg_context") else [])
    refusal = is_refusal(ans)
    flags = useful_flags(item, [c["text"] for c in texts])
    s = {"refusal": int(refusal), "useful": flags, "context_precision": mean_judged(flags) if flags else 0.0}
    if refusal:
        s.update(faithfulness=None, hallucination=0, n_claims=0)
    else:
        claims = extract_claims(item["question"], ans)
        sup, nj = verify(claims, full)
        s.update(n_claims=len(claims), n_judged=nj, faithfulness=ratio(sup, nj),
                 hallucination=int(sup < nj) if nj else None, claims=claims)
    s["correct"] = answer_correctness(item, ans, refusal)
    return s


def run_scoring(pairs: pd.DataFrame):
    items = {t["id"]: t for t in load_testset([f for f in TESTSET_FILES if f.exists()])}
    answers = {s: load_jsonl(SRC / f"answers_{s}.jsonl") for s in ("vector_rag", "graphrag")}
    OUT.mkdir(parents=True, exist_ok=True)
    info_path = OUT / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {
        "judge": ARGS.judge, "source_answers": "results/kg30", "pairs": len(pairs), "runs": []}
    info["runs"].append({"environment": env_info()})
    info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    sc_path = OUT / "scores.jsonl"
    done = {(r["id"], r["system"]) for r in load_jsonl_list(sc_path)}
    todo = [(r.id, r.system) for r in pairs.itertuples() if (r.id, r.system) not in done]
    for qid, system in tqdm(todo, desc=f"judge {ARGS.judge}"):
        s = score(items[qid], answers[system][qid])
        append_jsonl(sc_path, {"id": qid, "system": system, **s})
        flush_judge_log(OUT / "judge_log.jsonl", f"{system}:{qid}")


def load_jsonl_list(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def agree(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n=2000) -> dict:
    """% đồng ý + κ, CI 95% bootstrap lấy mẫu theo câu trả lời (groups)."""
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b, g = a[ok].astype(int), b[ok].astype(int), groups[ok]
    uniq = np.unique(g)
    idx = {u: np.flatnonzero(g == u) for u in uniq}
    r, ags, ks = rng(), [], []
    for _ in range(n):
        sel = np.concatenate([idx[u] for u in r.choice(uniq, len(uniq))])
        ags.append((a[sel] == b[sel]).mean())
        k = cohen_kappa(a[sel], b[sel])
        if not np.isnan(k):
            ks.append(k)
    k0 = cohen_kappa(a, b)
    return {"n": len(a), "pos_a": a.mean(), "pos_b": b.mean(), "agreement": (a == b).mean(),
            "agreement_ci95": f"[{np.percentile(ags, 2.5):.3f}, {np.percentile(ags, 97.5):.3f}]",
            "kappa": k0, "kappa_ci95": f"[{np.percentile(ks, 2.5):.3f}, {np.percentile(ks, 97.5):.3f}]",
            "level": landis_koch(k0)}


def report(pairs: pd.DataFrame):
    j2 = {(r["id"], r["system"]): r for r in load_jsonl_list(OUT / "scores.jsonl")}
    labels = pd.read_csv(HUMAN / "labels.csv", encoding="utf-8-sig")
    rows = []
    # đoạn hữu ích: từng đoạn
    u = labels[labels.kind == "useful"].copy()
    u["judge2"] = [(j2.get((r.id, r.system), {}).get("useful") or [None] * 99)[int(r.index)]
                   if (r.id, r.system) in j2 else None for r in u.itertuples()]
    u = u.astype({"human": float, "judge": float, "judge2": float}).dropna(subset=["human", "judge", "judge2"])
    g = (u.id + ":" + u.system).to_numpy()  # cả ba cặp trên cùng tập đoạn có đủ ba nhãn
    for (ca, cb, name) in (("human", "judge", "người – Llama"), ("human", "judge2", "người – judge 2"),
                           ("judge", "judge2", "Llama – judge 2")):
        rows.append({"nhãn": "Đoạn hữu ích", "cặp": name, **agree(u[ca].to_numpy(), u[cb].to_numpy(), g)})
    # mức câu trả lời
    pa = pairs.copy()
    pa["correct_judge2"] = [j2.get((r.id, r.system), {}).get("correct") for r in pa.itertuples()]
    pa["hallucination_judge2"] = [j2.get((r.id, r.system), {}).get("hallucination") if not r.refusal else None
                                  for r in pa.itertuples()]
    pa["faithfulness_judge2"] = [j2.get((r.id, r.system), {}).get("faithfulness") for r in pa.itertuples()]
    pa["context_precision_judge2"] = [j2.get((r.id, r.system), {}).get("context_precision") for r in pa.itertuples()]
    pa.loc[pa.refusal == 1, ["hallucination_human", "hallucination_judge"]] = np.nan
    g = (pa.id + ":" + pa.system).to_numpy()
    for lab, col in (("Câu trả lời đúng", "correct"), ("Có ý không được hỗ trợ", "hallucination")):
        h, l1, l2 = (pa[f"{col}_{x}"].astype(float).to_numpy() for x in ("human", "judge", "judge2"))
        common = ~(np.isnan(h) | np.isnan(l1) | np.isnan(l2))  # cả ba cặp trên cùng tập câu trả lời
        h, l1, l2 = (np.where(common, x, np.nan) for x in (h, l1, l2))
        for a, b, name in ((h, l1, "người – Llama"), (h, l2, "người – judge 2"), (l1, l2, "Llama – judge 2")):
            rows.append({"nhãn": lab, "cặp": name, **agree(a, b, g)})
    ag = pd.DataFrame(rows)

    # GraphRAG − Vector RAG theo từng nguồn nhãn, cùng 40 câu hỏi
    diffs = []
    for metric, col in (("retrieval precision", "context_precision"), ("faithfulness", "faithfulness"),
                        ("hallucination", "hallucination"), ("answer correctness", "correct")):
        for who in ("human", "judge", "judge2"):
            w = pa.pivot(index="id", columns="system", values=f"{col}_{who}").astype(float).dropna()
            e = paired_boot((w.graphrag - w.vector_rag).to_numpy())
            if e:
                e.update(metric=metric, who={"human": "người", "judge": "Llama", "judge2": "judge 2"}[who],
                         graphrag=w.graphrag.mean(), vector_rag=w.vector_rag.mean())
            diffs.append(e)
    holm(diffs)
    cols = ["metric", "who", "n", "graphrag", "vector_rag", "delta", "lo", "hi", "p", "p_holm", "significant_holm"]
    df = pd.DataFrame([d for d in diffs if d], columns=cols)
    pa.to_csv(OUT / "per_answer.csv", index=False, encoding="utf-8-sig")
    ag.to_csv(OUT / "agreement.csv", index=False, encoding="utf-8-sig")
    df.to_csv(OUT / "paired_diff.csv", index=False, encoding="utf-8-sig")
    log = load_jsonl_list(OUT / "judge_log.jsonl")
    fails = sum(1 for x in log if x.get("status") not in (None, "ok"))
    md = [f"# Judge thứ hai `{ARGS.judge}` trên 80 câu trả lời Y2 đã có nhãn người chấm", "",
          f"Câu trả lời: results/kg30 (không sinh lại); prompt và cách tính như evaluate_graphrag; một lượt chấm, "
          f"temperature 0. Đã chấm {len(j2)}/{len(pairs)} câu trả lời; {len(log)} lần gọi judge, {fails} lần lỗi.", "",
          "## Mức đồng thuận", "", ag.to_markdown(index=False, floatfmt=".3f"), "",
          "*pos_a / pos_b: tỉ lệ nhãn 'có' của vế 1 / vế 2. κ theo Landis & Koch. CI 95%: bootstrap theo câu trả lời.*",
          "", "## GraphRAG − Vector RAG theo từng nguồn nhãn (cùng 40 câu hỏi, Holm cho cả bảng)", "",
          df.to_markdown(index=False, floatfmt=".3f"), ""]
    (OUT / "judge2.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    pairs = pd.read_csv(HUMAN / "per_answer.csv", encoding="utf-8-sig")
    if ARGS.limit:
        pairs = pairs.head(ARGS.limit)
    if not ARGS.report_only:
        run_scoring(pairs)
    report(pairs)


if __name__ == "__main__":
    main()
