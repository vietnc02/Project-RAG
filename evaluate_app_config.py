"""Đánh giá cấu hình của ứng dụng hỏi đáp (app.py): Vector RAG, top-k = 4, có / không nén đoạn văn, ngưỡng từ chối.

    python evaluate_app_config.py                 # 144 câu của ý 1 -> results/app_eval/
    python evaluate_app_config.py --limit 3       # chạy thử (results/app_eval_thu/)
    python evaluate_app_config.py --report-only

Ứng dụng dùng chỉ mục Chroma 95 bài của ý 1, nên bộ câu hỏi phù hợp là 144 câu của ý 1 (86 single-hop, 35 multi-hop,
23 ngoài kho). Câu trả lời sinh bằng đúng hàm app.ask (cùng truy xuất, định dạng context, prompt, giới hạn 400 token),
với ngưỡng tắt (tau = -1) để mọi câu đều qua LLM; ngưỡng được áp dụng lại khi tổng hợp từ độ tương đồng top-1 đã ghi.
Chế độ: base (không nén) và text (nén đoạn văn như ý 4: giữ 50% số câu gần câu hỏi nhất của mỗi đoạn).

Chấm như ý 4 (evaluate_compression): faithfulness trên context ĐƯA VÀO LLM, hallucination, answer correctness, context
recall (ý của đáp án chuẩn còn trong context), answer relevancy, refusal; một lượt chấm, temperature 0.
"Nén giữ nguyên faithfulness" kiểm định non-inferiority, biên 0,05 như ý 4.
"""
import argparse
import hashlib
import math
import sys
from datetime import datetime

import pandas as pd
from tqdm import tqdm

import app
import compress
import config
from common import env_info, is_refusal
from evaluate import append_jsonl, bootstrap_ci, flush_judge_log, judge_log_table, load_jsonl, load_testset, ratio, verify
from evaluate_graphrag import answer_correctness, answer_relevancy, extract_claims
from report.stat_utils import holm, paired_boot

MODES = {"base": False, "text": True}
TOP_K = app.DEFAULTS["top_k"]
TAU = app.DEFAULTS["tau"]
NI_MARGIN = 0.05
METRICS = ["faithfulness", "hallucination", "answer_correctness", "context_recall", "answer_relevancy", "refusal"]


def gen(question: str, comp: bool) -> dict:
    r = app.ask(question, TOP_K, -1.0, comp)
    texts = [s.get("text_compressed", s["text"]) if comp else s["text"] for s in r["sources"]]
    return {"answer": r["answer"], "top1": r["top1"], "contexts": [{"text": t, "source": s["source"], "page": s["page"]}
                                                                    for s, t in zip(r["sources"], texts)],
            "prompt_tokens": r["context_tokens"], "prompt_tokens_no_context": compress.prompt_tokens("", question),
            "truncated": r.get("truncated", False), "latency_s": r["latency_s"]}


def score(item: dict, a: dict, gt_claims: list[str] | None) -> dict:
    q, ans = item["question"], a["answer"]
    refusal = is_refusal(ans)
    s = {"refusal": int(refusal), "context_tokens": a["prompt_tokens"] - a["prompt_tokens_no_context"],
         "context_recall": ratio(*verify(gt_claims, a["contexts"])) if gt_claims else math.nan}
    if refusal:
        s.update(n_claims=0, faithfulness=math.nan, hallucination=0)
    else:
        claims = extract_claims(q, ans)
        sup, nj = verify(claims, a["contexts"])
        s.update(n_claims=len(claims), n_judged=nj, faithfulness=ratio(sup, nj),
                 hallucination=int(sup < nj) if nj else math.nan, claims=claims)
    s["answer_relevancy"] = 0.0 if refusal else answer_relevancy(q, ans)
    s["answer_correctness"] = answer_correctness(item, ans, refusal)
    return s


def with_threshold(df: pd.DataFrame, tau: float) -> pd.DataFrame:
    """Áp ngưỡng như ứng dụng: top-1 < tau thì từ chối, không gọi LLM."""
    d = df.copy()
    low = d.top1 < tau
    d.loc[low, "refusal"] = 1
    d.loc[low, ["faithfulness", "context_recall"]] = math.nan
    d.loc[low, ["hallucination", "answer_relevancy"]] = 0
    d.loc[low, "answer_correctness"] = (d.loc[low, "type"] == "unanswerable").astype(int)
    d["llm_call"] = (~low).astype(int)
    return d


def report(out, items):
    rows = []
    for m in MODES:
        ans, sc = load_jsonl(out / m / "answers.jsonl"), load_jsonl(out / m / "scores.jsonl")
        rows += [{"mode": m, "id": t["id"], "type": t["type"], "top1": ans[t["id"]]["top1"],
                  "latency_s": ans[t["id"]]["latency_s"], "truncated": ans[t["id"]]["truncated"],
                  **{k: v for k, v in sc[t["id"]].items() if k not in ("id", "claims")}}
                 for t in items if t["id"] in sc]
    df = pd.DataFrame(rows)
    base_tok = df[df["mode"] == "base"].set_index("id")["context_tokens"]
    df["token_reduction"] = 1 - df["context_tokens"] / df["id"].map(base_tok)
    df.to_csv(out / "per_question.csv", index=False, encoding="utf-8-sig")

    def summarise(d: pd.DataFrame, label: str) -> dict:
        a, u = d[d.type != "unanswerable"], d[d.type == "unanswerable"]
        row = {"cấu hình": label, "n": len(a)}
        for k in ("token_reduction", *METRICS):
            mean, lo, hi = bootstrap_ci((a if k != "token_reduction" else d)[k].tolist())
            row[k], row[f"{k}_ci95"] = round(mean, 4), f"[{lo:.3f}, {hi:.3f}]"
        row["faithfulness_n"] = int(a.faithfulness.notna().sum())
        row["unanswerable_refused"] = f"{int(u.refusal.sum())}/{len(u)}"
        row["llm_calls"] = int(d["llm_call"].sum()) if "llm_call" in d else len(d)
        row["truncated"] = int(d.truncated.sum())
        row["latency_s"] = round(d.latency_s.mean(), 2)
        return row

    summ = []
    for m in MODES:
        g = df[df["mode"] == m]
        summ.append(summarise(g, m))
        summ.append(summarise(with_threshold(g, TAU), f"{m} + ngưỡng {TAU}"))
    sm = pd.DataFrame(summ)

    ans_df = df[df.type != "unanswerable"]
    comps = []
    for scope, sub in (("tất cả", ans_df), *((t, ans_df[ans_df.type == t]) for t in ("single", "multihop"))):
        if sub.empty:
            continue
        for k in METRICS:
            p = sub.pivot(index="id", columns="mode", values=k)[["base", "text"]].dropna()
            e = paired_boot((p["text"] - p["base"]).to_numpy(float))
            if e:
                comps.append({"loại câu": scope, "metric": k, "n_pairs": e.pop("n"), "diff": round(e["delta"], 4),
                              "ci95": f"[{e['lo']:.3f}, {e['hi']:.3f}]", **e})
    holm(comps)
    pr = pd.DataFrame(comps)
    ni = pr[pr.metric == "faithfulness"].assign(non_inferior=lambda d: d.lo > -NI_MARGIN)[
        ["loại câu", "n_pairs", "diff", "ci95", "non_inferior"]]
    sm.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    pr.to_csv(out / "paired_diff.csv", index=False, encoding="utf-8-sig")

    cols = ["cấu hình", "n", "token_reduction", "faithfulness", "faithfulness_ci95", "faithfulness_n", "hallucination",
            "answer_correctness", "answer_correctness_ci95", "context_recall", "answer_relevancy", "refusal",
            "unanswerable_refused", "llm_calls", "truncated", "latency_s"]
    logs = sorted(out.glob("*/judge_log.jsonl")) + sorted(out.glob("judge_log_gt.jsonl"))
    lines = [f"# Cấu hình của ứng dụng hỏi đáp trên {len(items)} câu của ý 1\n",
             f"Vector RAG trên Chroma 95 bài, top-k = {TOP_K}, prompt và giới hạn {app.MAX_ANSWER_TOKENS} token như "
             f"app.py; nén đoạn văn SENT_KEEP = {compress.SENT_KEEP}. LLM `{config.LLM_MODEL}`, judge `{config.JUDGE_MODEL}`, "
             f"một lượt chấm. Ngưỡng tau = {TAU} áp dụng khi tổng hợp (top-1 < tau thì từ chối, không gọi LLM).\n",
             "## 1. Kết quả (chỉ số tính trên câu có đáp án; token reduction trên mọi câu)\n",
             sm[cols].to_markdown(index=False), "",
             f"## 2. Nén có giữ faithfulness? (non-inferiority, biên −{NI_MARGIN})\n", ni.to_markdown(index=False), "",
             "## 3. Chênh lệch ghép cặp text − base (không áp ngưỡng; một họ Holm)\n",
             pr.drop(columns=["lo", "hi", "delta"]).to_markdown(index=False), ""]
    if logs:
        t = pd.concat([judge_log_table([fp]).assign(mode=fp.parent.name if fp.name == "judge_log.jsonl"
                                                    else "ground truth") for fp in logs], ignore_index=True)
        lines += ["## 4. Judge failures và truncate\n",
                  t[["mode", *[c for c in t if c not in ("mode", "system")]]].to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    items = load_testset(config.TESTSET_FILES)
    if args.limit:
        items = items[: args.limit]
    out = config.RESULTS_DIR / ("app_eval" + ("_thu" if args.limit else ""))
    if not args.report_only:
        info = {"started": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv[1:], "top_k": TOP_K,
                "tau": TAU, "sent_keep": compress.SENT_KEEP, "max_answer_tokens": app.MAX_ANSWER_TOKENS,
                "ni_margin": NI_MARGIN, "judge_pass": config.JUDGE_PASS, "seed": config.SEED,
                "testset": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in config.TESTSET_FILES},
                "environment": env_info()}
        answers = {}
        for m, comp in MODES.items():   # 1. sinh câu trả lời trước, rồi mới chấm (đỡ nạp lại model)
            (out / m).mkdir(parents=True, exist_ok=True)
            (out / m / "run_info.json").write_text(pd.Series({**info, "mode": m}).to_json(force_ascii=False, indent=2),
                                                   encoding="utf-8")
            answers[m] = load_jsonl(out / m / "answers.jsonl")
            for t in tqdm(items, desc=f"[{m}] trả lời"):
                if t["id"] not in answers[m]:
                    answers[m][t["id"]] = {"id": t["id"], **gen(t["question"], comp)}
                    append_jsonl(out / m / "answers.jsonl", answers[m][t["id"]])
        gt_path = out / "gt_claims.jsonl"   # 2. ý của đáp án chuẩn: tách 1 lần, dùng chung
        gts = load_jsonl(gt_path)
        for t in tqdm([t for t in items if t["type"] != "unanswerable"], desc="ý của đáp án chuẩn"):
            if t["id"] not in gts:
                gts[t["id"]] = {"id": t["id"], "claims": extract_claims(t["question"], t["ground_truth"])}
                append_jsonl(gt_path, gts[t["id"]])
                flush_judge_log(out / "judge_log_gt.jsonl", t["id"])
        for m in MODES:   # 3. chấm
            sc = load_jsonl(out / m / "scores.jsonl")
            for t in tqdm(items, desc=f"[{m}] chấm"):
                if t["id"] not in sc:
                    gt = gts[t["id"]]["claims"] if t["id"] in gts else None
                    sc[t["id"]] = {"id": t["id"], **score(t, answers[m][t["id"]], gt)}
                    append_jsonl(out / m / "scores.jsonl", sc[t["id"]])
                    flush_judge_log(out / m / "judge_log.jsonl", t["id"])
    report(out, items)


if __name__ == "__main__":
    main()
