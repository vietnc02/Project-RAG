"""Bước A của kế hoạch sau giai đoạn 3: phân tích lại Y1 và Y2 trên kết quả đã có. Không gọi Ollama, không ghi đè
kết quả cũ; mọi đầu ra nằm trong results/analysis_A/.

    python analysis_a.py

1. Y1 trên tập giao: các câu có đáp án mà CẢ HAI hệ đều trả lời (results/k4, điểm gộp 3 lần chấm). Tập giao là nhóm
   được chọn theo hành vi của hệ, không đại diện toàn bộ câu hỏi; bảng coverage đi kèm cho biết phần bị loại.
2. Y1 answer relevancy: trên toàn bộ câu (câu refuse = 0) và trên câu hệ đó có trả lời (n riêng mỗi hệ).
3. Y1 top-k 4 so với 8: kiểm tra điều kiện đối sánh rồi so paired trên lần chấm p0 (k8 chỉ có 1 lần chấm).
4. Y1 ca lỗi: phân nhóm mọi câu có đáp án theo kết cục của hai hệ, chọn ngẫu nhiên (seed 42) tối đa 10 ca để đối
   chiếu tay; không chọn theo kết quả thuận lợi.
5. Judge failures của Y1 (k4, k8, noise4) và Y2 (kg30): loại lỗi, thử lại có cứu được không, verdict nào bị mất,
   độ dài prompt của lần lỗi, và độ nhạy của retrieval precision Y2 với cách xử lý verdict thiếu.
"""
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "report"))
import config  # noqa: E402
from evaluate import load_jsonl  # noqa: E402
from stat_utils import boot, holm, isnan, paired_boot  # noqa: E402

R = config.RESULTS_DIR
OUT = R / "analysis_A"
SYS1 = {"lc": "langchain_rag", "sr": "langgraph_selfrag"}
NAME1 = {"lc": "RAG thuần", "sr": "Self-RAG"}
SYS2 = ("graphrag", "vector_rag")
TYPES = ("single", "multihop")
TYPE_VI = {"single": "single-hop", "multihop": "multi-hop", "all": "cả hai loại"}
N_CASES = {"rag_sai_selfrag_sua": 3, "ca_hai_sai": 2, "selfrag_phat_sinh_loi": 3, "selfrag_tu_choi_oan": 2}
CASE_VI = {"rag_sai_selfrag_sua": "RAG thuần sai hoặc có claim không căn cứ, Self-RAG đúng và có căn cứ",
           "ca_hai_sai": "Cả hai cùng trả lời và cùng sai",
           "selfrag_phat_sinh_loi": "RAG thuần đúng và có căn cứ, Self-RAG trả lời nhưng sai hoặc có claim không căn cứ",
           "selfrag_tu_choi_oan": "RAG thuần đúng, Self-RAG từ chối"}


def r3(x):
    return None if isnan(x) else round(float(x), 3)


def fmt_ci(b):
    return "" if b is None or isnan(b[0]) else f"{b[0]:.3f} [{b[1]:.3f}, {b[2]:.3f}]"


def fmt_paired(p):
    if p is None:
        return {"Δ": "", "CI 95%": "", "p": "", "p Holm": "", "ý nghĩa sau Holm": ""}
    return {"Δ": f"{p['delta']:+.3f}", "CI 95%": f"[{p['lo']:+.3f}, {p['hi']:+.3f}]", "p": f"{p['p']:.3f}",
            "p Holm": f"{p['p_holm']:.3f}", "ý nghĩa sau Holm": "có" if p["significant_holm"] else "không"}


def md(df):
    return df.to_markdown(index=False) if len(df) else "*(không có dòng nào)*"


# ---------------- dữ liệu Y1 ----------------
def load_testset_y1():
    ts = {}
    for f in config.TESTSET_FILES:
        for t in json.loads(Path(f).read_text(encoding="utf-8")):
            if t.get("keep", True) and t.get("reviewed"):
                ts[t["id"]] = {"type": "single", **t}
    return ts


TS = load_testset_y1()


def run_y1(run, suffix=""):
    d = R / run
    A = {s: load_jsonl(d / f"answers_{v}.jsonl") for s, v in SYS1.items()}
    S = {s: load_jsonl(d / f"scores_{v}{suffix}.jsonl") for s, v in SYS1.items()}
    ids = sorted(i for i in S["lc"] if i in S["sr"] and i in TS and TS[i]["type"] in TYPES)
    return A, S, ids


def ids_by_type(ids):
    return {"single": [i for i in ids if TS[i]["type"] == "single"],
            "multihop": [i for i in ids if TS[i]["type"] == "multihop"], "all": list(ids)}


# ---------------- 1 + 2. Y1: tập giao, coverage, relevancy ----------------
Y1_METRICS = [("faithfulness", "Faithfulness"), ("faithfulness_used", "Faithfulness (context thực dùng)"),
              ("answer_relevancy", "Answer relevancy"), ("hallucination", "Hallucination"),
              ("answer_correctness", "Answer correctness")]


def y1_intersection():
    A, S, ids = run_y1("k4")
    cov, rows, fam = [], [], []
    for qt, q in ids_by_type(ids).items():
        lc_ans = {i for i in q if not S["lc"][i]["refusal"]}
        sr_ans = {i for i in q if not S["sr"][i]["refusal"]}
        both = sorted(lc_ans & sr_ans)
        cov.append({"loại câu": TYPE_VI[qt], "n câu có đáp án": len(q), "RAG thuần trả lời": len(lc_ans),
                    "Self-RAG trả lời": len(sr_ans), "cả hai trả lời (tập giao)": len(both),
                    "chỉ RAG thuần trả lời": len(lc_ans - sr_ans), "chỉ Self-RAG trả lời": len(sr_ans - lc_ans),
                    "cả hai từ chối": len(set(q) - lc_ans - sr_ans)})
        for m, label in Y1_METRICS:
            pairs = [(S["lc"][i][m], S["sr"][i][m]) for i in both
                     if not (isnan(S["lc"][i][m]) or isnan(S["sr"][i][m]))]
            p = paired_boot([b - a for a, b in pairs]) if pairs else None
            fam.append(p)
            rows.append({"loại câu": TYPE_VI[qt], "chỉ số": label, "n cặp": len(pairs),
                         "RAG thuần": r3(np.mean([a for a, _ in pairs])) if pairs else None,
                         "Self-RAG": r3(np.mean([b for _, b in pairs])) if pairs else None, "_p": p})
    m_fam = holm(fam)
    tab = pd.DataFrame([{**{k: v for k, v in r.items() if k != "_p"}, **fmt_paired(r["_p"])} for r in rows])

    rel = []
    for qt, q in ids_by_type(ids).items():
        for s in SYS1:
            ans = [i for i in q if not S[s][i]["refusal"]]
            rel.append({"loại câu": TYPE_VI[qt], "hệ": NAME1[s], "n toàn bộ": len(q),
                        "relevancy toàn bộ (refuse = 0)": fmt_ci(boot([S[s][i]["answer_relevancy"] for i in q])),
                        "n đã trả lời": len(ans),
                        "relevancy trên câu đã trả lời": fmt_ci(boot([S[s][i]["answer_relevancy"] for i in ans])),
                        "tỉ lệ từ chối": r3(1 - len(ans) / len(q))})
    return pd.DataFrame(cov), tab, m_fam, pd.DataFrame(rel)


# ---------------- 3. Y1: top-k 4 so với 8 ----------------
def y1_topk():
    info = {k: json.loads((R / k / "run_info.json").read_text(encoding="utf-8")) for k in ("k4", "k8")}
    passes = {k: json.loads((R / k / "judge_passes.json").read_text(encoding="utf-8")) for k in ("k4", "k8")}
    _, S4, ids4 = run_y1("k4", ".p0")
    _, S8, ids8 = run_y1("k8", ".p0")
    common = sorted(set(ids4) & set(ids8))
    a, b = info["k4"], info["k8"]
    env = lambda x: x["environment"]  # noqa: E731
    checks = [
        ("Bộ câu hỏi (hash single + multi-hop)", all(a["testset"].get(f) == b["testset"].get(f)
                                                    for f in ("testset.json", "multihop.json"))),
        ("ID câu có đáp án trùng nhau", set(ids4) == set(ids8)),
        ("Model sinh / judge / embedding (digest)", env(a)["models"] == env(b)["models"]),
        ("Ollama server", env(a)["ollama_server"] == env(b)["ollama_server"]),
        ("Thư viện Python", env(a)["packages"] == env(b)["packages"]),
        ("num_ctx", a["num_ctx"] == b["num_ctx"]),
        ("Cấu hình Self-RAG", a["self_rag"] == b["self_rag"]),
        ("Số lần chấm", len(passes["k4"]["scores_langchain_rag.jsonl"]["passes"])
         == len(passes["k8"]["scores_langchain_rag.jsonl"]["passes"])),
    ]
    chk = pd.DataFrame([{"điều kiện": c, "giống nhau": "có" if ok else "KHÔNG"} for c, ok in checks])
    rows, fam = [], []
    metrics = [("faithfulness", "Faithfulness"), ("answer_relevancy", "Answer relevancy"),
               ("hallucination", "Hallucination"), ("answer_correctness", "Answer correctness"),
               ("refusal", "Refusal")]
    for qt, q in ids_by_type(common).items():
        for s in SYS1:
            for m, label in metrics:
                pairs = [(S4[s][i][m], S8[s][i][m]) for i in q if not (isnan(S4[s][i][m]) or isnan(S8[s][i][m]))]
                p = paired_boot([y - x for x, y in pairs]) if pairs else None
                fam.append(p)
                rows.append({"loại câu": TYPE_VI[qt], "hệ": NAME1[s], "chỉ số": label, "n cặp": len(pairs),
                             "k = 4": r3(np.mean([x for x, _ in pairs])) if pairs else None,
                             "k = 8": r3(np.mean([y for _, y in pairs])) if pairs else None, "_p": p})
    m_fam = holm(fam)
    tab = pd.DataFrame([{**{k: v for k, v in r.items() if k != "_p"}, **fmt_paired(r["_p"])} for r in rows])
    return chk, tab, m_fam, len(common), a["started"], b["started"]


# ---------------- 4. Y1: ca lỗi ----------------
def category(lc, sr):
    lc_ok = not lc["refusal"] and lc["answer_correctness"] and not lc["hallucination"]
    sr_ok = not sr["refusal"] and sr["answer_correctness"] and not sr["hallucination"]
    lc_bad = not lc["refusal"] and (not lc["answer_correctness"] or lc["hallucination"])
    sr_bad = not sr["refusal"] and (not sr["answer_correctness"] or sr["hallucination"])
    if lc_bad and sr_ok:
        return "rag_sai_selfrag_sua"
    if not lc["refusal"] and not sr["refusal"] and not lc["answer_correctness"] and not sr["answer_correctness"]:
        return "ca_hai_sai"
    if lc_ok and sr_bad:
        return "selfrag_phat_sinh_loi"
    if not lc["refusal"] and lc["answer_correctness"] and sr["refusal"]:
        return "selfrag_tu_choi_oan"
    return None


def y1_cases():
    A, S, ids = run_y1("k4")
    members = {c: [] for c in N_CASES}
    for i in ids:
        c = category(S["lc"][i], S["sr"][i])
        if c:
            members[c].append(i)
    rng = random.Random(config.SEED)
    picked = {c: sorted(rng.sample(v, min(N_CASES[c], len(v)))) for c, v in members.items()}
    allrows = [{"nhóm": c, "id": i, "loại câu": TS[i]["type"], "được chọn": i in picked[c]}
               for c, v in members.items() for i in v]
    cases, lines = [], []
    for c, sel in picked.items():
        lines += [f"### {CASE_VI[c]} ({len(members[c])} câu, chọn {len(sel)})\n"]
        for i in sel:
            t = TS[i]
            ctx = A["lc"][i]["contexts"]  # top-k ban đầu của câu hỏi gốc = context judge dùng cho cả hai hệ
            case = {"group": c, "id": i, "type": t["type"], "question": t["question"],
                    "ground_truth": t["ground_truth"], "judge_context": ctx,
                    "selfrag_context": A["sr"][i]["contexts"], "selfrag_trace": A["sr"][i]["trace"]}
            lines += [f"**{i}** ({TYPE_VI[t['type']]}): {t['question']}\n", f"- Đáp án chuẩn: {t['ground_truth']}"]
            for s in SYS1:
                sc = S[s][i]
                case[s] = {"answer": A[s][i]["answer"], "claims": sc.get("claims") or [],
                           **{k: sc.get(k) for k in ("refusal", "answer_correctness", "hallucination", "n_judged",
                                                     "n_unsupported", "faithfulness", "faithfulness_used",
                                                     "answer_relevancy", "retrieval_hit")}}
                kq = ("từ chối" if sc["refusal"] else
                      f"{'đúng' if sc['answer_correctness'] else 'sai'}, {int(sc.get('n_unsupported') or 0)}/"
                      f"{int(sc.get('n_judged') or 0)} claim không được hỗ trợ")
                lines.append(f"- {NAME1[s]} ({kq}): {A[s][i]['answer']}")
            lines += [f"- Trace Self-RAG: {' → '.join(A['sr'][i]['trace'])}",
                      "- Context judge dùng (top-k ban đầu): "
                      + "; ".join(f"{x['source']} tr.{x.get('page')}" for x in ctx),
                      "- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*\n"]
            cases.append(case)
    count = pd.DataFrame([{"nhóm": CASE_VI[c], "số câu": len(v),
                           "single-hop": sum(TS[i]["type"] == "single" for i in v),
                           "multi-hop": sum(TS[i]["type"] == "multihop" for i in v)} for c, v in members.items()])
    return count, pd.DataFrame(allrows), cases, lines


# ---------------- 5. judge failures ----------------
LOG_RUNS = {"k4": SYS1.values(), "k8": SYS1.values(), "noise4": SYS1.values(), "kg30": SYS2}


def load_logs():
    rows = []
    for run, systems in LOG_RUNS.items():
        for s in systems:
            for f in sorted((R / run).glob(f"judge_log_{s}.p*.jsonl")):
                for x in open(f, encoding="utf-8"):
                    if x.strip():
                        rows.append({"run": run, "system": s, **json.loads(x)})
    df = pd.DataFrame(rows)
    df["missing"] = df["missing"].fillna(0)
    df["failed"] = (df.status != "ok") | (df.missing > 0)
    df["kind"] = np.select([df.status == "ollama_error", df.status == "json_error", df.missing > 0],
                           ["Ollama huỷ (lặp token)", "JSON hỏng (đầu ra chạm num_predict = 1024)",
                            "thiếu verdict"], "ok")
    return df


def judge_failures():
    df = load_logs()
    # một "lần chấm" = (run, hệ, câu, lượt, prompt, số mục cần verdict); nhiều attempt = thử lại
    key = ["run", "system", "id", "pass", "prompt", "expected"]
    df["expected"] = df["expected"].fillna(-1)
    g = df.groupby(key, dropna=False)
    calls = g.agg(attempts=("attempt", "size"), any_failed=("failed", "any"),
                  final_failed=("failed", lambda x: bool(x.iloc[-1])), kinds=("kind", lambda x: sorted(set(x) - {"ok"})),
                  missing_final=("missing", "last")).reset_index()
    summ = []
    for (run, s, pr), c in calls.groupby(["run", "system", "prompt"]):
        f = c[c.any_failed]
        if not len(f):
            continue
        summ.append({"run": run, "hệ": s, "prompt": pr, "lần chấm": len(c), "có lỗi": len(f),
                     "thử lại cứu được": int((~f.final_failed).sum()), "vẫn lỗi sau thử lại": int(f.final_failed.sum()),
                     "loại lỗi": ", ".join(sorted({k for ks in f.kinds for k in ks}))})
    summ = pd.DataFrame(summ)

    # cùng một câu có lỗi giống nhau ở cả 3 lượt chấm không (temperature 0 nên lỗi thường lặp lại)
    unresolved = calls[calls.final_failed].copy()
    rep = unresolved.groupby(["run", "system", "id", "prompt", "expected"]).agg(
        lượt=("pass", lambda x: ",".join(str(int(v)) for v in sorted(x))),
        verdict_thiếu=("missing_final", "max")).reset_index()

    # độ dài prompt: lần JSON hỏng có prompt_tokens; lần Ollama huỷ không có -> so độ dài context (ký tự) của câu đó
    tok = df[df.prompt_tokens.notna()]
    jl = []
    for (run, pr), t in tok.groupby(["run", "prompt"]):
        bad = t[t.status == "json_error"]
        if len(bad):
            jl.append({"run": run, "prompt": pr, "prompt_tokens lần JSON hỏng": ", ".join(
                str(int(v)) for v in sorted(bad.prompt_tokens.unique())),
                       "trung vị mọi lần gọi": int(t.prompt_tokens.median()), "max mọi lần gọi": int(t.prompt_tokens.max()),
                       "output_tokens lần JSON hỏng": ", ".join(str(int(v)) for v in sorted(bad.output_tokens.unique()))})
    jl = pd.DataFrame(jl)

    ctx_rank = []
    for _, u in rep[rep.prompt == "useful"].iterrows():
        ans = load_jsonl(R / u.run / f"answers_{u.system}.jsonl")
        length = {i: sum(len(c["text"]) for c in a["contexts"]) for i, a in ans.items()}
        is_passage = int(u.expected) == len(ans[u.id]["contexts"])
        v = length[u.id]
        ctx_rank.append({"run": u.run, "hệ": u.system, "id": u.id, "số mục": int(u.expected),
                         "mục được chấm": "passage" if is_passage else "dòng relation của KG (context_recall / "
                                                                         "kg_relation_precision)",
                         "độ dài passage (ký tự)": v,
                         "bách phân vị trong cùng hệ": round(100 * np.mean([x <= v for x in length.values()]), 1)})
    ctx_rank = pd.DataFrame(ctx_rank)
    return df, summ, rep, jl, ctx_rank


def y2_sensitivity():
    """Retrieval precision GraphRAG − Vector RAG (điểm gộp 3 lần chấm) khi verdict thiếu bị loại / coi là 0 / coi là 1."""
    sc = {s: load_jsonl(R / "kg30" / f"scores_{s}.jsonl") for s in SYS2}
    papers_ids = [i for i in sc["graphrag"] if i in sc["vector_rag"]  # mọi câu có chấm passage ở cả hai hệ
                  and sc["graphrag"][i].get("useful") and sc["vector_rag"][i].get("useful")]
    n_missing = {s: sum(x is None for i in papers_ids for x in sc[s][i]["useful"]) for s in SYS2}
    rows, fam = [], []
    for how, fill in (("loại khỏi mẫu số (đang dùng)", None), ("coi là 0 (không hữu ích)", 0), ("coi là 1 (hữu ích)", 1)):
        def cp(s, i):
            f = [fill if x is None else x for x in sc[s][i]["useful"]]
            f = [x for x in f if x is not None]
            return float(np.mean(f)) if f else math.nan
        pairs = [(cp("graphrag", i), cp("vector_rag", i)) for i in papers_ids]
        pairs = [(a, b) for a, b in pairs if not (isnan(a) or isnan(b))]
        p = paired_boot([a - b for a, b in pairs])
        fam.append(p)
        rows.append({"verdict thiếu": how, "n cặp": len(pairs), "GraphRAG": r3(np.mean([a for a, _ in pairs])),
                     "Vector RAG": r3(np.mean([b for _, b in pairs])), "_p": p})
    holm(fam)
    tab = pd.DataFrame([{**{k: v for k, v in r.items() if k != "_p"}, **fmt_paired(r["_p"])} for r in rows])
    return tab, n_missing, len(papers_ids)


# ---------------- main ----------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cov, inter, m_inter, rel = y1_intersection()
    chk, topk, m_topk, n_common, st4, st8 = y1_topk()
    count, allcases, cases, case_lines = y1_cases()
    logs, fsum, frep, flen, fctx = judge_failures()
    sens, n_missing, n_sens = y2_sensitivity()

    for name, d in (("y1_coverage", cov), ("y1_intersection", inter), ("y1_relevancy", rel), ("y1_topk_checks", chk),
                    ("y1_topk", topk), ("y1_case_groups", allcases), ("judge_failures_summary", fsum),
                    ("judge_failures_unresolved", frep), ("judge_failures_prompt_tokens", flen),
                    ("judge_failures_context_length", fctx), ("y2_missing_verdict_sensitivity", sens)):
        d.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    (OUT / "y1_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1), encoding="utf-8")

    retry = logs.groupby(["run", "system", "id", "pass", "prompt", "expected"]).failed.agg(["any", "last"])
    lines = [
        "# Bước A: phân tích lại Y1 và Y2 trên kết quả đã có\n",
        "Chỉ đọc kết quả trong `results/` (không gọi Ollama, không chấm lại). Mọi Δ kèm CI 95% bootstrap ghép cặp "
        "(`report/stat_utils.py`); mỗi bảng Δ là một họ so sánh, p hiệu chỉnh Holm trong họ đó.\n",
        "## 1. Y1: so sánh trên tập giao (cả hai hệ đều trả lời)\n",
        "Nguồn: `results/k4` (top-k = 4), điểm gộp 3 lần chấm. Coverage của từng hệ:\n", md(cov), "",
        "Tập giao loại các câu mà ít nhất một hệ từ chối, nên là nhóm được chọn theo hành vi của hệ: kết quả dưới đây "
        "không đại diện cho toàn bộ câu hỏi và phải đọc cùng bảng coverage và kết quả trên toàn bộ tập trong báo cáo Y1.\n",
        f"Δ = Self-RAG − RAG thuần trên cùng câu (họ so sánh: {m_inter} phép thử):\n", md(inter), "",
        "## 2. Y1: answer relevancy trên toàn bộ câu và trên câu đã trả lời\n",
        "Relevancy toàn bộ tính câu từ chối = 0, nên phản ánh cả tỉ lệ từ chối; relevancy trên câu đã trả lời dùng n "
        "riêng của từng hệ, không phải phép so sánh ghép cặp.\n", md(rel), "",
        "## 3. Y1: top-k = 4 so với 8\n",
        f"Kiểm tra điều kiện đối sánh (k4 sinh câu trả lời lúc {st4}, k8 lúc {st8}):\n", md(chk), "",
        "k8 chỉ được chấm 1 lần, nên so sánh dùng lượt chấm p0 của cả hai (không dùng điểm gộp 3 lần của k4). Ngoài k, "
        "context mà judge dùng để chấm faithfulness / hallucination cũng đổi theo (top-4 so với top-8 ban đầu), nên "
        "Δ của hai chỉ số này gồm cả tác động của k lên câu trả lời lẫn việc judge có nhiều context hơn để tìm căn cứ. "
        "Câu trả lời của mỗi run được sinh trong một lần chạy riêng.\n",
        f"Δ = k8 − k4 trên {n_common} câu có đáp án chung (họ so sánh: {m_topk} phép thử):\n", md(topk), "",
        "## 4. Y1: ca lỗi để đối chiếu tay\n",
        "Phân nhóm mọi câu có đáp án theo nhãn judge (điểm gộp 3 lần chấm, k4). Mỗi nhóm chọn ngẫu nhiên (seed "
        f"{config.SEED}) vài câu, không chọn theo nội dung. Judge không lưu verdict từng claim, nên claim nào bị coi là "
        "không có căn cứ phải đối chiếu tay với context trong `y1_cases.json`; danh sách đầy đủ ở `y1_case_groups.csv`.\n",
        md(count), "", *case_lines,
        "## 5. Judge failures: Y1 (k4, k8, noise4) và Y2 (kg30)\n",
        "Một lần chấm = một câu × một lượt × một prompt; khi lỗi, judge thử lại tối đa "
        f"{config.JUDGE_RETRIES} lần với seed khác (temperature {config.JUDGE_TEMPERATURE}). "
        "Chỉ liệt kê prompt có lỗi:\n", md(fsum), "",
        f"Tổng: {int(retry['any'].sum())} lần chấm có lỗi, {int((retry['any'] & ~retry['last']).sum())} được thử lại cứu, "
        f"{int(retry['last'].sum())} vẫn lỗi. Các lần vẫn lỗi sau thử lại (theo câu; cột lượt = các lượt chấm bị lỗi):\n",
        md(frep), "",
        "Thử lại cứu được một phần lỗi, nhưng mọi câu còn lỗi đều lỗi ở tất cả các lượt chấm của run đó (kg30: cả 3 "
        "lượt; noise4 chỉ chấm 1 lượt): với temperature 0 judge giải mã tham lam, đổi seed khi thử lại hay khi chấm lại "
        "hầu như không đổi đầu ra. Với các câu này, ba lượt chấm không phải ba lần thử độc lập, và verdict thiếu không "
        "thể bù bằng cách gộp lượt.\n",
        "**Độ dài prompt.** Lần JSON hỏng có ghi số token:\n", md(flen), "",
        "Các lần Ollama huỷ không ghi số token; với prompt `useful` (chấm passage), so độ dài phần passage của chính câu "
        "đó với các câu khác của cùng hệ:\n", md(fctx), "",
        "Lỗi gặp cả ở prompt rất ngắn (tách claim, vài trăm token) do đầu ra lặp đến khi chạm num_predict; không có "
        "lần nào prompt vượt num_ctx (`truncated` = False ở mọi lần gọi). Vì vậy không thể quy các lỗi này cho context "
        "dài; nguyên nhân trực tiếp là judge lặp token (Ollama huỷ) hoặc sinh đầu ra quá dài.\n",
        "**Verdict thiếu được xử lý thế nào.** `judge_verdicts` loại mục không có verdict khỏi mẫu số (không tính là "
        "\"không\"). Chú thích cũ \"bị tính là không\" trong `evaluate.py` và dưới bảng judge failures của "
        "`results/*/summary.md` đã được sửa sau khi batch giai đoạn 3 chạy xong (chỉ sửa câu chữ, không đổi cách tính).\n",
        f"**Độ nhạy Y2.** Retrieval precision (điểm gộp 3 lần chấm, {n_sens} câu có chấm passage; số passage thiếu "
        f"verdict: GraphRAG {n_missing['graphrag']}, Vector RAG {n_missing['vector_rag']}). Δ = GraphRAG − Vector RAG:\n",
        md(sens), "",
    ]
    (OUT / "analysis_A.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
