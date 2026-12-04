"""Tổng hợp nhật ký sử dụng và phản hồi người dùng thử của app.py -> results/app/feedback_summary.md

    python app_feedback.py

Đọc results/app/queries.jsonl (mỗi câu hỏi) và feedback.jsonl (mỗi đánh giá, nối với câu hỏi qua id). Đánh giá gửi
nhiều lần cho cùng câu trả lời thì lấy lần cuối. Bỏ qua bản ghi kiểm thử (user = "kiem-thu" hoặc id không có trong
nhật ký câu hỏi). CI 95% bootstrap theo câu trả lời (report/stat_utils.boot).
"""
import json
import sys
from collections import Counter
from pathlib import Path

import config

sys.path.insert(0, str(Path(__file__).resolve().parent / "report"))
from stat_utils import boot  # noqa: E402

APP = config.RESULTS_DIR / "app"


def read(name: str) -> list[dict]:
    p = APP / name
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def pct(xs) -> str:
    m, lo, hi = boot(xs)
    return "--" if m != m else f"{100 * m:.0f}% [{100 * lo:.0f}; {100 * hi:.0f}]"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    queries = {q["id"]: q for q in read("queries.jsonl")}
    fb = {}
    for f in read("feedback.jsonl"):
        if f.get("id") in queries and (f.get("user") or "") != "kiem-thu":
            fb[f["id"]] = f
    users = Counter((f.get("user") or "(không tên)") for f in fb.values())
    answered = [q for q in queries.values() if not q["refused"]]
    lat = sorted(q["latency_s"] for q in queries.values())
    lines = [
        "# Nhật ký sử dụng và phản hồi người dùng thử (app.py)", "",
        f"- Số câu hỏi: {len(queries)} (trả lời {len(answered)}, từ chối {len(queries) - len(answered)}; "
        f"từ chối do ngưỡng τ, không gọi LLM: {sum(q['llm_calls'] == 0 for q in queries.values())})",
        f"- Độ trễ trung vị: {lat[len(lat) // 2] if lat else '--'} giây; lớn nhất: {lat[-1] if lat else '--'} giây",
        f"- Số câu trả lời được đánh giá: {len(fb)}, từ {len(users)} người dùng thử", "",
    ]
    if fb:
        rows = list(fb.values())
        ratings = [r["rating"] for r in rows if r.get("rating")]
        corr = Counter(r.get("correct") for r in rows if r.get("correct"))
        n_c = sum(corr.values())
        lines += [
            "| Chỉ tiêu | Kết quả |", "|---|---|",
            f"| Điểm hữu ích trung bình (1–5) | {sum(ratings) / len(ratings):.2f} (n = {len(ratings)}) |" if ratings
            else "| Điểm hữu ích trung bình (1–5) | -- |",
            f"| Đúng | {pct([r.get('correct') == 'yes' for r in rows if r.get('correct')])} |",
            f"| Đúng hoặc đúng một phần | {pct([r.get('correct') in ('yes', 'partial') for r in rows if r.get('correct')])} |",
            f"| Đoạn nguồn giúp kiểm tra câu trả lời | "
            f"{pct([r.get('sources_useful') == 'yes' for r in rows if r.get('sources_useful')])} |",
            "", f"Phân bố độ đúng (n = {n_c}): " + ", ".join(f"{k}: {v}" for k, v in corr.most_common()), "",
            "## Nhận xét của người dùng", "",
        ]
        lines += [f"- ({r.get('user') or 'không tên'}) {queries[r['id']]['question']} → {r['comment']}"
                  for r in rows if r.get("comment")] or ["- (chưa có)"]
    out = APP / "feedback_summary.md"
    APP.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
