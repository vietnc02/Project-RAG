"""Ứng dụng hỏi đáp trên kho bài báo, chạy hoàn toàn cục bộ (Nội dung 6: triển khai thực tế).

    python app.py                      # mở http://127.0.0.1:8000
    python app.py --port 8080 --tau 0.76 --top-k 4

Cấu hình theo khuyến nghị rút ra từ thực nghiệm (Chương 4 của quyển):
  - Vector RAG thuần (LangChain RAG, cùng chỉ mục Chroma 95 bài, cùng prompt sinh câu trả lời như Y1);
  - từ chối theo ngưỡng cosine τ của đoạn đứng đầu thay cho Self-RAG: nếu s < τ thì trả lời "không tìm thấy" ngay,
    không gọi LLM. τ = 0,76 chọn trên bộ câu hỏi Y1 (giữ 100% câu có đáp án, từ chối sẵn 17/23 câu ngoài kho);
  - tuỳ chọn nén đoạn văn (giữ 50% số câu gần câu hỏi nhất, compress.compress_passage của Y4).
Mỗi câu trả lời kèm đoạn nguồn (tên bài, trang, đường dẫn mở đúng trang PDF).

Chỉ dùng thư viện chuẩn (http.server) và mã sẵn có của dự án, không cần cài thêm gói. Server chỉ nghe trên
127.0.0.1, tài liệu và câu hỏi không rời khỏi máy. Nhật ký câu hỏi và phản hồi người dùng ghi vào results/app/
(đã bỏ qua trong .gitignore) để tổng hợp bằng app_feedback.py.
"""
import argparse
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import config
from common import GENERATE_PROMPT, REFUSAL_TEXT, get_llm, get_vectorstore, is_refusal

ROOT = Path(__file__).resolve().parent
APP_DIR = config.RESULTS_DIR / "app"
PAGE = ROOT / "app_static" / "index.html"
DEFAULTS = {"tau": 0.76, "top_k": 4, "compress": False}
_gpu = threading.Lock()  # một GPU: phục vụ tuần tự từng câu hỏi


def log(name: str, row: dict):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    with open(APP_DIR / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


MAX_ANSWER_TOKENS = 400  # prompt yêu cầu tối đa 5 câu; chặn trường hợp mô hình lặp lại tới hết cửa sổ ngữ cảnh
_answer_llm = None


def answer_llm():
    """Cùng mô hình, temperature, seed, num_ctx như thực nghiệm (common.get_llm), thêm giới hạn độ dài đầu ra."""
    global _answer_llm
    _answer_llm = _answer_llm or get_llm().model_copy(update={"num_predict": MAX_ANSWER_TOKENS})
    return _answer_llm


def retrieve(question: str, k: int):
    hits = get_vectorstore().similarity_search_with_score(question, k=k)  # khoảng cách cosine
    return [(d, 1 - dist) for d, dist in hits]


def ask(question: str, top_k: int, tau: float, compress: bool) -> dict:
    t0 = time.perf_counter()
    hits = retrieve(question, top_k)
    top1 = max((s for _, s in hits), default=0.0)
    sources = [{"source": d.metadata.get("source"), "page": d.metadata.get("page"), "topic": d.metadata.get("topic"),
                "path": d.metadata.get("path"), "score": round(s, 3), "text": d.page_content} for d, s in hits]
    out = {"id": uuid.uuid4().hex[:12], "question": question, "top1": round(top1, 3), "tau": tau, "top_k": top_k,
           "compress": compress, "sources": sources, "llm_calls": 0, "context_tokens": None}
    if top1 < tau:
        out.update(answer=REFUSAL_TEXT, refused=True,
                   reason=f"Đoạn liên quan nhất chỉ có độ tương đồng {top1:.2f} < ngưỡng {tau:.2f}: "
                          "kho tài liệu có thể không chứa câu trả lời.")
    else:
        texts = [d.page_content for d, _ in hits]
        if compress:
            from compress import compress_passage, query_vec
            q = query_vec(question)
            texts = [compress_passage(t, q) or t for t in texts]
            for s, t in zip(sources, texts):
                s["text_compressed"] = t
        context = "\n\n".join(f"[{i + 1}] (source: {s['source']}, page {s['page']})\n{t}"
                              for i, (s, t) in enumerate(zip(sources, texts)))
        msg = answer_llm().invoke(GENERATE_PROMPT.format_messages(context=context, question=question))
        answer = msg.content.strip()
        usage = getattr(msg, "usage_metadata", None) or {}
        cut = (msg.response_metadata or {}).get("done_reason") == "length"
        out.update(answer=answer, refused=is_refusal(answer), llm_calls=1, context_tokens=usage.get("input_tokens"),
                   truncated=cut,
                   reason="Mô hình không tìm thấy câu trả lời trong các đoạn được truy xuất." if is_refusal(answer)
                   else ("Câu trả lời bị cắt ở giới hạn độ dài (mô hình có thể đang lặp lại)." if cut else None))
    out["latency_s"] = round(time.perf_counter() - t0, 2)
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "RAGLocal/1.0"

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 100_000:
            raise ValueError("body too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def log_message(self, fmt, *args):  # gọn log console
        print(f"[{datetime.now():%H:%M:%S}] {self.address_string()} {fmt % args}")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/config":
            return self._json(200, self.server.defaults | {"model": config.LLM_MODEL, "embed": config.EMBED_MODEL,
                                                           "n_chunks": get_vectorstore()._collection.count()})
        if path.startswith("/pdf/"):
            rel = unquote(path[len("/pdf/"):])
            f = (config.PAPERS_DIR / rel).resolve()
            if config.PAPERS_DIR.resolve() not in f.parents or f.suffix.lower() != ".pdf" or not f.is_file():
                return self._json(404, {"error": "not found"})
            return self._send(200, f.read_bytes(), "application/pdf")
        self._json(404, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            data = self._body()
        except (ValueError, json.JSONDecodeError):
            return self._json(400, {"error": "JSON không hợp lệ"})
        if path == "/api/ask":
            q = str(data.get("question", "")).strip()
            if not q or len(q) > 1000:
                return self._json(400, {"error": "Câu hỏi trống hoặc dài quá 1000 ký tự"})
            d = self.server.defaults
            try:
                top_k = min(max(int(data.get("top_k", d["top_k"])), 1), 8)
                tau = min(max(float(data.get("tau", d["tau"])), 0.0), 1.0)
            except (TypeError, ValueError):
                return self._json(400, {"error": "top_k / tau không hợp lệ"})
            with _gpu:
                try:
                    res = ask(q, top_k, tau, bool(data.get("compress", d["compress"])))
                except Exception as e:  # Ollama chưa chạy, model thiếu...
                    return self._json(503, {"error": f"Không gọi được mô hình: {e}"})
            log("queries.jsonl", {"time": now()} | {k: v for k, v in res.items() if k != "sources"}
                | {"sources": [{k: s[k] for k in ("source", "page", "score")} for s in res["sources"]]})
            return self._json(200, res)
        if path == "/api/feedback":
            row = {k: data.get(k) for k in ("id", "rating", "correct", "sources_useful", "comment", "user")}
            if not row["id"]:
                return self._json(400, {"error": "thiếu id câu trả lời"})
            log("feedback.jsonl", {"time": now()} | row)
            return self._json(200, {"ok": True})
        self._json(404, {"error": "not found"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1", help="mặc định chỉ trong máy này")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--tau", type=float, default=DEFAULTS["tau"], help="ngưỡng cosine để từ chối")
    ap.add_argument("--top-k", type=int, default=DEFAULTS["top_k"])
    ap.add_argument("--compress", action="store_true", help="mặc định bật nén đoạn văn")
    a = ap.parse_args()
    get_vectorstore()  # giải nén Chroma lần đầu nếu cần
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.defaults = {"tau": a.tau, "top_k": a.top_k, "compress": a.compress}
    print(f"Mở http://{a.host}:{a.port}  (Ctrl+C để dừng)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
