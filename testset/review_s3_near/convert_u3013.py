"""Chuyển u3013 (phiếu near, nhãn "Giữ, cần sửa") thành câu single-hop có đáp án.

Người duyệt ghi: câu hỏi tính được trực tiếp từ công thức n/2 + ⌈n/(2s)⌉ trong bài Gidney (thuộc 30 bài), nên không phải
câu ngoài kho. Đáp án và câu hỏi lấy từ testset/review_s3_near/edits.json (đã import vào unanswerable_s3_near.json);
gold chunk là đoạn mô tả Ekerå-Håstad period finding (trang 14). Chạy một lần sau khi import phiếu near:
    python testset/review_s3_near/convert_u3013.py
"""
import json
from pathlib import Path

T = Path(__file__).resolve().parents[1]
NEAR, SINGLE = T / "unanswerable_s3_near.json", T / "singlehop_s3.json"
CHUNKS = T.parent / "data" / "kg" / "chunks_y2.jsonl"
QID, CHUNK_ID = "u3013", "6a430815085b-43"

near = json.loads(NEAR.read_text(encoding="utf-8"))
single = json.loads(SINGLE.read_text(encoding="utf-8"))
if any(t["id"] == QID for t in single):
    raise SystemExit(f"{QID} đã có trong {SINGLE.name}")
item = next(t for t in near if t["id"] == QID)
chunk = next(c for c in map(json.loads, CHUNKS.open(encoding="utf-8")) if c["chunk_id"] == CHUNK_ID)
new = {"id": QID, "type": "single", "question": item["question"], "ground_truth": item["ground_truth"],
       "source": chunk["source"], "topic": chunk["topic"], "page": chunk["page"], "chunk_id": CHUNK_ID,
       "chunk_text": chunk["text"], "reviewed": True, "keep": True, "original": item.get("original"),
       "edit_basis": item.get("edit_basis"), "review_note": item.get("review_note", ""),
       "review_sheet_id": item.get("review_sheet_id"), "converted_from": "unanswerable_s3_near"}
NEAR.write_text(json.dumps([t for t in near if t["id"] != QID], ensure_ascii=False, indent=2), encoding="utf-8")
SINGLE.write_text(json.dumps(single + [new], ensure_ascii=False, indent=2), encoding="utf-8")
print(f"{QID}: {NEAR.name} -> {SINGLE.name} (gold chunk {CHUNK_ID}, trang {chunk['page']})")
