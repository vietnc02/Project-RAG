# Nhật ký trao đổi và tiến độ giai đoạn 3

Cập nhật gần nhất ngày 11/11/2026, giờ Việt Nam (Asia/Saigon).

File này tóm tắt cuộc trao đổi và các thao tác đã thực hiện trong phiên làm việc. Đây không phải bản chép nguyên văn toàn bộ hội thoại. Các trạng thái tiến trình bên dưới là trạng thái tại thời điểm cập nhật; cần kiểm tra lại trước khi tiếp tục.

## Chạy tiếp lần 2 và tạm dừng lúc 21:09 ngày 11/11/2026

- 09:07 khởi động lại Ollama 0.40.4 và runner (PID 1392); trạng thái trước lưu ở `results/stage3/history/20261110T172654Z_stopped/`. KG30 lượt p0 chấm tiếp đúng từ câu 128.
- Đã xong lượt p0: GraphRAG và Vector RAG thứ tự gốc (k = 10/20/30, 277 câu mỗi k), GraphRAG o1 (k10 70/70, k20 157/157).
- Dừng theo yêu cầu khi Vector RAG o1 k10 lượt p0 ở câu 8/70. Tổng khoảng 3.900/10.992 lần chấm (35%).
- Đã dừng runner, evaluator, Ollama server và llama-server (ứng dụng Ollama trên khay hệ thống do người dùng mở, không đụng tới); xoá `runner.lock`; `run_state.json` ghi `stopped`. Mọi JSONL đọc được.

## Chạy tiếp và tạm dừng ngày 11/11/2026

- 00:26 (giờ VN) khởi động lại Ollama 0.40.4 (`OLLAMA_MODELS=D:\ollama_models`) và `run_stage3.py --phase all` (PID 7252). Trạng thái và log lần chạy trước lưu ở `results/stage3/history/20261108T090248Z_stopped/`.
- 7 việc sinh câu trả lời lấy từ cache; lượt p0 GraphRAG thứ tự gốc chấm tiếp đúng từ câu 195/277 của KG20 (194 câu đã chấm được bỏ qua), khoảng 50–75 giây mỗi câu.
- Dừng theo yêu cầu khi KG20 đã xong, KG30 đang ở câu 127/277. Đã dừng runner, evaluator, Ollama và llama-server; xoá `runner.lock`; `run_state.json` ghi `stopped` (bản trước khi sửa: `run_state.before_pause.*.json`). Mọi file JSONL trong `results/` đọc được, không có dòng ghi dở.
- Chạy tiếp bằng cùng lệnh; các câu đã chấm sẽ được bỏ qua.

## Quyết định và sửa hàm Holm ngày 11/11/2026

- Người dùng quyết định **giữ** Vector RAG trên thứ tự o1/o2 trong phần chấm còn lại (không cắt để tiết kiệm thời gian).
- Sửa `holm()` trong `report/stat_utils.py`: trước đây so sánh có chênh lệch toàn 0 (p = 1) bị loại khỏi họ, làm số so sánh m nhỏ hơn thực tế (kém thận trọng). Nay mọi so sánh khác None đều tính vào m.
- Tác động lên số liệu đã công bố (chạy lại `make_figures*.py` trên bản sao commit 0779f37 với hàm mới, so với stats đã commit):
  - Không so sánh nào đổi kết luận sau Holm: Y1 5, Y2 2, Y3 6, Y4 0 so sánh có ý nghĩa, như cũ.
  - Họ so sánh đổi: Y1 bảng top-k = 4 từ 6 lên 8 so sánh; Y3 bảng paired difference từ 30 lên 33. Y2 (15), Y3 Vector RAG theo k (10), Y4 (21 và 18) không đổi.
  - Mọi số liệu khác trong stats trùng khớp (Y4 chỉ lệch ở chữ số thập phân thứ 16 do làm tròn số thực).
  - Văn bản báo cáo đổi 3 chỗ: chú thích Bảng 6 của Y1 (6 → 8 so sánh), chú thích Bảng 11 của Y3 (30 → 33 so sánh), ô KG20 − KG30 trên 62 câu (Holm ≈ 0,12 → 0,14, vẫn không có ý nghĩa).
- Đã cập nhật `report/stats.json`, `report/stats_y3.json`, `report/Bao_cao_Y1.{docx,pdf}`, `report/Bao_cao_Y3.{docx,pdf}` (tạo lại trên dữ liệu đã commit, không lẫn dữ liệu giai đoạn 3 đang chạy). `evaluate_kg_scale.py` và `evaluate_compression.py` dùng chung hàm này nên các lần tổng hợp giai đoạn 3 sau đây sẽ dùng hàm mới.

## Rà soát các file chưa push ngày 10/11/2026

- Không có tiến trình nào đang chạy; runner ở trạng thái `stopped` (KG10/p0 277/277, KG20/p0 194/277).
- Kết quả đã commit còn nguyên: mọi dòng câu trả lời, điểm và judge log của 85 câu cũ giữ nguyên, phần mới chỉ nối thêm; 167 file JSONL đọc được hết.
- Bộ sau duyệt khớp phiếu (`sheet_id` a70992a66d53, 99/93/63): 192 câu giữ = đúng các câu nhãn 1, 2; 93 câu nhãn 2 đều có bản sửa và đã áp đúng; ghi chú ở nhãn 0 chỉ là lý do loại. 79 câu đổi nội dung câu hỏi đều đã được sinh lại câu trả lời (các câu trùng bản cũ chỉ là câu từ chối).
- 5 kiểm thử unit pass; `py_compile` các module giai đoạn 3 pass.
- Đã sửa: (1) `judge_pass_0` trong `run_info.json` của `kg_scale/k10`, `k20`, `k30` và `compression/base` bị lần sinh trước câu trả lời ngày 31/10 ghi đè, đã khôi phục từ commit và chuyển bản ghi đó vào `attempts`; (2) `.gitignore` chưa bỏ qua `results/ollama_s3_resume.*.log` (42 MB), đổi mẫu thành `results/ollama_s3*.log`.
- Kiểm tra mã của phiên trước: `stage3_review.py` (kiểm tra phiếu, sao lưu rồi mới xoá cache, chỉ xoá đúng phần bị ảnh hưởng) và `run_stage3.py` (lock, chặn đổi bộ câu hỏi giữa chừng, preflight Ollama 0.40.4) đúng logic. Phần thống kê viết lại cho đúng số cũ: chạy lại trên 85 câu, `paired_diff` của Y3 (30 dòng) và Y4 (91 dòng) trùng chênh lệch, số cặp và kết luận với bản đã commit.
- Đã sửa thêm: `evaluate_compression.py` gộp 91 so sánh (gồm baseline ngẫu nhiên / cắt đầu) vào một họ Holm, khác báo cáo Y4 (21 so sánh của 3 chế độ chính). Tách thành hai họ: 3 chế độ chính (21, sau Holm 0 có ý nghĩa, khớp báo cáo) và baseline / mức nén thêm (70).
- Điểm câu mới (GraphRAG KG10 p0 277/277, KG20 p0 194/277) hợp lệ: không truncate; lỗi judge chủ yếu "token repeat limit" ở bước chấm đoạn hữu ích (~3% lần gọi, câu cũ ~2%); sau thử lại còn 9 (KG10) và 12 (KG20) lần thiếu verdict, bị loại khỏi mẫu số như quy ước cũ. Cỡ mẫu khớp nhật ký: S10 83, S20 161; o1 in-scope 70/157, o2 68/152.
- Kiểm tra hết phần còn lại: cả 93 bản sửa khớp ghi chú (86 khớp nguyên văn trích dẫn, 7 đọc tay đều đúng ý); các file câu trả lời Y3, Y4, o1, o2 không trùng ID, không rỗng, không hỏng; o1, o2 dùng đúng KG và danh sách bài của thứ tự đó; không có đoạn truy xuất nào ngoài k bài ở mọi cấu hình; 130 bản ghi môi trường đều Ollama 0.40.4 và cùng digest qwen2.5:7b / llama3.1:8b / nomic-embed-text.
- Đã sửa `generate_stage3_extra.py`: bắt lỗi Ollama huỷ do lặp token (trước đây làm dừng cả lượt và có thể kẹt ở cùng ứng viên vì seed cố định); thêm bước judge kiểm tra mọi ý của đáp án multi-hop được hai đoạn hỗ trợ. Đã bỏ ứng viên thử `b001` (đáp án gán nhầm thông tin, chưa duyệt) khỏi `multihop_s3_bridge_raw.json`.
- Ghi nhận về phạm vi: câu near-topic hiện chỉ đưa vào bộ Y3/Y4 (`TESTSET_FILES_S3`); góp ý Y1.5 / X4 nhắm tới nội dung 1, nên muốn dùng cho Y1 cần chạy riêng RAG thuần và Self-RAG trên các câu này, và nên lấy đoạn neo trong corpus 95 bài.
- Ghi nhận, chưa sửa: `report/stat_utils.holm` bỏ các so sánh có chênh lệch toàn 0 khỏi họ so sánh (hơi kém thận trọng); hàm này đã dùng cho các báo cáo đã công bố nên cần quyết định trước khi chốt bảng mới.

## Tạm dừng theo yêu cầu lúc 21:08 ngày 08/11/2026

- Người dùng yêu cầu “tạm dừng”. Đã dừng runner, evaluator và cây tiến trình Ollama của phiên; giữ nguyên kết quả đã lưu.
- Mốc đã kiểm tra trên ID bộ câu hỏi hiện tại: GraphRAG KG10 lượt `p0` đủ **277/277**; GraphRAG KG20 lượt `p0` có **194/277**. Hai file điểm đều đọc được toàn bộ dòng JSONL.
- Đã sao lưu manifest trước khi dừng, cập nhật `run_state.json` thành `stopped` với lý do người dùng yêu cầu và bỏ lock của runner đã dừng.
- Khi người dùng yêu cầu tiếp tục: kiểm tra tiến trình, hash dữ liệu và cache, khởi động lại Ollama/runner; các câu đã có kết quả hợp lệ sẽ được bỏ qua. Câu đang xử lý nhưng chưa lưu sẽ được chạy lại.

## Kiểm tra tiến độ và tải máy lúc 18:03 ngày 08/11/2026

- Đã xác minh runner PID 24084 và evaluator đang tồn tại; log tăng đến 180/277 câu cho GraphRAG KG10, lượt `p0` (khoảng 65%). So với mốc 17:22 là 131 câu, đã tăng 49 câu. Đây vẫn là công việc chấm đầu tiên trong 21 công việc chấm; 7 công việc sinh câu trả lời đã hoàn tất.
- `nvidia-smi` đo GPU có lúc 98%, ba mẫu sau lần lượt 39%, 34%, 34%; VRAM khoảng 5301–5306/6144 MiB; nhiệt độ 61–62°C. Đây là các mẫu tức thời, không phải tải trung bình toàn phiên.
- CPU được đo khoảng 19%. `ollama ps` báo `llama3.1:8b` có phân bổ 25%/75% CPU/GPU, context 4096; embedding `nomic-embed-text` ở GPU. Tỷ lệ CPU/GPU này là phân bổ model, không phải phần trăm sử dụng CPU/GPU.
- Log lúc kiểm tra ước lượng còn khoảng 1 giờ cho phần KG10/p0 đang chạy; không phải thời gian hoàn thành cả batch. Chưa thay đổi cấu hình hiệu năng hoặc khởi chạy thêm job.

## Kế hoạch sau giai đoạn 3 — yêu cầu ngày 08/11/2026

- Đã đọc `C:\Users\nguye\Downloads\cap-nhat.docx`: 22 đề xuất cho Y1–Y4; đối chiếu với README, manifest và mã thống kê hiện tại.
- Đã tạo [KE_HOACH_SAU_GIAI_DOAN_3.md](KE_HOACH_SAU_GIAI_DOAN_3.md), gồm điều kiện khép lại giai đoạn 3, thứ tự ưu tiên, đầu ra và bảng đối chiếu đủ 22 đề xuất.
- Thứ tự đề xuất: chuẩn hóa phân tích → kiểm chứng judge/human → retrieval/HybridRAG và compression → benchmark ngoài miền nếu đủ nguồn lực → chốt báo cáo.
- Các đề xuất về Vector theo k, judge 3 lượt và hiệu chỉnh đa so sánh đã có phần triển khai; kế hoạch yêu cầu kiểm tra độ phủ/tính đúng và tận dụng kết quả, không mặc định chạy lại.
- Chưa chạy thí nghiệm mới theo tài liệu; không sửa đầu vào hoặc mã của batch giai đoạn 3 đang chạy. Chưa commit/push GitHub.

## Bảng tiến độ lúc 17:22 ngày 08/11/2026

Mẫu số chính hiện là 277 câu đã duyệt (254 có đáp án + 23 ngoài corpus), thay cho 340 câu khi còn dùng toàn bộ câu raw trước duyệt. Số bên dưới chỉ đếm ID thuộc bộ câu hỏi đang đánh giá.

| Bước | Tiến độ |
|---|---|
| Y3, GraphRAG KG10 / KG20 / KG30 — sinh câu trả lời | ✅ 277/277 cả ba |
| Y3, Vector RAG k10 / k20 / k30 — sinh câu trả lời | ✅ 277/277 cả ba |
| Y4, chế độ gốc `base` | ✅ 277/277 |
| Y4, nén KG / passage / cả hai | ✅ 277/277 mỗi chế độ |
| Thứ tự `o1`, cả GraphRAG và Vector RAG | ✅ KG10: 70/70; KG20: 157/157 câu in-scope mỗi hệ |
| Thứ tự `o2`, cả GraphRAG và Vector RAG | ✅ KG10: 68/68; KG20: 152/152 câu in-scope mỗi hệ |
| Chấm GraphRAG KG10, lượt 1 (`p0`) | 🔄 131/277, gồm 85 câu cũ và 46 câu mới được chấm |
| Các cấu hình Y3 gốc còn lại và Y4 | Có điểm của 85 câu cũ ở mỗi lượt; chưa chấm phần mở rộng |
| Chấm các cấu hình `o1/o2` | Chưa bắt đầu |
| Gộp 3 lượt và cập nhật báo cáo trên bộ mở rộng | Chưa đến bước này |

Đã xong 7/7 công việc sinh câu trả lời. Runner đang ở công việc chấm đầu tiên trong 21 công việc chấm (tổng cộng 28 công việc trong batch). Dấu ✅ ở các dòng sinh câu trả lời không có nghĩa là chấm điểm đã hoàn tất. Runner vẫn chạy; trạng thái trực tiếp ở `results/stage3/run_state.json`.

## Tiếp tục theo yêu cầu ngày 08/11/2026

- Người dùng yêu cầu “tiếp tục”, cho phép chạy lại batch đã dừng.
- Kiểm tra hash: bộ câu hỏi không thay đổi so với lần chạy trước. Kiểm tra 167 file JSONL trong kết quả Y3/Y4: tất cả đọc được. Năm kiểm thử unit đều pass.
- Trước khi tiếp tục, `base`, `kg`, `text` của Y4 có đủ 277 câu hợp lệ; `both` có 141/277, còn 136 câu. Sáu công việc sinh câu trả lời Y3 đã hoàn tất từ lần trước.
- Đã sao lưu manifest và log điều phối cũ vào `results/stage3/history/20261108T090219Z/`.
- Đã khởi động lại Ollama 0.40.4 và gọi `run_stage3.py --phase all` chạy nền. Runner kiểm tra lại cache của các công việc đã xong, chỉ sinh câu còn thiếu; sau phần trả lời là ba lượt chấm và tổng hợp bảng.
- Xem trạng thái thực tế trong [run_state.json](results/stage3/run_state.json) và [runner.out.log](results/stage3/runner.out.log). Các PID trong nhật ký cũ không còn đại diện cho lần chạy mới.
- Phạm vi vẫn là bộ 277 câu đã duyệt và bốn chế độ nén chính; dữ liệu pilot chưa duyệt và thí nghiệm Mistral chưa nằm trong batch này.

## Dừng theo yêu cầu lúc 01:20 ngày 06/11/2026

- Người dùng yêu cầu dừng mọi tiến trình đang chạy. Đã dừng runner, evaluator và các tiến trình con của dự án, Ollama server, ứng dụng Ollama và các llama-server.
- Kiểm tra sau khi dừng không còn tiến trình Python/Ollama/llama-server trong danh sách kiểm tra.
- Đã cập nhật `results/stage3/run_state.json` thành `stopped`, ghi lý do người dùng yêu cầu và gỡ lock của runner đã dừng. Không tự khởi động lại trước yêu cầu tiếp tục ngày 08/11.
- Sáu công việc sinh câu trả lời Y3 (thứ tự gốc, o1, o2; GraphRAG và Vector RAG) đã hoàn tất. Y4 dừng khi chế độ `both` ở 141/277 theo log cuối. Chưa bắt đầu ba lượt chấm của batch.
- Kết quả đã ghi được giữ nguyên; kiểm tra đọc JSONL của bốn file câu trả lời Y4 thành công. Câu đang sinh dở có thể cần chạy lại khi người dùng yêu cầu tiếp tục.

## Cập nhật lúc 19:53 ngày 05/11/2026

- Runner vẫn báo `running`, đã chạy khoảng 2 giờ 13 phút; chưa ghi nhận công việc thất bại.
- GraphRAG thứ tự gốc đã sinh đủ câu trả lời cho cả KG10, KG20 và KG30: **277/277 ở mỗi cấu hình**.
- Vector RAG thứ tự gốc: k10 **277/277**, k20 **277/277**, k30 **217/277**, còn 60 câu. Log tại thời điểm kiểm tra ước tính khoảng 9–10 phút cho riêng phần k30 còn lại; thời gian có thể thay đổi.
- Hiện ở công việc thứ 2 trong 7 công việc sinh câu trả lời (1 công việc đã hoàn tất). Chưa tới các thứ tự `o1/o2`, Y4 hoặc ba lượt chấm của batch này.
- Batch tiếp tục chạy nền; các số trên tính cả cache hợp lệ đã có trước khi khởi chạy, không phải toàn bộ là câu vừa sinh mới.

## Cập nhật lúc 17:42 ngày 05/11/2026 — đã chạy batch

Sau yêu cầu “thế thì làm tiếp đi”, trợ lý đã thực hiện:

- Chạy lại 5 kiểm thử unit: tất cả pass. Kiểm tra cú pháp các module giai đoạn 3 cũng pass.
- Chạy thử thực tế một câu đã duyệt (`t007`) với GraphRAG KG10 theo thứ tự `o1`: sinh câu trả lời, chấm điểm và xuất báo cáo thành công. Có 9 judge call, không ghi nhận lỗi/thiếu verdict/truncate trong lượt thử này. Đây chỉ là kiểm tra luồng chạy, không phải bằng chứng về chất lượng hệ thống.
- Kiểm tra phần báo cáo Y4 bằng 85 câu có điểm cũ: tạo được 21 so sánh ghép cặp, các cột p/Holm hợp lệ. Không gọi LLM trong phép kiểm tra báo cáo này.
- Dữ liệu thử nằm ở `results/.s3_smoke/`, đã được bỏ qua bởi Git và bước gộp điểm để không lẫn với kết quả chính.
- **Đã khởi động `run_stage3.py --phase all` chạy nền lúc 17:40:48**, giờ Việt Nam.
- PID runner ghi trong manifest: `24504`; tiến trình evaluator đầu tiên: `14004`. PID chỉ dùng cho lần chạy hiện tại.
- Công việc đầu tiên đang chạy: **`Y3_original_graphrag_answers`**, bắt đầu với KG10. Đã quan sát log tiến triển và sinh thêm câu trả lời; không chỉ dừng ở bước lập kế hoạch.

Phạm vi batch hiện tại gồm 28 công việc tuần tự: 7 công việc sinh câu trả lời, sau đó 7 công việc chấm cho mỗi lượt 0/1/2. Y3 chạy GraphRAG và Vector RAG trên thứ tự gốc (k=10/20/30) và `o1/o2` (k=10/20, câu in-scope). Y4 chạy bốn chế độ `base/kg/text/both`. Cuối batch gộp điểm và xuất lại các bảng tổng hợp. Dữ liệu là **277 câu đã duyệt: 254 có đáp án + 23 ngoài corpus**; các nhánh in-scope dùng tập con tương ứng.

Batch này chưa bao gồm sinh bổ sung entity-bridge/near-topic, mở rộng các baseline nén, hoặc thí nghiệm Mistral. Các phần đó vẫn còn trong danh sách công việc tiếp theo; chưa thể gọi toàn bộ giai đoạn 3 là hoàn tất.

Theo dõi trạng thái thực tế:

- [Trạng thái runner](results/stage3/run_state.json)
- [Log điều phối](results/stage3/runner.out.log)
- [Log công việc đầu tiên](results/stage3/Y3_original_graphrag_answers.log)
- Lệnh `run_stage3.py --phase status` hiện hiển thị thêm trạng thái runner và công việc gần nhất.

Batch chạy nền, có thể kéo dài nhiều giờ hoặc hơn tùy cấu hình. Khi một bước lỗi, runner ghi lỗi và dừng; câu đã lưu được dùng lại khi chạy tiếp. Để máy hoạt động và tránh sleep nếu muốn batch tiếp tục. Trợ lý chưa thay đổi thiết lập nguồn điện của Windows.

## Trạng thái trước khi khởi động batch ngày 05/11/2026

Theo kiểm tra trực tiếp khi người dùng hỏi “đang chạy những việc gì rồi”:

- Mistral `7b-instruct-v0.3-q4_K_M` **đã tải xong**, xuất hiện trong `/api/tags`, dung lượng 4.372.824.384 byte.
- Chỉ có Ollama server và ứng dụng Ollama đang chạy nền. `/api/ps` trả danh sách rỗng: không có model đang được nạp để suy luận.
- Không thấy tiến trình Python đang chạy; chưa có `results/stage3/run_state.json` hay `runner.lock`.
- **Hiện không có batch sinh câu hỏi, sinh câu trả lời hoặc chấm điểm giai đoạn 3 đang chạy.** Hai pilot đã kết thúc; batch đầy đủ chưa khởi động.
- Bộ đã duyệt vẫn là 277 câu: 254 có đáp án + 23 ngoài corpus; S10 = 83, S20 = 161. Hai ứng viên pilot vẫn chưa duyệt.

Phần ghi chép bên dưới giữ lại trạng thái lịch sử của phiên trước; thông tin tải Mistral đang chạy trong mục 7 đã được cập nhật bởi phần này.

## 1. Yêu cầu đã trao đổi

1. Người dùng cung cấp `C:\Users\nguye\Downloads\Đánh giá báo cáo Y1–Y4.docx`, cho biết đang thực hiện giai đoạn 3 và phần này chưa đưa lên GitHub.
2. Trợ lý đọc nội dung lộ trình trong tài liệu và kiểm tra Git để đối chiếu phần đang làm ở local.
3. Người dùng yêu cầu **tiếp tục giai đoạn 3**.
4. Khi được hỏi về phiếu duyệt, người dùng xác nhận **đã duyệt và sẽ gửi đường dẫn file**. Sau đó trợ lý tìm được `C:\Users\nguye\Downloads\human_labels.json` và xác nhận `sheet_id` khớp phiếu của dự án.
5. Người dùng yêu cầu **đọc kỹ README để biết thông tin**. Trợ lý đã đọc toàn bộ `README.md` và dùng đó làm cơ sở về môi trường, dữ liệu, quy trình và kết quả hiện có.
6. Người dùng yêu cầu **tạo một file lưu lại nội dung trao đổi và những gì đã làm được**. File này đáp ứng yêu cầu đó.

## 2. Bối cảnh cần giữ khi tiếp tục

- Thư mục dự án: `C:\Users\nguye\Project-RAG`.
- GitHub: `https://github.com/vietnc02/Project-RAG`.
- Khi kiểm tra đầu phiên, `main` local và `main` trên GitHub cùng commit `0779f37036d5efda1d2c4a8f93a7ed29bd15a43d`. Không có commit local chờ push; phần mới nằm ở các file chưa commit/chưa được Git theo dõi.
- Trong phiên này chưa thực hiện commit hay push.
- **Giai đoạn 3 của lộ trình cải thiện không đồng nghĩa với nội dung Y3**. Giai đoạn này mở rộng thí nghiệm của nhiều nội dung Y1–Y4.
- Các chỉ dẫn trong tài liệu đính kèm được đọc như nội dung tham khảo; yêu cầu công việc đến từ người dùng.

### Môi trường theo README và kiểm tra thực tế

- Python venv: `D:\RAG_env\venv\Scripts\python.exe` (Python 3.14.6).
- Ollama: `D:\Ollama\ollama.exe`, server `0.40.4`, cổng `11434`.
- Mô hình sinh: `qwen2.5:7b`, digest `845dbda0ea48`.
- Judge: `llama3.1:8b`, digest `46e0c10c039e`.
- Embedding: `nomic-embed-text`, digest `0a109f422b47`.
- Theo README: i3-12100F, RAM 16 GB, GTX 1660 Ti 6 GB; model ở `D:\ollama_models`.
- Y1 dùng corpus 95 bài. Y2–Y4 dùng 30 bài quantum, gồm 23 bài trong corpus Y1 và 7 bài bổ sung, với Chroma riêng.
- Baseline closed-book, từ chối theo cosine, Vector RAG theo k và baseline nén đã có từ các giai đoạn trước.
- Giữ quy trình judge 3 lượt; nhãn nhị phân lấy đa số, chỉ số liên tục lấy trung bình; bootstrap cố định seed; Holm theo họ so sánh.
- Biên non-inferiority đã nêu: Y3 correctness 0,10; Y4 faithfulness 0,05. Không thay biên để làm kết quả đạt yêu cầu.

## 3. Những phần đã có sẵn trước phiên này

Các mục này được phát hiện khi mở dự án, không phải toàn bộ do phiên này tạo:

- `generate_testset_s3.py` và 255 câu mới ở dạng raw: 206 single-hop, 49 multi-hop.
- Phiếu duyệt `testset/review_s3/phieu_duyet.html` và `key.json`.
- Hai thứ tự bài `data/kg/papers_o1.json`, `papers_o2.json`.
- KG10/KG20 đã dựng cho `o1`, `o2`, gồm `graph.json` và `vectors.npz`.
- Các thay đổi hỗ trợ `KG_ORDER`, `S3_RAW`, `--answers-only` trong cấu hình/evaluator.
- Câu trả lời sinh trước cho câu raw ở KG10/20/30 và một phần chế độ base của Y4.

## 4. Công việc đã hoàn thành trong phiên

### Đọc tài liệu và xác minh trạng thái

- Đọc lộ trình cải thiện trong file DOCX và toàn bộ README.
- Kiểm tra trạng thái working tree, lịch sử Git và commit hiện tại trên GitHub.
- Khởi động lại Ollama chạy nền vì ban đầu API chưa kết nối được; xác nhận phiên bản và ba model chính khớp README.

### Nhập kết quả duyệt 255 câu

- File nhãn: `testset/review_s3/human_labels.json`, được sao chép từ Downloads.
- `sheet_id`: `a70992a66d53`.
- Kết quả người duyệt: **99 giữ nguyên, 93 giữ nhưng cần sửa, 63 loại**.
- Đã chuyển các ghi chú sửa thành `testset/review_s3/edits.json`. Phần lớn là câu hỏi/đáp án thay thế được người duyệt ghi rõ; một số diễn đạt lại theo chỉ dẫn trong ghi chú.
- Script lưu cách áp dụng ghi chú: `testset/review_s3/apply_notes.py`.
- Đã áp dụng các sửa đổi và xuất **172 single-hop + 20 multi-hop = 192 câu mới được giữ**:
  - `testset/singlehop_s3.json`
  - `testset/multihop_s3.json`
- Nguồn quyết định duyệt là nhãn và ghi chú người dùng; thao tác áp dụng của trợ lý không phải một lượt người chấm độc lập thứ hai.
- Nhật ký nhập: `testset/review_s3/import_info.json`, có hash file nhãn, danh sách ID sửa và cache bị mất hiệu lực.

### Bảo vệ cache và lưu dấu vết lần chạy

- Thêm `stage3_review.py`: kiểm tra sheet/ID/nhãn; áp dụng bản sửa; phân biệt thay câu hỏi với thay đáp án chuẩn.
- Thay câu hỏi: bỏ câu trả lời cũ liên quan để sinh lại. Thay câu hỏi hoặc đáp án chuẩn: bỏ điểm và claim đáp án chuẩn cũ liên quan để chấm lại.
- Có sao lưu trước khi cập nhật cache tại `results/.s3_backups/`; thư mục này được thêm vào `.gitignore`.
- Thực tế lần nhập này đã loại khỏi cache **79 câu trả lời ở mỗi KG10/20/30** và **50 câu ở compression/base**, do câu hỏi được sửa. Đây là bỏ cache để tính lại, không phải mất bản gốc; bản sao lưu còn trên máy.
- Nhập lại cùng nhãn không xóa các câu trả lời đã được sinh lại theo bản sửa.
- Thêm `stage3_runtime.py`: ghi từng lần chạy tiếp cùng bộ câu hỏi/hash, seed, môi trường, chế độ raw/answers-only; chặn dùng chung thư mục kết quả khi model/digest/top-k/num_ctx thay đổi.
- Chặn chấm điểm với `S3_RAW=1`; chỉ cho phép chế độ này khi có `--answers-only`.
- `judge_passes.py` bỏ qua thư mục sao lưu khi gộp điểm.

### Chuẩn bị chạy và báo cáo

- Thêm `run_stage3.py`: các chế độ `status`, `plan`, `prepare`, `answers`, `score`, `all`; chạy tuần tự bằng đúng Python hiện tại, có log, lock và trạng thái công việc.
- `all` hiện là sinh câu trả lời rồi chấm 3 lượt cho Y3/Y4, gồm thứ tự gốc và `o1/o2`. `prepare` là bước riêng để sinh câu bổ sung.
- Có tùy chọn `--include-baselines` để mở rộng các baseline nén trên bộ mới.
- Kiểm tra trước khi chạy: Ollama/model, KG cần thiết, cỡ mẫu Y3/Y4; chặn đổi bộ câu hỏi giữa các công việc trong cùng lần chạy.
- Sửa nơi lưu báo cáo theo `KG_ORDER`, dùng lại KG30 gốc và bỏ nhãn số mẫu 15/37/62 bị cố định trong một số tiêu đề Y3.
- Bổ sung p và Holm trong bảng so sánh của evaluator Y3/Y4, dùng hàm thống kê chung của dự án.
- **Chưa chạy xong toàn bộ evaluator mới; chưa cập nhật các báo cáo Word/PDF hay các kết luận trong README theo bộ dữ liệu mới.**

### Sinh thử dữ liệu bổ sung

- Thêm `generate_stage3_extra.py`: tạo multi-hop theo entity chung và câu ngoài corpus gần chủ đề; có phiếu duyệt riêng, không ghi đè phiếu S3 ban đầu.
- Multi-hop: lấy cặp đoạn từ provenance của entity trong KG; lọc cosine, kiểm tra trích dẫn nguồn, hỏi từng đoạn có đủ trả lời hay không và kiểm tra hai đoạn kết hợp.
- Đã khảo sát cosine trên 200 cặp theo seed 42; phân vị 25% khoảng 0,736. Ngưỡng pilot hiện là 0,74. Đây là tham số lấy mẫu cần ghi rõ, không phải chỉ số chất lượng câu trả lời.
- Đã chạy pilot: có **1 ứng viên bridge** và **1 ứng viên near-topic**, đều chưa được người duyệt và chưa đưa vào tập chấm.
- **Lưu ý QA quan trọng:** khi đọc `b001`, trợ lý thấy câu trả lời có dấu hiệu gán lợi ích của đoạn nói về phương pháp khác cho SHA-512 và hỏi kích thước khóa trong khi nguồn không cho con số cụ thể. Không coi câu này là câu đạt chất lượng chỉ vì vượt qua bộ sàng lọc tự động. Cần loại/sửa khi duyệt và cải thiện kiểm tra hỗ trợ đáp án trước khi sinh quy mô lớn.
- Câu near-topic mới chỉ được sàng lọc trên các đoạn truy xuất. Điều đó chưa chứng minh không có đáp án trong toàn corpus; vẫn cần người duyệt.

## 5. Cỡ mẫu đã xác minh sau khi nhập duyệt

Đây là bộ Y3/Y4 đã duyệt đang được evaluator nạp, chưa gồm hai ứng viên pilot:

| Chỉ tiêu | Hiện có | Mục tiêu trong lộ trình |
|---|---:|---:|
| Single-hop | 199 | Theo tổng cỡ mẫu |
| Multi-hop | 55 | Ít nhất 100; ít nhất một nửa theo cầu nối entity |
| Tổng câu có đáp án | **254** | Ít nhất 250 cho Y4 |
| S10, câu thuộc 10 bài đầu | **83** | Khoảng 75–80 |
| S20, câu thuộc 20 bài đầu | 161 | Theo phạm vi đánh giá |
| Câu ngoài corpus cũ | 23 | Bổ sung 30–40 câu gần chủ đề |
| Entity-bridge đã duyệt | 0 | Cần bổ sung |
| Near-topic đã duyệt | 0 | Cần bổ sung |
| Tổng câu đang nạp | 277 | 254 có đáp án + 23 ngoài corpus |

Đạt cỡ mẫu không có nghĩa đã đạt non-inferiority hoặc đã hoàn tất giai đoạn 3. Cần chạy lại thí nghiệm và tính kết quả trên bộ mới.

## 6. Kiểm tra đã thực hiện

- 5 kiểm thử unit đã pass: nhãn không hợp lệ/lặp; sửa riêng đáp án chuẩn; sao lưu và loại cache cũ; nhập lại không xóa kết quả mới; thay model không dùng nhầm kết quả.
- Đã chạy `py_compile` trên các module mới và evaluator liên quan ở thời điểm kiểm tra. Một số chỉnh sửa báo cáo/generator sau lần kiểm tra đó cần được kiểm tra lại trước khi chạy dài.
- `run_stage3.py --phase status` chạy thành công và cho các số mẫu ở bảng trên.
- Kiểm tra môi trường trước khi chạy (`preflight`) đã pass với ba model gốc.
- Đã chạy thực tế hai pilot sinh dữ liệu; chưa có kiểm chứng end-to-end cho toàn bộ batch giai đoạn 3.

## 7. Tiến trình tại thời điểm cập nhật

- Ollama server đã chạy nền, PID quan sát được `19836`.
- Đang tải `mistral:7b-instruct-v0.3-q4_K_M` bằng Ollama, khoảng 4,4 GB. Lần kiểm tra gần nhất tải được khoảng 24%; **chưa xác nhận tải xong**.
- Mục đích dự kiến: Mistral làm judge thứ hai cho câu trả lời Qwen và làm mô hình sinh thứ hai với judge Llama. Mỗi cấu hình cần thư mục kết quả riêng; chưa chạy các thí nghiệm này.
- Thông tin model tham khảo: [Ollama Mistral tags](https://ollama.com/library/mistral/tags).
- Hai tiến trình pilot đã kết thúc. **Chưa khởi chạy batch `run_stage3.py --phase all`** tại thời điểm ghi nhật ký.
- Log server: `results/ollama_s3.out.log`, `results/ollama_s3.err.log` (được bỏ qua bởi Git).

## 8. Việc tiếp theo

1. Rà lại diff và chạy kiểm thử sau các chỉnh sửa cuối; thử evaluator với số ít câu trong thư mục kết quả riêng trước khi chạy dài.
2. Cải thiện QA generator, xử lý ứng viên `b001`, rồi sinh đủ câu entity-bridge và 30–40 câu near-topic. Chuẩn bị phiếu riêng sau khi hoàn tất mỗi đợt sinh, tránh đổi mã phiếu đang duyệt.
3. Người dùng duyệt các câu bổ sung. Không đánh dấu kết quả sàng lọc của mô hình là human review.
4. Chạy lại phần câu trả lời bị mất hiệu lực và phần còn thiếu trên bộ 254 câu đã duyệt; chạy Y3 với thứ tự gốc và hai thứ tự mới, cả GraphRAG và Vector RAG.
5. Chạy Y4 các chế độ nén; chấm 3 lượt, gộp điểm, cập nhật thống kê. Chưa dùng điểm cũ của 62 câu để kết luận cho bộ 254 câu.
6. Khi dữ liệu bổ sung được duyệt, nhập nhãn, kiểm tra cache và tiếp tục batch. Cân nhắc cập nhật Y1 riêng; không tự đưa câu có nguồn thuộc 7 bài bổ sung vào corpus Y1 95 bài.
7. Xác nhận tải Mistral hoàn tất và chạy thử trước khi dùng làm judge/mô hình sinh phụ. Luồng rejudge trên cùng câu trả lời và tổng hợp so sánh giữa model vẫn cần hoàn thiện.
8. Đánh giá bổ sung entity/relation gold cho câu mới nếu mở rộng phép đo chất lượng KG; gold hiện có chỉ phủ bộ 62 câu cũ.
9. Sau khi có kết quả đầy đủ, cập nhật báo cáo, README và nhật ký này. Chưa commit/push nếu chưa có yêu cầu tiếp theo của người dùng.

## 9. Lệnh tiếp tục tham khảo

Chạy từ thư mục dự án bằng PowerShell:

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& 'D:\RAG_env\venv\Scripts\python.exe' run_stage3.py --phase status
& 'D:\RAG_env\venv\Scripts\python.exe' -m unittest discover -s tests -v
& 'D:\RAG_env\venv\Scripts\python.exe' run_stage3.py --phase plan
```

Sau khi xác minh các điểm QA còn lại, các lệnh chạy dài là:

```powershell
# Hai bước độc lập; prepare chỉ tạo câu raw và phiếu duyệt.
& 'D:\RAG_env\venv\Scripts\python.exe' run_stage3.py --phase prepare
& 'D:\RAG_env\venv\Scripts\python.exe' run_stage3.py --phase all
```

Các lệnh trên là hướng dẫn tiếp tục, không phải xác nhận rằng batch đã chạy. Trước khi chạy hãy kiểm tra tiến trình GPU/runner và `RESULTS_DIR`, `S3_RAW`, `KG_ORDER`, `LLM_MODEL`, `JUDGE_MODEL` để tránh chạy trùng hoặc dùng nhầm cấu hình.
