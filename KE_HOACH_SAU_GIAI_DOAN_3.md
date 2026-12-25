# Kế hoạch sau giai đoạn 3

Lập ngày 08/11/2026, dựa trên `C:\Users\nguye\Downloads\cap-nhat.docx`, README, nhật ký và mã nguồn hiện tại. Đây là kế hoạch đề xuất; các thí nghiệm mới bên dưới chưa được khởi chạy. Nội dung tài liệu được dùng để đánh giá yêu cầu nghiên cứu, không được coi là lệnh tự động thực thi.

## 1. Điểm xuất phát và điều kiện chuyển tiếp

Tài liệu có **22 đề xuất: Y1 có 5, Y2 có 6, Y3 có 5 và Y4 có 6**. Một số nhận xét sử dụng số liệu của bộ cũ, nên phải đối chiếu lại sau khi giai đoạn 3 hoàn tất.

| Nội dung | Tình trạng đã xác minh | Cách xử lý sau giai đoạn 3 |
|---|---|---|
| Cỡ mẫu Y3/Y4 | Bộ đang chạy có 277 câu: 254 có đáp án, 23 ngoài corpus; S10 = 83, S20 = 161 | Tính lại CI và kết luận; không lấy n = 15 hoặc n = 62 của báo cáo cũ làm mẫu số mới |
| Vector RAG theo k | Đã có triển khai, nằm trong batch giai đoạn 3 | Dùng kết quả hoàn chỉnh của batch; không dựng lại thí nghiệm tương tự |
| Judge 3 lượt | Đã có pipeline; batch đang chấm, chưa gộp xong | Kiểm tra đủ cả 3 lượt trên đúng ID rồi phân tích độ biến thiên |
| Hiệu chỉnh đa so sánh | Đã có Holm trong `report/stat_utils.py` | Rà tính đúng của phép kiểm định và họ so sánh; không thêm BH chỉ để chọn kết quả có ý nghĩa |
| Human audit | Đã có audit mở rộng nhiều nội dung; Y2 riêng vẫn là 18 câu × 2 hệ | Mở rộng riêng Y2 lên 30–50 câu, không lấy tổng số câu trả lời của các nội dung thay cho số câu hỏi Y2 |
| Mức nén | Đã có thêm `both_l25`, `both_l40` ngoài cấu hình chính | Kiểm tra độ phủ và provenance của kết quả; các mức này chưa thay thế lưới giữ 30/50/70% cho từng cách nén |

**Cổng hoàn tất giai đoạn 3:**

1. Hoàn thành 7 công việc sinh câu trả lời và 21 công việc chấm của batch; kiểm tra tiến trình kết thúc thành công, không chỉ dựa vào số dòng cache.
2. Đối soát ID dự kiến cho từng cấu hình/thứ tự, đủ 3 lượt chấm, không trùng ID; phân biệt refusal, điểm thiếu và lỗi judge. Kiểm tra các câu cache cũ còn hợp lệ theo nội dung câu hỏi, đáp án chuẩn và cấu hình.
3. Gộp điểm, lưu hash bộ câu hỏi, cấu hình/model digest, phiên bản mã và danh sách thiếu/lỗi. Báo cáo mới phải chỉ rõ phạm vi mẫu của từng bảng.
4. Đối chiếu lại các đầu việc giai đoạn 3 còn thiếu: mới có 55 multi-hop; entity-bridge và near-topic đã duyệt đều bằng 0; gold cho câu mới và đánh giá model/judge phụ chưa hoàn tất. Hoàn thành theo phạm vi đã thống nhất hoặc ghi rõ phần hoãn và giới hạn kết luận. Không đánh dấu toàn bộ giai đoạn 3 hoàn thành chỉ vì batch hiện tại chạy xong.

Các bước bên dưới dùng snapshot đã chốt. Nếu nhập thêm câu được duyệt, phải tạo phiên bản dữ liệu mới và chạy bù trước khi hợp nhất kết quả.

## 2. Thứ tự thực hiện đề xuất

| Bước sau giai đoạn 3 | Việc chính | Đầu ra / điều kiện hoàn tất | Ưu tiên |
|---|---|---|---|
| A — Chuẩn hóa phân tích | Mẫu số, refusal, intersection, lỗi judge, kiểm định, phạm vi gold | Bảng Y1–Y4 có mẫu số rõ ràng; sổ lỗi; 5–10 ví dụ; kết luận thống kê được rà lại | Bắt buộc |
| B — Kiểm chứng đánh giá | Mở rộng human Y2; đối chiếu judge; định lượng độ ổn định | Phiếu và nhãn human; agreement/CI; phân tích sai lệch theo loại câu/context | Bắt buộc |
| C — Cải thiện retrieval | Giảm trọng số entity phổ biến; HybridRAG | Pilot có baseline và ngân sách context tương đương; kết quả paired | Sau A, B |
| D — Nén có kiểm soát | Lưới mức nén; Vector RAG nén; một phương pháp nén học máy | Đường chất lượng–token–độ trễ; phân tích refusal theo câu | Sau A, B; có thể tách khỏi C |
| E — Kiểm tra khả năng khái quát | 10–20 câu benchmark multi-hop ngoài miền | Bộ kiểm tra và corpus riêng; kết quả thăm dò tách biệt | Mở rộng nếu còn nguồn lực |
| F — Chốt báo cáo | Cập nhật Y1–Y4, README và nhật ký | Mỗi kết luận truy được về dữ liệu, cấu hình, bảng và giới hạn | Sau các nhánh đã chọn |

Không ấn định số giờ chạy trước khi đo pilot trên máy hiện tại. Một GPU chạy tuần tự; kế hoạch này không khởi chạy thêm tác vụ cạnh tranh với batch giai đoạn 3.

## 3. Bước A — Hoàn thiện phân tích từ dữ liệu đã có

### Y1: so sánh công bằng và giải thích lỗi

- Lập bảng faithfulness trên **tập giao những câu cả hai hệ đều trả lời**, ghép theo ID và tách single/multi-hop. Giữ cả kết quả toàn bộ tập và coverage/refusal: tập giao là một nhóm được chọn theo hành vi của hệ, không đại diện toàn bộ câu hỏi.
- Đưa relevancy toàn bộ và relevancy trên câu đã trả lời vào phần kết quả chính. Với bảng so sánh paired, dùng cùng tập giao; bảng riêng mỗi hệ phải ghi n riêng.
- Với top-k = 4/8, kiểm tra cùng câu hỏi, model, prompt và cấu hình còn lại trước khi kiểm định. Nếu không đối sánh được, ghi rõ là so sánh mô tả; không ghép các lần chạy khác điều kiện thành bằng chứng tác động riêng của k.
- Chọn 5–10 ca có ID và trích dẫn bằng chứng: RAG sai/Self-RAG sửa được, cả hai sai, Self-RAG phát sinh lỗi, từ chối oan. Lưu câu hỏi, đáp án, context, claim lỗi và giải thích; không chỉ chọn ca thuận lợi.

### Y2/Y4: tách lỗi công cụ khỏi hành vi mô hình

- Truy lại các judge call lỗi mà tài liệu nêu. Phân loại timeout, parse/schema, output thiếu, context quá dài hoặc nguyên nhân khác dựa trên log. Không mặc định mọi lỗi đều do độ dài context.
- Lưu điểm cũ và danh sách lỗi; chỉ chấm lại phần lỗi với cấu hình cố định. Điểm chưa chấm được phải được đánh dấu thiếu và báo cáo tỷ lệ thiếu, không tự coi là verdict “không”. Báo cáo độ nhạy nếu cách xử lý lỗi làm thay đổi kết luận.
- Y4: đưa relevancy toàn bộ/answered lên bảng chính. Phân tích tất cả ca mới từ trả lời sang từ chối oan trong snapshot mới; 5 ca trong tài liệu là danh sách lịch sử, không phải số lượng cố định.
- So sánh evidence và claim cần thiết trước/sau nén, context recall, độ dài và phần bị cắt. Recall không đổi **chưa chứng minh** mô hình “mất tự tin”; cần thử phục hồi đoạn bị bỏ trong một ablation riêng và giữ các yếu tố khác cố định.

### Thống kê và Y3

- Rà lại `paired_boot` và `holm` trước khi dùng bảng cuối. Hiện `holm` loại các so sánh có delta = CI = 0 khỏi số phép thử; cần xác định họ so sánh trước và xử lý nhất quán các phép thử hợp lệ có p = 1. Rà cách tính p từ bootstrap, điểm thiếu, và phép kiểm định phù hợp với metric nhị phân/liên tục.
- Báo cáo effect size, CI, n paired và p đã hiệu chỉnh. Chốt nhóm phép thử trước các thí nghiệm mới; không thay phương pháp hiệu chỉnh theo kết quả thuận lợi.
- Tính lại Y3 trên S10/S20 mới, tách in-scope và toàn bộ chủ đề. Giữ tiêu chí non-inferiority đã định nghĩa của dự án; không suy “không có ý nghĩa thống kê” thành “hai hệ tương đương”. Không lặp lại nhận định ngưỡng phát hiện >20 điểm % nếu chưa tính lại trên thiết kế hiện tại.
- Ghi rõ 353 entity/263 relation từ 62 câu chỉ là gold liên quan đến câu hỏi cũ. Tách kết quả gold cũ khỏi đánh giá câu mới; nếu muốn kết luận trên bộ mới, cần mở rộng và duyệt gold tương ứng.
- Với đường tăng trưởng KG: dùng các thứ tự bài đã có, fit dạng Heaps và thể hiện độ biến thiên giữa các thứ tự. Chốt định nghĩa độ dốc và đơn vị trước; “<0,1” chưa đủ nghĩa nếu không nói entity/bài hay độ tăng tương đối. Ngoại suy ngoài 30 bài chỉ là thăm dò, không khẳng định số bài đủ để bão hòa.

Đầu ra dự kiến: các bảng bổ sung cho báo cáo, danh sách lỗi và file phân tích ca; lưu trong thư mục kết quả riêng sau khi triển khai, không ghi đè snapshot giai đoạn 3.

## 4. Bước B — Human evaluation và độ tin cậy của judge

1. Mở rộng Y2 từ 18 lên **30–50 câu hỏi**, cân bằng single/multi-hop và ca retrieval tốt/kém. Với 2 hệ, tương ứng 60–100 câu trả lời; nếu giữ 18 câu cũ thì cần thêm 12–32 câu hỏi.
2. Trộn thứ tự và ẩn tên hệ khi người dùng chấm. Viết rubric rõ cho correctness, faithfulness, retrieval precision và refusal. Nếu có người chấm thứ hai, cho chấm độc lập ít nhất 20% số câu hỏi của cả hai hệ; nếu chỉ có một người, nêu rõ hạn chế và không gọi đó là agreement giữa người chấm.
3. Tính agreement với human kèm CI, tỷ lệ đồng thuận và phân bố nhãn; κ thấp có thể chịu ảnh hưởng mất cân bằng nhãn. Phân biệt **judge lặp lại ổn định** với **judge chấm đúng**.
4. Tái sử dụng 3 lượt chấm đã có. Kiểm tra riêng độ phủ Y1; nếu Y1 chưa có đủ lượt trên 50 câu cố định thì chỉ chạy bổ sung phần thiếu. Báo cáo SD theo câu/cấu hình và độ nhất trí giữa các lượt.
5. Dùng Mistral đã tải làm judge phụ trên cùng câu trả lời của một mẫu phân tầng khoảng 50 câu, có phần trùng human audit. Mistral là judge độc lập bổ sung, chưa được coi là tốt hơn Llama nếu chưa kiểm chứng. Chạy model sinh phụ là một thí nghiệm khác, không trộn vào phép so sánh judge.
6. Chỉ cân nhắc tăng số lượt vượt 3 khi độ biến thiên đủ lớn để ảnh hưởng kết luận; xác định số lượt từ pilot và dừng theo ngân sách đã chốt. Không mặc định chạy 20 lượt toàn bộ. Phương án API là tùy chọn riêng cần đánh giá chất lượng, dữ liệu gửi đi và chi phí trước khi thực hiện.

Kiểm tra giả thuyết context dài: lấy các ca judge/human bất đồng, phân tầng theo độ dài, kiểm tra claim và bằng chứng thủ công. Nếu làm thử nghiệm rút ngắn context cho judge, phải giữ bằng chứng cần thiết; tương quan độ dài với điểm thấp chưa xác lập nguyên nhân.

## 5. Bước C — Retrieval và HybridRAG

- **Down-weight entity phổ biến:** đo phân bố số chunk/entity trước; thử một cấu hình giảm trọng số cố định cho entity trên 50 chunk, so với baseline. Có thể dùng IDF ở một thử nghiệm riêng. Ban đầu chỉ thay đóng góp entity vào điểm chunk, giữ cách chọn seed/relation và top-k cố định để quy được tác động.
- Đo gold-hit, recall/precision theo nhãn phù hợp trước khi sinh lại toàn bộ câu trả lời; sau đó đánh giá correctness/faithfulness trên cùng ID. Không dùng gold-hit thay thế hoàn toàn retrieval precision.
- **HybridRAG:** kết hợp kết quả Vector và Graph, loại chunk trùng, chốt cách xếp hạng/fusion trên tập phát triển. So sánh với cả hai baseline ở ngân sách token tương đương, tính cả mô tả KG. Nếu thử nối nguyên hai context, báo cáo riêng chi phí tăng và không quy mọi cải thiện cho kiến trúc.
- Pilot khoảng 30–50 câu phân tầng, tách dữ liệu chọn cấu hình khỏi tập đánh giá cuối. Nếu dùng tập đã xem nhiều lần, gắn nhãn kết quả thăm dò; cần holdout mới cho tuyên bố xác nhận.
- Chỉ mở rộng cấu hình đã khóa sau pilot. Lưu token, thời gian retrieval/generation và lỗi cùng chất lượng; kết quả không cải thiện vẫn là kết quả cần báo cáo.

## 6. Bước D — Compression

1. Giữ baseline không nén; thử tỷ lệ giữ **30%, 50%, 70%** cho KG, passage và cả hai. Ban đầu dùng ba mức đồng tỷ lệ cho chế độ cả hai, chưa mở lưới chéo 3×3. Tái sử dụng cache tương thích.
2. Tỷ lệ giữ entity/câu không bằng tỷ lệ giảm token: ghi token thực đo, giới hạn context và truncation. Vẽ đường trade-off theo token thực tế, correctness/faithfulness, refusal và độ trễ.
3. Thêm Vector RAG giữ 50% câu passage, cùng cách nén và generator với GraphRAG. So sánh mức thay đổi so với baseline riêng của từng kiến trúc, rồi so sánh hai mức thay đổi trên cùng câu hỏi; không suy kiến trúc nào tốt hơn từ việc một bên p < 0,05 còn bên kia không.
4. Pilot **một** phương pháp học máy, ưu tiên LLMLingua-2; RECOMP là phương án thay thế. Dùng checkpoint công khai phù hợp, kiểm tra giới hạn phần cứng và chất lượng trước khi mở rộng. Không mặc định huấn luyện model mới trong phạm vi này.
5. Đo thêm thời gian/bộ nhớ của compressor, fact retention và bằng chứng bị mất. RECOMP có cả extractive và abstractive; nếu chọn abstractive, cần kiểm tra thông tin bị viết lại hoặc thêm vào. Nguồn: [LLMLingua-2](https://arxiv.org/abs/2403.12968), [RECOMP](https://github.com/carriex/recomp/blob/main/README.md).

Pilot 10–20 câu dùng để kiểm tra vận hành và đo chi phí, sau đó mới quyết định quy mô đánh giá. Không dùng pilot nhỏ để kết luận vượt trội.

## 7. Bước E — Benchmark ngoài miền

- Chọn 10–20 câu từ một bộ multi-hop trước, ưu tiên HotpotQA có supporting facts. Đây là kiểm tra thăm dò; quy mô này chưa đủ cho kết luận tổng quát. Nguồn dữ liệu và giao thức: [HotpotQA](https://hotpotqa.github.io/), [repository chính thức](https://github.com/hotpotqa/hotpot).
- Nạp tài liệu hỗ trợ và distractor theo setting đã chọn, dựng KG và Vector index riêng từ cùng corpus. Không đưa câu Wikipedia vào corpus quantum hiện tại rồi so chất lượng trả lời.
- Ghi split, cách lấy mẫu, nguồn/điều kiện sử dụng và tiêu chí multi-hop; không lựa câu theo kết quả hệ nào thắng. Tách dữ liệu phát triển và đánh giá.
- Báo cáo answer quality và supporting evidence theo giao thức thích hợp; không gộp điểm benchmark với điểm quantum. Nhánh này kiểm tra ngoài miền, không thay thế việc bổ sung entity-bridge trong miền ở giai đoạn 3.

## 8. Đối chiếu đủ 22 đề xuất trong tài liệu

| Mục trong `cap-nhat.docx` | Quyết định / nơi xử lý |
|---|---|
| Y1.1 — Faithfulness khác mẫu số | A: thêm tập giao và n; giữ báo cáo coverage |
| Y1.2 — Relevancy/refusal | A: bảng toàn bộ và answered trong phần chính |
| Y1.3 — top-k 4/8 | A: kiểm định nếu điều kiện đối sánh hợp lệ, nếu không ghi mô tả |
| Y1.4 — 5–10 ví dụ lỗi | A: chọn ca theo nhóm lỗi, có ID và evidence |
| Y1.5 — Judge 3 lần/50 câu | B: kiểm tra độ phủ Y1, tái sử dụng và chạy bù thiếu |
| Y2.1 — Human 30–50 câu | B: mở rộng riêng Y2, ghi số câu và số câu trả lời |
| Y2.2 — Judge failures | A: điều tra log, chấm lại lỗi, báo cáo missingness |
| Y2.3 — Context dài/judge nghiêm | B: kiểm chứng giả thuyết với human, không coi là kết luận sẵn |
| Y2.4 — Entity >50 chunk | C: thử nghiệm thay trọng số có kiểm soát |
| Y2.5 — HybridRAG | C: fusion, dedup, so sánh cùng ngân sách |
| Y2.6 — HotpotQA/MuSiQue | E: pilot ngoài miền với corpus/index riêng |
| Y3.1 — S10 nhỏ | A: cập nhật S10 = 83 của bộ đang chạy; tính lại CI/độ nhạy |
| Y3.2 — Judge 5–20 lượt/API | B: dùng 3 lượt trước, ưu tiên kiểm chứng với human và judge phụ |
| Y3.3 — Vector theo k | Đã nằm trong giai đoạn 3; A tổng hợp kết quả đầy đủ |
| Y3.4 — Phạm vi gold | A: giới hạn tuyên bố; mở rộng gold nếu đánh giá bộ mới |
| Y3.5 — Heaps/saturation | A: fit và bất định; ngoại suy chỉ thăm dò |
| Y4.1 — Nhiều mức nén | D: 30/50/70%, báo cáo token thực |
| Y4.2 — Đa so sánh | A: rà Holm đã có và phép kiểm định; chốt họ so sánh |
| Y4.3 — Refusal sau nén | A/D: kiểm tra từng ca, ablation phục hồi evidence nếu cần |
| Y4.4 — Relevancy toàn bộ/answered | A: chuyển vào bảng chính |
| Y4.5 — Vector passage 50% | D: so sánh tác động nén giữa hai kiến trúc |
| Y4.6 — RECOMP/LLMLingua | D: một pilot checkpoint có sẵn, đo cả chi phí |

## 9. Điều kiện chốt báo cáo

- Mọi bảng có phiên bản dữ liệu, n thực tế, định nghĩa metric và phạm vi câu hỏi; không lẫn số cũ với số mở rộng.
- Các kết luận chính dựa trên kết quả đã kiểm tra chất lượng judge, xử lý thiếu/lỗi rõ ràng và thống kê phù hợp.
- Phân biệt kết quả xác nhận, phân tích thăm dò và giả thuyết; không coi “không khác biệt” là bằng nhau hoặc coi recall không đổi là bằng chứng về trạng thái tự tin của mô hình.
- Cập nhật báo cáo Y1–Y4, README và nhật ký cùng nguồn kết quả. Các nhánh hoãn có lý do và giới hạn đi kèm.
- Chỉ chuyển sang công bố/đẩy GitHub theo yêu cầu riêng. Việc tạo kế hoạch này không thay đổi dữ liệu hay mã đang được batch giai đoạn 3 sử dụng.
