# Chấm bổ sung các câu duyệt sau đợt chạy chính (KG30, 1 lượt chấm)

Số câu: 41; số dòng điểm: 82

| Nhóm | Hệ thống | n | Retrieval precision | Gold chunk recall | Faithfulness | Hallucination | Correctness | Từ chối |
|---|---|---|---|---|---|---|---|---|
| chuyển thành câu có đáp án | vector_rag | 1 | 0.000 | 0.000 | – | 0.000 | 0.000 | 1.000 |
| cầu thực thể | vector_rag | 10 | 0.575 | 0.250 | 0.847 | 0.400 | 0.700 | 0.300 |
| ngoài kho gần chủ đề | vector_rag | 30 | – | – | 0.847 | 0.333 | 0.367 | 0.367 |
| chuyển thành câu có đáp án | graphrag | 1 | 0.250 | 1.000 | 0.714 | 1.000 | 1.000 | 0.000 |
| cầu thực thể | graphrag | 10 | 0.531 | 0.350 | 0.860 | 0.600 | 0.700 | 0.100 |
| ngoài kho gần chủ đề | graphrag | 30 | – | – | 0.853 | 0.433 | 0.200 | 0.200 |

## Chênh lệch ghép cặp GraphRAG − Vector RAG (CI 95% bootstrap)

| Nhóm | Chỉ số | n cặp | Chênh lệch | CI 95% | p |
|---|---|---|---|---|---|
| chuyển thành câu có đáp án | context_precision | 1 | +0.250 | [+0.250; +0.250] | 0.000 |
| chuyển thành câu có đáp án | gold_chunk_recall | 1 | +1.000 | [+1.000; +1.000] | 0.000 |
| chuyển thành câu có đáp án | hallucination | 1 | +1.000 | [+1.000; +1.000] | 0.000 |
| chuyển thành câu có đáp án | answer_correctness | 1 | +1.000 | [+1.000; +1.000] | 0.000 |
| chuyển thành câu có đáp án | refusal | 1 | -1.000 | [-1.000; -1.000] | 0.000 |
| cầu thực thể | context_precision | 8 | -0.031 | [-0.188; +0.125] | 0.899 |
| cầu thực thể | gold_chunk_recall | 10 | +0.100 | [-0.200; +0.350] | 0.554 |
| cầu thực thể | faithfulness | 7 | +0.023 | [-0.137; +0.180] | 0.771 |
| cầu thực thể | hallucination | 10 | +0.200 | [-0.300; +0.600] | 0.532 |
| cầu thực thể | answer_correctness | 10 | +0.000 | [-0.300; +0.300] | 1.000 |
| cầu thực thể | refusal | 10 | -0.200 | [-0.500; +0.000] | 0.216 |
| ngoài kho gần chủ đề | faithfulness | 15 | +0.019 | [-0.064; +0.118] | 0.694 |
| ngoài kho gần chủ đề | hallucination | 30 | +0.100 | [-0.167; +0.367] | 0.517 |
| ngoài kho gần chủ đề | answer_correctness | 30 | -0.167 | [-0.400; +0.067] | 0.195 |
| ngoài kho gần chủ đề | refusal | 30 | -0.167 | [-0.400; +0.067] | 0.195 |
