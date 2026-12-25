# Judge thứ hai `mistral:7b-instruct-v0.3-q4_K_M` trên 80 câu trả lời Y2 đã có nhãn người chấm

Câu trả lời: results/kg30 (không sinh lại); prompt và cách tính như evaluate_graphrag; một lượt chấm, temperature 0. Đã chấm 80/80 câu trả lời; 320 lần gọi judge, 4 lần lỗi.

## Mức đồng thuận

| nhãn                   | cặp             |   n |   pos_a |   pos_b |   agreement | agreement_ci95   |   kappa | kappa_ci95      | level             |
|:-----------------------|:----------------|----:|--------:|--------:|------------:|:-----------------|--------:|:----------------|:------------------|
| Đoạn hữu ích           | người – Llama   | 307 |   0.251 |   0.554 |       0.547 | [0.489, 0.608]   |   0.141 | [0.048, 0.234]  | rất thấp          |
| Đoạn hữu ích           | người – judge 2 | 307 |   0.251 |   0.632 |       0.515 | [0.451, 0.577]   |   0.142 | [0.064, 0.220]  | rất thấp          |
| Đoạn hữu ích           | Llama – judge 2 | 307 |   0.554 |   0.632 |       0.733 | [0.683, 0.784]   |   0.450 | [0.350, 0.549]  | trung bình        |
| Câu trả lời đúng       | người – Llama   |  80 |   0.525 |   0.825 |       0.625 | [0.525, 0.725]   |   0.225 | [0.062, 0.391]  | thấp              |
| Câu trả lời đúng       | người – judge 2 |  80 |   0.525 |   0.850 |       0.625 | [0.512, 0.725]   |   0.223 | [0.066, 0.393]  | thấp              |
| Câu trả lời đúng       | Llama – judge 2 |  80 |   0.825 |   0.850 |       0.950 | [0.900, 0.988]   |   0.817 | [0.611, 0.963]  | gần như hoàn toàn |
| Có ý không được hỗ trợ | người – Llama   |  72 |   0.181 |   0.472 |       0.597 | [0.486, 0.708]   |   0.165 | [-0.013, 0.353] | rất thấp          |
| Có ý không được hỗ trợ | người – judge 2 |  72 |   0.181 |   0.222 |       0.708 | [0.597, 0.806]   |   0.096 | [-0.143, 0.341] | rất thấp          |
| Có ý không được hỗ trợ | Llama – judge 2 |  72 |   0.472 |   0.222 |       0.611 | [0.500, 0.722]   |   0.197 | [0.000, 0.400]  | rất thấp          |

*pos_a / pos_b: tỉ lệ nhãn 'có' của vế 1 / vế 2. κ theo Landis & Koch. CI 95%: bootstrap theo câu trả lời.*

## GraphRAG − Vector RAG theo từng nguồn nhãn (cùng 40 câu hỏi, Holm cho cả bảng)

| metric              | who     |   n |   graphrag |   vector_rag |   delta |     lo |     hi |     p |   p_holm | significant_holm   |
|:--------------------|:--------|----:|-----------:|-------------:|--------:|-------:|-------:|------:|---------:|:-------------------|
| retrieval precision | người   |  40 |      0.188 |        0.306 |  -0.119 | -0.188 | -0.050 | 0.000 |    0.000 | True               |
| retrieval precision | Llama   |  38 |      0.507 |        0.614 |  -0.107 | -0.197 | -0.013 | 0.021 |    0.191 | False              |
| retrieval precision | judge 2 |  39 |      0.583 |        0.660 |  -0.077 | -0.167 |  0.019 | 0.120 |    0.843 | False              |
| faithfulness        | người   |  33 |      0.980 |        0.922 |   0.058 |  0.014 |  0.110 | 0.009 |    0.097 | False              |
| faithfulness        | Llama   |  33 |      0.847 |        0.911 |  -0.064 | -0.123 | -0.003 | 0.040 |    0.317 | False              |
| faithfulness        | judge 2 |  33 |      0.946 |        0.956 |  -0.010 | -0.068 |  0.048 | 0.715 |    1.000 | False              |
| hallucination       | người   |  33 |      0.121 |        0.242 |  -0.121 | -0.273 |  0.030 | 0.201 |    1.000 | False              |
| hallucination       | Llama   |  33 |      0.545 |        0.394 |   0.152 | -0.030 |  0.333 | 0.161 |    0.965 | False              |
| hallucination       | judge 2 |  33 |      0.182 |        0.182 |   0.000 | -0.182 |  0.182 | 1.000 |    1.000 | False              |
| answer correctness  | người   |  40 |      0.425 |        0.625 |  -0.200 | -0.350 | -0.050 | 0.016 |    0.160 | False              |
| answer correctness  | Llama   |  40 |      0.850 |        0.800 |   0.050 | -0.075 |  0.200 | 0.591 |    1.000 | False              |
| answer correctness  | judge 2 |  40 |      0.875 |        0.825 |   0.050 | -0.075 |  0.200 | 0.578 |    1.000 | False              |
