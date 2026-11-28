# Human judge so với LLM-judge (ý 2, gộp đợt 1 và đợt 2)

80 câu trả lời (40 câu hỏi × 2 hệ; single-hop 20, multi-hop 20 câu hỏi), judge gốc `llama3.1:8b` (results/kg30).

## 1. Mức agreement

| nhãn                                   |   n_labels |   n_answers |   human_pos |   judge_pos |   agreement | agreement_ci95   |   kappa | kappa_ci95     | mức (Landis & Koch)   |
|:---------------------------------------|-----------:|------------:|------------:|------------:|------------:|:-----------------|--------:|:---------------|:----------------------|
| Passage hữu ích (retrieval precision)  |        311 |          78 |       0.248 |       0.559 |       0.54  | [0.476, 0.603]   |   0.132 | [0.041, 0.231] | rất thấp              |
| Câu trả lời đúng (answer correctness)  |         80 |          80 |       0.525 |       0.825 |       0.625 | [0.512, 0.725]   |   0.225 | [0.058, 0.391] | thấp                  |
| Có ý không được hỗ trợ (hallucination) |         72 |          72 |       0.181 |       0.472 |       0.597 | [0.486, 0.708]   |   0.165 | [-0.02, 0.342] | rất thấp              |

*CI 95%: bootstrap theo câu trả lời. κ theo Landis & Koch: < 0,2 rất thấp, 0,2–0,4 thấp, 0,4–0,6 trung bình, 0,6–0,8 khá, > 0,8 gần như hoàn toàn. Hallucination chỉ tính câu không refuse; judge gốc không lưu verdict từng ý nên so ở mức câu trả lời. Khi một nhãn chiếm phần lớn (human_pos / judge_pos gần 0 hoặc 1, vd. answer correctness), κ có thể thấp dù % agreement cao (prevalence paradox), nên đọc κ cùng % agreement.*

Faithfulness (mức câu trả lời, n = 72): trung bình human judge 0.951, judge 0.878; sai khác tuyệt đối trung bình 0.114; tương quan Pearson 0.259.

## 2. GraphRAG − Vector RAG trên cùng mẫu: nhãn human judge và nhãn judge

| metric            | who   |   n_pairs |   graphrag |   vector_rag |   diff | ci95             | significant   |
|:------------------|:------|----------:|-----------:|-------------:|-------:|:-----------------|:--------------|
| context_precision | human |        40 |      0.188 |        0.306 | -0.119 | [-0.188, -0.05]  | True          |
| context_precision | judge |        38 |      0.507 |        0.614 | -0.107 | [-0.197, -0.013] | True          |
| faithfulness      | human |        33 |      0.98  |        0.922 |  0.058 | [0.014, 0.11]    | True          |
| faithfulness      | judge |        33 |      0.847 |        0.911 | -0.064 | [-0.123, -0.003] | True          |
| hallucination     | human |        40 |      0.125 |        0.2   | -0.075 | [-0.225, 0.075]  | False         |
| hallucination     | judge |        40 |      0.525 |        0.325 |  0.2   | [0.025, 0.375]   | True          |
| correct           | human |        40 |      0.425 |        0.625 | -0.2   | [-0.35, -0.05]   | True          |
| correct           | judge |        40 |      0.85  |        0.8   |  0.05  | [-0.075, 0.2]    | False         |

## 3. Nguồn chênh lệch

Chiều lệch (số nhãn / câu trả lời): useful: judge 1 – human 0 = 120, judge 0 – human 1 = 23; correct: judge 1 – human 0 = 27, judge 0 – human 1 = 3; hallucination: judge 1 – human 0 = 25, judge 0 – human 1 = 4

Answer correctness theo loại câu: multihop: human 0.35, judge 0.875 (22 câu judge 1 – human 0); single: human 0.7, judge 0.775 (5 câu judge 1 – human 0)

Passage hữu ích theo hệ: graphrag: human 0.188, judge 0.506; vector_rag: human 0.306, judge 0.613; theo vị trí: #1: human 0.438, judge 0.628; #2: human 0.212, judge 0.506; #3: human 0.163, judge 0.538; #4: human 0.175, judge 0.564

Faithfulness theo hệ: graphrag: human 0.974, judge 0.842 (17 câu judge có ý không được hỗ trợ – human không); vector_rag: human 0.926, judge 0.916 (8 câu judge có ý không được hỗ trợ – human không)
