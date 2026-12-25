# Human judge so với LLM-judge (ý 2, đợt 2)

44 câu trả lời (22 câu hỏi × 2 hệ; single-hop 11, multi-hop 11 câu hỏi), judge gốc `llama3.1:8b` (results/kg30).

## 1. Mức agreement

| nhãn                                   |   n_labels |   n_answers |   human_pos |   judge_pos |   agreement | agreement_ci95   |   kappa | kappa_ci95    | mức (Landis & Koch)   |
|:---------------------------------------|-----------:|------------:|------------:|------------:|------------:|:-----------------|--------:|:--------------|:----------------------|
| Passage hữu ích (retrieval precision)  |        172 |          43 |       0.669 |       0.581 |       0.715 | [0.645, 0.779]   |   0.397 | [0.238, 0.54] | thấp                  |
| Câu trả lời đúng (answer correctness)  |         44 |          44 |       0.591 |       0.818 |       0.727 | [0.591, 0.841]   |   0.383 | [0.13, 0.626] | thấp                  |
| Có ý không được hỗ trợ (hallucination) |         40 |          40 |       0.175 |       0.425 |       0.7   | [0.55, 0.825]    |   0.335 | [0.082, 0.6]  | thấp                  |

*CI 95%: bootstrap theo câu trả lời. κ theo Landis & Koch: < 0,2 rất thấp, 0,2–0,4 thấp, 0,4–0,6 trung bình, 0,6–0,8 khá, > 0,8 gần như hoàn toàn. Hallucination chỉ tính câu không refuse; judge gốc không lưu verdict từng ý nên so ở mức câu trả lời. Khi một nhãn chiếm phần lớn (human_pos / judge_pos gần 0 hoặc 1, vd. answer correctness), κ có thể thấp dù % agreement cao (prevalence paradox), nên đọc κ cùng % agreement.*

Faithfulness (mức câu trả lời, n = 40): trung bình human judge 0.93, judge 0.886; sai khác tuyệt đối trung bình 0.093; tương quan Pearson 0.453.

## 2. GraphRAG − Vector RAG trên cùng mẫu: nhãn human judge và nhãn judge

| metric            | who   |   n_pairs |   graphrag |   vector_rag |   diff | ci95             | significant   |
|:------------------|:------|----------:|-----------:|-------------:|-------:|:-----------------|:--------------|
| context_precision | human |        22 |      0.602 |        0.716 | -0.114 | [-0.182, -0.045] | True          |
| context_precision | judge |        21 |      0.5   |        0.667 | -0.167 | [-0.286, -0.048] | True          |
| faithfulness      | human |        18 |      0.887 |        0.981 | -0.094 | [-0.204, -0.006] | True          |
| faithfulness      | judge |        18 |      0.85  |        0.927 | -0.078 | [-0.144, -0.014] | True          |
| hallucination     | human |        22 |      0.273 |        0.045 |  0.227 | [0.045, 0.409]   | True          |
| hallucination     | judge |        22 |      0.5   |        0.273 |  0.227 | [0.0, 0.455]     | False         |
| correct           | human |        22 |      0.455 |        0.727 | -0.273 | [-0.5, -0.045]   | True          |
| correct           | judge |        22 |      0.864 |        0.773 |  0.091 | [-0.091, 0.273]  | False         |

## 3. Nguồn chênh lệch

Chiều lệch (số nhãn / câu trả lời): useful: judge 1 – human 0 = 17, judge 0 – human 1 = 32; correct: judge 1 – human 0 = 11, judge 0 – human 1 = 1; hallucination: judge 1 – human 0 = 11, judge 0 – human 1 = 1

Answer correctness theo loại câu: multihop: human 0.318, judge 0.818 (11 câu judge 1 – human 0); single: human 0.864, judge 0.818 (0 câu judge 1 – human 0)

Passage hữu ích theo hệ: graphrag: human 0.602, judge 0.5; vector_rag: human 0.716, judge 0.659; theo vị trí: #1: human 0.864, judge 0.628; #2: human 0.614, judge 0.535; #3: human 0.568, judge 0.535; #4: human 0.591, judge 0.628

Faithfulness theo hệ: graphrag: human 0.883, judge 0.846 (6 câu judge có ý không được hỗ trợ – human không); vector_rag: human 0.982, judge 0.931 (5 câu judge có ý không được hỗ trợ – human không)
