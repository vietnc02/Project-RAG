# Cấu hình của ứng dụng hỏi đáp trên 144 câu của ý 1

Vector RAG trên Chroma 95 bài, top-k = 4, prompt và giới hạn 400 token như app.py; nén đoạn văn SENT_KEEP = 0.5. LLM `qwen2.5:7b`, judge `llama3.1:8b`, một lượt chấm. Ngưỡng tau = 0.76 áp dụng khi tổng hợp (top-1 < tau thì từ chối, không gọi LLM).

## 1. Kết quả (chỉ số tính trên câu có đáp án; token reduction trên mọi câu)

| cấu hình           |   n |   token_reduction |   faithfulness | faithfulness_ci95   |   faithfulness_n |   hallucination |   answer_correctness | answer_correctness_ci95   |   context_recall |   answer_relevancy |   refusal | unanswerable_refused   |   llm_calls |   truncated |   latency_s |
|:-------------------|----:|------------------:|---------------:|:--------------------|-----------------:|----------------:|---------------------:|:--------------------------|-----------------:|-------------------:|----------:|:-----------------------|------------:|------------:|------------:|
| base               | 121 |            0      |         0.8662 | [0.826, 0.903]      |              109 |           0.405 |               0.8595 | [0.793, 0.917]            |           0.7959 |             0.7409 |    0.0992 | 23/23                  |         144 |           0 |       10.71 |
| base + ngưỡng 0.76 | 121 |            0      |         0.8662 | [0.826, 0.903]      |              109 |           0.405 |               0.8595 | [0.793, 0.917]            |           0.7959 |             0.7409 |    0.0992 | 23/23                  |         127 |           0 |       10.71 |
| text               | 121 |            0.3917 |         0.8657 | [0.833, 0.897]      |              108 |           0.425 |               0.8182 | [0.744, 0.884]            |           0.6839 |             0.7435 |    0.0992 | 23/23                  |         144 |           0 |       10.79 |
| text + ngưỡng 0.76 | 121 |            0.3917 |         0.8657 | [0.833, 0.897]      |              108 |           0.425 |               0.8182 | [0.744, 0.884]            |           0.6839 |             0.7435 |    0.0992 | 23/23                  |         127 |           0 |       10.79 |

## 2. Nén có giữ faithfulness? (non-inferiority, biên −0.05)

| loại câu   |   n_pairs |    diff | ci95            | non_inferior   |
|:-----------|----------:|--------:|:----------------|:---------------|
| tất cả     |       107 | -0.0008 | [-0.038, 0.038] | True           |
| single     |        78 |  0.0064 | [-0.036, 0.051] | True           |
| multihop   |        29 | -0.0201 | [-0.101, 0.063] | False          |

## 3. Chênh lệch ghép cặp text − base (không áp ngưỡng; một họ Holm)

| loại câu   | metric             |   n_pairs |    diff | ci95             |      p |   p_holm |   family_size | significant   | significant_holm   |
|:-----------|:-------------------|----------:|--------:|:-----------------|-------:|---------:|--------------:|:--------------|:-------------------|
| tất cả     | faithfulness       |       107 | -0.0008 | [-0.038, 0.038]  | 0.9424 |        1 |            18 | False         | False              |
| tất cả     | hallucination      |       120 |  0.025  | [-0.067, 0.117]  | 0.6648 |        1 |            18 | False         | False              |
| tất cả     | answer_correctness |       121 | -0.0413 | [-0.091, 0.008]  | 0.152  |        1 |            18 | False         | False              |
| tất cả     | context_recall     |       120 | -0.1166 | [-0.150, -0.086] | 0      |        0 |            18 | True          | True               |
| tất cả     | answer_relevancy   |       121 |  0.0026 | [-0.018, 0.022]  | 0.8072 |        1 |            18 | False         | False              |
| tất cả     | refusal            |       121 |  0      | [-0.025, 0.025]  | 1      |        1 |            18 | False         | False              |
| single     | faithfulness       |        78 |  0.0064 | [-0.036, 0.051]  | 0.7848 |        1 |            18 | False         | False              |
| single     | hallucination      |        85 |  0.0118 | [-0.094, 0.118]  | 0.8796 |        1 |            18 | False         | False              |
| single     | answer_correctness |        86 | -0.0581 | [-0.128, 0.012]  | 0.1248 |        1 |            18 | False         | False              |
| single     | context_recall     |        85 | -0.1116 | [-0.154, -0.073] | 0      |        0 |            18 | True          | True               |
| single     | answer_relevancy   |        86 | -0.0003 | [-0.009, 0.008]  | 0.9388 |        1 |            18 | False         | False              |
| single     | refusal            |        86 |  0      | [0.000, 0.000]   | 1      |        1 |            18 | False         | False              |
| multihop   | faithfulness       |        29 | -0.0201 | [-0.101, 0.063]  | 0.6208 |        1 |            18 | False         | False              |
| multihop   | hallucination      |        35 |  0.0571 | [-0.143, 0.257]  | 0.6592 |        1 |            18 | False         | False              |
| multihop   | answer_correctness |        35 |  0      | [-0.086, 0.086]  | 1      |        1 |            18 | False         | False              |
| multihop   | context_recall     |        35 | -0.1287 | [-0.176, -0.084] | 0      |        0 |            18 | True          | True               |
| multihop   | answer_relevancy   |        35 |  0.0097 | [-0.056, 0.076]  | 0.738  |        1 |            18 | False         | False              |
| multihop   | refusal            |        35 |  0      | [-0.086, 0.086]  | 1      |        1 |            18 | False         | False              |

## 4. Judge failures và truncate

| mode         | prompt            |   calls |   judge_failures |   json_error |   ollama_error |   output_cut |   calls_missing_verdicts |   verdicts_missing |   truncated_prompt |   retries |   unresolved |   prompt_tokens_max |   prompt_tokens_median |
|:-------------|:------------------|--------:|-----------------:|-------------:|---------------:|-------------:|-------------------------:|-------------------:|-------------------:|----------:|-------------:|--------------------:|-----------------------:|
| base         | correctness       |     109 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                 343 |                    207 |
| base         | extract_claims    |     109 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                 216 |                    143 |
| base         | reverse_questions |     109 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                 194 |                    133 |
| base         | verify_claims     |     230 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                1479 |                    980 |
| base         | (tổng)            |     557 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                1479 |                    216 |
| text         | correctness       |     109 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                 393 |                    199 |
| text         | extract_claims    |     112 |                4 |            4 |              0 |            4 |                        0 |                  0 |                  0 |         3 |            1 |                 253 |                    136 |
| text         | reverse_questions |     109 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                 240 |                    129 |
| text         | verify_claims     |     240 |               13 |            7 |              1 |            7 |                       13 |                 41 |                  0 |        10 |            3 |                1149 |                    615 |
| text         | (tổng)            |     570 |               17 |           11 |              1 |           11 |                       13 |                 41 |                  0 |        13 |            4 |                1149 |                    207 |
| ground truth | extract_claims    |     121 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                 217 |                    127 |
| ground truth | (tổng)            |     121 |                0 |            0 |              0 |            0 |                        0 |                  0 |                  0 |         0 |            0 |                 217 |                    127 |
