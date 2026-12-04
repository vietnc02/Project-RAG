# Chấm lại một phần đợt 1 (nội dung 2): độ nhất quán của người chấm

10 câu trả lời của đợt 1 (10 câu trả lời có passage, 40 passage), chấm lại mù; so với nhãn đợt 1 của đúng các ô đó và với judge gốc (results/kg30).

| nhãn             | so sánh              |   n_labels |   n_answers |   tỉ lệ 'có' (vế 1) |   tỉ lệ 'có' (vế 2) |   agreement | agreement_ci95   |   kappa | kappa_ci95      | mức (Landis & Koch)   |
|:-----------------|:---------------------|-----------:|------------:|--------------------:|--------------------:|------------:|:-----------------|--------:|:----------------|:----------------------|
| Passage hữu ích  | lần chấm lại – đợt 1 |         40 |          10 |               0.625 |               0.15  |       0.525 | [0.375, 0.675]   |   0.191 | [0.055, 0.395]  | rất thấp              |
| Passage hữu ích  | lần chấm lại – judge |         39 |          10 |               0.615 |               0.359 |       0.59  | [0.436, 0.75]    |   0.23  | [-0.059, 0.5]   | thấp                  |
| Passage hữu ích  | đợt 1 – judge        |         39 |          10 |               0.154 |               0.359 |       0.692 | [0.5, 0.872]     |   0.235 | [-0.036, 0.631] | thấp                  |
| Câu trả lời đúng | lần chấm lại – đợt 1 |         10 |          10 |               0.5   |               0.4   |       0.7   | [0.4, 0.9]       |   0.4   | [-0.207, 0.8]   | trung bình            |
| Câu trả lời đúng | lần chấm lại – judge |         10 |          10 |               0.5   |               0.8   |       0.7   | [0.4, 1.0]       |   0.4   | [0.0, 1.0]      | trung bình            |
| Câu trả lời đúng | đợt 1 – judge        |         10 |          10 |               0.4   |               0.8   |       0.6   | [0.3, 0.9]       |   0.286 | [0.0, 0.783]    | thấp                  |

Tỉ lệ passage hữu ích: lần chấm lại 0.625, đợt 1 0.150, judge 0.359. Ô đổi nhãn: 22 (passage 0 → 1: 19, 1 → 0: 0; đúng / sai đổi: 3).
