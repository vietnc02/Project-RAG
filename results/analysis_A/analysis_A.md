# Bước A: phân tích lại Y1 và Y2 trên kết quả đã có

Chỉ đọc kết quả trong `results/` (không gọi Ollama, không chấm lại). Mọi Δ kèm CI 95% bootstrap ghép cặp (`report/stat_utils.py`); mỗi bảng Δ là một họ so sánh, p hiệu chỉnh Holm trong họ đó.

## 1. Y1: so sánh trên tập giao (cả hai hệ đều trả lời)

Nguồn: `results/k4` (top-k = 4), điểm gộp 3 lần chấm. Coverage của từng hệ:

| loại câu    |   n câu có đáp án |   RAG thuần trả lời |   Self-RAG trả lời |   cả hai trả lời (tập giao) |   chỉ RAG thuần trả lời |   chỉ Self-RAG trả lời |   cả hai từ chối |
|:------------|------------------:|--------------------:|-------------------:|----------------------------:|------------------------:|-----------------------:|-----------------:|
| single-hop  |                86 |                  79 |                 78 |                          77 |                       2 |                      1 |                6 |
| multi-hop   |                35 |                  30 |                 18 |                          18 |                      12 |                      0 |                5 |
| cả hai loại |               121 |                 109 |                 96 |                          95 |                      14 |                      1 |               11 |

Tập giao loại các câu mà ít nhất một hệ từ chối, nên là nhóm được chọn theo hành vi của hệ: kết quả dưới đây không đại diện cho toàn bộ câu hỏi và phải đọc cùng bảng coverage và kết quả trên toàn bộ tập trong báo cáo Y1.

Δ = Self-RAG − RAG thuần trên cùng câu (họ so sánh: 15 phép thử):

| loại câu    | chỉ số                           |   n cặp |   RAG thuần |   Self-RAG |      Δ | CI 95%           |     p |   p Holm | ý nghĩa sau Holm   |
|:------------|:---------------------------------|--------:|------------:|-----------:|-------:|:-----------------|------:|---------:|:-------------------|
| single-hop  | Faithfulness                     |      77 |       0.893 |      0.91  |  0.016 | [-0.022, +0.059] | 0.424 |        1 | không              |
| single-hop  | Faithfulness (context thực dùng) |      77 |       0.893 |      0.897 |  0.004 | [-0.038, +0.050] | 0.891 |        1 | không              |
| single-hop  | Answer relevancy                 |      77 |       0.824 |      0.818 | -0.006 | [-0.015, +0.003] | 0.231 |        1 | không              |
| single-hop  | Hallucination                    |      77 |       0.299 |      0.338 |  0.039 | [-0.065, +0.143] | 0.538 |        1 | không              |
| single-hop  | Answer correctness               |      77 |       0.948 |      0.948 |  0     | [-0.039, +0.039] | 1     |        1 | không              |
| multi-hop   | Faithfulness                     |      18 |       0.815 |      0.828 |  0.012 | [-0.035, +0.066] | 0.662 |        1 | không              |
| multi-hop   | Faithfulness (context thực dùng) |      18 |       0.815 |      0.774 | -0.041 | [-0.110, +0.031] | 0.256 |        1 | không              |
| multi-hop   | Answer relevancy                 |      18 |       0.812 |      0.811 | -0     | [-0.017, +0.017] | 0.97  |        1 | không              |
| multi-hop   | Hallucination                    |      18 |       0.889 |      0.722 | -0.167 | [-0.389, +0.056] | 0.238 |        1 | không              |
| multi-hop   | Answer correctness               |      18 |       0.944 |      0.944 |  0     | [+0.000, +0.000] | 1     |        1 | không              |
| cả hai loại | Faithfulness                     |      95 |       0.878 |      0.894 |  0.016 | [-0.016, +0.051] | 0.376 |        1 | không              |
| cả hai loại | Faithfulness (context thực dùng) |      95 |       0.878 |      0.873 | -0.005 | [-0.041, +0.034] | 0.791 |        1 | không              |
| cả hai loại | Answer relevancy                 |      95 |       0.822 |      0.817 | -0.005 | [-0.013, +0.003] | 0.278 |        1 | không              |
| cả hai loại | Hallucination                    |      95 |       0.411 |      0.411 |  0     | [-0.095, +0.095] | 1     |        1 | không              |
| cả hai loại | Answer correctness               |      95 |       0.947 |      0.947 |  0     | [-0.032, +0.032] | 1     |        1 | không              |

## 2. Y1: answer relevancy trên toàn bộ câu và trên câu đã trả lời

Relevancy toàn bộ tính câu từ chối = 0, nên phản ánh cả tỉ lệ từ chối; relevancy trên câu đã trả lời dùng n riêng của từng hệ, không phải phép so sánh ghép cặp.

| loại câu    | hệ        |   n toàn bộ | relevancy toàn bộ (refuse = 0)   |   n đã trả lời | relevancy trên câu đã trả lời   |   tỉ lệ từ chối |
|:------------|:----------|------------:|:---------------------------------|---------------:|:--------------------------------|----------------:|
| single-hop  | RAG thuần |          86 | 0.756 [0.703, 0.801]             |             79 | 0.823 [0.808, 0.837]            |           0.081 |
| single-hop  | Self-RAG  |          86 | 0.742 [0.686, 0.790]             |             78 | 0.818 [0.804, 0.832]            |           0.093 |
| multi-hop   | RAG thuần |          35 | 0.702 [0.602, 0.786]             |             30 | 0.819 [0.803, 0.834]            |           0.143 |
| multi-hop   | Self-RAG  |          35 | 0.417 [0.282, 0.551]             |             18 | 0.811 [0.792, 0.832]            |           0.486 |
| cả hai loại | RAG thuần |         121 | 0.740 [0.692, 0.782]             |            109 | 0.822 [0.811, 0.833]            |           0.099 |
| cả hai loại | Self-RAG  |         121 | 0.648 [0.586, 0.705]             |             96 | 0.817 [0.805, 0.830]            |           0.207 |

## 3. Y1: top-k = 4 so với 8

Kiểm tra điều kiện đối sánh (k4 sinh câu trả lời lúc 2026-10-21T18:53:04, k8 lúc 2026-10-22T14:52:49):

| điều kiện                               | giống nhau   |
|:----------------------------------------|:-------------|
| Bộ câu hỏi (hash single + multi-hop)    | có           |
| ID câu có đáp án trùng nhau             | có           |
| Model sinh / judge / embedding (digest) | có           |
| Ollama server                           | có           |
| Thư viện Python                         | có           |
| num_ctx                                 | có           |
| Cấu hình Self-RAG                       | có           |
| Số lần chấm                             | KHÔNG        |

k8 chỉ được chấm 1 lần, nên so sánh dùng lượt chấm p0 của cả hai (không dùng điểm gộp 3 lần của k4). Ngoài k, context mà judge dùng để chấm faithfulness / hallucination cũng đổi theo (top-4 so với top-8 ban đầu), nên Δ của hai chỉ số này gồm cả tác động của k lên câu trả lời lẫn việc judge có nhiều context hơn để tìm căn cứ. Câu trả lời của mỗi run được sinh trong một lần chạy riêng.

Δ = k8 − k4 trên 121 câu có đáp án chung (họ so sánh: 30 phép thử):

| loại câu    | hệ        | chỉ số             |   n cặp |   k = 4 |   k = 8 |      Δ | CI 95%           |     p |   p Holm | ý nghĩa sau Holm   |
|:------------|:----------|:-------------------|--------:|--------:|--------:|-------:|:-----------------|------:|---------:|:-------------------|
| single-hop  | RAG thuần | Faithfulness       |      79 |   0.891 |   0.902 |  0.011 | [-0.042, +0.068] | 0.701 |    1     | không              |
| single-hop  | RAG thuần | Answer relevancy   |      86 |   0.758 |   0.777 |  0.019 | [-0.004, +0.050] | 0.126 |    1     | không              |
| single-hop  | RAG thuần | Hallucination      |      86 |   0.302 |   0.337 |  0.035 | [-0.081, +0.151] | 0.622 |    1     | không              |
| single-hop  | RAG thuần | Answer correctness |      86 |   0.86  |   0.907 |  0.047 | [-0.012, +0.105] | 0.132 |    1     | không              |
| single-hop  | RAG thuần | Refusal            |      86 |   0.081 |   0.058 | -0.023 | [-0.058, +0.000] | 0.268 |    1     | không              |
| single-hop  | Self-RAG  | Faithfulness       |      78 |   0.914 |   0.927 |  0.013 | [-0.016, +0.043] | 0.39  |    1     | không              |
| single-hop  | Self-RAG  | Answer relevancy   |      86 |   0.744 |   0.776 |  0.032 | [+0.003, +0.070] | 0.012 |    0.348 | không              |
| single-hop  | Self-RAG  | Hallucination      |      86 |   0.279 |   0.279 |  0     | [-0.093, +0.093] | 1     |    1     | không              |
| single-hop  | Self-RAG  | Answer correctness |      86 |   0.86  |   0.895 |  0.035 | [+0.000, +0.081] | 0.097 |    1     | không              |
| single-hop  | Self-RAG  | Refusal            |      86 |   0.093 |   0.058 | -0.035 | [-0.081, +0.000] | 0.097 |    1     | không              |
| multi-hop   | RAG thuần | Faithfulness       |      29 |   0.797 |   0.841 |  0.044 | [-0.024, +0.117] | 0.204 |    1     | không              |
| multi-hop   | RAG thuần | Answer relevancy   |      35 |   0.704 |   0.748 |  0.044 | [-0.050, +0.146] | 0.379 |    1     | không              |
| multi-hop   | RAG thuần | Hallucination      |      35 |   0.714 |   0.571 | -0.143 | [-0.314, +0.029] | 0.162 |    1     | không              |
| multi-hop   | RAG thuần | Answer correctness |      35 |   0.829 |   0.914 |  0.086 | [-0.029, +0.229] | 0.245 |    1     | không              |
| multi-hop   | RAG thuần | Refusal            |      35 |   0.143 |   0.086 | -0.057 | [-0.171, +0.057] | 0.451 |    1     | không              |
| multi-hop   | Self-RAG  | Faithfulness       |      17 |   0.835 |   0.85  |  0.015 | [-0.083, +0.107] | 0.68  |    1     | không              |
| multi-hop   | Self-RAG  | Answer relevancy   |      35 |   0.417 |   0.443 |  0.026 | [-0.051, +0.109] | 0.545 |    1     | không              |
| multi-hop   | Self-RAG  | Hallucination      |      35 |   0.371 |   0.343 | -0.029 | [-0.200, +0.143] | 0.835 |    1     | không              |
| multi-hop   | Self-RAG  | Answer correctness |      35 |   0.486 |   0.514 |  0.029 | [-0.086, +0.143] | 0.847 |    1     | không              |
| multi-hop   | Self-RAG  | Refusal            |      35 |   0.486 |   0.457 | -0.029 | [-0.114, +0.057] | 0.793 |    1     | không              |
| cả hai loại | RAG thuần | Faithfulness       |     108 |   0.866 |   0.886 |  0.02  | [-0.022, +0.068] | 0.372 |    1     | không              |
| cả hai loại | RAG thuần | Answer relevancy   |     121 |   0.742 |   0.768 |  0.026 | [-0.005, +0.063] | 0.113 |    1     | không              |
| cả hai loại | RAG thuần | Hallucination      |     121 |   0.421 |   0.405 | -0.017 | [-0.116, +0.083] | 0.822 |    1     | không              |
| cả hai loại | RAG thuần | Answer correctness |     121 |   0.851 |   0.909 |  0.058 | [+0.008, +0.116] | 0.024 |    0.708 | không              |
| cả hai loại | RAG thuần | Refusal            |     121 |   0.099 |   0.066 | -0.033 | [-0.074, +0.000] | 0.125 |    1     | không              |
| cả hai loại | Self-RAG  | Faithfulness       |      95 |   0.9   |   0.913 |  0.014 | [-0.015, +0.044] | 0.366 |    1     | không              |
| cả hai loại | Self-RAG  | Answer relevancy   |     121 |   0.649 |   0.68  |  0.03  | [-0.001, +0.067] | 0.056 |    1     | không              |
| cả hai loại | Self-RAG  | Hallucination      |     121 |   0.306 |   0.298 | -0.008 | [-0.091, +0.066] | 0.935 |    1     | không              |
| cả hai loại | Self-RAG  | Answer correctness |     121 |   0.752 |   0.785 |  0.033 | [-0.008, +0.083] | 0.201 |    1     | không              |
| cả hai loại | Self-RAG  | Refusal            |     121 |   0.207 |   0.174 | -0.033 | [-0.074, +0.000] | 0.14  |    1     | không              |

## 4. Y1: ca lỗi để đối chiếu tay

Phân nhóm mọi câu có đáp án theo nhãn judge (điểm gộp 3 lần chấm, k4). Mỗi nhóm chọn ngẫu nhiên (seed 42) vài câu, không chọn theo nội dung. Judge không lưu verdict từng claim, nên claim nào bị coi là không có căn cứ phải đối chiếu tay với context trong `y1_cases.json`; danh sách đầy đủ ở `y1_case_groups.csv`.

| nhóm                                                                               |   số câu |   single-hop |   multi-hop |
|:-----------------------------------------------------------------------------------|---------:|-------------:|------------:|
| RAG thuần sai hoặc có claim không căn cứ, Self-RAG đúng và có căn cứ               |       11 |            7 |           4 |
| Cả hai cùng trả lời và cùng sai                                                    |        4 |            3 |           1 |
| RAG thuần đúng và có căn cứ, Self-RAG trả lời nhưng sai hoặc có claim không căn cứ |       11 |           10 |           1 |
| RAG thuần đúng, Self-RAG từ chối                                                   |       13 |            1 |          12 |

### RAG thuần sai hoặc có claim không căn cứ, Self-RAG đúng và có căn cứ (11 câu, chọn 3)

**m005** (multi-hop): What is the status of CRYSTALS-Dilithium support in cryptographic libraries such as OpenSSL and Botan, and which industry players have adopted Dilithium?

- Đáp án chuẩn: Botan offers a rich PQC suite in its C++ API, and wolfSSL and Bouncy Castle already integrate Kyber and Dilithium into their TLS stacks, whereas OpenSSL did not officially support PQC as of early 2025 but plans to integrate Kyber, Dilithium and others. Dilithium is expected to be the default signature in most deployments, and Kyber and Dilithium have seen early adoption by Cloudflare, Amazon Web Services and IBM.
- RAG thuần (đúng, 1/8 claim không được hỗ trợ): CRYSTALS-Dilithium, also known as ML-DSA, is supported in cryptographic libraries like Botan, which added implementations of CRYSTALS-Kyber and CRYSTALS-Dilithium by late 2023. OpenSSL is in a transitional phase and does not officially support PQC as of early 2025, but plans for integration are underway. Industry players aligning with NIST choices include many national agencies and industry groups worldwide, with some approving certain alternate algorithms.
- Self-RAG (đúng, 0/4 claim không được hỗ trợ): Botan has implemented Dilithium and other NIST post-quantum algorithms. OpenSSL is in a transitional phase and does not yet officially support PQC but plans to integrate Dilithium and Kyber in the near future. Industry players like wolfSSL and Bouncy Castle have also integrated Dilithium into their TLS stacks.
- Trace Self-RAG: retrieve → grade_documents(1/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): A Survey of Post-Quantum Cryptography Support in Cryptographic Libraries tr.8; A Survey of Post-Quantum Cryptography Support in Cryptographic Libraries tr.11; Are Enterprises Ready for Quantum-Safe Cybersecurity tr.4; Post-Quantum Cryptography and Quantum-Safe Security tr.11
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

**m023** (multi-hop): How does the spiking neuromorphic transformer use STDP to compute Query-Key similarity in memory, and on what information does STDP base its synaptic weight updates?

- Đáp án chuẩn: The Q-K similarity is not computed and stored separately; it is embedded in the synapse through STDP-driven plasticity, so both computation and storage happen locally in synaptic hardware, which is the principle of in-memory computing (each synapse acts as both compute and storage element). STDP adjusts the weight between a pre- and post-synaptic neuron according to their relative spike times within roughly tens of milliseconds, using information local to the synapse and local in time.
- RAG thuần (đúng, 1/4 claim không được hỗ trợ): STDP in the Spiking STDP Transformer (S2TDPT) embeds query–key correlations in synaptic weights, allowing the computation of query-key similarity through spike-timing-dependent plasticity. Synaptic weight updates in STDP base on the timing of pre-synaptic and post-synaptic spikes, reflecting the temporal coding of information in biological neural circuits.
- Self-RAG (đúng, 0/3 claim không được hỗ trợ): STDP in the Spiking STDP Transformer (S2TDPT) embeds query–key correlations in synaptic weights, allowing computation of query-key similarity through spike timing rather than magnitude. Synaptic weight updates in STDP base on the timing of pre-synaptic and post-synaptic spikes, reflecting the core mechanism of memory and learning in biological brains.
- Trace Self-RAG: retrieve → grade_documents(2/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): Attention via synaptic plasticity is all you need - A biologically inspired spiking neuromorphic transformer tr.1; Attention via synaptic plasticity is all you need - A biologically inspired spiking neuromorphic transformer tr.15; Attention via synaptic plasticity is all you need - A biologically inspired spiking neuromorphic transformer tr.1; Attention via synaptic plasticity is all you need - A biologically inspired spiking neuromorphic transformer tr.5
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

**q082** (single-hop): Under the Harvest-Now, Decrypt-Later (HNDL) model, what is the status of encrypted data transmitted or stored today without quantum resistance?

- Đáp án chuẩn: It is effectively 'pre-compromised', even if quantum computers capable of breaking RSA-2048 or ECC-256 are a decade away; once decrypted it could undermine national security, erode public trust and violate regulations such as GDPR and FISMA.
- RAG thuần (đúng, 0/4 claim không được hỗ trợ): Under the Harvest-Now, Decrypt-Later (HNDL) model, encrypted data transmitted or stored today without quantum resistance faces a significant risk of being retroactively decrypted in the future when quantum computers become powerful enough to break the current encryption.
- Self-RAG (đúng, 0/4 claim không được hỗ trợ): Under the Harvest-Now, Decrypt-Later (HNDL) model, encrypted data transmitted or stored today without quantum resistance faces a significant risk of being compromised in the future when quantum computers become powerful enough to decrypt it. Adversaries can collect and store this data now, waiting for quantum technology to advance before decrypting it retroactively.
- Trace Self-RAG: retrieve → grade_documents(4/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): harvest-now-decrypt-later-pqc-threat-model tr.1; The-Quantum-Security-Deadline tr.6; harvest-now-decrypt-later-pqc-threat-model tr.13; Harvest-Now, Decrypt-Later - A Temporal Cybersecurity Risk in the Quantum Transition tr.3
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

### Cả hai cùng trả lời và cùng sai (4 câu, chọn 2)

**m027** (multi-hop): When do experts expect cryptographically relevant quantum computers (CRQCs) able to break 2048-bit RSA, and what post-quantum algorithms has NIST standardized in response?

- Đáp án chuẩn: Industry experts estimate that CRQCs capable of breaking 2048-bit RSA keys could emerge within the next decade, potentially sooner given exponential R&D investment, because integer factorization and elliptic curve discrete logarithms are efficiently solvable on a CRQC. After a multi-year process NIST standardized a first set of PQC algorithms, including lattice-based key encapsulation (CRYSTALS-Kyber) and digital signatures.
- RAG thuần (sai, 1/4 claim không được hỗ trợ): Experts expect CRQCs capable of breaking 2048-bit RSA to emerge within the next decade, potentially sooner given current R&D trends. NIST released formal post-quantum algorithm standards in August 2024 as part of its Post-Quantum Cryptography Standardization Initiative.
- Self-RAG (sai, 1/4 claim không được hỗ trợ): Experts expect cryptographically relevant quantum computers (CRQCs) able to break 2048-bit RSA to be available by the late 2020s or early 2030s. In response, NIST has standardized post-quantum algorithms and released formal standards in August 2024.
- Trace Self-RAG: retrieve → grade_documents(1/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): The-Quantum-Security-Deadline tr.6; harvest-now-decrypt-later-pqc-threat-model tr.2; A Survey of Post-Quantum Cryptography Support in Cryptographic Libraries tr.3; Investigating CRYSTALS-Kyber Vulnerabilities - Attack Analysis and Mitigation tr.2
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

**q070** (single-hop): What is the Single NIAH task in the RULER benchmark, and how does Multi-keys NIAH differ from it?

- Đáp án chuẩn: In Single NIAH, one key-value needle (e.g., a word key and a number value) is inserted into an essay haystack whose size scales with context length, and the model must retrieve the value. Multi-keys NIAH inserts multiple needles with different keys as distractors, and the model must retrieve the value of only the queried key.
- RAG thuần (sai, 0/3 claim không được hỗ trợ): The Single NIAH (S-NIAH) task in the RULER benchmark involves retrieving a single "needle" from a "haystack". Multiple "needles" are inserted into the "haystack" in the Multi-keys NIAH (MK-NIAH) task, distinguishing it by requiring the model to retrieve multiple key-value pairs.
- Self-RAG (sai, 1/3 claim không được hỗ trợ): The Single NIAH (S-NIAH) task in the RULER benchmark involves retrieving a single key-value pair from a "haystack" of distractor texts. Multi-keys NIAH (MK-NIAH) differs by inserting multiple key-value pairs into the "haystack," requiring the model to retrieve multiple values in response to a query.
- Trace Self-RAG: retrieve → grade_documents(1/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): Ruler - What’s the real context size of your long-context language models tr.1; Ruler - What’s the real context size of your long-context language models tr.3; Ruler - What’s the real context size of your long-context language models tr.3; Ruler - What’s the real context size of your long-context language models tr.4
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

### RAG thuần đúng và có căn cứ, Self-RAG trả lời nhưng sai hoặc có claim không căn cứ (11 câu, chọn 3)

**q006** (single-hop): What type of QGAN was designed to generate classical image data using linear optical circuits and Fock-space encoding?

- Đáp án chuẩn: A photonic QGAN, implemented on a photonic processor (Quandela's Ascella) rather than qubits, which uses linear optical circuits and Fock-space encoding and is trained end-to-end to produce digit-like images.
- RAG thuần (đúng, 0/6 claim không được hỗ trợ): A photonic QGAN was designed to generate classical image data using linear optical circuits and Fock-space encoding, implemented on a photonic processor (Quandela’s Ascella).
- Self-RAG (đúng, 1/5 claim không được hỗ trợ): A photonic QGAN was designed to generate classical image data using linear optical circuits and Fock-space encoding.
- Trace Self-RAG: retrieve → grade_documents(1/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): A Survey of Quantum Generative Adversarial Networks tr.15; A Survey of Quantum Generative Adversarial Networks tr.7; A Survey of Quantum Generative Adversarial Networks tr.8; A Survey of Quantum Generative Adversarial Networks tr.16
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

**q008** (single-hop): According to the meta-survey of cyber deception, what is the 'need for intelligent adaptation' gap in honeypot research, and what practical deployment challenges are identified?

- Đáp án chuẩn: Modern papers identify intelligent adaptation as a major gap: they advocate AI integration to build adaptive honeynets that learn from attacker interactions and improve deception strategies without manual reconfiguration. Practical challenges include high maintenance costs to keep deception environments current with legitimate system updates and patches, and the significant resource demands of high-interaction honeypots.
- RAG thuần (đúng, 0/8 claim không được hỗ trợ): The 'need for intelligent adaptation' gap in honeypot research highlights the requirement for AI integration to create adaptive honeynets that can learn from attacker interactions and improve strategies dynamically. Practical deployment challenges include high maintenance costs for keeping deception environments current and significant resource demands of high-interaction honeypots.
- Self-RAG (đúng, 0/7 claim không được hỗ trợ): The 'need for intelligent adaptation' gap in honeypot research highlights the requirement for AI integration to create adaptive honeynets that can learn from attacker interactions. Practical deployment challenges include high maintenance costs for keeping deception environments current and significant resource demands of high-interaction honeypots.
- Trace Self-RAG: retrieve → grade_documents(1/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): A Systematic Meta-Survey of Cyber Deception - Unified Taxonomy and Research Directions tr.27; Advancing Cybersecurity with Honeypots and Deception Strategies tr.4; AI-Powered Honeypots - Enhancing Deception Technologies for Cyber Defense tr.3; A Systematic Meta-Survey of Cyber Deception - Unified Taxonomy and Research Directions tr.22
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

**q013** (single-hop): In the experimental evaluation of honeypots and deception strategies, which system was used to simulate attacks and which tools performed the reconnaissance network scans?

- Đáp án chuẩn: Kali Linux was used to simulate attacks; network scans targeting open ports and service banners were performed with tools such as Nmap and Nessus.
- RAG thuần (đúng, 0/3 claim không được hỗ trợ): Kali Linux was used to simulate attacks, and tools such as Nmap and Nessus were used to perform reconnaissance network scans.
- Self-RAG (đúng, 1/5 claim không được hỗ trợ): Kali Linux was used to simulate attacks. Network scans targeting open ports and service banners were performed using tools such as Nmap and Nessus for reconnaissance attacks.
- Trace Self-RAG: retrieve → grade_documents(1/4) → generate → grade_generation(useful)
- Context judge dùng (top-k ban đầu): Evaluating Deception and Moving Target Defense with Network Attack Simulation tr.1; AI-Powered Honeypots - Enhancing Deception Technologies for Cyber Defense tr.2; Advancing Cybersecurity with Honeypots and Deception Strategies tr.20; Use of Deception to Improve Client Honeypot Detection of Drive-by-Download Attacks tr.8
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

### RAG thuần đúng, Self-RAG từ chối (13 câu, chọn 2)

**m064** (multi-hop): Why do large post-quantum keys and signatures cause problems for 5G network slices and handovers, and how large is the handshake overhead of hash-based signature schemes?

- Đáp án chuẩn: In eMBB slices, the per-packet size increase from PQC can add substantial aggregate bandwidth and cause fragmentation; latency-critical alerting with sub-10 ms bounds can only use schemes with very low processing latency; and handovers require repeated authentication and key establishment, so larger PQC handshake messages can worsen signalling congestion. Hash-based signature schemes are especially costly: their large signatures cause handshake overheads of 245% to 890% relative to classical algorithms, mainly because signatures must be sent over multiple packets.
- RAG thuần (đúng, 0/6 claim không được hỗ trợ): Large post-quantum keys and signatures cause problems for 5G network slices and handovers due to increased resource consumption and potential delays. The handshake overhead of hash-based signature schemes ranges from 245% to 890% relative to classical algorithms, primarily due to the need to transmit signatures over multiple packets.
- Self-RAG (từ chối): I cannot find the answer in the provided documents.
- Trace Self-RAG: retrieve → grade_documents(1/4) → generate → grade_generation(not_grounded) → generate → grade_generation(refusal)
- Context judge dùng (top-k ban đầu): Post-Quantum Cryptography and Quantum-Safe Security tr.16; Next-Generation Quantum Security - The Impact of Quantum Computing on Cybersecurity—Threats, Mitigations, and Solutions tr.16; A_Comprehensive_Survey_on_Pre_Versus_Post_Quantum_Security_Schemes_for_5G-Enabled_IoT_Applications tr.9; Post-Quantum Cryptography and Quantum-Safe Security tr.15
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

**m070** (multi-hop): How does InPars use a T5 model for reranking, and how does VulnBot's Memory Retriever retrieve and re-rank past tasks?

- Đáp án chuẩn: InPars uses BM25 to select 1,000 candidates and re-ranks them with a fine-tuned T5-base (220M) model (monoT5) adapted as a binary classifier of document-query relevance. VulnBot's Memory Retriever uses the bce-embedding-base-v1 model for embeddings and the bce-reranker-base-v1 model for re-ranking: it retrieves the top 3 most similar vectors with a relevance score above 0.5, and the re-ranking algorithm then selects the most relevant tasks.
- RAG thuần (đúng, 0/7 claim không được hỗ trợ): InPars uses a fine-tuned T5 model (monoT5) adapted as a binary classifier to assess document-query relevance for reranking. VulnBot's Memory Retriever retrieves top 3 most similar vectors with a relevance score greater than 0.5 from a vector database, then re-ranks them using a re-ranking algorithm.
- Self-RAG (từ chối): I cannot find the answer in the provided documents.
- Trace Self-RAG: retrieve → grade_documents(0/4) → transform_query → retrieve → grade_documents(0/4) → transform_query → retrieve → grade_documents(0/4) → abstain
- Context judge dùng (top-k ban đầu): A Comprehensive Survey of Small Language Models in the Era of Large Language Models - Techniques, Enhancements, Applications, Collaboration with LLMs, and Trustworthiness tr.27; VulnBot - Autonomous Penetration Testing for A Multi-Agent Collaborative Framework tr.9; VulnBot - Autonomous Penetration Testing for A Multi-Agent Collaborative Framework tr.12; VulnBot - Autonomous Penetration Testing for A Multi-Agent Collaborative Framework tr.12
- Nhận xét sau khi đối chiếu tay (claim nào sai / thiếu căn cứ, vì sao): *chưa điền*

## 5. Judge failures: Y1 (k4, k8, noise4) và Y2 (kg30)

Một lần chấm = một câu × một lượt × một prompt; khi lỗi, judge thử lại tối đa 3 lần với seed khác (temperature 0.0). Chỉ liệt kê prompt có lỗi:

| run    | hệ                | prompt         |   lần chấm |   có lỗi |   thử lại cứu được |   vẫn lỗi sau thử lại | loại lỗi                                                  |
|:-------|:------------------|:---------------|-----------:|---------:|-------------------:|----------------------:|:----------------------------------------------------------|
| k4     | langchain_rag     | verify_claims  |        327 |        1 |                  1 |                     0 | thiếu verdict                                             |
| k4     | langgraph_selfrag | extract_claims |        288 |        1 |                  1 |                     0 | JSON hỏng (đầu ra chạm num_predict = 1024)                |
| k4     | langgraph_selfrag | verify_claims  |        288 |        2 |                  2 |                     0 | Ollama huỷ (lặp token)                                    |
| k8     | langchain_rag     | extract_claims |        113 |        2 |                  2 |                     0 | JSON hỏng (đầu ra chạm num_predict = 1024)                |
| k8     | langgraph_selfrag | verify_claims  |        100 |        1 |                  1 |                     0 | Ollama huỷ (lặp token)                                    |
| kg30   | graphrag          | useful         |        372 |       15 |                  3 |                    12 | Ollama huỷ (lặp token)                                    |
| kg30   | vector_rag        | useful         |        186 |        6 |                  0 |                     6 | JSON hỏng (đầu ra chạm num_predict = 1024), thiếu verdict |
| noise4 | langchain_rag     | extract_claims |        110 |        1 |                  0 |                     1 | JSON hỏng (đầu ra chạm num_predict = 1024)                |
| noise4 | langgraph_selfrag | extract_claims |         95 |        1 |                  1 |                     0 | JSON hỏng (đầu ra chạm num_predict = 1024)                |

Tổng: 30 lần chấm có lỗi, 11 được thử lại cứu, 19 vẫn lỗi. Các lần vẫn lỗi sau thử lại (theo câu; cột lượt = các lượt chấm bị lỗi):

| run    | system        | id   | prompt         |   expected | lượt   |   verdict_thiếu |
|:-------|:--------------|:-----|:---------------|-----------:|:-------|----------------:|
| kg30   | graphrag      | g026 | useful         |          4 | 0,1,2  |               4 |
| kg30   | graphrag      | q015 | useful         |          4 | 0,1,2  |               4 |
| kg30   | graphrag      | q061 | useful         |         12 | 0,1,2  |              12 |
| kg30   | graphrag      | s002 | useful         |         12 | 0,1,2  |              12 |
| kg30   | vector_rag    | q044 | useful         |          4 | 0,1,2  |               4 |
| kg30   | vector_rag    | q092 | useful         |          4 | 0,1,2  |               1 |
| noise4 | langchain_rag | q051 | extract_claims |         -1 | 0      |               0 |

Thử lại cứu được một phần lỗi, nhưng mọi câu còn lỗi đều lỗi ở tất cả các lượt chấm của run đó (kg30: cả 3 lượt; noise4 chỉ chấm 1 lượt): với temperature 0 judge giải mã tham lam, đổi seed khi thử lại hay khi chấm lại hầu như không đổi đầu ra. Với các câu này, ba lượt chấm không phải ba lần thử độc lập, và verdict thiếu không thể bù bằng cách gộp lượt.

**Độ dài prompt.** Lần JSON hỏng có ghi số token:

| run    | prompt         | prompt_tokens lần JSON hỏng   |   trung vị mọi lần gọi |   max mọi lần gọi |   output_tokens lần JSON hỏng |
|:-------|:---------------|:------------------------------|-----------------------:|------------------:|------------------------------:|
| k4     | extract_claims | 173                           |                    138 |               331 |                          1024 |
| k8     | extract_claims | 159, 245                      |                    138 |               286 |                          1024 |
| kg30   | useful         | 993                           |                    993 |              1545 |                          1024 |
| noise4 | extract_claims | 145, 264                      |                    140 |               264 |                          1024 |

Các lần Ollama huỷ không ghi số token; với prompt `useful` (chấm passage), so độ dài phần passage của chính câu đó với các câu khác của cùng hệ:

| run   | hệ         | id   |   số mục | mục được chấm                                                 |   độ dài passage (ký tự) |   bách phân vị trong cùng hệ |
|:------|:-----------|:-----|---------:|:--------------------------------------------------------------|-------------------------:|-----------------------------:|
| kg30  | graphrag   | g026 |        4 | passage                                                       |                     3804 |                         55.3 |
| kg30  | graphrag   | q015 |        4 | passage                                                       |                     3843 |                         68.2 |
| kg30  | graphrag   | q061 |       12 | dòng relation của KG (context_recall / kg_relation_precision) |                     3661 |                         27.1 |
| kg30  | graphrag   | s002 |       12 | dòng relation của KG (context_recall / kg_relation_precision) |                     3707 |                         34.1 |
| kg30  | vector_rag | q044 |        4 | passage                                                       |                     3783 |                         69.4 |
| kg30  | vector_rag | q092 |        4 | passage                                                       |                     3416 |                         23.5 |

Lỗi gặp cả ở prompt rất ngắn (tách claim, vài trăm token) do đầu ra lặp đến khi chạm num_predict; không có lần nào prompt vượt num_ctx (`truncated` = False ở mọi lần gọi). Vì vậy không thể quy các lỗi này cho context dài; nguyên nhân trực tiếp là judge lặp token (Ollama huỷ) hoặc sinh đầu ra quá dài.

**Verdict thiếu được xử lý thế nào.** `judge_verdicts` loại mục không có verdict khỏi mẫu số (không tính là "không"). Chú thích cũ "bị tính là không" trong `evaluate.py` và dưới bảng judge failures của `results/*/summary.md` đã được sửa sau khi batch giai đoạn 3 chạy xong (chỉ sửa câu chữ, không đổi cách tính).

**Độ nhạy Y2.** Retrieval precision (điểm gộp 3 lần chấm, 62 câu có chấm passage; số passage thiếu verdict: GraphRAG 8, Vector RAG 5). Δ = GraphRAG − Vector RAG:

| verdict thiếu                |   n cặp |   GraphRAG |   Vector RAG |      Δ | CI 95%           |     p |   p Holm | ý nghĩa sau Holm   |
|:-----------------------------|--------:|-----------:|-------------:|-------:|:-----------------|------:|---------:|:-------------------|
| loại khỏi mẫu số (đang dùng) |      59 |      0.504 |        0.633 | -0.129 | [-0.205, -0.051] | 0.002 |    0.005 | có                 |
| coi là 0 (không hữu ích)     |      62 |      0.488 |        0.617 | -0.129 | [-0.206, -0.048] | 0.002 |    0.005 | có                 |
| coi là 1 (hữu ích)           |      62 |      0.52  |        0.637 | -0.117 | [-0.194, -0.036] | 0.005 |    0.005 | có                 |
