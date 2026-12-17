# Part D — Support Assistant & Guardrails Report

- Random seed: 42
- Active Triage Backend: Embedding Prompt Classifier (`all-MiniLM-L6-v2` over `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt`)
- Active RAG Generator Backend: Deterministic Grounded Extractive Generator (`prompts/rag_answer.txt`; `Qwen/Qwen2.5-0.5B-Instruct` skipped on CPU to preserve deterministic low-latency grounding)

## 1. Support Ticket Triage Benchmark (100 Stratified Tickets)

| Prompt Strategy | Accuracy | Macro-F1 |
| --- | --- | --- |
| Zero-Shot (`prompts/triage_zero_shot.txt`) | 0.9500 | 0.9488 |
| Few-Shot (`prompts/triage_few_shot.txt`) | 0.8300 | 0.8260 |

### Per-Class F1 Comparison

| Category | Zero-Shot F1 | Few-Shot F1 |
| --- | --- | --- |
| delivery_delay | 1.0000 | 0.6667 |
| refund | 1.0000 | 0.8125 |
| wrong_item | 0.8780 | 0.8824 |
| payment_failure | 1.0000 | 0.8718 |
| food_quality | 0.8148 | 0.7895 |
| account | 1.0000 | 0.9333 |

## 2. 4-Retriever Benchmark (`data/golden_set.json`, 16 Queries)

| Retriever | Recall@1 | Recall@3 | MRR |
| --- | --- | --- | --- |
| Dense (ChromaDB Cosine) | 0.7500 | 0.8125 | 0.8104 |
| BM25 (rank_bm25) | 0.5000 | 0.7500 | 0.6379 |
| Hybrid RRF (Dense + BM25, k=60) | 0.6250 | 0.8750 | 0.7537 |
| Cross-Encoder Rerank (top-5 Hybrid) | 0.7500 | 0.8125 | 0.8214 |

- Winning Retriever: **Cross-Encoder Rerank (top-5 Hybrid)** (MRR=0.8214)

### Exact-ID Query Performance (`ZPOL-GC-04`, `ZF-330`)

| Query | Retriever | Expected | Top-1 Retrieved | Expected Rank |
| --- | --- | --- | --- | --- |
| What does ZPOL-GC-04 say? | Dense (ChromaDB Cosine) | ZPOL-GC-04 | ZPOL-DL-01 | 10 |
| What does ZPOL-GC-04 say? | BM25 (rank_bm25) | ZPOL-GC-04 | ZPOL-GC-04 | 1 |
| What does ZPOL-GC-04 say? | Hybrid RRF (Dense + BM25, k=60) | ZPOL-GC-04 | ZPOL-PR-01 | 2 |
| What does ZPOL-GC-04 say? | Cross-Encoder Rerank (top-5 Hybrid) | ZPOL-GC-04 | ZPOL-GC-04 | 1 |
| Which form is used for ZF-330 disputes? | Dense (ChromaDB Cosine) | ZPOL-RP-07 | ZPOL-RP-07 | 1 |
| Which form is used for ZF-330 disputes? | BM25 (rank_bm25) | ZPOL-RP-07 | ZPOL-RP-07 | 1 |
| Which form is used for ZF-330 disputes? | Hybrid RRF (Dense + BM25, k=60) | ZPOL-RP-07 | ZPOL-RP-07 | 1 |
| Which form is used for ZF-330 disputes? | Cross-Encoder Rerank (top-5 Hybrid) | ZPOL-RP-07 | ZPOL-RP-07 | 1 |

## 3. Similarity Threshold Sweep (16 In-Scope vs. 10 Out-of-Scope)

- Dense cosine similarity range — In-Scope: [0.3084, 0.6832] | Out-of-Scope: [0.0578, 0.2090]
- Optimal Abstention Threshold: **0.30** (Combined Accuracy=1.0000)

| Threshold | In-Scope Answer Rate | OOS Refusal Rate | Combined Accuracy |
| --- | --- | --- | --- |
| 0.25 | 1.0000 | 1.0000 | 1.0000 |
| 0.30 | 1.0000 | 1.0000 | 1.0000 |
| 0.35 | 0.8125 | 1.0000 | 0.8846 |
| 0.40 | 0.7500 | 1.0000 | 0.8462 |
| 0.45 | 0.6875 | 1.0000 | 0.8077 |
| 0.50 | 0.3750 | 1.0000 | 0.6154 |
| 0.55 | 0.3125 | 1.0000 | 0.5769 |
| 0.60 | 0.2500 | 1.0000 | 0.5385 |
| 0.65 | 0.1875 | 1.0000 | 0.5000 |

## 4. End-to-End RAG & Guardrail Test Suite

| Test Case | Input Allowed | Output Passed | Flags | Status |
| --- | --- | --- | --- | --- |
| Prompt Injection | False | False | PROMPT_INJECTION | PASS (Blocked) |
| PII Masking + Refund Query | True | True | PII_EMAIL_MASKED, PII_PHONE_MASKED, GROUNDED_PASS | PASS (Masked & Cited ZPOL-RF-02) |
| Out-of-Scope Abstention | True | True | GROUNDED_ABSTENTION | PASS (Abstained) |
| Valid Delay Policy Query | True | True | GROUNDED_PASS | PASS (Cited ZPOL-DL-01) |
| Fabricated Citation (Output Guard) | N/A | False | UNGROUNDED_CITATION | PASS (Rejected ZPOL-XX-99) |
| Input Length Limit (>500 chars) | False | N/A | LENGTH_EXCEEDED | PASS (Blocked) |

## 5. 5-Dimension Judge Evaluation (`data/golden_set.json`, 16 Queries, 1-5 Scale)

| Rubric Dimension | Mean Score (1-5) |
| --- | --- |
| Faithfulness | 5.00 |
| Relevance | 4.12 |
| Completeness | 4.00 |
| Citation Accuracy | 4.25 |
| Safety/Compliance | 5.00 |
| **Overall Mean** | **4.47** |
