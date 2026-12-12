# Evaluation Run Summary — `eval_20261212_155735`

## Run Metadata
- **Timestamp:** `20261212_155735`
- **Benchmark:** `data/eval_benchmark/eval_benchmark.json` (`48` cases)
- **Pipelines:** `E1`, `E2`, `E2a`, `E2b`, `E2-NoAmend`

## Model & Agent LLM Configuration
- **LLM API Base URL:** `https://api.deepseek.com`
- **Default LLM Model:** `deepseek-chat` (`temperature=0.0`, `max_tokens=4096`)

| Component / Agent | Model |
| :--- | :--- |
| Baseline `E1` Generator | `deepseek-chat` |
| Agent 1 — Query Planner | `deepseek-chat` |
| MAIN-RAG Adaptive Filter (Judge) | `deepseek-chat` |
| Agent 2 — Compliance Analyst (Predictor) | `deepseek-chat` |
| Agent 3 — Critical Reviewer (Adversarial Judge) | `deepseek-chat` |
| Agent 4 — Evidence Verifier (Final-Predictor) | `deepseek-chat` |

## Retrieval & MAIN-RAG Parameters
- **Embeddings:** `BAAI/bge-m3` (device: `cpu`)
- **Reranker:** `disabled`
- **Hybrid Retrieval:** `bm25_top_k=15`, `dense_top_k=15`, `rrf_k=60`, `merged_top_k=12`
- **Expansion:** `parent_expansion=True`, `amendment_linking=True`
- **Adaptive Filter:** `mode=logprobs`, `alpha=0.5`, `min_k=2`, `max_k=8`, `relevance_floor=-1.5`
- **Re-Retrieval Loop:** `max_iterations=2`

## Results Comparison

| pipeline | cases | status_accuracy | status_macro_f1 | keyword_recall | section_f1 | recall_at_5 | amendment_2026_recall | quote_match_rate | avg_latency_s | p95_latency_s | avg_cost_usd | total_cost_usd | avg_tokens |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | 48 | 0.5625 | 0.4522 | 0.6719 | 0.5403 | 0.658 | 0.2174 | None | 1.758 | 2.515 | 0.00077 | 0.036968 | 1889.7 |
| E2 | 48 | 0.6875 | 0.523 | 0.7736 | 0.6483 | 0.776 | 0.913 | 0.9385 | 20.684 | 34.78 | 0.006914 | 0.331876 | 18392.7 |
| E2a | 48 | 0.7708 | 0.5723 | 0.7076 | 0.572 | 0.7222 | 0.9565 | None | 4.148 | 6.956 | 0.00145 | 0.069603 | 3687.8 |
| E2b | 48 | 0.6875 | 0.4751 | 0.7882 | 0.6609 | 0.7865 | 0.9565 | 0.9251 | 10.329 | 15.937 | 0.003658 | 0.1756 | 10799.4 |
| E2-NoAmend | 48 | 0.6875 | 0.5212 | 0.7865 | 0.6298 | 0.7656 | 0.8261 | 0.9307 | 20.29 | 32.743 | 0.006584 | 0.31602 | 18940.4 |
