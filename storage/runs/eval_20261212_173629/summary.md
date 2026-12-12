# Evaluation Run Summary — `eval_20261212_173629`

## Run Metadata
- **Timestamp:** `20261212_173629`
- **Benchmark:** `D:\project\aiml507\BD-L-MAIN-RAG\data\eval_benchmark\eval_benchmark.json` (`48` cases)
- **Pipelines:** `E2`, `E2-NoAmend`

## Model & Agent LLM Configuration
- **LLM API Base URL:** `https://api.deepseek.com`
- **Default LLM Model:** `deepseek-chat` (`temperature=0.0`, `max_tokens=4096`)

| Component / Agent | Model |
| :--- | :--- |
| Baseline `E1` Generator | `deepseek-chat` |
| Agent 1 — Query Planner | `deepseek-chat` |
| MAIN-RAG Adaptive Filter (Judge) | `deepseek-chat` |
| Agent 2 — Compliance Analyst (Predictor) | `deepseek-chat` |
| Agent 3 — Critical Reviewer (Adversarial Judge) | `deepseek-v4-pro` |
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
| E2 | 48 | 0.7292 | 0.5212 | 0.809 | 0.6617 | 0.7969 | 0.9565 | 0.8994 | 23.275 | 30.362 | 0.010252 | 0.492085 | 14362.2 |
| E2-NoAmend | 48 | 0.7083 | 0.548 | 0.7927 | 0.6435 | 0.7483 | 0.7826 | 0.9544 | 25.875 | 40.517 | 0.009994 | 0.479736 | 13944.2 |
