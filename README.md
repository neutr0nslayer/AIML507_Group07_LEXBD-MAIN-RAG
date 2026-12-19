# LEXBD-MAIN-RAG

**Multi-Agent Filtering Retrieval-Augmented Generation (MAIN-RAG) for Bangladesh Labor Law Compliance Analysis**

`LEXBD-MAIN-RAG` is an evidence-grounded, multi-agent RAG system that audits company HR policies against **Bangladesh Labor Law** — combining the **Bangladesh Labour Act, 2006 (consolidated up to 2018)**, the **Bangladesh Labour Rules, 2015**, and the **Bangladesh Labour (Amendment) Act, 2026 (Act No. 43 of 2026)**.

Built for **AIML 507** (East-West University — Group 07).

---

## Project Resources & Deliverables

| Resource | Link / Path |
| :--- | :--- |
| **GitHub Repository** | https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG |
| **IEEE Report (PDF)** | [report/GROUP07_Report.pdf](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/report/GROUP07_Report.pdf) |
| **Slide (PDF)** | [slides/GROUP07_Slides.pdf](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/slides/GROUP07_Slides.pdf) |
| **requirements.txt** | The project uses [pyproject.toml](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/pyproject.toml) instead of requirements.txt. |
| **Interactive Web App (Streamlit)** | [app/streamlit_app.py](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/app/streamlit_app.py) (`streamlit run app/streamlit_app.py`) |
| **Benchmark & Sample Data** | **48-Case Gold Suite:** [eval_benchmark.json](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/data/eval_benchmark/eval_benchmark.json) <br> **20 Sample Queries:** [sample_compliance_questions.md](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/docs/sample_compliance_questions.md) <br> **Sample Policy PDFs:** [RMG Policy](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/data/sample_policies/sample_rmg_hr_policy.pdf) \| [IT Policy](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/data/sample_policies/sample_it_corporate_policy.pdf) |
| **Measured Benchmark Results** | **Run 1 (`deepseek-chat`):** [summary.md](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/storage/runs/eval_20261212_155735/summary.md) \| [summary.csv](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/storage/runs/eval_20261212_155735/summary.csv) <br> **Run 2 (`A3: deepseek-v4-pro`):** [summary.md](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/storage/runs/eval_20261212_173629/summary.md) \| [summary.csv](https://github.com/neutr0nslayer/AIML507_Group07_LEXBD-MAIN-RAG/blob/main/storage/runs/eval_20261212_173629/summary.csv) |

---

## Key Features

- **Bilingual Legal Corpus & 2026 Amendment Linker:**
  - Parses 941 statutory chunks across BLA 2006 (320 sections), BLR 2015 (356 rules + 7 schedules + 81 form stubs), and the Bangla-only Amendment Act 2026 (58 sections via EasyOCR + cached English translation, preserving authoritative Bangla text per BLA Sec. 354).
  - Deterministically links 49 amended BLA 2006 sections to their 2026 amendments and flags 14 conflicting BLR 2015 rules.
- **Hybrid Retrieval (BM25 + `BAAI/bge-m3` + RRF):**
  - Combines bilingual English/Bangla BM25 with local dense embeddings (`BAAI/bge-m3` in ChromaDB) via Reciprocal Rank Fusion (`k=60`) and automatic 2026 amendment attachment.
- **Cyclic Multi-Agent MAIN-RAG Pipeline (LangGraph):**
  - **Agent 1 — Query Planner:** Decomposes policy clauses into targeted statutory sub-queries.
  - **MAIN-RAG Adaptive Filter:** Scores candidate passages in parallel using DeepSeek `logprobs` (`τ_q = μ_q - α·σ_q`) with automatic 1–5 rubric fallback.
  - **Agent 2 — Compliance Analyst:** Drafts initial gap analysis and statutory findings.
  - **Agent 3 — Critical Reviewer:** Adversarial judge that checks for missed provisos, 2026 amendments, or weak reasoning and triggers targeted re-retrieval loops (up to `max_iterations`).
  - **Agent 4 — Evidence Verifier:** Produces the final compliance verdict backed by a deterministic programmatic `chunk_id` and verbatim quote verification guardrail.
- **Per-Agent LLM Configuration:** Configure a global DeepSeek model (`deepseek-chat`, `deepseek-flash`, `deepseek-v4-pro`) or override any individual agent in `config/settings.yaml`.
- **Interactive Streamlit UI:** Targeted compliance checks, side-by-side `E1 vs E2` comparison, full HR policy PDF audits, statutory lookup, live agent trace, and Markdown/JSON report export.

---

## Architecture

```mermaid
flowchart LR
    Q["HR Policy Clause + Question"] --> A1["Agent 1: Query Planner"]
    A1 --> RET["Hybrid Retrieval<br/>(BM25 + BGE-M3 + RRF + 2026 Linker)"]
    RET --> AF["MAIN-RAG Adaptive Filter<br/>(logprobs τ_q = μ_q - α·σ_q)"]
    AF --> A2["Agent 2: Compliance Analyst"]
    A2 --> A3["Agent 3: Critical Reviewer"]
    A3 -- "Needs more context" --> A1
    A3 -- "Approved / Max Loops" --> A4["Agent 4: Evidence Verifier<br/>+ Programmatic Quote Guardrail"]
    A4 --> OUT["Verified Compliance Report"]
```

---

## Pipelines & Ablation Study (`E1` & `E2` Variants)

To systematically measure the contribution of each architectural component — hybrid retrieval, deterministic 2026 amendment linking, `logprobs`-based adaptive filtering, adversarial self-critique, and programmatic quote verification — we evaluate **five pipelines** on the identical 48-case gold benchmark:

### Component Matrix

| Component | `E1` | `E2a` | `E2b` | `E2-NoAmend` | `E2` (Full) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Dense Retrieval (`BAAI/bge-m3`) | ✓ | ✓ | ✓ | ✓ | ✓ |
| Bilingual BM25 + RRF Fusion | ✗ | ✓ | ✓ | ✓ | ✓ |
| Deterministic 2026 Amendment Linker | ✗ | ✓ | ✓ | ✗ | ✓ |
| Agent 1 — Query Planner | ✗ | ✓ | ✓ | ✓ | ✓ |
| MAIN-RAG Adaptive Filter (`logprobs` $\tau_q$) | ✗ | ✗ | ✓ | ✓ | ✓ |
| Agent 2 — Compliance Analyst | ✗ *(1-shot)* | ✓ | ✓ | ✓ | ✓ |
| Agent 3 — Critical Reviewer (Cyclic Loop) | ✗ | ✗ | ✗ | ✓ | ✓ |
| Agent 4 — Evidence Verifier + Quote Guardrail | ✗ | ✗ | ✓ | ✓ | ✓ |

### Detailed Pipeline Descriptions

- **`E1` — Conventional Single-Agent RAG Baseline:**
  Performs standard dense-only top-5 retrieval (`BAAI/bge-m3`) with no query decomposition, no BM25 fusion, no 2026 amendment linking, and no verification. The top-5 passages are passed directly to a single LLM call. **Research role:** Establishes the lower-bound baseline and exposes how standard RAG misses Bangla-origin 2026 amendments (`21.7%` recall) and produces unverified citations.

- **`E2a` — Hybrid Retrieval + 2026 Amendment Linker (No Filter / Reviewer / Verifier):**
  Adds **Agent 1 (Query Planner)** to decompose the policy clause into legal sub-queries, runs **Hybrid BM25 + Dense (RRF)** retrieval, and automatically attaches linked 2026 amendments and BLR 2015 conflict tags. The top passages go straight to **Agent 2 (Compliance Analyst)** as the final output. **Research role:** Isolates the accuracy and 2026-amendment recall boost gained purely from better retrieval and statutory linking at low latency (`4.15s`) and low cost (`$0.070`).

- **`E2b` — MAIN-RAG Adaptive Filter + Evidence Verifier (No Adversarial Review Loop):**
  Extends `E2a` by enabling the **MAIN-RAG Adaptive Filter** (parallel DeepSeek `logprobs` relevance scoring with dynamic threshold $\tau_q = \mu_q - \alpha\sigma_q$) to prune noisy passages before analysis, and **Agent 4 (Evidence Verifier)** with the deterministic programmatic `chunk_id` and verbatim quote-matching guardrail. **Research role:** Measures how adaptive filtering improves retrieval precision (`Recall@5: 78.7%`, `Section F1: 0.661`, `Keyword Recall: 78.8%`) and enforces grounded citations (`92.5%` verbatim quote match) without paying for multi-turn review loops.

- **`E2-NoAmend` — Full MAIN-RAG Without 2026 Amendment Linker:**
  Runs the complete 4-agent cyclic LangGraph architecture (including Adaptive Filter, Agent 3 Critical Reviewer re-retrieval loops, and Agent 4 Verifier), but **disables the deterministic 2026 Amendment Linker**. **Research role:** Direct ablation of the statutory amendment graph — demonstrates that even with multi-agent re-retrieval, disabling the linker drops 2026 amendment recall from `91.3%–95.7%` down to `82.6%`.

- **`E2` — Full Cyclic MAIN-RAG System:**
  Enables every component: Query Planner, Hybrid RRF Retrieval, 2026 Amendment Linker, `logprobs` Adaptive Filter, Compliance Analyst, **Agent 3 (Critical Reviewer)** adversarial critique with up to 2 targeted re-retrieval loops, and **Agent 4 (Evidence Verifier)** with programmatic quote verification. **Research role:** Evaluates the complete end-to-end multi-agent architecture, achieving the highest verbatim citation faithfulness (`93.9%` quote match rate) and full auditability via the LangGraph reasoning trace.

---

## Benchmark Results (48-Case Gold Suite)

Evaluated on `data/eval_benchmark/eval_benchmark.json` (48 curated cases across 6 domains):
- **Run 1 (`eval_20261212_155735`):** `deepseek-chat` for all agents.
- **Run 2 (`eval_20261212_173629`):** Hybrid config — `deepseek-chat` default + **`deepseek-v4-pro`** on **Agent 3 (Critical Reviewer)**.

| Pipeline | Status Acc | Macro-F1 | Keyword Recall | Section F1 | Recall@5 | 2026 Amend Recall | Quote Match | Avg Latency | Total Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **E1** (Dense Baseline) | 0.5625 | 0.4522 | 0.6719 | 0.5403 | 0.6580 | 0.2174 | — | 1.76s | \$0.037 |
| **E2a** (Hybrid + 2026 Linker) | <u><ins>**0.7708**</ins></u> | <u><ins>**0.5723**</ins></u> | 0.7076 | 0.5720 | 0.7222 | <u><ins>**0.9565**</ins></u> | — | 4.15s | \$0.070 |
| **E2b** (+ Filter + Verifier) | 0.6875 | 0.4751 | 0.7882 | 0.6609 | 0.7865 | <u><ins>**0.9565**</ins></u> | 0.9251 | 10.33s | \$0.176 |
| **E2-NoAmend** (`chat`) | 0.6875 | 0.5212 | 0.7865 | 0.6298 | 0.7656 | 0.8261 | 0.9307 | 20.29s | \$0.316 |
| **E2** (`chat`) | 0.6875 | 0.5230 | 0.7736 | 0.6483 | 0.7760 | 0.9130 | 0.9385 | 20.68s | \$0.332 |
| **E2-NoAmend** (`A3: v4-pro`) | 0.7083 | 0.5480 | 0.7927 | 0.6435 | 0.7483 | 0.7826 | <u><ins>**0.9544**</ins></u> | 25.88s | \$0.480 |
| **E2** (`A3: v4-pro`) | 0.7292 | 0.5212 | <u><ins>**0.8090**</ins></u> | <u><ins>**0.6617**</ins></u> | <u><ins>**0.7969**</ins></u> | <u><ins>**0.9565**</ins></u> | 0.8994 | 23.28s | \$0.492 |

### Key Benchmark Highlights (vs. Baseline `E1`)
- **Upgrading Agent 3 to `deepseek-v4-pro` (`E2`):** Boosted full MAIN-RAG across the board — **Status Accuracy** `68.8% → 72.9%` (+4.2 pp), **Keyword Recall** `77.4% → 80.9%` (best overall), **Section F1** `0.648 → 0.662` (best overall), **Recall@5** `77.6% → 79.7%` (best overall), and **2026 Amendment Recall** `91.3% → 95.7%` — while cutting average tokens from `18.4k → 14.4k` (fewer unnecessary re-retrieval loops).
- **2026 Amendment Recall:** **`95.7%`** (`E2 [A3: v4-pro]`, `E2a`, `E2b`) vs. **`21.7%`** (`E1`) — a **+74.0 pp** jump driven by the deterministic 2026 Amendment Linker (`E2-NoAmend` drops to `78.3%–82.6%`).
- **Status Accuracy & Macro-F1:** **`77.1%` / `0.572`** (`E2a`) and **`72.9%`** (`E2 [A3: v4-pro]`) vs. **`56.3%` / `0.452`** (`E1`) — up to **+20.8 pp** accuracy gain.
- **Verbatim Citation Faithfulness:** **`95.4%`** (`E2-NoAmend [A3: v4-pro]`) and **`93.9%`** (`E2 [chat]`) Quote Match Rate verified programmatically against retrieved statutory chunks (unverified in `E1`/`E2a`).

### Evaluation Metrics Explained

| Metric | What It Measures | Why It Matters |
| :--- | :--- | :--- |
| **Status Acc** | % of the 48 cases where the predicted compliance status (`COMPLIANT`, `NON_COMPLIANT`, `PARTIALLY_COMPLIANT`, `AMBIGUOUS_POLICY`, `INSUFFICIENT_EVIDENCE`) exactly matches the gold label. | Overall classification accuracy. |
| **Macro-F1** | Unweighted average F1 score across all 5 compliance status classes. | Ensures balanced performance across both frequent and rare compliance classes. |
| **Keyword Recall** | % of case-specific `required_keywords` present in the generated compliance summary. | Verifies that explanations include key statutory facts and thresholds (e.g., `120 days`, `48 hours`, `11 days`). |
| **Section F1** | Harmonic mean of Precision & Recall between cited statutory sections and gold expected sections. | Measures exact citation accuracy without hallucinating irrelevant sections. |
| **Recall@5** | % of gold statutory sections found within the top 5 retrieved/kept passages. | Evaluates retrieval quality independently of final generation. |
| **2026 Amend Recall** | % of 2026-affected cases where the pipeline successfully retrieved/cited the Bangladesh Labour (Amendment) Act, 2026. | Tests whether the system catches Bangla-origin 2026 amendments instead of relying on outdated 2006/2015 provisions. |
| **Quote Match** | % of supporting quotes verified **verbatim** inside retrieved statutory chunks by Agent 4's programmatic guardrail (`—` for `E1`/`E2a`). | Measures anti-hallucination and citation faithfulness. |
| **Avg Latency** | Mean wall-clock time (seconds) per case from query input to final report. | Captures end-to-end speed trade-offs. |
| **Total Cost** | Estimated total DeepSeek API cost (USD) across all 48 cases based on prompt, cache-hit, and completion tokens. | Captures cost-efficiency of each pipeline. |

---

## Quickstart

### 1. Environment Setup
```powershell
Copy-Item .env.example .env
Copy-Item config\settings.example.yaml config\settings.yaml
# Add your DEEPSEEK_API_KEY in .env (and optionally customize LLM models in config\settings.yaml)

python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### 2. Build Legal Corpus & Indexes
Place the 3 statutory PDFs in `LAW/` and run:
```powershell
.venv\Scripts\python.exe -m src.ingestion.build_index
.venv\Scripts\python.exe -m src.retrieval.index_corpus
```

### 3. Run the Streamlit App
```powershell
.venv\Scripts\streamlit.exe run app\streamlit_app.py
```
Open `http://localhost:8501`. For Docker and per-agent LLM switching instructions, see [docs/instraction.md](docs/instraction.md).

### 4. Run Evaluation & Tests
```powershell
# Run 48-case evaluation benchmark
.venv\Scripts\python.exe -m src.evaluation.run_experiments

# Run unit tests
.venv\Scripts\python.exe -m pytest -v
```

> **Full Setup & Usage Guide:** See [docs/instraction.md](docs/instraction.md) for complete step-by-step instructions (including Docker, per-agent LLM switching, and post-restart quickstart) and [docs/TECHNICAL_SPEC.md](docs/TECHNICAL_SPEC.md) for the full technical specification.

---

## Dataset & Sample Data

### 1. Official Statutory Corpus (How to Obtain)
Raw statutory PDFs are excluded from Git (`LAW/` is gitignored). To reproduce the 941-chunk legal index, download the three official Bangladesh government publications from the **Department of Inspection for Factories and Establishments (DIFE)** / **Ministry of Labour and Employment (MoLE)** / **Bangladesh Gazette** portals and place them in `LAW/` with these filenames (matching `config/settings.example.yaml`):

| File in `LAW/` | Official Statutory Document | Source Portal |
| :--- | :--- | :--- |
| `Bangladesh-Labour-Act-2006_English-Upto-2018.pdf` | Bangladesh Labour Act, 2006 (Act No. XLII of 2006, consolidated up to 2018) | `dife.gov.bd` / `bdlaws.minlaw.gov.bd` |
| `bangladesh_labor_rules_2015_english_version_15-09-2015-1.pdf` | Bangladesh Labour Rules, 2015 (S.R.O. No. 291-Law/2015) | `dife.gov.bd` / `mole.gov.bd` |
| `Bangladesh Labour (Amendment) Act, 2026.pdf` | Bangladesh Labour (Amendment) Act, 2026 (Act No. 43 of 2026, Bangla Gazette) | `dpp.gov.bd` (Bangladesh Gazette) |

Then run `src.ingestion.build_index` and `src.retrieval.index_corpus` (see Quickstart Step 2).

### 2. Included Sample Data (Ready to Run)
- **Sample HR Policy PDFs:**
  - [data/sample_policies/sample_rmg_hr_policy.pdf](data/sample_policies/sample_rmg_hr_policy.pdf) — Synthetic multi-page RMG factory HR policy (contains deliberate BLA 2006 / Act 2026 violations for PDF audit testing).
  - [data/sample_policies/sample_it_corporate_policy.pdf](data/sample_policies/sample_it_corporate_policy.pdf) — Synthetic IT/corporate HR policy PDF.
- **20 Ready-to-Use Demo Questions:** [docs/sample_compliance_questions.md](docs/sample_compliance_questions.md) (10 employee general Q&A prompts + 10 employer HR policy audit clauses).
- **48-Case Gold Benchmark Dataset:** [data/eval_benchmark/eval_benchmark.json](data/eval_benchmark/eval_benchmark.json).

---

## Sample Input & Output

### Sample Input (Targeted Compliance Check)
- **Compliance Question:** *"Does our 16-week maternity leave policy comply with current Bangladesh labor law including the Bangladesh Labour (Amendment) Act, 2026?"*
- **Company HR Policy Clause:** *"Section 4.2 Maternity Leave: Female employees who have completed at least 6 months of continuous service are entitled to 16 weeks (112 days) of paid maternity leave — 8 weeks before and 8 weeks after delivery."*

### Sample Output (`E2` — Full Cyclic MAIN-RAG)
```json
{
  "compliance_status": "NON_COMPLIANT",
  "severity": "HIGH",
  "confidence": 0.96,
  "summary": "The company's 16-week (112-day) maternity leave policy violates current Bangladesh labor law. Under the Bangladesh Labour (Amendment) Act, 2026 (Act No. 43 of 2026), Section 16 amends BLA 2006 Section 46(1) to replace '8 weeks' and '8 weeks' with '90 (ninety) days' and '60 (sixty) days', and Section 27 amends Section 117(8)(d) to 120 days of continuous-service maternity leave.",
  "cited_sections": [
    "Bangladesh Labour Act, 2006 Section 46(1) (as amended by Act 2026 Section 16)",
    "Bangladesh Labour Act, 2006 Section 117(8)(d) (as amended by Act 2026 Section 27)"
  ],
  "supporting_quotes": [
    {
      "chunk_id": "ACT_2026_SEC_16_C1",
      "quote": "in sub-section (1), for the words \"eight weeks\" and \"eight weeks\", the figures and words \"90 (ninety) days\" and \"60 (sixty) days\" shall respectively be substituted;"
    },
    {
      "chunk_id": "ACT_2026_SEC_27_C1",
      "quote": "\"(d) maternity leave for a period not exceeding 120 (one hundred twenty) days;\""
    }
  ],
  "amendment_2026_impact": "Act No. 43 of 2026 overrides the prior 16-week (8+8 weeks) BLA 2006 threshold.",
  "verification_guardrail": {
    "passed": true,
    "quote_match_rate": 1.0,
    "invalid_chunk_ids": []
  }
}
```

---

## Evaluation Scripts, Test Questions & Measured Results

### Evaluation Scripts
- **[src/evaluation/run_experiments.py](src/evaluation/run_experiments.py)** — End-to-end CLI benchmark runner supporting `--pipelines E1 E2 E2a E2b E2-NoAmend` and `--limit N`. Automatically saves `summary.md`, `summary.csv`, `run_metadata.json`, and per-case `<pipeline>_details.jsonl`.
- **[src/evaluation/metrics.py](src/evaluation/metrics.py)** — Computes Status Accuracy, 5-class Macro-F1, Keyword Recall, Section P/R/F1, Recall@5, 2026 Amendment Recall, programmatic verbatim Quote Match Rate, Latency (mean/p95), Cost, and Tokens.
- **[tests/test_evaluation.py](tests/test_evaluation.py)** — Automated unit tests verifying benchmark schema integrity, metric math, and sample PDF clause extraction (`pytest -v`: 12/12 passing).

### Sample Test Questions with Gold Reference Answers (`data/eval_benchmark/eval_benchmark.json`)

| Case ID | Category | Test Policy / Question (Summary) | Gold Reference Status | Gold Expected Sections & Required Keywords |
| :--- | :--- | :--- | :---: | :--- |
| `CAT1_01` | Core Non-Compliance | Factory requires 14h/week overtime at 1.5× basic wage | `NON_COMPLIANT` | `BLA Sec. 100, 102, 108` · `48 hours`, `twice`, `2x` |
| `CAT2_01` | Compliant Policies | 11 paid festival holidays; work on holiday gets 2 compensatory days + 1 substitute holiday | `COMPLIANT` | `BLA Sec. 118` · `11`, `festival`, `compensatory` |
| `CAT3_01` | 2026 Amendments & Conflicts | 16-week (112-day) maternity leave policy vs. 2026 Amendment Act | `NON_COMPLIANT` | `BLA Sec. 46`, `Act 2026 Sec. 16, 27` · `120`, `90`, `60` |
| `CAT4_02` | Exceptions & Provisos | Female worker with 2 surviving children denied paid maternity benefit, granted earned/medical leave | `COMPLIANT` | `BLA Sec. 46(2)`, `BLR Rule 38` · `two`, `surviving` |
| `CAT5_01` | Ambiguous Clauses | Policy states "reasonable notice will be given" without specifying days | `AMBIGUOUS_POLICY` | `BLA Sec. 26` · `120 days`, `60 days` |
| `CAT6_01` | Out-of-Scope | Corporate NDA / intellectual property assignment clause | `INSUFFICIENT_EVIDENCE` | *(Out of scope of BLA 2006 / BLR 2015 / Act 2026)* |

### Stored Measured Results
- **Run 1 (`deepseek-chat`, all 5 pipelines, 48 cases):** [storage/runs/eval_20261212_155735/summary.md](storage/runs/eval_20261212_155735/summary.md) (`summary.csv`, `run_metadata.json`, and per-case JSONL logs included).
- **Run 2 (Hybrid `A3: deepseek-v4-pro`, `E2` & `E2-NoAmend`, 48 cases):** Reported in the **Benchmark Results** table above (`eval_20261212_173629`).

---

## Project Structure

```text
LEXBD-MAIN-RAG/
├── app/streamlit_app.py          # Interactive Streamlit compliance app
├── config/settings.yaml          # Global & per-agent LLM, retrieval, and MAIN-RAG config
├── data/
│   ├── eval_benchmark/           # 48-case gold compliance benchmark
│   ├── processed/                # Processed corpus, OCR/bilingual Act 2026 & amendment map
│   └── sample_policies/          # Synthetic RMG & IT HR policy PDFs
├── src/
│   ├── agents/                   # Query Planner, Analyst, Critical Reviewer, Verifier
│   ├── evaluation/               # Metrics & CLI benchmark runner
│   ├── ingestion/                # PDF parser, EasyOCR, bilingual normalizer, 2026 linker, chunker
│   ├── llm/                      # DeepSeek OpenAI-compatible client with cost/logprobs tracking
│   ├── pipelines/                # E1 baseline, cyclic LangGraph MAIN-RAG, policy PDF processor
│   └── retrieval/                # BM25, ChromaDB/bge-m3, RRF hybrid retriever, adaptive filter
├── tests/                        # Unit tests (ingestion, retrieval, MAIN-RAG, evaluation)
├── docs/
│   ├── instraction.md            # Detailed setup & model-switching guide
│   └── sample_compliance_questions.md  # 20 ready-to-use employee & employer test cases
└── Dockerfile & docker-compose.yml     # docker not fully supported yet
```

---

## Disclaimer

This system is developed for academic research (AIML 507) based on the Bangladesh Labour Act, 2006 (up to 2018), Bangladesh Labour Rules, 2015, and Bangladesh Labour (Amendment) Act, 2026. It does not constitute formal legal advice.
