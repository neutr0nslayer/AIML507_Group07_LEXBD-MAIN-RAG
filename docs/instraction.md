# LEXBD-MAIN-RAG — Instructions Guide

Step-by-step guide to running the **LEXBD-MAIN-RAG** Bangladesh Labor Law Compliance Analyzer, switching LLMs, and running evaluations.

---

## 1. Prerequisites & Environment Setup

1. **Create `.env` and `config/settings.yaml` from the templates** (if not already present — both are gitignored):
   ```powershell
   Copy-Item .env.example .env
   Copy-Item config\settings.example.yaml config\settings.yaml
   ```
2. **Edit `.env`** and add your DeepSeek API key:
   ```env
   DEEPSEEK_API_KEY=sk-your-key-here
   DEEPSEEK_BASE_URL=https://api.deepseek.com
   CHROMA_MODE=local
   EMBEDDING_DEVICE=cuda
   LOG_LEVEL=INFO
   ```
3. **Install dependencies** (if setting up on a fresh machine):
   ```powershell
   python -m venv .venv
   .venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```
4. **Build the legal corpus & retrieval indexes** (one-time; skip if `storage/chroma_db/` and `storage/bm25_index/` already exist):
   ```powershell
   .venv\Scripts\python.exe -m src.ingestion.build_index
   .venv\Scripts\python.exe -m src.retrieval.index_corpus
   ```

---

## 2. Running the Streamlit App (Local — Recommended)

1. Open PowerShell in the project root (`d:\project\aiml507\BD-L-MAIN-RAG`).
2. Start the Streamlit server:
   ```powershell
   .venv\Scripts\streamlit.exe run app\streamlit_app.py
   ```
3. Open your browser to `http://localhost:8501`.

### Using the App
- **Sidebar Control Panel:**
  - Switch between pipelines: `E2` (Full MAIN-RAG), `E1` (Baseline), `E2a`, `E2b`, `E2-NoAmend`.
  - Enable **Side-by-Side: Compare E1 vs E2** to run Baseline and MAIN-RAG side by side.
  - Adjust the **Adaptive Filter Threshold (`α`)** slider (`τ_q = μ_q - α·σ_q`).
  - Toggle **Authoritative Bangla Excerpts (Act 2026)** (per BLA Sec. 354).
- **Tab 1 — Targeted Compliance Check:** Choose a preset scenario or paste any HR policy clause and compliance question. View the status badge, 2026 Amendment Act impact, citation/quote guardrail status, full agent reasoning trace, and download Markdown/JSON reports.
- **Tab 2 — Full Policy PDF Audit:** Upload a company HR policy PDF or load one of the sample PDFs in `data/sample_policies/`, inspect extracted clauses, and batch-audit selected clauses.
- **Tab 3 — Statutory Lookup:** Search directly across BLA 2006 (upto 2018), BLR 2015, and Amendment Act 2026 with optional 2026 amendment auto-linking.

---

## 3. Running with Docker

1. Make sure **Docker Desktop** is running.
2. Build and start the containers:
   ```powershell
   docker compose up --build
   ```
3. Open `http://localhost:8501`.

> **Windows Troubleshooting (`docker-credential-desktop` not found):**
> Open `%USERPROFILE%\.docker\config.json`, remove the `"credsStore": "desktop"` line (or set it to `""`), save, and re-run `docker compose up --build`.

---

## 4. Changing the LLM Model (Global or Per-Agent)

1. Open `config/settings.yaml`.
2. Update `llm.model` (default for all agents) and/or override any individual agent under `llm.agent_models` (`null` inherits `llm.model`):
   ```yaml
   llm:
     model: "deepseek-chat"                            # Global default
     temperature: 0.0
     max_tokens: 4096
     timeout_seconds: 120
     max_retries: 3
     agent_models:
       baseline_e1: null
       query_planner: null                            # Agent 1
       adaptive_filter: null                          # MAIN-RAG Filter Judge
       compliance_analyst: null                       # Agent 2
       critical_reviewer: "deepseek-v4-pro"           # Agent 3 override example
       evidence_verifier: null                        # Agent 4
   ```
3. **Restart the Streamlit app** (`Ctrl+C`, then re-run `.venv\Scripts\streamlit.exe run app\streamlit_app.py`).
4. Verify the active models under **System Configuration** in the left sidebar (and in `summary.md` / `run_metadata.json` for benchmark runs).

### Available DeepSeek Model Names
| Model Name | Description | Best For |
|---|---|---|
| `deepseek-chat` | Default DeepSeek chat model | General testing & baseline runs |
| `deepseek-flash` | `DeepSeek-V4.1-Flash-1017` (fast, low cost) | Fast interactive runs & bulk audits |
| `deepseek-v4-pro` | `DeepSeek-V4-Pro-0813` (strongest reasoning) | Highest-accuracy legal reasoning & verification |

---

## 5. Running the Evaluation Benchmark

Run all 5 pipelines (`E1`, `E2`, `E2a`, `E2b`, `E2-NoAmend`) on the 48-case gold benchmark (`data/eval_benchmark/eval_benchmark.json`):

```powershell
# Full 48-case run (all pipelines)
.venv\Scripts\python.exe -m src.evaluation.run_experiments
or 
.\.venv\Scripts\python -m src.evaluation.run_experiments --pipelines E1 E2 E2a E2b E2-NoAmend

# Quick 2-case dry run
.venv\Scripts\python.exe -m src.evaluation.run_experiments --limit 2

# Specific pipelines only
.venv\Scripts\python.exe -m src.evaluation.run_experiments --pipelines E1 E2
```

Results (including active model info, per-agent LLM config, `summary.md`, `summary.csv`, `run_metadata.json`, and per-case JSONL logs) are saved under `storage/runs/eval_<timestamp>/`.

---

## 6. Quick Start After a PC Restart (2nd, 3rd, 4th+ Runs)

You **do not** need to re-install packages, re-ingest PDFs, or rebuild ChromaDB/BM25 indexes after a restart — everything is saved in `.venv/`, `data/processed/`, and `storage/`.

### Option A — Launch the Streamlit App (Local)
1. Open PowerShell and navigate to the project folder:
   ```powershell
   cd d:\project\aiml507\BD-L-MAIN-RAG
   ```
2. Start the app:
   ```powershell
   .venv\Scripts\streamlit.exe run app\streamlit_app.py
   ```
3. Open `http://localhost:8501` in your browser.
4. Press `Ctrl+C` in PowerShell when done.

### Option B — Launch with Docker
1. Start **Docker Desktop** and wait until it is ready.
2. In PowerShell:
   ```powershell
   cd d:\project\aiml507\BD-L-MAIN-RAG
   docker compose up
   ```
   *(Use `docker compose up --build` only if you changed code or dependencies.)*
3. Open `http://localhost:8501`. Press `Ctrl+C` (or run `docker compose down`) when done.

### Option C — Run Another Benchmark Evaluation
1. *(Optional)* Update `llm.model` or `llm.agent_models` in `config/settings.yaml` (e.g., `critical_reviewer: "deepseek-v4-pro"`).
2. Run only the pipeline(s) you want:
   ```powershell
   cd d:\project\aiml507\BD-L-MAIN-RAG
   .venv\Scripts\python.exe -m src.evaluation.run_experiments --pipelines E2
   ```
3. New results are saved in a fresh timestamped folder under `storage/runs/eval_<timestamp>/` without overwriting previous runs.

---

## 7. Running Unit Tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```
