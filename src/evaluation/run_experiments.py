from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.config import get_settings
from src.evaluation.metrics import aggregate_experiment_metrics, evaluate_case_record
from src.llm.client import DeepSeekClient
from src.pipelines.baseline_rag import run_baseline_e1
from src.pipelines.main_rag_graph import PipelineMode, run_main_rag
from src.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)


def _build_run_metadata(
    settings: Any,
    run_stamp: str,
    pipelines: list[str],
    num_cases: int,
    bench_path: Path,
    embedding_device: str,
) -> dict[str, Any]:
    default_llm = settings.llm.model
    return {
        "run_id": f"eval_{run_stamp}",
        "timestamp": run_stamp,
        "benchmark_file": str(bench_path),
        "cases_evaluated": num_cases,
        "pipelines": pipelines,
        "llm": {
            "base_url": settings.deepseek_base_url,
            "default_model": default_llm,
            "temperature": settings.llm.temperature,
            "max_tokens": settings.llm.max_tokens,
            "agents": {
                "baseline_e1": settings.llm.model_for("baseline_e1"),
                "agent_1_query_planner": settings.llm.model_for("query_planner"),
                "adaptive_filter_judge": settings.llm.model_for("adaptive_filter"),
                "agent_2_compliance_analyst": settings.llm.model_for("compliance_analyst"),
                "agent_3_critical_reviewer": settings.llm.model_for("critical_reviewer"),
                "agent_4_evidence_verifier": settings.llm.model_for("evidence_verifier"),
            },
        },
        "retrieval": {
            "embedding_model": settings.embeddings.model_name,
            "embedding_device": embedding_device,
            "reranker_enabled": settings.reranker.enabled,
            "reranker_model": settings.reranker.model_name if settings.reranker.enabled else None,
            "bm25_top_k": settings.retrieval.bm25_top_k,
            "dense_top_k": settings.retrieval.dense_top_k,
            "rrf_k": settings.retrieval.rrf_k,
            "merged_top_k": settings.retrieval.merged_top_k,
            "enable_parent_expansion": settings.retrieval.enable_parent_expansion,
            "enable_amendment_linking": settings.retrieval.enable_amendment_linking,
        },
        "main_rag": {
            "adaptive_filter_mode": settings.main_rag.adaptive_filter_mode,
            "alpha": settings.main_rag.alpha,
            "min_k": settings.main_rag.min_k,
            "max_k": settings.main_rag.max_k,
            "relevance_floor": settings.main_rag.relevance_floor,
            "max_iterations": settings.main_rag.max_iterations,
        },
    }


def _render_summary_markdown(metadata: dict[str, Any], summary_rows: list[dict[str, Any]]) -> str:
    llm = metadata["llm"]
    agents = llm["agents"]
    ret = metadata["retrieval"]
    mr = metadata["main_rag"]

    lines = [
        f"# Evaluation Run Summary — `{metadata['run_id']}`",
        "",
        "## Run Metadata",
        f"- **Timestamp:** `{metadata['timestamp']}`",
        f"- **Benchmark:** `{metadata['benchmark_file']}` (`{metadata['cases_evaluated']}` cases)",
        f"- **Pipelines:** {', '.join(f'`{p}`' for p in metadata['pipelines'])}",
        "",
        "## Model & Agent LLM Configuration",
        f"- **LLM API Base URL:** `{llm['base_url']}`",
        f"- **Default LLM Model:** `{llm['default_model']}` (`temperature={llm['temperature']}`, `max_tokens={llm['max_tokens']}`)",
        "",
        "| Component / Agent | Model |",
        "| :--- | :--- |",
        f"| Baseline `E1` Generator | `{agents['baseline_e1']}` |",
        f"| Agent 1 — Query Planner | `{agents['agent_1_query_planner']}` |",
        f"| MAIN-RAG Adaptive Filter (Judge) | `{agents['adaptive_filter_judge']}` |",
        f"| Agent 2 — Compliance Analyst (Predictor) | `{agents['agent_2_compliance_analyst']}` |",
        f"| Agent 3 — Critical Reviewer (Adversarial Judge) | `{agents['agent_3_critical_reviewer']}` |",
        f"| Agent 4 — Evidence Verifier (Final-Predictor) | `{agents['agent_4_evidence_verifier']}` |",
        "",
        "## Retrieval & MAIN-RAG Parameters",
        f"- **Embeddings:** `{ret['embedding_model']}` (device: `{ret['embedding_device']}`)",
        f"- **Reranker:** `{ret['reranker_model'] if ret['reranker_enabled'] else 'disabled'}`",
        f"- **Hybrid Retrieval:** `bm25_top_k={ret['bm25_top_k']}`, `dense_top_k={ret['dense_top_k']}`, `rrf_k={ret['rrf_k']}`, `merged_top_k={ret['merged_top_k']}`",
        f"- **Expansion:** `parent_expansion={ret['enable_parent_expansion']}`, `amendment_linking={ret['enable_amendment_linking']}`",
        f"- **Adaptive Filter:** `mode={mr['adaptive_filter_mode']}`, `alpha={mr['alpha']}`, `min_k={mr['min_k']}`, `max_k={mr['max_k']}`, `relevance_floor={mr['relevance_floor']}`",
        f"- **Re-Retrieval Loop:** `max_iterations={mr['max_iterations']}`",
        "",
        "## Results Comparison",
        "",
        _to_markdown_table(summary_rows),
        "",
    ]
    return "\n".join(lines)


def _to_markdown_table(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    cols = list(rows[0].keys())
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for r in rows:
        vals = [str(r.get(c, "")) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def run_benchmark(
    pipelines: list[str],
    limit: int | None = None,
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    bench_path = settings.resolve_path(settings.paths.eval_benchmark_dir) / "eval_benchmark.json"
    runs_dir = settings.resolve_path(settings.paths.runs_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)

    with bench_path.open("r", encoding="utf-8") as f:
        cases: list[dict[str, Any]] = json.load(f)

    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c["case_id"] in wanted]
    if limit is not None:
        cases = cases[:limit]

    retriever = HybridRetriever.from_disk(settings)
    llm = DeepSeekClient(settings)

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_out_dir = runs_dir / f"eval_{run_stamp}"
    run_out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []

    # Quiet noisy HTTP client logs so tqdm progress bars stay clean
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    def _pipeline_model_label(pipe_name: str) -> str:
        if pipe_name == "E1":
            return settings.llm.model_for("baseline_e1")
        default_m = settings.llm.model
        short_names = {
            "query_planner": "A1",
            "adaptive_filter": "AF",
            "compliance_analyst": "A2",
            "critical_reviewer": "A3",
            "evidence_verifier": "A4",
        }
        overrides = [
            f"{tag}:{settings.llm.model_for(role)}"
            for role, tag in short_names.items()
            if settings.llm.model_for(role) != default_m
        ]
        return f"{default_m} ({', '.join(overrides)})" if overrides else default_m

    tqdm.write(
        f"\n[BD-L-MAIN-RAG Eval] Run: eval_{run_stamp} | Cases: {len(cases)} | "
        f"Pipelines: {', '.join(pipelines)} | Default LLM: {settings.llm.model}"
    )

    outer_bar = tqdm(pipelines, desc="Overall", unit="pipe", position=0)
    for pipe in outer_bar:
        model_label = _pipeline_model_label(pipe)
        outer_bar.set_postfix_str(f"{pipe} [{model_label}]")
        case_records: list[dict[str, Any]] = []
        raw_outputs: list[dict[str, Any]] = []
        running_correct = 0
        running_cost = 0.0

        inner_bar = tqdm(
            cases,
            desc=f"{pipe} [{model_label}]",
            unit="case",
            position=1,
            leave=False,
        )
        for idx, case in enumerate(inner_bar, start=1):
            inner_bar.set_postfix(
                case=case["case_id"],
                acc=f"{running_correct / idx:.0%}" if idx > 1 else "—",
                cost=f"${running_cost:.4f}",
            )
            if pipe == "E1":
                out = run_baseline_e1(
                    question=case["question"],
                    policy_text=case["policy_clause_text"],
                    retriever=retriever,
                    llm=llm,
                    settings=settings,
                )
            else:
                out = run_main_rag(
                    question=case["question"],
                    policy_text=case["policy_clause_text"],
                    retriever=retriever,
                    llm=llm,
                    settings=settings,
                    pipeline_mode=pipe,  # type: ignore[arg-type]
                )
            rec = evaluate_case_record(case, out)
            case_records.append(rec)
            raw_outputs.append({"case_id": case["case_id"], "metrics": rec, "output": out})
            running_correct += int(bool(rec.get("status_match")))
            running_cost += float(rec.get("cost_usd", 0.0))
            inner_bar.set_postfix(
                case=case["case_id"],
                acc=f"{running_correct / idx:.0%}",
                cost=f"${running_cost:.4f}",
            )
        inner_bar.close()

        with (run_out_dir / f"{pipe}_details.jsonl").open("w", encoding="utf-8") as f:
            for item in raw_outputs:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        agg = aggregate_experiment_metrics(case_records)
        summary_rows.append({"pipeline": pipe, **agg})

    # Write run_metadata.json, CSV & rich Markdown summary
    metadata = _build_run_metadata(
        settings=settings,
        run_stamp=run_stamp,
        pipelines=pipelines,
        num_cases=len(cases),
        bench_path=bench_path,
        embedding_device=retriever.dense.device,
    )
    (run_out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = run_out_dir / "summary.csv"
    if summary_rows:
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    md_summary = _render_summary_markdown(metadata, summary_rows)
    (run_out_dir / "summary.md").write_text(md_summary, encoding="utf-8")
    logger.info("Saved evaluation results to %s\n\n%s", run_out_dir, _to_markdown_table(summary_rows))
    return {"run_dir": str(run_out_dir), "metadata": metadata, "summary": summary_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BD-L-MAIN-RAG benchmark experiments.")
    parser.add_argument(
        "--pipelines",
        nargs="+",
        default=["E1", "E2"],
        choices=["E1", "E2", "E2a", "E2b", "E2-NoAmend"],
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of cases.")
    parser.add_argument("--cases", nargs="+", default=None, help="Optional specific case_ids.")
    args = parser.parse_args()

    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    run_benchmark(pipelines=args.pipelines, limit=args.limit, case_ids=args.cases)


if __name__ == "__main__":
    main()
