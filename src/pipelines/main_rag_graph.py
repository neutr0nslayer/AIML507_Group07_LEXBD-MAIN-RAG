from __future__ import annotations

import logging
import time
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph

from src.agents.compliance_analyst import run_compliance_analyst
from src.agents.critical_reviewer import run_critical_reviewer
from src.agents.evidence_verifier import run_evidence_verifier
from src.agents.query_planner import run_query_planner
from src.config import Settings
from src.llm.client import DeepSeekClient, LLMCallMetrics
from src.retrieval.adaptive_filter import apply_adaptive_filter
from src.retrieval.hybrid_retriever import HybridRetriever
from src.schemas import ScoredPassage

logger = logging.getLogger(__name__)

PipelineMode = Literal["E2", "E2a", "E2b", "E2-NoAmend"]


class MainRagState(TypedDict, total=False):
    question: str
    policy_text: str
    pipeline_mode: PipelineMode
    iteration_count: int
    max_iterations: int
    enable_amendment_linking: bool
    enable_adaptive_filter: bool
    enable_reviewer: bool
    enable_verifier: bool
    alpha: float

    retrieval_plan: dict[str, Any]
    raw_passages: list[ScoredPassage]
    filtered_passages: list[ScoredPassage]
    dropped_passages: list[ScoredPassage]
    filter_stats: dict[str, Any]
    candidate_findings: dict[str, Any]
    review_critique: dict[str, Any]
    verified_report: dict[str, Any]

    trace_events: list[dict[str, Any]]
    metrics_log: list[dict[str, Any]]


def _aggregate_metrics(metrics_log: list[dict[str, Any]], total_wall_s: float) -> dict[str, Any]:
    return {
        "total_prompt_tokens": sum(m.get("prompt_tokens", 0) for m in metrics_log),
        "total_completion_tokens": sum(m.get("completion_tokens", 0) for m in metrics_log),
        "total_cached_tokens": sum(m.get("cached_tokens", 0) for m in metrics_log),
        "total_estimated_cost_usd": round(
            sum(m.get("estimated_cost_usd", 0.0) for m in metrics_log), 6
        ),
        "llm_calls": len(metrics_log),
        "wall_latency_seconds": round(total_wall_s, 3),
    }


def _record_metric(log: list[dict[str, Any]], stage: str, m: LLMCallMetrics) -> list[dict[str, Any]]:
    entry = {"stage": stage, **m.__dict__}
    return [*log, entry]


def build_main_rag_graph(
    retriever: HybridRetriever,
    llm: DeepSeekClient,
    settings: Settings,
):
    """Build and compile the cyclic LangGraph state machine for MAIN-RAG (E2 + ablations)."""

    def node_planner(state: MainRagState) -> MainRagState:
        critique = state.get("review_critique") or {}
        followup = critique.get("followup_queries") or []
        plan, m = run_query_planner(
            question=state["question"],
            policy_text=state["policy_text"],
            llm=llm.with_model(settings.llm.model_for("query_planner")),
            reviewer_followup=followup if state.get("iteration_count", 0) > 0 else None,
        )
        events = [
            *(state.get("trace_events") or []),
            {
                "node": "query_planner",
                "iteration": state.get("iteration_count", 0),
                "sub_queries": plan.get("sub_queries", []),
                "legal_domains": plan.get("legal_domains", []),
            },
        ]
        return {
            "retrieval_plan": plan,
            "trace_events": events,
            "metrics_log": _record_metric(state.get("metrics_log") or [], "query_planner", m),
        }

    def node_retrieve(state: MainRagState) -> MainRagState:
        sub_queries = (state.get("retrieval_plan") or {}).get("sub_queries") or [state["question"]]
        existing = {p.chunk.chunk_id: p for p in (state.get("raw_passages") or [])}

        for sq in sub_queries[:4]:
            hits = retriever.retrieve(
                sq,
                top_k=settings.retrieval.merged_top_k,
                enable_amendment_linking=state.get("enable_amendment_linking", True),
            )
            for h in hits:
                cid = h.chunk.chunk_id
                if cid not in existing or h.rrf_score > existing[cid].rrf_score:
                    existing[cid] = h

        merged = sorted(existing.values(), key=lambda p: p.rrf_score, reverse=True)
        # Cap candidate pool before adaptive filter to keep API calls bounded
        merged = merged[:14]

        events = [
            *(state.get("trace_events") or []),
            {
                "node": "hybrid_retrieve",
                "iteration": state.get("iteration_count", 0),
                "candidate_count": len(merged),
                "chunk_ids": [p.chunk.chunk_id for p in merged],
            },
        ]
        return {"raw_passages": merged, "trace_events": events}

    def node_adaptive_filter(state: MainRagState) -> MainRagState:
        raw = state.get("raw_passages") or []
        if not state.get("enable_adaptive_filter", True):
            kept = raw[: settings.main_rag.max_k]
            dropped = raw[settings.main_rag.max_k :]
            events = [
                *(state.get("trace_events") or []),
                {
                    "node": "adaptive_filter",
                    "mode": "disabled",
                    "kept_count": len(kept),
                    "dropped_count": len(dropped),
                },
            ]
            return {
                "filtered_passages": kept,
                "dropped_passages": dropped,
                "filter_stats": {"mode": "disabled"},
                "trace_events": events,
            }

        res = apply_adaptive_filter(
            passages=raw,
            question=state["question"],
            policy_text=state["policy_text"],
            llm=llm.with_model(settings.llm.model_for("adaptive_filter")),
            settings=settings,
            alpha=state.get("alpha"),
        )
        m_log = list(state.get("metrics_log") or [])
        for m in res.metrics:
            m_log = _record_metric(m_log, "adaptive_filter", m)

        stats = {
            "mode": res.mode_used,
            "mean_score": res.mean_score,
            "std_score": res.std_score,
            "threshold_tau": res.threshold_tau,
            "kept_count": len(res.kept),
            "dropped_count": len(res.dropped),
        }
        events = [
            *(state.get("trace_events") or []),
            {"node": "adaptive_filter", "iteration": state.get("iteration_count", 0), **stats},
        ]
        return {
            "filtered_passages": res.kept,
            "dropped_passages": res.dropped,
            "filter_stats": stats,
            "trace_events": events,
            "metrics_log": m_log,
        }

    def node_analyst(state: MainRagState) -> MainRagState:
        passages = state.get("filtered_passages") or []
        findings, m = run_compliance_analyst(
            question=state["question"],
            policy_text=state["policy_text"],
            passages=passages,
            llm=llm.with_model(settings.llm.model_for("compliance_analyst")),
        )
        events = [
            *(state.get("trace_events") or []),
            {
                "node": "compliance_analyst",
                "iteration": state.get("iteration_count", 0),
                "preliminary_status": findings.get("preliminary_status"),
                "uses_2026_amendment": findings.get("uses_2026_amendment"),
                "agent_output": findings,
            },
        ]
        out: MainRagState = {
            "candidate_findings": findings,
            "trace_events": events,
            "metrics_log": _record_metric(state.get("metrics_log") or [], "compliance_analyst", m),
        }
        if not state.get("enable_verifier", True) and not state.get("enable_reviewer", True):
            # E2a ablation: Analyst output is final
            out["verified_report"] = {
                "compliance_status": findings.get("preliminary_status", "INSUFFICIENT_EVIDENCE"),
                "severity": findings.get("severity", "N/A"),
                "confidence": 0.7,
                "summary": "; ".join(
                    f.get("gap_analysis", "") for f in findings.get("findings", [])
                ),
                "detailed_findings": findings.get("findings", []),
                "cited_sections": [
                    s for f in findings.get("findings", []) for s in f.get("cited_sections", [])
                ],
                "cited_chunk_ids": [
                    cid for f in findings.get("findings", []) for cid in f.get("cited_chunk_ids", [])
                ],
                "supporting_quotes": [],
                "amendment_2026_impact": "Evaluated in E2a ablation (no verifier).",
                "limitations": "E2a ablation: Reviewer and Verifier disabled.",
            }
        return out

    def node_reviewer(state: MainRagState) -> MainRagState:
        passages = state.get("filtered_passages") or []
        critique, m = run_critical_reviewer(
            question=state["question"],
            policy_text=state["policy_text"],
            passages=passages,
            candidate_findings=state.get("candidate_findings") or {},
            llm=llm.with_model(settings.llm.model_for("critical_reviewer")),
        )
        next_iter = state.get("iteration_count", 0) + 1
        events = [
            *(state.get("trace_events") or []),
            {
                "node": "critical_reviewer",
                "iteration": state.get("iteration_count", 0),
                "agrees_with_analyst": critique.get("agrees_with_analyst"),
                "needs_more_context": critique.get("needs_more_context"),
                "followup_queries": critique.get("followup_queries", []),
                "agent_output": critique,
            },
        ]
        return {
            "review_critique": critique,
            "iteration_count": next_iter,
            "trace_events": events,
            "metrics_log": _record_metric(state.get("metrics_log") or [], "critical_reviewer", m),
        }

    def node_verifier(state: MainRagState) -> MainRagState:
        passages = state.get("filtered_passages") or []
        report, m = run_evidence_verifier(
            question=state["question"],
            policy_text=state["policy_text"],
            passages=passages,
            candidate_findings=state.get("candidate_findings") or {},
            review_critique=state.get("review_critique") or {},
            llm=llm.with_model(settings.llm.model_for("evidence_verifier")),
        )
        events = [
            *(state.get("trace_events") or []),
            {
                "node": "evidence_verifier",
                "compliance_status": report.get("compliance_status"),
                "guardrail_passed": (report.get("verification_guardrail") or {}).get("passed"),
                "agent_output": {
                    "compliance_status": report.get("compliance_status"),
                    "severity": report.get("severity"),
                    "confidence": report.get("confidence"),
                    "summary": report.get("summary"),
                    "amendment_2026_impact": report.get("amendment_2026_impact"),
                    "verification_guardrail": report.get("verification_guardrail"),
                },
            },
        ]
        return {
            "verified_report": report,
            "trace_events": events,
            "metrics_log": _record_metric(state.get("metrics_log") or [], "evidence_verifier", m),
        }

    def route_after_analyst(state: MainRagState) -> str:
        if state.get("enable_reviewer", True):
            return "reviewer"
        if state.get("enable_verifier", True):
            return "verifier"
        return END

    def route_after_reviewer(state: MainRagState) -> str:
        critique = state.get("review_critique") or {}
        needs_more = bool(critique.get("needs_more_context")) and bool(
            critique.get("followup_queries")
        )
        if needs_more and state.get("iteration_count", 0) < state.get("max_iterations", 2):
            return "planner"
        return "verifier"

    graph = StateGraph(MainRagState)
    graph.add_node("planner", node_planner)
    graph.add_node("retrieve", node_retrieve)
    graph.add_node("adaptive_filter", node_adaptive_filter)
    graph.add_node("analyst", node_analyst)
    graph.add_node("reviewer", node_reviewer)
    graph.add_node("verifier", node_verifier)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "retrieve")
    graph.add_edge("retrieve", "adaptive_filter")
    graph.add_edge("adaptive_filter", "analyst")
    graph.add_conditional_edges(
        "analyst",
        route_after_analyst,
        {"reviewer": "reviewer", "verifier": "verifier", END: END},
    )
    graph.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {"planner": "planner", "verifier": "verifier"},
    )
    graph.add_edge("verifier", END)
    return graph.compile()


def run_main_rag(
    question: str,
    policy_text: str,
    retriever: HybridRetriever,
    llm: DeepSeekClient,
    settings: Settings,
    pipeline_mode: PipelineMode = "E2",
    alpha: float | None = None,
) -> dict[str, Any]:
    """Execute MAIN-RAG (E2) or one of its ablations (E2a, E2b, E2-NoAmend)."""
    t0 = time.perf_counter()
    compiled = build_main_rag_graph(retriever=retriever, llm=llm, settings=settings)

    initial_state: MainRagState = {
        "question": question,
        "policy_text": policy_text,
        "pipeline_mode": pipeline_mode,
        "iteration_count": 0,
        "max_iterations": settings.main_rag.max_iterations,
        "enable_amendment_linking": pipeline_mode != "E2-NoAmend",
        "enable_adaptive_filter": pipeline_mode != "E2a",
        "enable_reviewer": pipeline_mode in ("E2", "E2-NoAmend"),
        "enable_verifier": pipeline_mode != "E2a",
        "alpha": settings.main_rag.alpha if alpha is None else alpha,
        "raw_passages": [],
        "trace_events": [],
        "metrics_log": [],
    }

    final_state = compiled.invoke(initial_state)
    wall_s = time.perf_counter() - t0

    return {
        "pipeline": pipeline_mode,
        "result": final_state.get("verified_report", {}),
        "filter_stats": final_state.get("filter_stats", {}),
        "kept_chunks": [p.chunk.chunk_id for p in (final_state.get("filtered_passages") or [])],
        "dropped_chunks": [p.chunk.chunk_id for p in (final_state.get("dropped_passages") or [])],
        "trace_events": final_state.get("trace_events", []),
        "metrics": _aggregate_metrics(final_state.get("metrics_log") or [], wall_s),
        "disclaimer": settings.app.disclaimer,
    }
