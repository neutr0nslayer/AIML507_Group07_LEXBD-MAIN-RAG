from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import Settings, get_settings
from src.llm.client import DeepSeekClient
from src.pipelines.baseline_rag import run_baseline_e1
from src.pipelines.main_rag_graph import PipelineMode, run_main_rag
from src.pipelines.policy_processor import extract_policy_clauses_from_pdf
from src.retrieval.hybrid_retriever import HybridRetriever
from src.schemas import LegalChunk, PolicyClause

st.set_page_config(
    page_title="BD-L-MAIN-RAG | Bangladesh Labor Law Compliance",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

STATUS_STYLES: dict[str, tuple[str, str]] = {
    "COMPLIANT": ("#15803d", "#dcfce7"),
    "NON_COMPLIANT": ("#b91c1c", "#fee2e2"),
    "PARTIALLY_COMPLIANT": ("#b45309", "#fef3c7"),
    "AMBIGUOUS_POLICY": ("#6d28d9", "#ede9fe"),
    "INSUFFICIENT_EVIDENCE": ("#475569", "#f1f5f9"),
}

PRESET_CASES: dict[str, dict[str, str]] = {
    "Custom Input": {"question": "", "policy": ""},
    "Maternity Leave (16 wks vs 2026 Act 120 days)": {
        "question": "Does our 16-week maternity leave policy comply with current Bangladesh labor law including the 2026 Amendment Act?",
        "policy": (
            "Section 4.2 Maternity Leave: Female employees who have completed at least 6 months of continuous "
            "service are entitled to 16 weeks (112 days) of paid maternity leave — 8 weeks before and 8 weeks "
            "after delivery."
        ),
    },
    "Overtime Hours & Wage Rate": {
        "question": "Is our overtime cap of 12 hours per week paid at 1.5x basic wage compliant with BLA 2006?",
        "policy": (
            "Section 3.4 Overtime Policy: Workers may be required to work up to 12 hours of overtime per week "
            "during peak production. Overtime is compensated at 1.5 times the employee's basic hourly wage."
        ),
    },
    "Festival Holidays & Compensatory Leave": {
        "question": "Does our 9-day festival holiday policy comply with Bangladesh labor law?",
        "policy": (
            "Section 5.1 Festival Holidays: All permanent employees are granted 9 paid festival holidays per "
            "calendar year. Work on a festival holiday is compensated with 1 day of compensatory leave only."
        ),
    },
    "WPPF (Workers' Profit Participation Fund)": {
        "question": "Is our company exempt from establishing a Workers' Profit Participation Fund (WPPF)?",
        "policy": (
            "Section 7.3 Profit Sharing: As a manufacturing company with paid-up capital of BDT 2 crore, the "
            "company distributes discretionary annual bonuses instead of maintaining a statutory WPPF."
        ),
    },
}


@st.cache_resource(show_spinner="Loading legal corpus indexes (BM25 + BAAI/bge-m3 + 2026 Amendment Map)...")
def load_resources() -> tuple[Settings, HybridRetriever, dict[str, LegalChunk]]:
    settings = get_settings()
    retriever = HybridRetriever.from_disk(settings)
    chunks_by_id = {ch.chunk_id: ch for ch in retriever.bm25.chunks}
    return settings, retriever, chunks_by_id


def _get_llm(settings: Settings) -> DeepSeekClient:
    return DeepSeekClient(settings)


def _status_badge_html(status: str) -> str:
    fg, bg = STATUS_STYLES.get(status, ("#334155", "#e2e8f0"))
    return (
        f'<span style="background:{bg};color:{fg};padding:4px 12px;border-radius:999px;'
        f'font-weight:700;font-size:0.9rem;border:1px solid {fg}33;">{status}</span>'
    )


def _format_report_markdown(
    question: str,
    policy_text: str,
    output: dict[str, Any],
) -> str:
    res = output.get("result", {})
    metrics = output.get("metrics", {})
    lines = [
        "# BD-L-MAIN-RAG Compliance Report",
        "",
        f"- **Pipeline:** `{output.get('pipeline', 'E2')}`",
        f"- **Compliance Status:** `{res.get('compliance_status', 'N/A')}`",
        f"- **Severity:** `{res.get('severity', 'N/A')}`",
        f"- **Confidence:** `{res.get('confidence', 'N/A')}`",
        "",
        "## Question",
        question,
        "",
        "## Policy Clause",
        policy_text,
        "",
        "## Executive Summary",
        res.get("summary", ""),
        "",
        "## 2026 Amendment Act Impact",
        res.get("amendment_2026_impact", "None noted."),
        "",
        "## Cited Statutory Sections",
    ]
    for sec in res.get("cited_sections", []):
        lines.append(f"- {sec}")
    lines.append("")
    lines.append("## Supporting Quotes")
    for q in res.get("supporting_quotes", []):
        lines.append(f"> {q}")
    lines.extend(
        [
            "",
            "## Remediation / Recommendations",
            str(res.get("remediation") or res.get("recommendations") or "None provided."),
            "",
            "## Run Metrics",
            f"- Latency: {metrics.get('wall_latency_seconds', metrics.get('latency_seconds', 0))} s",
            f"- Cost (USD): ${metrics.get('total_estimated_cost_usd', metrics.get('estimated_cost_usd', 0)):.6f}",
            "",
            f"*{output.get('disclaimer', '')}*",
        ]
    )
    return "\n".join(lines)


def _render_single_result(
    output: dict[str, Any],
    chunks_by_id: dict[str, LegalChunk],
    show_bangla: bool,
    question: str,
    policy_text: str,
    key_prefix: str = "main",
) -> None:
    res = output.get("result", {})
    metrics = output.get("metrics", {})
    pipeline = output.get("pipeline", "E2")

    status = str(res.get("compliance_status", "INSUFFICIENT_EVIDENCE"))
    severity = str(res.get("severity", "N/A"))
    confidence = res.get("confidence")
    guardrail = res.get("programmatic_verification") or {}

    st.markdown(f"### Result — `{pipeline}`", unsafe_allow_html=False)
    st.markdown(_status_badge_html(status), unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Severity", severity)
    c2.metric("Confidence", f"{confidence:.2f}" if isinstance(confidence, (int, float)) else str(confidence or "—"))
    latency = metrics.get("wall_latency_seconds", metrics.get("latency_seconds", 0.0))
    c3.metric("Latency", f"{latency:.2f}s")
    cost = metrics.get("total_estimated_cost_usd", metrics.get("estimated_cost_usd", 0.0))
    c4.metric("Est. Cost", f"${cost:.5f}")

    # Programmatic citation/quote guardrail badge
    if guardrail:
        passed = guardrail.get("passed", False)
        qmr = guardrail.get("quote_match_rate", 0.0)
        if passed:
            st.success(f"Citation & Quote Guardrail: **PASSED** (Verbatim quote match rate: {qmr:.0%})")
        else:
            st.warning(
                f"Citation & Quote Guardrail: **FLAGGED** (Quote match rate: {qmr:.0%}) — "
                f"issues: {guardrail.get('issues', [])}"
            )

    st.markdown("#### Compliance Assessment")
    st.write(res.get("summary", "No summary returned."))

    # 2026 Amendment Impact Callout
    amend_impact = res.get("amendment_2026_impact")
    if amend_impact:
        st.info(f"**2026 Amendment Act Impact:** {amend_impact}")

    remediation = res.get("remediation") or res.get("recommendations")
    if remediation:
        st.markdown("#### Recommended Remediation")
        if isinstance(remediation, list):
            for item in remediation:
                st.markdown(f"- {item}")
        else:
            st.write(remediation)

    limitations = res.get("limitations")
    if limitations:
        st.caption(f"Limitations / Caveats: {limitations}")

    # Evidence & Citation Cards
    st.markdown("#### Evidence & Statutory Citations")
    cited = res.get("cited_sections") or []
    quotes = res.get("supporting_quotes") or []
    if cited:
        st.markdown("**Cited Sections:** " + " · ".join(f"`{s}`" for s in cited))
    if quotes:
        for q in quotes:
            st.markdown(f"> {q}")

    chunk_ids = output.get("kept_chunks") or output.get("retrieved_chunks") or []
    if chunk_ids:
        with st.expander(f"Inspect {len(chunk_ids)} Retrieved / Kept Statutory Passages", expanded=False):
            for cid in chunk_ids:
                ch = chunks_by_id.get(cid)
                if not ch:
                    st.text(f"- {cid}")
                    continue
                header = f"**{ch.act_name}** — Sec/Rule `{ch.section_number}` ({ch.section_title}) · pp. {ch.page_start}-{ch.page_end}"
                badges = []
                if ch.doc_id == "BLA_AMEND_2026":
                    badges.append("`2026_AMENDMENT`")
                if ch.amended_by:
                    badges.append("`AMENDED_BY_2026`")
                if ch.conflicts_with_2026:
                    badges.append("`CONFLICTS_WITH_2026`")
                st.markdown(header + (" " + " ".join(badges) if badges else ""))
                st.write(ch.text_en or "(No English text)")
                if show_bangla and ch.text_bn:
                    with st.expander(f"Authoritative Bangla Text ({ch.chunk_id}) — BLA Sec. 354", expanded=False):
                        st.write(ch.text_bn)
                st.divider()

    # Live Agent Reasoning Trace (MAIN-RAG pipelines)
    trace = output.get("trace_events") or []
    filter_stats = output.get("filter_stats") or {}
    if trace or filter_stats:
        with st.expander("Agent Reasoning Trace & Adaptive Filter Telemetry", expanded=False):
            if filter_stats:
                st.markdown("**MAIN-RAG Adaptive Filter (`logprobs` thresholding):**")
                st.json(filter_stats)
            dropped = output.get("dropped_chunks") or []
            if dropped:
                st.caption(f"Dropped chunks ({len(dropped)}): {', '.join(dropped)}")
            if trace:
                st.markdown("**LangGraph Execution Timeline:**")
                for i, ev in enumerate(trace, start=1):
                    st.markdown(f"**{i}. `{ev.get('node', 'step')}`**")
                    st.json(ev)

    # Export buttons
    dl1, dl2 = st.columns(2)
    md_report = _format_report_markdown(question, policy_text, output)
    dl1.download_button(
        label="Download Markdown Report",
        data=md_report,
        file_name=f"compliance_report_{pipeline.lower()}.md",
        mime="text/markdown",
        key=f"{key_prefix}_dl_md",
    )
    dl2.download_button(
        label="Download JSON Report",
        data=json.dumps(output, indent=2, ensure_ascii=False, default=str),
        file_name=f"compliance_report_{pipeline.lower()}.json",
        mime="application/json",
        key=f"{key_prefix}_dl_json",
    )


def _run_pipeline(
    pipeline_mode: str,
    question: str,
    policy_text: str,
    retriever: HybridRetriever,
    llm: DeepSeekClient,
    settings: Settings,
    alpha: float,
) -> dict[str, Any]:
    if pipeline_mode == "E1":
        return run_baseline_e1(
            question=question,
            policy_text=policy_text,
            retriever=retriever,
            llm=llm,
            settings=settings,
        )
    return run_main_rag(
        question=question,
        policy_text=policy_text,
        retriever=retriever,
        llm=llm,
        settings=settings,
        pipeline_mode=pipeline_mode,  # type: ignore[arg-type]
        alpha=alpha,
    )


def main() -> None:
    st.title("⚖️ BD-L-MAIN-RAG — Bangladesh Labor Law Compliance Analyzer")
    st.caption(
        "Multi-Agent Filtering RAG (MAIN-RAG) grounded in the Bangladesh Labour Act 2006 (upto 2018), "
        "Bangladesh Labour Rules 2015, and Bangladesh Labour (Amendment) Act 2026."
    )

    try:
        settings, retriever, chunks_by_id = load_resources()
    except Exception as exc:
        st.error(f"Failed to load legal corpus indexes: {exc}")
        st.stop()

    st.warning(settings.app.disclaimer)

    # ── Sidebar Control Panel ──
    with st.sidebar:
        st.header("Control Panel")
        pipeline_mode = st.selectbox(
            "Active Pipeline",
            options=["E2", "E1", "E2a", "E2b", "E2-NoAmend"],
            index=0,
            help=(
                "E2: Full MAIN-RAG (Planner + Hybrid + 2026 Linker + Adaptive Filter + Analyst + Reviewer + Verifier)\n"
                "E1: Dense-only Single-Agent Baseline\n"
                "E2a: Hybrid + 2026 Linker + Analyst (no filter/reviewer/verifier)\n"
                "E2b: Hybrid + 2026 Linker + Filter + Analyst + Verifier (no reviewer loop)\n"
                "E2-NoAmend: Full MAIN-RAG without 2026 Amendment Linker"
            ),
        )
        compare_e1_e2 = st.checkbox(
            "Side-by-Side: Compare E1 vs E2",
            value=False,
            help="Run both Baseline E1 and Full MAIN-RAG E2 on the same input to compare results.",
        )
        alpha = st.slider(
            "Adaptive Filter Threshold (α)",
            min_value=0.0,
            max_value=1.5,
            value=float(settings.main_rag.alpha),
            step=0.1,
            help="Higher α keeps more passages (τ_q = μ_q - α·σ_q); lower α filters more strictly.",
        )
        show_bangla = st.checkbox(
            "Show Authoritative Bangla Excerpts (Act 2026)",
            value=True,
            help="Per BLA Sec. 354, the Bangla text prevails in case of conflict.",
        )

        st.divider()
        st.subheader("System Configuration")
        st.markdown(f"- **Default LLM:** `{settings.llm.model}`")
        overrides = {k: v for k, v in settings.llm.agent_models.items() if v}
        if overrides:
            for role, mdl in overrides.items():
                st.markdown(f"  - `{role}`: `{mdl}`")
        st.markdown(f"- **Embeddings:** `{settings.embeddings.model_name}`")
        st.markdown(f"- **Indexed Chunks:** `{len(chunks_by_id)}`")
        st.markdown(f"- **Max Reviewer Loops:** `{settings.main_rag.max_iterations}`")

    # ── Main Tabs ──
    tab_check, tab_audit, tab_lookup = st.tabs(
        ["🔍 Targeted Compliance Check", "📄 Full Policy PDF Audit", "📚 Statutory Lookup"]
    )

    # ── Tab 1: Targeted Compliance Check ──
    with tab_check:
        preset_name = st.selectbox("Load a Preset Scenario (optional)", list(PRESET_CASES.keys()))
        preset = PRESET_CASES[preset_name]

        question = st.text_input(
            "Compliance Question",
            value=preset["question"],
            placeholder="e.g., Does our maternity leave policy comply with the 2026 Amendment Act?",
        )
        policy_text = st.text_area(
            "Company HR Policy Clause",
            value=preset["policy"],
            height=140,
            placeholder="Paste the company HR policy clause here...",
        )

        if st.button("Run Compliance Analysis", type="primary", use_container_width=True):
            if not question.strip() or not policy_text.strip():
                st.error("Please enter both a compliance question and a company policy clause.")
            else:
                try:
                    llm = _get_llm(settings)
                except Exception as exc:
                    st.error(f"LLM initialization failed (check DEEPSEEK_API_KEY in .env): {exc}")
                    st.stop()

                if compare_e1_e2:
                    col_l, col_r = st.columns(2)
                    with col_l:
                        with st.spinner("Running E1 (Baseline RAG)..."):
                            out_e1 = _run_pipeline("E1", question, policy_text, retriever, llm, settings, alpha)
                        _render_single_result(out_e1, chunks_by_id, show_bangla, question, policy_text, "cmp_e1")
                    with col_r:
                        with st.spinner("Running E2 (Full MAIN-RAG)..."):
                            out_e2 = _run_pipeline("E2", question, policy_text, retriever, llm, settings, alpha)
                        _render_single_result(out_e2, chunks_by_id, show_bangla, question, policy_text, "cmp_e2")
                else:
                    with st.spinner(f"Running {pipeline_mode} compliance analysis..."):
                        out = _run_pipeline(pipeline_mode, question, policy_text, retriever, llm, settings, alpha)
                    _render_single_result(out, chunks_by_id, show_bangla, question, policy_text, "single")

    # ── Tab 2: Full HR Policy PDF Audit ──
    with tab_audit:
        st.markdown("Upload a company HR policy PDF or load one of the built-in sample policies.")
        sample_dir = REPO_ROOT / "data" / "sample_policies"
        sample_files = sorted(sample_dir.glob("*.pdf")) if sample_dir.exists() else []

        src_col1, src_col2 = st.columns(2)
        uploaded_pdf = src_col1.file_uploader("Upload HR Policy PDF", type=["pdf"])
        sample_choice = src_col2.selectbox(
            "Or Load Sample Policy PDF",
            options=["(None)"] + [p.name for p in sample_files],
        )

        clauses: list[PolicyClause] = []
        if uploaded_pdf is not None:
            clauses = extract_policy_clauses_from_pdf(uploaded_pdf.read())
        elif sample_choice != "(None)":
            clauses = extract_policy_clauses_from_pdf(sample_dir / sample_choice)

        if clauses:
            st.success(f"Extracted **{len(clauses)}** policy clauses.")
            rows = [
                {
                    "Clause ID": c.clause_id,
                    "Page": c.page_number,
                    "Domain": c.domain,
                    "Heading": c.heading,
                    "Preview": c.text[:120].replace("\n", " ") + ("..." if len(c.text) > 120 else ""),
                }
                for c in clauses
            ]
            st.dataframe(rows, use_container_width=True, hide_index=True)

            clause_options = {f"{c.clause_id} (p.{c.page_number} · {c.domain}): {c.heading}": c for c in clauses}
            selected_labels = st.multiselect(
                "Select clauses to audit",
                options=list(clause_options.keys()),
                default=list(clause_options.keys())[:2],
            )
            audit_btn = st.button("Audit Selected Clauses", type="primary")
            if audit_btn and selected_labels:
                try:
                    llm = _get_llm(settings)
                except Exception as exc:
                    st.error(f"LLM initialization failed: {exc}")
                    st.stop()

                progress = st.progress(0.0)
                audit_results: list[dict[str, Any]] = []
                for idx, label in enumerate(selected_labels):
                    cl = clause_options[label]
                    q = f"Assess whether this {cl.domain} policy clause complies with Bangladesh labor law (BLA 2006, BLR 2015, and Amendment Act 2026)."
                    out = _run_pipeline(pipeline_mode, q, cl.text, retriever, llm, settings, alpha)
                    audit_results.append({"clause": cl.model_dump(), "output": out})
                    progress.progress((idx + 1) / len(selected_labels))

                summary_rows = [
                    {
                        "Clause": r["clause"]["clause_id"],
                        "Domain": r["clause"]["domain"],
                        "Status": r["output"].get("result", {}).get("compliance_status", "N/A"),
                        "Severity": r["output"].get("result", {}).get("severity", "N/A"),
                        "Summary": r["output"].get("result", {}).get("summary", "")[:140],
                    }
                    for r in audit_results
                ]
                st.markdown("### Audit Summary")
                st.dataframe(summary_rows, use_container_width=True, hide_index=True)

                for i, r in enumerate(audit_results):
                    cl = r["clause"]
                    with st.expander(f"{cl['clause_id']} — {cl['heading']} ({r['output'].get('result', {}).get('compliance_status')})"):
                        _render_single_result(
                            r["output"],
                            chunks_by_id,
                            show_bangla,
                            f"Audit of {cl['heading']}",
                            cl["text"],
                            f"audit_{i}",
                        )

    # ── Tab 3: Statutory Lookup ──
    with tab_lookup:
        st.markdown("Search directly across **BLA 2006 (upto 2018)**, **BLR 2015**, and **Amendment Act 2026**.")
        lc1, lc2, lc3 = st.columns([3, 1, 1])
        lookup_query = lc1.text_input(
            "Statutory Search Query",
            placeholder="e.g., maternity leave 120 days, overtime 48 hours, trade union 20 workers...",
        )
        doc_filter = lc2.selectbox(
            "Filter by Document",
            options=["ALL", "BLA_2006_UPTO_2018", "BLR_2015", "BLA_AMEND_2026"],
        )
        link_2026 = lc3.checkbox("Auto-Link 2026 Amendments", value=True)

        if lookup_query.strip():
            hits = retriever.retrieve(
                lookup_query,
                top_k=10,
                enable_amendment_linking=link_2026,
            )
            if doc_filter != "ALL":
                hits = [h for h in hits if h.chunk.doc_id == doc_filter]

            st.caption(f"Showing {len(hits)} matching statutory passages.")
            for p in hits:
                ch = p.chunk
                tags = " · ".join(f"`{t}`" for t in p.temporal_tags)
                st.markdown(
                    f"**{ch.act_name}** — Sec/Rule `{ch.section_number}` ({ch.section_title}) "
                    f"· RRF `{p.rrf_score:.4f}` {tags}"
                )
                st.write(ch.text_en or "(No English text)")
                if show_bangla and ch.text_bn:
                    with st.expander(f"Authoritative Bangla Text ({ch.chunk_id})"):
                        st.write(ch.text_bn)
                st.divider()


if __name__ == "__main__":
    main()
