from __future__ import annotations

import html
import json
import re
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
    page_title="LEXBD-MAIN-RAG | Bangladesh Labor Law Compliance",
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

DOC_DISPLAY_NAMES: dict[str, str] = {
    "ALL": "All Laws",
    "BLA_2006_UPTO_2018": "Bangladesh Labour Act, 2006 (up to 2018)",
    "BLR_2015": "Bangladesh Labour Rules, 2015",
    "BLA_AMEND_2026": "Bangladesh Labour (Amendment) Act, 2026",
}

PIPELINE_DISPLAY_NAMES: dict[str, str] = {
    "E1": "E1 — Baseline RAG",
    "E2": "E2 — Full MAIN-RAG",
    "E2a": "E2a — Hybrid + 2026 Linker",
    "E2b": "E2b — Filter + Verifier",
    "E2-NoAmend": "E2-NoAmend — No 2026 Linker",
}

PIPELINE_DESCRIPTIONS: dict[str, str] = {
    "E2": "All 4 Agents (Planner, Analyst, Critical Reviewer loop, Verifier) + Hybrid RRF + 2026 Amendment Linker + logprobs Adaptive Filter + Quote Guardrail.",
    "E1": "Conventional single-agent RAG baseline: dense-only top-5 retrieval (BAAI/bge-m3) with 1 LLM call and no 2026 linker or verification.",
    "E2a": "Agent 1 (Planner) + Hybrid BM25/Dense (RRF) + 2026 Amendment Linker + Agent 2 (Analyst). No adaptive filter, reviewer, or verifier.",
    "E2b": "Hybrid (RRF) + 2026 Linker + MAIN-RAG Adaptive Filter + Agent 2 (Analyst) + Agent 4 (Verifier & Quote Guardrail). No Agent 3 reviewer loop.",
    "E2-NoAmend": "Full 4-agent cyclic MAIN-RAG with Adaptive Filter and Quote Guardrail, but with the deterministic 2026 Amendment Linker disabled.",
}

PRESET_CASES: dict[str, dict[str, str]] = {
    "Custom Input": {"question": "", "policy": ""},
    "Maternity Leave (16 wks vs 2026 Amendment Act 120 days)": {
        "question": "Does our 16-week maternity leave policy comply with current Bangladesh labor law including the Bangladesh Labour (Amendment) Act, 2026?",
        "policy": (
            "Section 4.2 Maternity Leave: Female employees who have completed at least 6 months of continuous "
            "service are entitled to 16 weeks (112 days) of paid maternity leave — 8 weeks before and 8 weeks "
            "after delivery."
        ),
    },
    "Overtime Hours & Wage Rate": {
        "question": "Is our overtime cap of 12 hours per week paid at 1.5x basic wage compliant with the Bangladesh Labour Act, 2006?",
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


_CHUNK_ID_RE = re.compile(r"\b(?:BLA_2006|BLR_2015|ACT_2026)_[A-Za-z0-9_]+\b")


def _format_chunk_label(cid: str, chunks_by_id: dict[str, LegalChunk]) -> str:
    """Format a chunk as: Full Law Name — Section/Rule X, Clause Y: Title · Ref: CHUNK_ID."""
    ch = chunks_by_id.get(cid)
    if not ch:
        return cid
    unit = "Rule" if ch.chunk_type == "rule" else "Section"
    base_unit = f"{unit} {ch.section_number}"
    sub = (ch.subsection or "").strip()
    clause_part = f", {sub}" if sub else ""
    raw_title = (ch.section_title or "").strip()
    title = (
        f": {raw_title}"
        if raw_title and raw_title.lower() != base_unit.lower()
        else ""
    )
    return f"{ch.act_name} — {base_unit}{clause_part}{title} · Ref: {cid}"


_ABBREV_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bBLA_2006_UPTO_2018\b"), "Bangladesh Labour Act, 2006 (up to 2018)"),
    (re.compile(r"\bBLR_2015\b"), "Bangladesh Labour Rules, 2015"),
    (re.compile(r"\bBLA_AMEND_2026\b"), "Bangladesh Labour (Amendment) Act, 2026"),
    (re.compile(r"\bBLA\s+2006\b"), "Bangladesh Labour Act, 2006"),
    (re.compile(r"\bBLR\s+2015\b"), "Bangladesh Labour Rules, 2015"),
    (re.compile(r"\bAct\s+2026\b"), "Bangladesh Labour (Amendment) Act, 2026"),
    (re.compile(r"\bBLA\s+Sec\."), "Bangladesh Labour Act, 2006 Sec."),
]


def _humanize_text(text: str, chunks_by_id: dict[str, LegalChunk]) -> str:
    """Replace any raw internal chunk IDs and law abbreviations with actual full law names."""
    if not text:
        return text
    out = _CHUNK_ID_RE.sub(lambda m: _format_chunk_label(m.group(0), chunks_by_id), text)
    for pattern, full_name in _ABBREV_REPLACEMENTS:
        out = pattern.sub(full_name, out)
    return out


_SEC_NUM_RE = re.compile(r"(?:Section|Rule|Sec\.)\s*(\d+[A-Za-z]?)", re.IGNORECASE)

_CITE_TOOLTIP_CSS = """
<style>
.cite-wrap { display: flex; flex-wrap: wrap; gap: 8px; margin: 6px 0 12px 0; }
.cite-pill {
    position: relative;
    display: inline-block;
    background: #f1f5f9;
    color: #0f172a;
    border: 1px solid #cbd5e1;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: help;
}
.cite-pill:hover { background: #e2e8f0; border-color: #64748b; }
.cite-pill .cite-tooltip {
    visibility: hidden;
    opacity: 0;
    position: absolute;
    z-index: 9999;
    top: calc(100% + 8px);
    left: 0;
    width: 460px;
    max-width: 85vw;
    max-height: 320px;
    overflow-y: auto;
    background: #0f172a;
    color: #f8fafc;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 12px 14px;
    box-shadow: 0 12px 28px rgba(0,0,0,0.28);
    font-weight: 400;
    font-size: 0.83rem;
    line-height: 1.45;
    transition: opacity 0.15s ease;
    pointer-events: auto;
}
.cite-pill:hover .cite-tooltip { visibility: visible; opacity: 1; }
.cite-tooltip-src { color: #93c5fd; font-weight: 600; font-size: 0.78rem; margin-top: 6px; }
.cite-tooltip-src:first-child { margin-top: 0; }
.cite-tooltip-q { margin: 3px 0 8px 0; padding-left: 8px; border-left: 2px solid #60a5fa; color: #e2e8f0; }
</style>
"""


def _match_quotes_for_citation(
    citation_text: str,
    quotes: list[Any],
    chunks_by_id: dict[str, LegalChunk],
) -> list[tuple[str, str]]:
    """Find supporting quotes belonging to any section/rule referenced in `citation_text`."""
    nums = {m.upper() for m in _SEC_NUM_RE.findall(citation_text)}
    matched: list[tuple[str, str]] = []
    if not nums:
        return matched
    for q in quotes:
        if not isinstance(q, dict):
            continue
        cid = str(q.get("chunk_id", ""))
        ch = chunks_by_id.get(cid)
        if ch and ch.section_number.upper() in nums:
            matched.append(
                (
                    _format_chunk_label(cid, chunks_by_id),
                    _humanize_text(str(q.get("quote", "")).strip(), chunks_by_id),
                )
            )
    return matched


def _render_cited_sections_with_hover(
    cited: list[Any],
    quotes: list[Any],
    chunks_by_id: dict[str, LegalChunk],
) -> None:
    st.markdown(_CITE_TOOLTIP_CSS, unsafe_allow_html=True)
    pills_html: list[str] = ['<div class="cite-wrap">']
    for s in cited:
        label = _humanize_text(str(s), chunks_by_id)
        matched = _match_quotes_for_citation(label, quotes, chunks_by_id)
        if matched:
            body_parts = []
            for src, q_text in matched:
                body_parts.append(
                    f'<div class="cite-tooltip-src">{html.escape(src)}</div>'
                    f'<div class="cite-tooltip-q">&ldquo;{html.escape(q_text)}&rdquo;</div>'
                )
            tooltip_inner = "".join(body_parts)
        else:
            tooltip_inner = '<div class="cite-tooltip-src">No direct supporting quote linked to this section.</div>'
        pills_html.append(
            f'<span class="cite-pill">{html.escape(label)}'
            f'<span class="cite-tooltip">{tooltip_inner}</span></span>'
        )
    pills_html.append("</div>")
    st.markdown("**Cited Sections** *(hover any section to preview its supporting quotes)*:", unsafe_allow_html=False)
    st.markdown("".join(pills_html), unsafe_allow_html=True)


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
        if isinstance(q, dict):
            q_text = q.get("quote", "")
            q_cid = q.get("chunk_id", "")
            lines.append(f"> \"{q_text}\"")
            if q_cid:
                lines.append(f"> — *{q_cid}*")
            lines.append("")
        else:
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
    st.write(_humanize_text(str(res.get("summary", "No summary returned.")), chunks_by_id))

    # 2026 Amendment Impact Callout
    amend_impact = res.get("amendment_2026_impact")
    if amend_impact:
        st.info(f"**2026 Amendment Act Impact:** {_humanize_text(str(amend_impact), chunks_by_id)}")

    remediation = res.get("remediation") or res.get("recommendations")
    if remediation:
        st.markdown("#### Recommended Remediation")
        if isinstance(remediation, list):
            for item in remediation:
                st.markdown(f"- {_humanize_text(str(item), chunks_by_id)}")
        else:
            st.write(_humanize_text(str(remediation), chunks_by_id))

    limitations = res.get("limitations")
    if limitations:
        st.caption(f"Limitations / Caveats: {_humanize_text(str(limitations), chunks_by_id)}")

    # Evidence & Citation Cards
    st.markdown("#### Evidence & Statutory Citations")
    cited = res.get("cited_sections") or []
    quotes = res.get("supporting_quotes") or []
    if cited:
        _render_cited_sections_with_hover(cited, quotes, chunks_by_id)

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
                    with st.expander(f"Authoritative Bangla Text — {_format_chunk_label(ch.chunk_id, chunks_by_id)} (Bangladesh Labour Act, 2006 Sec. 354)", expanded=False):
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
                readable_dropped = [_format_chunk_label(cid, chunks_by_id) for cid in dropped]
                st.caption(f"Dropped passages ({len(dropped)}): " + " | ".join(readable_dropped))
            if trace:
                st.markdown("**LangGraph Execution Timeline:**")
                for i, ev in enumerate(trace, start=1):
                    ev_display = dict(ev)
                    agent_out = ev_display.pop("agent_output", None)
                    if "chunk_ids" in ev_display and isinstance(ev_display["chunk_ids"], list):
                        ev_display["passages"] = [
                            _format_chunk_label(cid, chunks_by_id) for cid in ev_display.pop("chunk_ids")
                        ]
                    st.markdown(f"**{i}. `{ev_display.get('node', 'step')}`**")
                    st.json(ev_display, expanded=1)
                    if agent_out is not None:
                        st.caption(f"Full `{ev_display.get('node', 'agent')}` output:")
                        st.json(agent_out, expanded=2)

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
    st.title("⚖️ LEXBD-MAIN-RAG — Bangladesh Labor Law Compliance Analyzer")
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
            options=list(PIPELINE_DISPLAY_NAMES.keys()),
            index=1,
            format_func=lambda k: PIPELINE_DISPLAY_NAMES[k],
            help="\n\n".join(f"**{k}:** {v}" for k, v in PIPELINE_DESCRIPTIONS.items()),
        )
        st.caption(PIPELINE_DESCRIPTIONS[pipeline_mode])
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
            "Show Authoritative Bangla Excerpts (Bangladesh Labour (Amendment) Act, 2026)",
            value=True,
            help="Per Bangladesh Labour Act, 2006 Section 354, the Bangla text prevails in case of conflict.",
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

        with st.expander("📖 Agents Quick Guide", expanded=False):
            st.markdown(
                f"**Agent 1 — Query Planner** (`{settings.llm.model_for('query_planner')}`)\n"
                "Decomposes the question & policy clause into statutory sub-queries.\n\n"
                f"**MAIN-RAG Adaptive Filter** (`{settings.llm.model_for('adaptive_filter')}`)\n"
                "Scores passages via `logprobs` (`τ_q = μ_q - α·σ_q`) to prune noise.\n\n"
                f"**Agent 2 — Compliance Analyst** (`{settings.llm.model_for('compliance_analyst')}`)\n"
                "Drafts gap analysis, status, and statutory citations.\n\n"
                f"**Agent 3 — Critical Reviewer** (`{settings.llm.model_for('critical_reviewer')}`)\n"
                "Audits the draft for missed provisos/2026 amendments and triggers re-retrieval.\n\n"
                f"**Agent 4 — Evidence Verifier** (`{settings.llm.model_for('evidence_verifier')}`)\n"
                "Produces final verdict + programmatic verbatim quote guardrail."
            )

    # ── Main Tabs ──
    tab_check, tab_audit, tab_lookup, tab_docs = st.tabs(
        [
            "🔍 Targeted Compliance Check",
            "📄 Full Policy PDF Audit",
            "📚 Statutory Lookup",
            "📖 System Docs & Agents",
        ]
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
            "Company HR Policy Clause (optional — leave blank for general Bangladesh labor law Q&A)",
            value=preset["policy"],
            height=140,
            placeholder="Optional: paste a company HR policy clause to audit, or leave blank to ask a general labor law question...",
        )

        if st.button("Run Compliance Analysis", type="primary", use_container_width=True):
            if not question.strip():
                st.error("Please enter a compliance or labor law question.")
            else:
                effective_policy = (
                    policy_text.strip()
                    if policy_text.strip()
                    else "(No specific company policy clause provided — answer as a general Bangladesh labor law question grounded in the Bangladesh Labour Act, 2006, Bangladesh Labour Rules, 2015, and Bangladesh Labour (Amendment) Act, 2026.)"
                )
                try:
                    llm = _get_llm(settings)
                except Exception as exc:
                    st.error(f"LLM initialization failed (check DEEPSEEK_API_KEY in .env): {exc}")
                    st.stop()

                if compare_e1_e2:
                    col_l, col_r = st.columns(2)
                    with col_l:
                        with st.spinner("Running E1 (Baseline RAG)..."):
                            out_e1 = _run_pipeline("E1", question, effective_policy, retriever, llm, settings, alpha)
                        _render_single_result(out_e1, chunks_by_id, show_bangla, question, effective_policy, "cmp_e1")
                    with col_r:
                        with st.spinner("Running E2 (Full MAIN-RAG)..."):
                            out_e2 = _run_pipeline("E2", question, effective_policy, retriever, llm, settings, alpha)
                        _render_single_result(out_e2, chunks_by_id, show_bangla, question, effective_policy, "cmp_e2")
                else:
                    with st.spinner(f"Running {pipeline_mode} compliance analysis..."):
                        out = _run_pipeline(pipeline_mode, question, effective_policy, retriever, llm, settings, alpha)
                    _render_single_result(out, chunks_by_id, show_bangla, question, effective_policy, "single")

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
                    q = f"Assess whether this {cl.domain} policy clause complies with Bangladesh labor law (Bangladesh Labour Act, 2006, Bangladesh Labour Rules, 2015, and Bangladesh Labour (Amendment) Act, 2026)."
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
        st.markdown(
            "Search directly across the **Bangladesh Labour Act, 2006 (up to 2018)**, "
            "**Bangladesh Labour Rules, 2015**, and **Bangladesh Labour (Amendment) Act, 2026**."
        )
        lc1, lc2, lc3 = st.columns([3, 2, 1])
        lookup_query = lc1.text_input(
            "Statutory Search Query",
            placeholder="e.g., maternity leave 120 days, overtime 48 hours, trade union 20 workers...",
        )
        doc_filter = lc2.selectbox(
            "Filter by Law",
            options=list(DOC_DISPLAY_NAMES.keys()),
            format_func=lambda k: DOC_DISPLAY_NAMES[k],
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
                    with st.expander(f"Authoritative Bangla Text — {_format_chunk_label(ch.chunk_id, chunks_by_id)}"):
                        st.write(ch.text_bn)
                st.divider()

    # ── Tab 4: System Docs & Agents ──
    with tab_docs:
        st.header("System Architecture & Agent Documentation")
        st.markdown(
            "**LEXBD-MAIN-RAG** is a Multi-Agent Filtering Retrieval-Augmented Generation (MAIN-RAG) "
            "system for evidence-based compliance analysis against **Bangladesh Labor Law**."
        )

        st.subheader("1. Multi-Agent Pipeline & Active Models")
        agent_docs = [
            {
                "Stage": "Agent 1 — Query Planner",
                "Active Model": settings.llm.model_for("query_planner"),
                "Role": "Decomposes the user question and HR policy clause into focused statutory sub-queries and legal domains. On re-retrieval loops, incorporates Agent 3's follow-up queries.",
            },
            {
                "Stage": "Hybrid Retriever + 2026 Linker",
                "Active Model": f"{settings.embeddings.model_name} + BM25 (RRF)",
                "Role": "Fuses bilingual English/Bangla BM25 and dense ChromaDB search via Reciprocal Rank Fusion (k=60), then deterministically attaches linked 2026 Amendment Act sections and flags conflicting BLR 2015 rules.",
            },
            {
                "Stage": "MAIN-RAG Adaptive Filter (Judge)",
                "Active Model": settings.llm.model_for("adaptive_filter"),
                "Role": f"Scores candidate passages in parallel using DeepSeek logprobs (log P(Yes) - log P(No)) with dynamic threshold τ_q = μ_q - α·σ_q (current α={alpha:.1f}) and automatic 1–5 rubric fallback, pruning noisy passages while preserving linked 2026 amendments.",
            },
            {
                "Stage": "Agent 2 — Compliance Analyst",
                "Active Model": settings.llm.model_for("compliance_analyst"),
                "Role": "Evaluates the HR policy clause against the filtered statutory passages to draft an initial compliance status, severity, gap analysis, and cited sections.",
            },
            {
                "Stage": "Agent 3 — Critical Reviewer",
                "Active Model": settings.llm.model_for("critical_reviewer"),
                "Role": f"Adversarial judge that audits Agent 2's draft for missed provisos, overlooked 2026 amendments, or weak reasoning. Can trigger up to {settings.main_rag.max_iterations} targeted re-retrieval loops back to Agent 1.",
            },
            {
                "Stage": "Agent 4 — Evidence Verifier",
                "Active Model": settings.llm.model_for("evidence_verifier"),
                "Role": "Synthesizes the final compliance report and runs a deterministic programmatic guardrail checking every cited chunk ID and verbatim supporting quote against the retrieved statutory text.",
            },
        ]
        for item in agent_docs:
            st.markdown(
                f"**{item['Stage']}** · Model: `{item['Active Model']}`  \n"
                f"{item['Role']}"
            )
            st.divider()

        st.subheader("2. Pipelines & Ablation Variants")
        for k in PIPELINE_DISPLAY_NAMES:
            st.markdown(f"- **{PIPELINE_DISPLAY_NAMES[k]}:** {PIPELINE_DESCRIPTIONS[k]}")

        st.subheader("3. Indexed Legal Corpus")
        c1, c2, c3 = st.columns(3)
        c1.info(
            "**Bangladesh Labour Act, 2006 (up to 2018)**\n\n"
            "320 statutory sections — primary labor law baseline."
        )
        c2.info(
            "**Bangladesh Labour Rules, 2015**\n\n"
            "356 rules, 7 schedules, and 81 form stubs (14 rules auto-flagged as conflicting with 2026 amendments)."
        )
        c3.info(
            "**Bangladesh Labour (Amendment) Act, 2026**\n\n"
            "Act No. 43 of 2026 — 58 Bangla sections extracted via EasyOCR + cached English translation. "
            "49 BLA 2006 sections deterministically linked. Per Section 354, Bangla text prevails."
        )

        st.subheader("4. 48-Case Benchmark Summary")
        bench_rows = [
            {"Pipeline": "E1 (Baseline)", "Status Acc": "0.5625", "Macro-F1": "0.4522", "Keyword Recall": "0.6719", "Section F1": "0.5403", "Recall@5": "0.6580", "2026 Amend Recall": "0.2174", "Quote Match": "—"},
            {"Pipeline": "E2a (chat)", "Status Acc": "0.7708", "Macro-F1": "0.5723", "Keyword Recall": "0.7076", "Section F1": "0.5720", "Recall@5": "0.7222", "2026 Amend Recall": "0.9565", "Quote Match": "—"},
            {"Pipeline": "E2b (chat)", "Status Acc": "0.6875", "Macro-F1": "0.4751", "Keyword Recall": "0.7882", "Section F1": "0.6609", "Recall@5": "0.7865", "2026 Amend Recall": "0.9565", "Quote Match": "0.9251"},
            {"Pipeline": "E2 (chat)", "Status Acc": "0.6875", "Macro-F1": "0.5230", "Keyword Recall": "0.7736", "Section F1": "0.6483", "Recall@5": "0.7760", "2026 Amend Recall": "0.9130", "Quote Match": "0.9385"},
            {"Pipeline": "E2 (A3: v4-pro)", "Status Acc": "0.7292", "Macro-F1": "0.5212", "Keyword Recall": "0.8090", "Section F1": "0.6617", "Recall@5": "0.7969", "2026 Amend Recall": "0.9565", "Quote Match": "0.8994"},
        ]
        st.dataframe(bench_rows, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
