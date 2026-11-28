"""
RAMARA Tier 4: Five-Module Streamlit Presentation Workbench.

Dissertation Project:
"DESIGN, IMPLEMENTATION AND EVALUATION OF A RETRIEVAL-AUGMENTED MULTI-AGENT AI
RESEARCH ASSISTANT FOR LITERATURE REVIEW AND EVIDENCE-BASED RESEARCH GAP
IDENTIFICATION: A DESIGN SCIENCE STUDY (RAMARA)"

Five Interactive Modules:
1. Corpus Manager & API Search (arXiv, Semantic Scholar, PDF upload, passage viewer)
2. Multi-Agent Synthesis Studio (live 4-agent LangGraph execution & audit trail)
3. Systematic Review Matrix Viewer (NOUN 7-column table & APA 7th references)
4. Evidence-Based Gap Explorer (taxonomic gap cards with verbatim quote coordinates)
5. Evaluation & Export Dashboard (RAGAS scorecards, 3-system ablation, SciPy stats,
   adversarial fault audit, and one-click MS Word .docx and .csv exporters)
"""

from __future__ import annotations

import io
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from agents_module import (
    ENTAILMENT_THRESHOLD,
    GAP_TAXONOMY,
    NOUN_TABLE_COLUMNS,
    T_MAX,
    run_ramara_pipeline,
)
from evaluation_module import (
    compute_paired_statistics,
    compute_ragas_metrics,
    run_ablation_benchmark,
    run_fault_injection_audit,
)
from hybrid_index_module import (
    ALPHA_LIMITATION,
    CRAG_THRESHOLD_AMBIGUOUS,
    CRAG_THRESHOLD_CORRECT,
    DEFAULT_INDEX_DIR,
    EMBEDDING_MODEL_NAME,
    HybridRetrieverIndex,
)
from ingestion_module import (
    DEFAULT_DB_PATH,
    IMRAD_SECTIONS,
    delete_paper,
    get_corpus_stats,
    ingest_api_record,
    ingest_pdf_bytes,
    init_db,
    list_chunks,
    list_extracted_gaps,
    list_papers,
    search_arxiv,
    search_semantic_scholar,
    seed_quickstart_corpus,
)

try:
    from docx import Document
    from docx.enum.section import WD_ORIENT
    from docx.shared import Inches, Pt
except ImportError:  # pragma: no cover
    Document = None


# ---------------------------------------------------------------------------
# Page Configuration & Academic Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="RAMARA | Multi-Agent AI Research Assistant",
    page_icon=":books:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .ramara-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 60%, #1d4ed8 100%);
        color: #f8fafc;
        padding: 1.4rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .ramara-hero h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #ffffff;
    }
    .ramara-hero p {
        margin: 0;
        font-size: 0.92rem;
        color: #dbeafe;
        line-height: 1.45;
    }
    .badge-row {
        margin-top: 0.75rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .ramara-badge {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .gap-quote {
        background: #f8fafc;
        border-left: 4px solid #1d4ed8;
        padding: 0.75rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.45rem 0;
        color: #0f172a;
        font-size: 0.92rem;
    }
    .audit-step {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 4px solid #0f766e;
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.55rem;
    }
    .audit-step-title {
        font-weight: 700;
        color: #0f172a;
        font-size: 0.92rem;
    }
    .audit-step-meta {
        font-size: 0.80rem;
        color: #475569;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Export Generators (MS Word .docx and CSV)
# ---------------------------------------------------------------------------
def build_matrix_csv_bytes(matrix_rows: List[Dict[str, Any]]) -> bytes:
    """Export the NOUN 7-column Systematic Analysis Review Table as UTF-8 CSV."""
    clean_rows = [
        {col: row.get(col, "") for col in NOUN_TABLE_COLUMNS}
        for row in matrix_rows
    ]
    df = pd.DataFrame(clean_rows, columns=list(NOUN_TABLE_COLUMNS))
    return df.to_csv(index=False).encode("utf-8")


def build_gaps_csv_bytes(gaps: List[Dict[str, Any]]) -> bytes:
    """Export extracted evidence-based research gaps as UTF-8 CSV."""
    rows = []
    for g in gaps:
        spans = g.get("evidence_spans") or []
        coords = "; ".join(
            f"{sp.get('citation', sp.get('paper_id', ''))} [{sp.get('section_type', '')}, p.{sp.get('page_number', 1)}]"
            for sp in spans
        )
        rows.append(
            {
                "Gap ID": g.get("gap_id", ""),
                "Category": g.get("gap_category", ""),
                "Verification Status": g.get("verification_status", ""),
                "Entailment Score": g.get("entailment_score", 0.0),
                "Gap Statement": g.get("gap_statement", ""),
                "Supporting Citations": ", ".join(g.get("supporting_citations") or g.get("supporting_papers") or []),
                "Evidence Coordinates": coords,
            }
        )
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def build_dissertation_docx_bytes(
    state: Dict[str, Any],
    ragas_metrics: Dict[str, float],
    ablation_data: Dict[str, Any] | None = None,
    fault_data: Dict[str, Any] | None = None,
) -> bytes:
    """Generate a structured MS Word (.docx) dissertation synthesis report."""
    if Document is None:
        raise RuntimeError("python-docx is required for MS Word export.")

    doc = Document()
    section = doc.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = Inches(0.6)
    section.right_margin = Inches(0.6)

    title_p = doc.add_heading("RAMARA: Evidence-Based Literature Review & Research Gap Report", level=0)
    title_p.runs[0].font.size = Pt(16)

    doc.add_paragraph(
        "M.Sc. Information Technology Dissertation System Output: "
        "Design, Implementation and Evaluation of a Retrieval-Augmented Multi-Agent AI Research Assistant "
        "for Literature Review and Evidence-Based Research Gap Identification (RAMARA)."
    )
    doc.add_paragraph(
        f"Session ID: {state.get('session_id', 'N/A')} | "
        f"Generated (UTC): {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} | "
        f"Query: {state.get('query', 'N/A')} | Cost Compliance: $0.00 / NGN 0.00 (100% FOSS)"
    )

    # Section 1: Automated RAGAS Scorecard
    doc.add_heading("1. Automated Verification & RAGAS Quality Metrics", level=1)
    m_table = doc.add_table(rows=1, cols=4)
    m_table.style = "Table Grid"
    headers = ["Faithfulness (Eq. 3)", "Answer Relevancy", "Context Precision", "Citation Verification Rate"]
    for idx, h in enumerate(headers):
        m_table.rows[0].cells[idx].text = h
    vals_row = m_table.add_row().cells
    vals_row[0].text = f"{ragas_metrics.get('faithfulness', 0.0):.4f}"
    vals_row[1].text = f"{ragas_metrics.get('answer_relevancy', 0.0):.4f}"
    vals_row[2].text = f"{ragas_metrics.get('context_precision', 0.0):.4f}"
    vals_row[3].text = f"{ragas_metrics.get('citation_verification_rate', 0.0):.4f}"

    # Section 2: NOUN 7-Column Systematic Analysis Review Table
    doc.add_heading("2. NOUN 7-Column Systematic Analysis Review Matrix", level=1)
    matrix_rows = state.get("synthesis_matrix") or []
    if matrix_rows:
        t = doc.add_table(rows=1, cols=len(NOUN_TABLE_COLUMNS))
        t.style = "Table Grid"
        for idx, col in enumerate(NOUN_TABLE_COLUMNS):
            t.rows[0].cells[idx].text = col
        for row in matrix_rows:
            cells = t.add_row().cells
            for idx, col in enumerate(NOUN_TABLE_COLUMNS):
                cells[idx].text = str(row.get(col, ""))
    else:
        doc.add_paragraph("No synthesis rows recorded in this session.")

    # Section 3: Evidence-Based Research Gaps
    doc.add_heading("3. Evidence-Based Research Gap Taxonomy", level=1)
    gaps = state.get("extracted_gaps") or []
    if gaps:
        for gap in gaps:
            doc.add_heading(
                f"{gap.get('gap_category', 'Gap')} Gap "
                f"[{gap.get('verification_status', 'PENDING')} | "
                f"Entailment = {float(gap.get('entailment_score', 0.0)):.4f}]",
                level=2,
            )
            doc.add_paragraph(gap.get("gap_statement", ""))
            for sp in gap.get("evidence_spans") or []:
                doc.add_paragraph(
                    f"Source Coordinate: {sp.get('citation', sp.get('paper_id', ''))} | "
                    f"DOI: {sp.get('doi', 'N/A')} | Section: {sp.get('section_type', '')} | "
                    f"Page: {sp.get('page_number', 1)} | Chunk ID: {sp.get('chunk_id', '')[:12]}\n"
                    f"Verbatim Quote: \"{sp.get('quote', '')}\"",
                    style="List Bullet",
                )
    else:
        doc.add_paragraph("No verified research gaps recorded in this session.")

    # Section 4: Optional Ablation & Fault Injection Summary
    if ablation_data:
        doc.add_heading("4. Three-System Ablation Benchmark Summary (n = 8 Studies)", level=1)
        a_table = doc.add_table(rows=1, cols=5)
        a_table.style = "Table Grid"
        for idx, col in enumerate(
            ["System", "Faithfulness", "Answer Relevancy", "Context Precision", "Citation Verification"]
        ):
            a_table.rows[0].cells[idx].text = col
        for entry in ablation_data.get("summary_table") or []:
            c = a_table.add_row().cells
            c[0].text = entry["system_name"]
            c[1].text = f"{entry['faithfulness_mean']:.4f} +/- {entry['faithfulness_std']:.4f}"
            c[2].text = f"{entry['answer_relevancy_mean']:.4f} +/- {entry['answer_relevancy_std']:.4f}"
            c[3].text = f"{entry['context_precision_mean']:.4f} +/- {entry['context_precision_std']:.4f}"
            c[4].text = f"{entry['citation_verification_rate_mean']:.4f} +/- {entry['citation_verification_rate_std']:.4f}"

    if fault_data:
        doc.add_heading("5. Adversarial Fault-Injection Audit Results", level=1)
        doc.add_paragraph(
            f"Passed: {fault_data['passed_cases']}/{fault_data['total_cases']} | "
            f"Fault Rejection Rate: {fault_data['fault_rejection_rate'] * 100:.1f}% | "
            f"Valid Acceptance Rate: {fault_data['valid_acceptance_rate'] * 100:.1f}%"
        )

    # Section 6: Verified APA 7th Edition References
    doc.add_heading("6. Verified APA 7th Edition References (Generated from SQLite)", level=1)
    for ref in state.get("apa_references") or []:
        doc.add_paragraph(ref.replace("*", ""), style="List Bullet")

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Session Initialization & Sidebar Navigation
# ---------------------------------------------------------------------------
init_db(DEFAULT_DB_PATH)
if "ramara_state" not in st.session_state:
    st.session_state["ramara_state"] = None
if "ramara_ragas" not in st.session_state:
    st.session_state["ramara_ragas"] = None
if "ramara_ablation" not in st.session_state:
    st.session_state["ramara_ablation"] = None
if "ramara_stats" not in st.session_state:
    st.session_state["ramara_stats"] = None
if "ramara_faults" not in st.session_state:
    st.session_state["ramara_faults"] = None
if "arxiv_results" not in st.session_state:
    st.session_state["arxiv_results"] = []
if "s2_results" not in st.session_state:
    st.session_state["s2_results"] = []

stats = get_corpus_stats(DEFAULT_DB_PATH)

with st.sidebar:
    st.markdown("## RAMARA Workbench")
    st.caption("Retrieval-Augmented Multi-Agent AI Research Assistant")
    st.divider()

    active_module = st.radio(
        "Navigation",
        options=[
            "1. Corpus Manager & API Search",
            "2. Multi-Agent Synthesis Studio",
            "3. Systematic Review Matrix Viewer",
            "4. Evidence-Based Gap Explorer",
            "5. Evaluation & Export Dashboard",
        ],
        index=0,
    )

    st.divider()
    st.markdown("### Corpus Telemetry")
    c1, c2 = st.columns(2)
    c1.metric("Papers", stats["paper_count"])
    c2.metric("IMRaD Chunks", stats["chunk_count"])
    st.metric("Verified Gaps in DB", stats["gap_count"])

    if st.button("Seed Verified 8-Study Corpus", width="stretch", type="primary"):
        res = seed_quickstart_corpus(DEFAULT_DB_PATH, reset=False)
        st.success(f"Seeded {res['papers_seeded']} studies ({res['chunks_seeded']} IMRaD chunks).")
        st.rerun()

    st.divider()
    prefer_offline = st.toggle(
        "Ultra-Light CPU Offline Mode",
        value=True,
        help=(
            "When enabled, uses deterministic 384-d embeddings for instant execution on "
            "8 GB RAM consumer laptops (Intel Core m3-7Y30) without network downloads. "
            "Disable to load BAAI/bge-small-en-v1.5 neural weights via ONNX/SentenceTransformers."
        ),
    )

    st.divider()
    st.markdown("### System Compliance")
    st.caption(
        "Cost: $0.00 / NGN 0.00 (100% FOSS)\n"
        f"Embeddings: {EMBEDDING_MODEL_NAME}\n"
        f"Loop Cap: T_max = {T_MAX} | Entailment >= {ENTAILMENT_THRESHOLD}\n"
        f"Host: {platform.system()} ({platform.machine()})"
    )


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="ramara-hero">
        <h1>RAMARA: Retrieval-Augmented Multi-Agent AI Research Assistant</h1>
        <p>
            Design, Implementation and Evaluation of a Retrieval-Augmented Multi-Agent AI Research Assistant
            for Literature Review and Evidence-Based Research Gap Identification: A Design Science Study
        </p>
        <div class="badge-row">
            <span class="ramara-badge">Cost: $0.00 / NGN 0.00 (100% FOSS)</span>
            <span class="ramara-badge">SQLite 3 (FK Cascade) + ChromaDB + BM25</span>
            <span class="ramara-badge">Weighted RRF (alpha=1.25) + CRAG Gating</span>
            <span class="ramara-badge">4-Agent LangGraph + Equation 3 Critic-Verifier</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# MODULE 1: Corpus Manager & API Search
# ---------------------------------------------------------------------------
if active_module == "1. Corpus Manager & API Search":
    st.subheader("Module 1: Corpus Manager, Live Academic APIs & IMRaD PDF Ingestion")

    tab_seed, tab_arxiv, tab_s2, tab_pdf, tab_viewer = st.tabs(
        [
            "Benchmark Corpus",
            "arXiv REST API",
            "Semantic Scholar API",
            "Upload Local PDF",
            "SQLite Papers & Passages",
        ]
    )

    with tab_seed:
        st.markdown(
            "Populate or reset the verified **8-study benchmark corpus (2023-2025, 32 IMRaD section chunks)** "
            "and synchronize the local ChromaDB + BM25Okapi hybrid index."
        )
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if st.button("Seed / Refresh 8-Study Corpus", type="primary", width="stretch"):
                res = seed_quickstart_corpus(DEFAULT_DB_PATH, reset=False)
                st.success(
                    f"Corpus ready: {res['papers_seeded']} papers, {res['chunks_seeded']} IMRaD chunks."
                )
                st.rerun()
        with col_b:
            if st.button("Reset DB & Re-Seed Cleanly", width="stretch"):
                res = seed_quickstart_corpus(DEFAULT_DB_PATH, reset=True)
                st.warning(
                    f"Database reset and re-seeded with {res['papers_seeded']} papers ({res['chunks_seeded']} chunks)."
                )
                st.rerun()
        with col_c:
            if st.button("Rebuild Hybrid Index (Chroma + BM25)", width="stretch"):
                idx = HybridRetrieverIndex(
                    db_path=DEFAULT_DB_PATH,
                    index_dir=DEFAULT_INDEX_DIR,
                    prefer_offline_fallback=prefer_offline,
                )
                info = idx.sync_from_sqlite(force_rebuild=True)
                st.info(
                    f"Synchronized {info['indexed_chunks']} chunks into {info['vector_store']} "
                    f"({info['embedding_backend']})."
                )

        if stats["sections"]:
            st.markdown("#### IMRaD Section Distribution")
            sec_df = pd.DataFrame(
                [{"IMRaD Section": k, "Chunk Count": v} for k, v in stats["sections"].items()]
            )
            st.bar_chart(sec_df.set_index("IMRaD Section"))

    with tab_arxiv:
        st.markdown("Query the public **arXiv REST API** ($0.00 cost, zero API keys required).")
        q_col, n_col = st.columns([4, 1])
        arxiv_query = q_col.text_input(
            "arXiv Search Query",
            value="retrieval augmented generation multi-agent literature review",
            key="arxiv_q",
        )
        arxiv_limit = n_col.number_input("Max Results", min_value=1, max_value=15, value=5, key="arxiv_n")
        if st.button("Search arXiv", type="primary"):
            with st.spinner("Querying arXiv REST API..."):
                res = search_arxiv(arxiv_query, max_results=int(arxiv_limit))
            if res["status"] == "ok":
                st.session_state["arxiv_results"] = res["results"]
                st.success(res["message"])
            else:
                st.error(res["message"])

        for idx, rec in enumerate(st.session_state["arxiv_results"]):
            with st.expander(f"[{rec['published_year']}] {rec['title']}"):
                st.write(f"**Authors:** {', '.join(rec['authors'])}")
                st.write(f"**DOI:** `{rec['doi']}` | **Venue:** {rec['container_title']}")
                st.write(rec["abstract"])
                b1, b2 = st.columns(2)
                if b1.button("Ingest Metadata + Abstract", key=f"arxiv_ing_abs_{idx}"):
                    out = ingest_api_record(rec, db_path=DEFAULT_DB_PATH, download_pdf=False)
                    st.success(f"Ingested paper_id={out['paper_id'][:12]} ({out['chunks_inserted']} chunks).")
                    st.rerun()
                if b2.button("Download PDF & Full IMRaD Parse", key=f"arxiv_ing_pdf_{idx}"):
                    with st.spinner("Downloading PDF and running PyMuPDF IMRaD segmenter..."):
                        out = ingest_api_record(rec, db_path=DEFAULT_DB_PATH, download_pdf=True)
                    st.success(f"Ingested paper_id={out['paper_id'][:12]} ({out['chunks_inserted']} chunks).")
                    st.rerun()

    with tab_s2:
        st.markdown("Query the public **Semantic Scholar Graph API** ($0.00 cost, unauthenticated endpoint).")
        q_col, n_col = st.columns([4, 1])
        s2_query = q_col.text_input(
            "Semantic Scholar Search Query",
            value="corrective retrieval augmented generation citation verification",
            key="s2_q",
        )
        s2_limit = n_col.number_input("Max Results", min_value=1, max_value=15, value=5, key="s2_n")
        if st.button("Search Semantic Scholar", type="primary"):
            with st.spinner("Querying Semantic Scholar Graph API..."):
                res = search_semantic_scholar(s2_query, limit=int(s2_limit))
            if res["status"] == "ok":
                st.session_state["s2_results"] = res["results"]
                st.success(res["message"])
            else:
                st.warning(res["message"])

        for idx, rec in enumerate(st.session_state["s2_results"]):
            with st.expander(f"[{rec['published_year']}] {rec['title']}"):
                st.write(f"**Authors:** {', '.join(rec['authors'])}")
                st.write(f"**DOI:** `{rec['doi']}` | **Venue:** {rec['container_title']}")
                st.write(rec["abstract"] or "No abstract returned by API.")
                if st.button("Ingest Record into SQLite", key=f"s2_ing_{idx}"):
                    out = ingest_api_record(rec, db_path=DEFAULT_DB_PATH, download_pdf=False)
                    st.success(f"Ingested paper_id={out['paper_id'][:12]} ({out['chunks_inserted']} chunks).")
                    st.rerun()

    with tab_pdf:
        st.markdown(
            "Upload an academic PDF. RAMARA runs **PyMuPDF (`fitz`) section-aware IMRaD segmentation**, "
            "regex sanitization (stripping ASCII control chars & prompt-injection tokens), and deterministic SHA-256 hashing."
        )
        uploaded = st.file_uploader("Select PDF Manuscript", type=["pdf"])
        c1, c2 = st.columns(2)
        pdf_title = c1.text_input("Title (optional; auto-extracted from PDF if blank)")
        pdf_authors = c2.text_input("Authors (comma-separated, optional)")
        c3, c4, c5 = st.columns(3)
        pdf_year = c3.number_input("Publication Year", min_value=1990, max_value=2030, value=2025)
        pdf_venue = c4.text_input("Journal / Conference Venue", value="Uploaded Academic Manuscript")
        pdf_doi = c5.text_input("DOI (optional; auto-generated local hash if blank)")

        if uploaded is not None and st.button("Parse IMRaD Sections & Ingest PDF", type="primary"):
            try:
                authors_list = [a.strip() for a in pdf_authors.split(",") if a.strip()] or None
                with st.spinner("Running PyMuPDF IMRaD segmentation and SQLite ingestion..."):
                    res = ingest_pdf_bytes(
                        pdf_bytes=uploaded.getvalue(),
                        filename=uploaded.name,
                        title=pdf_title or None,
                        authors=authors_list,
                        published_year=int(pdf_year),
                        container_title=pdf_venue,
                        doi=pdf_doi or None,
                        db_path=DEFAULT_DB_PATH,
                    )
                st.success(
                    f"Ingested '{res['title']}' | SHA-256 paper_id={res['paper_id'][:16]}... "
                    f"| {res['chunks_inserted']} IMRaD chunks stored."
                )
                st.rerun()
            except Exception as exc:
                st.error(f"PDF ingestion failed: {exc}")

    with tab_viewer:
        papers = list_papers(DEFAULT_DB_PATH)
        st.markdown(f"#### Indexed Papers ({len(papers)})")
        if papers:
            p_df = pd.DataFrame(
                [
                    {
                        "Paper ID": p["paper_id"][:12] + "...",
                        "Year": p["published_year"],
                        "Title": p["title"],
                        "Authors": ", ".join(p["authors"]),
                        "Venue": p["container_title"],
                        "DOI": p["doi"],
                        "Chunks": p["chunk_count"],
                    }
                    for p in papers
                ]
            )
            st.dataframe(p_df, width="stretch", hide_index=True)

            with st.expander("Delete Paper (Tests SQLite PRAGMA foreign_keys = ON CASCADE)"):
                options_map = {f"[{p['published_year']}] {p['title']}": p["paper_id"] for p in papers}
                chosen_label = st.selectbox("Select paper to remove", list(options_map.keys()))
                if st.button("Delete Selected Paper & Cascade Chunks", type="secondary"):
                    deleted = delete_paper(options_map[chosen_label], DEFAULT_DB_PATH)
                    if deleted:
                        st.warning("Paper and all foreign-key linked document chunks deleted via ON DELETE CASCADE.")
                        st.rerun()

            st.markdown("#### Document Passage Table Viewer")
            f1, f2 = st.columns(2)
            paper_filter_opts = {"All Papers": None}
            paper_filter_opts.update({f"[{p['published_year']}] {p['title'][:55]}": p["paper_id"] for p in papers})
            sel_paper = f1.selectbox("Filter by Paper", list(paper_filter_opts.keys()))
            sel_section = f2.selectbox("Filter by IMRaD Section", ["All"] + list(IMRAD_SECTIONS))

            chunks = list_chunks(
                db_path=DEFAULT_DB_PATH,
                paper_id=paper_filter_opts[sel_paper],
                section_type=None if sel_section == "All" else sel_section,
            )
            c_df = pd.DataFrame(
                [
                    {
                        "Chunk ID": c["chunk_id"][:12] + "...",
                        "Paper": c["title"][:45],
                        "Section": c["section_type"],
                        "Page": c["page_number"],
                        "Passage Text": c["chunk_text"],
                    }
                    for c in chunks
                ]
            )
            st.dataframe(c_df, width="stretch", hide_index=True)
        else:
            st.info("No papers indexed yet. Click 'Seed Verified 8-Study Corpus' in the sidebar to begin.")


# ---------------------------------------------------------------------------
# MODULE 2: Multi-Agent Synthesis Studio
# ---------------------------------------------------------------------------
elif active_module == "2. Multi-Agent Synthesis Studio":
    st.subheader("Module 2: Four-Agent LangGraph Multi-Agent Synthesis Studio")
    st.caption(
        f"Executes Agent 1 (Retriever-Indexer: Weighted RRF alpha={ALPHA_LIMITATION} & CRAG Gate "
        f"[CORRECT >= {CRAG_THRESHOLD_CORRECT}, AMBIGUOUS >= {CRAG_THRESHOLD_AMBIGUOUS}]) -> "
        "Agent 2 (Literature Synthesizer) -> Agent 3 (Gap Extractor) -> "
        f"Agent 4 (Critic-Verifier: Eq. 3 Entailment >= {ENTAILMENT_THRESHOLD}, T_max = {T_MAX})."
    )

    if stats["paper_count"] == 0:
        st.warning("The corpus is empty. Seed the 8-study corpus from the sidebar before running synthesis.")

    query = st.text_area(
        "Research Question / Literature Review Prompt",
        value=(
            "What are the methodological, evaluation, empirical, and hardware resource limitations "
            "in retrieval-augmented generation, multi-agent literature review, and automated citation verification systems?"
        ),
        height=90,
    )

    fc1, fc2, fc3, fc4 = st.columns([1, 1, 2, 1])
    year_min = fc1.number_input("Year From", min_value=2000, max_value=2030, value=2023)
    year_max = fc2.number_input("Year To", min_value=2000, max_value=2030, value=2025)
    selected_sections = fc3.multiselect(
        "IMRaD Section Filter (blank = all)",
        options=list(IMRAD_SECTIONS),
        default=[],
    )
    top_k = fc4.slider("Top-K Chunks", min_value=6, max_value=32, value=24)

    if st.button("Execute 4-Agent RAMARA Pipeline", type="primary", width="stretch"):
        if stats["paper_count"] == 0:
            seed_quickstart_corpus(DEFAULT_DB_PATH, reset=False)

        live_container = st.empty()
        live_logs: List[Dict[str, Any]] = []

        def on_agent_step(entry: Dict[str, Any]) -> None:
            live_logs.append(entry)
            with live_container.container():
                for lg in live_logs:
                    st.markdown(
                        f"""
                        <div class="audit-step">
                            <div class="audit-step-title">{lg['agent']} [{lg['status']}]</div>
                            <div class="audit-step-meta">
                                Iteration {lg['iteration']} | {lg['duration_ms']} ms | {lg['timestamp']}
                            </div>
                            <div>{lg['details']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

        with st.status("Running RAMARA Multi-Agent State Machine...", expanded=True) as status_box:
            state = run_ramara_pipeline(
                query=query,
                filters={
                    "year_min": int(year_min),
                    "year_max": int(year_max),
                    "section_types": selected_sections or None,
                    "top_k": int(top_k),
                },
                db_path=DEFAULT_DB_PATH,
                index_dir=DEFAULT_INDEX_DIR,
                max_iterations=T_MAX,
                prefer_offline_fallback=prefer_offline,
                step_callback=on_agent_step,
            )
            ragas = compute_ragas_metrics(state)
            st.session_state["ramara_state"] = state
            st.session_state["ramara_ragas"] = ragas
            status_box.update(
                label=(
                    f"RAMARA Pipeline Completed in {state['metrics']['total_latency_ms']} ms | "
                    f"Faithfulness F = {ragas['faithfulness']:.4f}"
                ),
                state="complete",
            )

    state = st.session_state.get("ramara_state")
    if state:
        st.divider()
        m = state["metrics"]
        crag = state["crag_summary"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Eq. 3 Faithfulness (F)", f"{m['faithfulness']:.4f}")
        k2.metric("Citation Verification", f"{m['citation_verification_rate'] * 100:.1f}%")
        k3.metric("Studies Synthesized", m["studies_synthesized"])
        k4.metric("Verified Gap Clusters", m["gaps_verified"])
        k5.metric("Latency (ms)", f"{m['total_latency_ms']:.1f}")

        st.markdown("#### CRAG Confidence Gating Breakdown (Equation 2)")
        g1, g2, g3 = st.columns(3)
        g1.metric("CORRECT (s_i >= 0.40)", crag.get("CORRECT", 0))
        g2.metric("AMBIGUOUS (0.18 <= s_i < 0.40)", crag.get("AMBIGUOUS", 0))
        g3.metric("INCORRECT (Discarded, s_i < 0.18)", crag.get("INCORRECT", 0))

        with st.expander("Agent Execution Audit Trail", expanded=True):
            audit_df = pd.DataFrame(state.get("audit_logs") or [])
            st.dataframe(audit_df, width="stretch", hide_index=True)

        with st.expander("Inspect Retained Evidence Chunks (Weighted RRF & CRAG Scores)"):
            ret_df = pd.DataFrame(
                [
                    {
                        "Paper": c["title"][:42],
                        "Section": c["section_type"],
                        "alpha": c["alpha"],
                        "r_dense": c["r_dense"],
                        "r_bm25": c["r_bm25"],
                        "RRF Score": c["rrf_score"],
                        "CRAG Conf": c["crag_confidence"],
                        "CRAG Action": c["crag_action"],
                        "Page": c["page_number"],
                        "Refined Text": c["refined_text"][:160] + "...",
                    }
                    for c in state.get("retrieved_chunks") or []
                ]
            )
            st.dataframe(ret_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# MODULE 3: Systematic Review Matrix Viewer
# ---------------------------------------------------------------------------
elif active_module == "3. Systematic Review Matrix Viewer":
    st.subheader("Module 3: NOUN 7-Column Systematic Analysis Review Matrix")
    state = st.session_state.get("ramara_state")

    if not state or not state.get("synthesis_matrix"):
        st.info("No active synthesis session yet. Execute the 4-Agent Pipeline in Module 2 to populate the NOUN matrix.")
    else:
        matrix = state["synthesis_matrix"]
        search_term = st.text_input("Filter matrix rows by author, title, method, or limitation keyword", value="")

        filtered_rows = []
        for row in matrix:
            haystack = " ".join(str(row.get(col, "")) for col in NOUN_TABLE_COLUMNS).lower()
            if not search_term or search_term.lower() in haystack:
                filtered_rows.append(row)

        display_df = pd.DataFrame(
            [{col: r.get(col, "") for col in NOUN_TABLE_COLUMNS} for r in filtered_rows],
            columns=list(NOUN_TABLE_COLUMNS),
        )
        st.dataframe(display_df, width="stretch", hide_index=True, height=440)

        st.download_button(
            label="Download NOUN Review Matrix (.csv)",
            data=build_matrix_csv_bytes(filtered_rows),
            file_name="ramara_noun_systematic_review_matrix.csv",
            mime="text/csv",
        )

        with st.expander("Agent 4 Row-Level Entailment & Grounding Audit"):
            audit_rows = [
                {
                    "S/N": r["S/N"],
                    "Author": r["Author"],
                    "DOI": r.get("_doi", ""),
                    "Entailment Score": r.get("_entailment_score", 0.0),
                    "Verification Status": r.get("_verification_status", "PENDING"),
                    "Pages Cited": ", ".join(str(p) for p in r.get("_page_numbers") or []),
                }
                for r in filtered_rows
            ]
            st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

        st.markdown("#### Verified APA 7th Edition Reference List (Generated Strictly from SQLite)")
        for ref in state.get("apa_references") or []:
            st.markdown(f"- {ref}")


# ---------------------------------------------------------------------------
# MODULE 4: Evidence-Based Gap Explorer
# ---------------------------------------------------------------------------
elif active_module == "4. Evidence-Based Gap Explorer":
    st.subheader("Module 4: Evidence-Based Research Gap Explorer")

    state = st.session_state.get("ramara_state")
    source_choice = st.radio(
        "Gap Data Source",
        options=["Current Synthesis Session", "All Persisted Gaps in SQLite"],
        horizontal=True,
    )

    if source_choice == "Current Synthesis Session" and state:
        gaps = state.get("extracted_gaps") or []
    else:
        gaps = list_extracted_gaps(DEFAULT_DB_PATH)

    if not gaps:
        st.info("No extracted research gaps available yet. Run the Multi-Agent Synthesis Studio in Module 2.")
    else:
        fc1, fc2 = st.columns(2)
        cat_filter = fc1.multiselect(
            "Filter by Gap Taxonomy Category",
            options=list(GAP_TAXONOMY),
            default=list(GAP_TAXONOMY),
        )
        status_filter = fc2.selectbox("Verification Status", ["ALL", "VERIFIED", "REJECTED"])

        visible_gaps = [
            g
            for g in gaps
            if g.get("gap_category") in cat_filter
            and (status_filter == "ALL" or g.get("verification_status") == status_filter)
        ]

        st.caption(f"Displaying {len(visible_gaps)} of {len(gaps)} evidence-based research gap clusters.")

        for g in visible_gaps:
            cat = g.get("gap_category", "Methodological")
            status = g.get("verification_status", "PENDING")
            ent_score = float(g.get("entailment_score", 0.0))
            cites = g.get("supporting_citations") or g.get("supporting_papers") or []
            header = f"[{cat}] {status} | Entailment = {ent_score:.4f} | Sources: {', '.join(cites[:4])}"

            with st.expander(header, expanded=True):
                st.markdown(f"**Gap Statement:** {g.get('gap_statement', '')}")
                st.markdown(f"**Gap ID:** `{g.get('gap_id', '')[:20]}...`")
                spans = g.get("evidence_spans") or []
                if spans:
                    st.markdown("**Verbatim Evidence Spans & Exact Coordinates:**")
                    for sp in spans:
                        st.markdown(
                            f"""
                            <div class="gap-quote">
                                <strong>{sp.get('citation', sp.get('paper_id', ''))}</strong>
                                (DOI: <code>{sp.get('doi', 'N/A')}</code> |
                                Section: <strong>{sp.get('section_type', 'Limitation')}</strong> |
                                Page: <strong>{sp.get('page_number', 1)}</strong> |
                                Chunk: <code>{str(sp.get('chunk_id', ''))[:12]}</code>)<br/>
                                &ldquo;{sp.get('quote', '')}&rdquo;
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

        st.download_button(
            label="Download Extracted Gaps (.csv)",
            data=build_gaps_csv_bytes(visible_gaps),
            file_name="ramara_evidence_based_gaps.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# MODULE 5: Evaluation & Export Dashboard
# ---------------------------------------------------------------------------
elif active_module == "5. Evaluation & Export Dashboard":
    st.subheader("Module 5: Evaluation Benchmarking, Fault-Injection Audit & Dissertation Export")

    state = st.session_state.get("ramara_state")
    ragas = st.session_state.get("ramara_ragas")

    if ragas:
        st.markdown("#### Current Session Automated RAGAS Scorecards")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Faithfulness (Eq. 3)", f"{ragas['faithfulness']:.4f}")
        s2.metric("Answer Relevancy", f"{ragas['answer_relevancy']:.4f}")
        s3.metric("Context Precision", f"{ragas['context_precision']:.4f}")
        s4.metric("Citation Verification Rate", f"{ragas['citation_verification_rate']:.4f}")
    else:
        st.info("Run a synthesis session in Module 2 to populate session-specific RAGAS scorecards and exports.")

    st.divider()
    col_eval_a, col_eval_b = st.columns(2)

    with col_eval_a:
        if st.button("Run 3-System Ablation Benchmark & SciPy Stats (n = 8)", type="primary", width="stretch"):
            with st.spinner("Evaluating Zero-Shot LLM vs Single-Agent Naive RAG vs Proposed RAMARA across n = 8 studies..."):
                ablation = run_ablation_benchmark(
                    db_path=DEFAULT_DB_PATH,
                    index_dir=DEFAULT_INDEX_DIR,
                    prefer_offline_fallback=prefer_offline,
                )
                stat_rows = compute_paired_statistics(ablation)
                st.session_state["ramara_ablation"] = ablation
                st.session_state["ramara_stats"] = stat_rows
            st.success("3-system ablation benchmark and SciPy inferential tests completed.")

    with col_eval_b:
        if st.button("Run Adversarial Fault-Injection Audit (FAULT_01 - FAULT_05)", type="secondary", width="stretch"):
            with st.spinner("Injecting adversarial citation, entailment, and misattribution faults into Agent 4..."):
                faults = run_fault_injection_audit(
                    db_path=DEFAULT_DB_PATH,
                    prefer_offline_fallback=prefer_offline,
                )
                st.session_state["ramara_faults"] = faults
            st.success(f"Fault-Injection Audit Complete: {faults['passed_cases']}/{faults['total_cases']} passed.")

    ablation = st.session_state.get("ramara_ablation")
    stat_rows = st.session_state.get("ramara_stats")
    if ablation:
        st.markdown("#### Three-System Ablation Benchmark Summary (n = 8 Benchmark Studies)")
        ab_df = pd.DataFrame(
            [
                {
                    "System": row["system_name"],
                    "Faithfulness": row["faithfulness_mean"],
                    "Answer Relevancy": row["answer_relevancy_mean"],
                    "Context Precision": row["context_precision_mean"],
                    "Citation Verification": row["citation_verification_rate_mean"],
                }
                for row in ablation["summary_table"]
            ]
        )
        st.dataframe(ab_df, width="stretch", hide_index=True)
        st.bar_chart(ab_df.set_index("System"))

    if stat_rows:
        st.markdown("#### Paired Inferential Statistical Tests (Student's t-test & Wilcoxon Signed-Rank, n = 8)")
        st.dataframe(pd.DataFrame(stat_rows), width="stretch", hide_index=True)

    faults = st.session_state.get("ramara_faults")
    if faults:
        st.markdown("#### Adversarial Fault-Injection Audit (Agent 4 Critic-Verifier)")
        f1, f2, f3 = st.columns(3)
        f1.metric("Audit Pass Ratio", f"{faults['passed_cases']} / {faults['total_cases']}")
        f2.metric("Fault Rejection Rate", f"{faults['fault_rejection_rate'] * 100:.1f}%")
        f3.metric("Valid Acceptance Rate", f"{faults['valid_acceptance_rate'] * 100:.1f}%")
        st.dataframe(pd.DataFrame(faults["cases"]), width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### One-Click Dissertation Exporters (.docx, .csv, .json)")
    if state and ragas:
        ex1, ex2, ex3, ex4 = st.columns(4)
        with ex1:
            if Document is not None:
                docx_bytes = build_dissertation_docx_bytes(
                    state=state,
                    ragas_metrics=ragas,
                    ablation_data=ablation,
                    fault_data=faults,
                )
                st.download_button(
                    label="Export MS Word (.docx)",
                    data=docx_bytes,
                    file_name=f"RAMARA_Dissertation_Report_{state['session_id']}.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    width="stretch",
                )
            else:
                st.warning("Install python-docx to enable .docx export.")
        with ex2:
            st.download_button(
                label="Export NOUN Matrix (.csv)",
                data=build_matrix_csv_bytes(state.get("synthesis_matrix") or []),
                file_name=f"RAMARA_NOUN_Matrix_{state['session_id']}.csv",
                mime="text/csv",
                width="stretch",
            )
        with ex3:
            st.download_button(
                label="Export Research Gaps (.csv)",
                data=build_gaps_csv_bytes(state.get("extracted_gaps") or []),
                file_name=f"RAMARA_Research_Gaps_{state['session_id']}.csv",
                mime="text/csv",
                width="stretch",
            )
        with ex4:
            json_payload = json.dumps(
                {
                    "session_state": state,
                    "ragas_metrics": ragas,
                    "ablation_benchmark": ablation,
                    "paired_statistics": stat_rows,
                    "fault_injection_audit": faults,
                },
                indent=2,
                default=str,
            ).encode("utf-8")
            st.download_button(
                label="Export Full Audit (.json)",
                data=json_payload,
                file_name=f"RAMARA_Session_{state['session_id']}.json",
                mime="application/json",
                width="stretch",
            )
    else:
        st.caption("Complete a synthesis run in Module 2 to activate one-click .docx, .csv, and .json downloads.")
