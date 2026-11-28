"""
RAMARA Tier 3: Four-Agent LangGraph State Machine with Equation 3 Verification.

Agents & Workflow (iteration cap T_max = 3):
- Agent 1 (Retriever-Indexer): Executes Section-Weighted RRF (Eq. 1) & CRAG Gating (Eq. 2).
- Agent 2 (Literature Synthesizer): Formats the NOUN 7-column Systematic Analysis Review Table:
    S/N | Author | Titles | Objectives/Research Purpose | Methodology | Results/Findings | Gap/Limitation
- Agent 3 (Gap Extractor): Clusters verified limitation passages into four taxonomic categories:
    Methodological | Evaluation | Empirical | Resource
    with exact verbatim quotes and page/chunk coordinates.
- Agent 4 (Critic-Verifier): Enforces Equation 3:
    F = (1 / |S|) * Sum [ I(paper_id in D_SQLite) * I(entails(C(st_j), st_j) >= 0.65) ]
    Rejects unindexed citations and unentailed claims; re-routes to Agent 2 on failure
    up to T_max = 3; formats APA 7th edition references strictly from SQLite fields.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, TypedDict, Union

from hybrid_index_module import (
    BGEEmbeddingEngine,
    DEFAULT_INDEX_DIR,
    HybridRetrieverIndex,
    tokenize_text,
)
from ingestion_module import (
    DEFAULT_DB_PATH,
    compute_sha256_id,
    get_paper_by_id,
    list_chunks,
    sanitize_text,
    save_extracted_gaps,
)

try:
    from langgraph.graph import END, StateGraph
except ImportError:  # pragma: no cover
    END = "__end__"
    StateGraph = None


logger = logging.getLogger("ramara.agents")

T_MAX = 3
ENTAILMENT_THRESHOLD = 0.65

NOUN_TABLE_COLUMNS: Tuple[str, ...] = (
    "S/N",
    "Author",
    "Titles",
    "Objectives/Research Purpose",
    "Methodology",
    "Results/Findings",
    "Gap/Limitation",
)

GAP_TAXONOMY: Tuple[str, ...] = (
    "Methodological",
    "Evaluation",
    "Empirical",
    "Resource",
)

# Distinctive system names used to detect cross-paper misattributions in Agent 4.
DISTINCTIVE_ENTITY_TOKENS: Tuple[str, ...] = (
    "crag",
    "t5-large",
    "ragas",
    "wikieval",
    "self-rag",
    "llama-2",
    "ai scientist",
    "aider",
    "neurips",
    "researchagent",
    "alce",
    "asqa",
    "qampari",
    "autogen",
    "assistantagent",
    "userproxyagent",
)

GAP_CATEGORY_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "Methodological": (
        "methodological", "evaluator", "closed-loop", "cyclic", "regeneration",
        "state machine", "architecture", "pipeline", "entailment gating",
        "decompose", "web search", "post-hoc", "t5-large", "misattributed",
    ),
    "Evaluation": (
        "evaluation", "ragas", "llm-as-a-judge", "gpt-4", "gpt-3.5",
        "non-deterministic", "drift", "doi", "registry", "fault-injection",
        "adversarial", "threshold", "benchmark", "citation verification",
    ),
    "Empirical": (
        "empirical", "statistical", "paired", "inferential", "imrad",
        "section-aware", "quotation", "verbatim", "conversational drift",
        "structured academic", "review table", "scholarly corpora", "limitation sections",
    ),
    "Resource": (
        "resource", "hardware", "cpu", "cpu-only", "ram", "8 gb", "laptop",
        "gpu", "vram", "nvidia", "paid", "commercial", "financial", "cost",
        "usd", "api fees", "computational overhead", "latency",
    ),
}


class ResearchState(TypedDict, total=False):
    """LangGraph shared state object passed across all four RAMARA agents."""

    session_id: str
    query: str
    filters: Dict[str, Any]
    retrieved_chunks: List[Dict[str, Any]]
    discarded_chunks: List[Dict[str, Any]]
    crag_summary: Dict[str, int]
    synthesis_matrix: List[Dict[str, Any]]
    extracted_gaps: List[Dict[str, Any]]
    critic_feedback: List[str]
    verification_report: Dict[str, Any]
    apa_references: List[str]
    audit_logs: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    iteration_count: int
    max_iterations: int
    verified: bool
    db_path: str
    index_dir: str
    prefer_offline_fallback: bool
    embedding_backend: str


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_short_citation(authors: Sequence[str], year: Optional[int]) -> str:
    """Format compact academic author citation, e.g. 'Yan et al. (2024)'."""
    clean_authors = [sanitize_text(a) for a in authors if sanitize_text(a)] or ["Unknown"]
    year_str = str(year) if year else "n.d."

    def surname(name: str) -> str:
        if "," in name:
            return name.split(",")[0].strip()
        parts = name.split()
        return parts[-1] if parts else name

    if len(clean_authors) == 1:
        return f"{surname(clean_authors[0])} ({year_str})"
    if len(clean_authors) == 2:
        return f"{surname(clean_authors[0])} & {surname(clean_authors[1])} ({year_str})"
    return f"{surname(clean_authors[0])} et al. ({year_str})"


def format_apa7_reference(paper: Dict[str, Any]) -> str:
    """
    Format a verified APA 7th edition reference strictly from SQLite paper fields
    (authors, published_year, title, container_title, doi).
    """
    authors_raw = paper.get("authors") or ["Unknown Author"]
    if isinstance(authors_raw, str):
        authors_list = [authors_raw]
    else:
        authors_list = [sanitize_text(a) for a in authors_raw if sanitize_text(a)] or ["Unknown Author"]

    def format_one_author(full_name: str) -> str:
        if "," in full_name:
            parts = [p.strip() for p in full_name.split(",", 1)]
            last = parts[0]
            given_tokens = parts[1].split() if len(parts) > 1 else []
        else:
            tokens = full_name.split()
            if len(tokens) == 1:
                return tokens[0]
            last = tokens[-1]
            given_tokens = tokens[:-1]

        initials: List[str] = []
        for tok in given_tokens:
            if "-" in tok:
                sub = "-".join(f"{seg[0].upper()}." for seg in tok.split("-") if seg)
                if sub:
                    initials.append(sub)
            elif tok:
                initials.append(f"{tok[0].upper()}.")
        return f"{last}, {' '.join(initials)}" if initials else last

    formatted_authors = [format_one_author(a) for a in authors_list]
    if len(formatted_authors) == 1:
        author_block = formatted_authors[0]
    elif len(formatted_authors) == 2:
        author_block = f"{formatted_authors[0]}, & {formatted_authors[1]}"
    elif len(formatted_authors) <= 20:
        author_block = f"{', '.join(formatted_authors[:-1])}, & {formatted_authors[-1]}"
    else:
        author_block = f"{', '.join(formatted_authors[:19])}, ... {formatted_authors[-1]}"

    year = paper.get("published_year") or "n.d."
    title = sanitize_text(paper.get("title", "Untitled Study")).rstrip(".")
    container = sanitize_text(paper.get("container_title", "")).rstrip(".")
    doi = sanitize_text(paper.get("doi", ""))

    ref = f"{author_block} ({year}). {title}."
    if container:
        ref += f" *{container}*."
    if doi:
        doi_url = doi if doi.lower().startswith("http") else f"https://doi.org/{doi}"
        ref += f" {doi_url}"
    return ref


def _extract_ngrams(tokens: Sequence[str], n: int = 2) -> set[Tuple[str, ...]]:
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def compute_entailment_score(
    evidence_texts: Sequence[str],
    claim_text: str,
    embedding_engine: Optional[BGEEmbeddingEngine] = None,
) -> float:
    """
    Compute an NLI-aligned entailment score in [0.0, 1.0] measuring whether
    evidence_texts C(st_j) logically and lexically entail claim st_j.

    Combines:
    - Exact/verbatim substring grounding check
    - Content-token precision (proportion of claim terms supported by evidence)
    - Bigram precision (phrase-level grounding)
    - Dense cosine similarity against the best-matching evidence chunk
    - Distinctive-entity misattribution penalty (guards against cross-paper attribution errors)
    """
    clean_claim = sanitize_text(claim_text)
    clean_evidence = [sanitize_text(e) for e in evidence_texts if sanitize_text(e)]
    if not clean_claim or not clean_evidence:
        return 0.0

    combined_evidence_lower = " ".join(clean_evidence).lower()
    claim_lower = clean_claim.lower()

    # Check if the entire normalized claim appears verbatim inside any evidence chunk.
    if len(claim_lower) >= 20 and claim_lower in combined_evidence_lower:
        return 0.99

    claim_tokens = tokenize_text(clean_claim, remove_stopwords=True)
    if not claim_tokens:
        return 0.0

    evidence_tokens = tokenize_text(combined_evidence_lower, remove_stopwords=True)
    evidence_token_set = set(evidence_tokens)

    matched_tokens = 0
    for tok in claim_tokens:
        if tok in evidence_token_set:
            matched_tokens += 1
        elif len(tok) >= 5 and any(et.startswith(tok[:5]) for et in evidence_token_set):
            matched_tokens += 1
    token_precision = matched_tokens / len(claim_tokens)

    claim_bigrams = _extract_ngrams(claim_tokens, 2)
    evidence_bigrams = _extract_ngrams(evidence_tokens, 2)
    if claim_bigrams:
        bigram_precision = len(claim_bigrams & evidence_bigrams) / len(claim_bigrams)
    else:
        bigram_precision = token_precision

    engine = embedding_engine or BGEEmbeddingEngine(prefer_offline_fallback=True)
    max_dense_sim = max(
        (engine.cosine_similarity(clean_claim, ev) for ev in clean_evidence),
        default=0.0,
    )

    # Detect embedded verbatim quotes (e.g. "..." >= 25 chars) that match source chunks directly.
    quoted_spans = re.findall(r'"([^"]{25,})"', clean_claim)
    verbatim_bonus = 0.0
    for span in quoted_spans:
        if span.lower() in combined_evidence_lower:
            verbatim_bonus = 0.18
            break

    # Detect substantial contiguous 6-word exact overlap windows.
    if verbatim_bonus == 0.0 and len(claim_tokens) >= 6:
        raw_words = re.findall(r"[a-z0-9]+", claim_lower)
        for i in range(0, max(0, len(raw_words) - 5)):
            window = " ".join(raw_words[i : i + 6])
            if window in combined_evidence_lower:
                verbatim_bonus = 0.12
                break

    score = (
        0.55 * token_precision
        + 0.25 * bigram_precision
        + 0.20 * max_dense_sim
        + verbatim_bonus
    )

    # Misattribution guard: penalize if claim names a specific system/dataset not in cited paper.
    for entity in DISTINCTIVE_ENTITY_TOKENS:
        pattern = rf"\b{re.escape(entity)}\b"
        if re.search(pattern, claim_lower) and not re.search(pattern, combined_evidence_lower):
            score *= 0.35
            break

    return round(max(0.0, min(1.0, float(score))), 4)


def verify_claim_against_db(
    claim_text: str,
    paper_id: str,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
    claimed_doi: Optional[str] = None,
    embedding_engine: Optional[BGEEmbeddingEngine] = None,
    threshold: float = ENTAILMENT_THRESHOLD,
) -> Dict[str, Any]:
    """
    Agent 4 atomic verifier enforcing both indicators of Equation 3:
    1. I(paper_id in D_SQLite) [plus DOI match when claimed_doi is supplied]
    2. I(entails(C(st_j), st_j) >= 0.65)
    """
    paper = get_paper_by_id(paper_id, db_path=db_path) if paper_id else None
    if paper is None:
        return {
            "paper_id": paper_id,
            "in_db": False,
            "doi_valid": False,
            "entailment_score": 0.0,
            "threshold": threshold,
            "indicator": 0,
            "verified": False,
            "status": "REJECTED",
            "reason": "Unindexed paper_id not found in SQLite D_SQLite.",
        }

    db_doi = sanitize_text(paper.get("doi") or "").lower()
    if claimed_doi is not None:
        clean_claimed_doi = sanitize_text(claimed_doi).lower()
        if clean_claimed_doi and clean_claimed_doi != db_doi:
            return {
                "paper_id": paper_id,
                "in_db": True,
                "doi_valid": False,
                "entailment_score": 0.0,
                "threshold": threshold,
                "indicator": 0,
                "verified": False,
                "status": "REJECTED",
                "reason": (
                    f"Fabricated or mismatched DOI '{claimed_doi}' does not match "
                    f"SQLite record DOI '{paper.get('doi')}'."
                ),
            }

    paper_chunks = list_chunks(db_path=db_path, paper_id=paper_id)
    evidence_texts = [c["chunk_text"] for c in paper_chunks]
    if paper.get("title"):
        evidence_texts.append(paper["title"])

    if not evidence_texts:
        return {
            "paper_id": paper_id,
            "in_db": True,
            "doi_valid": True,
            "entailment_score": 0.0,
            "threshold": threshold,
            "indicator": 0,
            "verified": False,
            "status": "REJECTED",
            "reason": "Paper exists in SQLite but has no indexed document chunks.",
        }

    entailment = compute_entailment_score(
        evidence_texts=evidence_texts,
        claim_text=claim_text,
        embedding_engine=embedding_engine,
    )
    passed = entailment >= threshold
    return {
        "paper_id": paper_id,
        "in_db": True,
        "doi_valid": True,
        "entailment_score": entailment,
        "threshold": threshold,
        "indicator": 1 if passed else 0,
        "verified": passed,
        "status": "VERIFIED" if passed else "REJECTED",
        "reason": (
            f"Verified against D_SQLite (entailment={entailment:.4f} >= {threshold:.2f})."
            if passed
            else f"Entailment failure (score={entailment:.4f} < {threshold:.2f}): claim unsupported or misattributed."
        ),
    }


def compute_faithfulness_equation_3(verification_items: Sequence[Dict[str, Any]]) -> float:
    """
    Equation 3:
    F = (1 / |S|) * Sum_{j=1}^{|S|} [ I(paper_id in D_SQLite) * I(entails(C(st_j), st_j) >= 0.65) ]
    """
    if not verification_items:
        return 0.0
    total_passed = sum(int(item.get("indicator", 0)) for item in verification_items)
    return round(total_passed / len(verification_items), 4)


def _classify_gap_category(text: str) -> str:
    """Map a limitation text span to one of the four RAMARA gap taxonomy categories."""
    lower = text.lower()
    scores: Dict[str, int] = {cat: 0 for cat in GAP_TAXONOMY}
    for cat, keywords in GAP_CATEGORY_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                scores[cat] += 2 if " " in kw else 1
    best_cat = max(GAP_TAXONOMY, key=lambda c: scores[c])
    return best_cat if scores[best_cat] > 0 else "Methodological"


def _select_best_sentence(text: str, max_chars: int = 360) -> str:
    """Return a clean extractive summary span bounded by max_chars."""
    cleaned = sanitize_text(text)
    if len(cleaned) <= max_chars:
        return cleaned
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
    acc: List[str] = []
    total = 0
    for sent in sentences:
        if total + len(sent) + 1 <= max_chars or not acc:
            acc.append(sent)
            total += len(sent) + 1
        else:
            break
    return " ".join(acc)


def _make_agent_nodes(
    step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Callable[[ResearchState], ResearchState]]:
    """Construct the four RAMARA agent node functions."""

    def emit_log(state: ResearchState, entry: Dict[str, Any]) -> List[Dict[str, Any]]:
        logs = list(state.get("audit_logs") or [])
        logs.append(entry)
        if step_callback is not None:
            try:
                step_callback(entry)
            except Exception:
                pass
        return logs

    def retriever_indexer_node(state: ResearchState) -> ResearchState:
        """Agent 1 (Retriever-Indexer): Hybrid Weighted RRF + CRAG Confidence Gating."""
        t0 = time.perf_counter()
        db_path = state.get("db_path", str(DEFAULT_DB_PATH))
        index_dir = state.get("index_dir", str(DEFAULT_INDEX_DIR))
        filters = state.get("filters") or {}
        prefer_offline = bool(state.get("prefer_offline_fallback", False))

        retriever = HybridRetrieverIndex(
            db_path=db_path,
            index_dir=index_dir,
            prefer_offline_fallback=prefer_offline,
        )
        retrieval = retriever.retrieve(
            query=state["query"],
            top_k=int(filters.get("top_k", 24)),
            year_min=filters.get("year_min"),
            year_max=filters.get("year_max"),
            section_types=filters.get("section_types"),
            apply_crag=True,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        summary = retrieval["crag_summary"]

        log_entry = {
            "timestamp": _now_iso(),
            "agent": "Agent 1: Retriever-Indexer",
            "iteration": int(state.get("iteration_count", 0)),
            "status": "COMPLETED",
            "duration_ms": elapsed_ms,
            "details": (
                f"Indexed {retrieval['total_candidates']} candidate chunks via "
                f"{retrieval['embedding_backend']} + BM25Okapi. "
                f"CRAG Gate retained {len(retrieval['retained_chunks'])} chunks "
                f"(CORRECT={summary['CORRECT']}, AMBIGUOUS={summary['AMBIGUOUS']}, "
                f"INCORRECT={summary['INCORRECT']})."
            ),
        }

        return {
            **state,
            "retrieved_chunks": retrieval["retained_chunks"],
            "discarded_chunks": retrieval["discarded_chunks"],
            "crag_summary": summary,
            "embedding_backend": retrieval["embedding_backend"],
            "audit_logs": emit_log(state, log_entry),
        }

    def literature_synthesizer_node(state: ResearchState) -> ResearchState:
        """
        Agent 2 (Literature Synthesizer): Formats the NOUN 7-column Systematic
        Analysis Review Table grounded strictly in retrieved SQLite study chunks.
        """
        t0 = time.perf_counter()
        db_path = state.get("db_path", str(DEFAULT_DB_PATH))
        retained = state.get("retrieved_chunks") or []
        feedback = state.get("critic_feedback") or []
        iteration = int(state.get("iteration_count", 0))

        # Order distinct papers by best RRF score among retained chunks.
        paper_best_score: Dict[str, float] = {}
        paper_chunk_ids: Dict[str, List[str]] = {}
        for chunk in retained:
            pid = chunk["paper_id"]
            score = float(chunk.get("rrf_score", 0.0))
            if pid not in paper_best_score or score > paper_best_score[pid]:
                paper_best_score[pid] = score
            paper_chunk_ids.setdefault(pid, []).append(chunk["chunk_id"])

        ordered_paper_ids = sorted(
            paper_best_score.keys(), key=lambda pid: (-paper_best_score[pid], pid)
        )

        matrix_rows: List[Dict[str, Any]] = []
        for idx, pid in enumerate(ordered_paper_ids, start=1):
            paper = get_paper_by_id(pid, db_path=db_path)
            if not paper:
                continue
            all_paper_chunks = list_chunks(db_path=db_path, paper_id=pid)
            by_section: Dict[str, List[Dict[str, Any]]] = {}
            for ch in all_paper_chunks:
                by_section.setdefault(ch["section_type"], []).append(ch)

            # On corrective re-routing, strictly extract direct verbatim passages.
            strict_mode = bool(feedback)
            max_len = 450 if strict_mode else 380

            abstract_src = " ".join(
                c["chunk_text"] for c in (by_section.get("Abstract") or by_section.get("Intro") or all_paper_chunks[:1])
            )
            method_src = " ".join(
                c["chunk_text"] for c in (by_section.get("Method") or by_section.get("Abstract") or all_paper_chunks[:1])
            )
            result_src = " ".join(
                c["chunk_text"] for c in (by_section.get("Result") or by_section.get("Abstract") or all_paper_chunks[:1])
            )
            limitation_src = " ".join(
                c["chunk_text"] for c in (by_section.get("Limitation") or by_section.get("Result") or all_paper_chunks[-1:])
            )

            row = {
                "S/N": idx,
                "Author": _format_short_citation(paper["authors"], paper.get("published_year")),
                "Titles": paper["title"],
                "Objectives/Research Purpose": _select_best_sentence(abstract_src, max_chars=max_len),
                "Methodology": _select_best_sentence(method_src, max_chars=max_len),
                "Results/Findings": _select_best_sentence(result_src, max_chars=max_len),
                "Gap/Limitation": _select_best_sentence(limitation_src, max_chars=max_len),
                "_paper_id": pid,
                "_doi": paper.get("doi") or "",
                "_published_year": paper.get("published_year"),
                "_supporting_chunk_ids": paper_chunk_ids.get(pid, []),
                "_page_numbers": sorted({int(c.get("page_number") or 1) for c in all_paper_chunks}),
                "_verification_status": "PENDING",
                "_entailment_score": 0.0,
            }
            matrix_rows.append(row)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mode_note = " (corrective re-synthesis after Critic feedback)" if feedback else ""
        log_entry = {
            "timestamp": _now_iso(),
            "agent": "Agent 2: Literature Synthesizer",
            "iteration": iteration,
            "status": "COMPLETED",
            "duration_ms": elapsed_ms,
            "details": (
                f"Synthesized {len(matrix_rows)} studies into the NOUN 7-column "
                f"Systematic Analysis Review Table{mode_note}."
            ),
        }

        return {
            **state,
            "synthesis_matrix": matrix_rows,
            "audit_logs": emit_log(state, log_entry),
        }

    def gap_extractor_node(state: ResearchState) -> ResearchState:
        """
        Agent 3 (Gap Extractor): Clusters verified limitation passages into four
        taxonomic categories (Methodological, Evaluation, Empirical, Resource)
        with verbatim quotes and exact page/chunk coordinates.
        """
        t0 = time.perf_counter()
        db_path = state.get("db_path", str(DEFAULT_DB_PATH))
        session_id = state.get("session_id", "session")
        matrix_rows = state.get("synthesis_matrix") or []
        iteration = int(state.get("iteration_count", 0))

        active_paper_ids = [row["_paper_id"] for row in matrix_rows if row.get("_paper_id")]
        clustered: Dict[str, List[Dict[str, Any]]] = {cat: [] for cat in GAP_TAXONOMY}

        for pid in active_paper_ids:
            paper = get_paper_by_id(pid, db_path=db_path)
            if not paper:
                continue
            lim_chunks = list_chunks(db_path=db_path, paper_id=pid, section_type="Limitation")
            if not lim_chunks:
                # Fallback to any chunk mentioning limitation/challenge/gap
                all_p = list_chunks(db_path=db_path, paper_id=pid)
                lim_chunks = [
                    c
                    for c in all_p
                    if re.search(r"\b(limitation|gap|challenge|bottleneck|constraint)\b", c["chunk_text"], re.I)
                ]

            citation_label = _format_short_citation(paper["authors"], paper.get("published_year"))
            for ch in lim_chunks:
                verbatim_quote = sanitize_text(ch["chunk_text"])
                category = _classify_gap_category(verbatim_quote)
                clustered[category].append(
                    {
                        "paper_id": pid,
                        "citation": citation_label,
                        "title": paper["title"],
                        "doi": paper.get("doi") or "",
                        "chunk_id": ch["chunk_id"],
                        "section_type": ch["section_type"],
                        "page_number": int(ch.get("page_number") or 1),
                        "quote": verbatim_quote,
                    }
                )

        extracted_gaps: List[Dict[str, Any]] = []
        for category in GAP_TAXONOMY:
            spans = clustered[category]
            if not spans:
                continue
            supporting_papers = list(dict.fromkeys(s["paper_id"] for s in spans))
            supporting_citations = list(dict.fromkeys(s["citation"] for s in spans))

            # Construct an evidence-anchored gap statement directly incorporating verified quotes.
            primary_quotes = [f'"{s["quote"]}"' for s in spans[:2]]
            gap_statement = (
                f"{category} Gap identified across {', '.join(supporting_citations)}: "
                + " ".join(primary_quotes)
            )
            gap_id = compute_sha256_id(
                f"{session_id}:{category}:{','.join(sorted(supporting_papers))}"
            )
            extracted_gaps.append(
                {
                    "gap_id": gap_id,
                    "session_id": session_id,
                    "gap_category": category,
                    "gap_statement": gap_statement,
                    "supporting_papers": supporting_papers,
                    "supporting_citations": supporting_citations,
                    "evidence_spans": spans,
                    "entailment_score": 0.0,
                    "verification_status": "PENDING",
                }
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        categories_found = [g["gap_category"] for g in extracted_gaps]
        log_entry = {
            "timestamp": _now_iso(),
            "agent": "Agent 3: Gap Extractor",
            "iteration": iteration,
            "status": "COMPLETED",
            "duration_ms": elapsed_ms,
            "details": (
                f"Extracted {len(extracted_gaps)} evidence-based gap clusters across "
                f"categories {categories_found} with verbatim page-level coordinates."
            ),
        }

        return {
            **state,
            "extracted_gaps": extracted_gaps,
            "audit_logs": emit_log(state, log_entry),
        }

    def critic_verifier_node(state: ResearchState) -> ResearchState:
        """
        Agent 4 (Critic-Verifier): Enforces Equation 3 faithfulness and relational
        citation verification against SQLite D_SQLite, triggers re-routing if needed,
        and formats verified APA 7th edition references.
        """
        t0 = time.perf_counter()
        db_path = state.get("db_path", str(DEFAULT_DB_PATH))
        session_id = state.get("session_id", "session")
        iteration = int(state.get("iteration_count", 0)) + 1
        max_iters = int(state.get("max_iterations", T_MAX))
        prefer_offline = bool(state.get("prefer_offline_fallback", False))
        engine = BGEEmbeddingEngine(prefer_offline_fallback=prefer_offline)

        matrix_rows = [dict(r) for r in (state.get("synthesis_matrix") or [])]
        gaps = [dict(g) for g in (state.get("extracted_gaps") or [])]

        verification_items: List[Dict[str, Any]] = []
        feedback: List[str] = []
        verified_paper_ids: List[str] = []

        # Verify every row in the NOUN 7-column synthesis matrix.
        for row in matrix_rows:
            pid = row.get("_paper_id", "")
            doi = row.get("_doi")
            claim_bundle = " ".join(
                [
                    row.get("Objectives/Research Purpose", ""),
                    row.get("Methodology", ""),
                    row.get("Results/Findings", ""),
                    row.get("Gap/Limitation", ""),
                ]
            ).strip()

            check = verify_claim_against_db(
                claim_text=claim_bundle,
                paper_id=pid,
                db_path=db_path,
                claimed_doi=doi if doi else None,
                embedding_engine=engine,
                threshold=ENTAILMENT_THRESHOLD,
            )
            row["_entailment_score"] = check["entailment_score"]
            row["_verification_status"] = check["status"]
            verification_items.append(
                {
                    "item_type": "matrix_row",
                    "item_id": f"row_{row.get('S/N')}",
                    **check,
                }
            )
            if check["verified"]:
                if pid not in verified_paper_ids:
                    verified_paper_ids.append(pid)
            else:
                feedback.append(
                    f"Matrix Row S/N {row.get('S/N')} ({row.get('Author')}): {check['reason']}"
                )

        # Verify every extracted gap across all of its supporting papers & evidence spans.
        for gap in gaps:
            spans = gap.get("evidence_spans") or []
            span_scores: List[float] = []
            all_spans_ok = bool(spans)

            for span in spans:
                sp_pid = span.get("paper_id", "")
                sp_doi = span.get("doi")
                sp_quote = span.get("quote", "")
                check = verify_claim_against_db(
                    claim_text=sp_quote,
                    paper_id=sp_pid,
                    db_path=db_path,
                    claimed_doi=sp_doi if sp_doi else None,
                    embedding_engine=engine,
                    threshold=ENTAILMENT_THRESHOLD,
                )
                span_scores.append(check["entailment_score"])
                if not check["verified"]:
                    all_spans_ok = False
                    feedback.append(
                        f"Gap '{gap.get('gap_category')}' span ({sp_pid}): {check['reason']}"
                    )
                elif sp_pid not in verified_paper_ids:
                    verified_paper_ids.append(sp_pid)

            mean_entailment = (
                round(sum(span_scores) / len(span_scores), 4) if span_scores else 0.0
            )
            gap_passed = all_spans_ok and mean_entailment >= ENTAILMENT_THRESHOLD
            gap["entailment_score"] = mean_entailment
            gap["verification_status"] = "VERIFIED" if gap_passed else "REJECTED"
            verification_items.append(
                {
                    "item_type": "research_gap",
                    "item_id": gap.get("gap_id", ""),
                    "paper_id": (gap.get("supporting_papers") or [""])[0],
                    "in_db": all_spans_ok,
                    "doi_valid": all_spans_ok,
                    "entailment_score": mean_entailment,
                    "threshold": ENTAILMENT_THRESHOLD,
                    "indicator": 1 if gap_passed else 0,
                    "verified": gap_passed,
                    "status": gap["verification_status"],
                    "reason": "All supporting verbatim spans verified." if gap_passed else "One or more gap spans failed verification.",
                }
            )

        faithfulness_f = compute_faithfulness_equation_3(verification_items)
        total_claims = len(verification_items)
        verified_claims = sum(1 for v in verification_items if v["verified"])
        rejected_claims = total_claims - verified_claims
        all_verified = (total_claims > 0 and rejected_claims == 0) or total_claims == 0

        # Format APA 7th edition references strictly from verified SQLite records.
        apa_refs: List[str] = []
        for pid in verified_paper_ids:
            paper_record = get_paper_by_id(pid, db_path=db_path)
            if paper_record:
                apa_refs.append(format_apa7_reference(paper_record))
        apa_refs.sort()

        will_reroute = (not all_verified) and (iteration < max_iters)
        if not will_reroute:
            # Persist verified gaps into SQLite extracted_gaps table.
            verified_gaps_to_save = [g for g in gaps if g["verification_status"] == "VERIFIED"]
            if verified_gaps_to_save:
                save_extracted_gaps(verified_gaps_to_save, session_id=session_id, db_path=db_path)

        citation_rate = (
            round(
                sum(1 for v in verification_items if v["in_db"] and v["doi_valid"]) / total_claims,
                4,
            )
            if total_claims > 0
            else 0.0
        )

        verification_report = {
            "equation_3_faithfulness": faithfulness_f,
            "entailment_threshold": ENTAILMENT_THRESHOLD,
            "total_claims": total_claims,
            "verified_claims": verified_claims,
            "rejected_claims": rejected_claims,
            "citation_verification_rate": citation_rate,
            "iteration": iteration,
            "max_iterations": max_iters,
            "rerouted_to_synthesizer": will_reroute,
            "item_results": verification_items,
        }

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        action_msg = (
            f"Re-routing to Agent 2 (iteration {iteration}/{max_iters})."
            if will_reroute
            else f"Verification finalized with {len(apa_refs)} APA 7th references."
        )
        log_entry = {
            "timestamp": _now_iso(),
            "agent": "Agent 4: Critic-Verifier",
            "iteration": iteration,
            "status": "REROUTE" if will_reroute else "VERIFIED",
            "duration_ms": elapsed_ms,
            "details": (
                f"Equation 3 Faithfulness F = {faithfulness_f:.4f} "
                f"({verified_claims}/{total_claims} claims verified, "
                f"Citation Verification Rate = {citation_rate:.4f}). {action_msg}"
            ),
        }

        return {
            **state,
            "synthesis_matrix": matrix_rows,
            "extracted_gaps": gaps,
            "critic_feedback": feedback,
            "verification_report": verification_report,
            "apa_references": apa_refs,
            "iteration_count": iteration,
            "verified": all_verified,
            "audit_logs": emit_log(state, log_entry),
        }

    return {
        "retriever_indexer": retriever_indexer_node,
        "literature_synthesizer": literature_synthesizer_node,
        "gap_extractor": gap_extractor_node,
        "critic_verifier": critic_verifier_node,
    }


def _route_after_critic(state: ResearchState) -> str:
    """Conditional LangGraph edge: re-route to Agent 2 if unverified and below T_max."""
    verified = bool(state.get("verified", False))
    iteration = int(state.get("iteration_count", 0))
    max_iters = int(state.get("max_iterations", T_MAX))
    if not verified and iteration < max_iters:
        return "literature_synthesizer"
    return END


def build_ramara_graph(
    step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Any:
    """
    Build and compile the four-agent LangGraph StateGraph:
      retriever_indexer -> literature_synthesizer -> gap_extractor -> critic_verifier
                                  ^                                          |
                                  |_______ (if unverified & iter < T_max) ___|
    """
    nodes = _make_agent_nodes(step_callback=step_callback)

    if StateGraph is not None:
        graph = StateGraph(ResearchState)
        graph.add_node("retriever_indexer", nodes["retriever_indexer"])
        graph.add_node("literature_synthesizer", nodes["literature_synthesizer"])
        graph.add_node("gap_extractor", nodes["gap_extractor"])
        graph.add_node("critic_verifier", nodes["critic_verifier"])

        graph.set_entry_point("retriever_indexer")
        graph.add_edge("retriever_indexer", "literature_synthesizer")
        graph.add_edge("literature_synthesizer", "gap_extractor")
        graph.add_edge("gap_extractor", "critic_verifier")
        graph.add_conditional_edges(
            "critic_verifier",
            _route_after_critic,
            {
                "literature_synthesizer": "literature_synthesizer",
                END: END,
            },
        )
        return graph.compile()

    # Fallback executor with identical transition semantics if langgraph is absent.
    class _FallbackCompiledGraph:
        def invoke(self, initial_state: ResearchState) -> ResearchState:
            st = nodes["retriever_indexer"](initial_state)
            while True:
                st = nodes["literature_synthesizer"](st)
                st = nodes["gap_extractor"](st)
                st = nodes["critic_verifier"](st)
                if _route_after_critic(st) == END:
                    return st

    return _FallbackCompiledGraph()


def run_ramara_pipeline(
    query: str,
    filters: Optional[Dict[str, Any]] = None,
    db_path: Union[str, Path] = DEFAULT_DB_PATH,
    index_dir: Union[str, Path] = DEFAULT_INDEX_DIR,
    max_iterations: int = T_MAX,
    prefer_offline_fallback: bool = False,
    step_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> ResearchState:
    """Execute the complete RAMARA four-agent LangGraph pipeline end-to-end."""
    t_start = time.perf_counter()
    session_id = f"ramara_{uuid.uuid4().hex[:12]}"

    initial_state: ResearchState = {
        "session_id": session_id,
        "query": sanitize_text(query),
        "filters": dict(filters or {}),
        "retrieved_chunks": [],
        "discarded_chunks": [],
        "crag_summary": {"CORRECT": 0, "AMBIGUOUS": 0, "INCORRECT": 0},
        "synthesis_matrix": [],
        "extracted_gaps": [],
        "critic_feedback": [],
        "verification_report": {},
        "apa_references": [],
        "audit_logs": [],
        "metrics": {},
        "iteration_count": 0,
        "max_iterations": max(1, int(max_iterations)),
        "verified": False,
        "db_path": str(Path(db_path).resolve()),
        "index_dir": str(Path(index_dir).resolve()),
        "prefer_offline_fallback": prefer_offline_fallback,
        "embedding_backend": "",
    }

    compiled = build_ramara_graph(step_callback=step_callback)
    final_state: ResearchState = compiled.invoke(initial_state)

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
    vrep = final_state.get("verification_report") or {}
    crag = final_state.get("crag_summary") or {"CORRECT": 0, "AMBIGUOUS": 0, "INCORRECT": 0}
    total_gated = sum(crag.values())
    retained_count = crag.get("CORRECT", 0) + crag.get("AMBIGUOUS", 0)

    final_state["metrics"] = {
        "faithfulness": float(vrep.get("equation_3_faithfulness", 0.0)),
        "citation_verification_rate": float(vrep.get("citation_verification_rate", 0.0)),
        "crag_retention_rate": round(retained_count / total_gated, 4) if total_gated else 0.0,
        "studies_synthesized": len(final_state.get("synthesis_matrix") or []),
        "gaps_verified": sum(
            1
            for g in (final_state.get("extracted_gaps") or [])
            if g.get("verification_status") == "VERIFIED"
        ),
        "iterations_used": int(final_state.get("iteration_count", 1)),
        "total_latency_ms": total_ms,
        "langgraph_engine": "langgraph.StateGraph" if StateGraph is not None else "fallback-state-machine",
    }
    return final_state
