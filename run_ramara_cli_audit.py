"""
RAMARA Headless CLI Verification Runner (run_ramara_cli_audit.py).

Executes the complete RAMARA end-to-end dissertation verification suite:
1. Initializes SQLite 3 with PRAGMA foreign_keys = ON and seeds the 8-study
   (2023-2025, 32 IMRaD chunks) benchmark corpus.
2. Builds the hybrid ChromaDB + BM25Okapi index and executes the 4-agent
   LangGraph state machine.
3. Computes automated RAGAS metrics (Faithfulness, Answer Relevancy,
   Context Precision, Citation Verification Rate).
4. Runs the 5-case adversarial fault-injection audit (FAULT_01 through FAULT_05).
5. Executes the 3-system ablation benchmark and SciPy paired statistical tests
   (Paired Student's t-test and Wilcoxon signed-rank test across n = 8 studies).
6. Writes the complete structured output to `ramara_verified_session_output.json`.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from agents_module import T_MAX, run_ramara_pipeline
from evaluation_module import (
    compute_paired_statistics,
    compute_ragas_metrics,
    run_ablation_benchmark,
    run_fault_injection_audit,
)
from hybrid_index_module import DEFAULT_INDEX_DIR
from ingestion_module import DEFAULT_DB_PATH, get_corpus_stats, seed_quickstart_corpus


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_JSON = BASE_DIR / "ramara_verified_session_output.json"

DEFAULT_AUDIT_QUERY = (
    "What are the methodological, evaluation, empirical, and hardware resource limitations "
    "in retrieval-augmented generation, multi-agent literature review, and automated citation verification?"
)


def run_full_cli_audit(
    query: str = DEFAULT_AUDIT_QUERY,
    db_path: Path = DEFAULT_DB_PATH,
    index_dir: Path = DEFAULT_INDEX_DIR,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    prefer_offline_fallback: bool = True,
    reset_db: bool = True,
) -> Dict[str, Any]:
    """Execute full headless verification and write ramara_verified_session_output.json."""
    print("=" * 78)
    print("RAMARA HEADLESS CLI VERIFICATION AUDIT")
    print("Cost Compliance: $0.00 / NGN 0.00 (100% FOSS)")
    print("=" * 78)

    # 1. Seed verified 8-study benchmark corpus (32 IMRaD chunks)
    seed_info = seed_quickstart_corpus(db_path=db_path, reset=reset_db)
    corpus_stats = get_corpus_stats(db_path=db_path)
    print(
        f"[1/5] Corpus Seeded: {corpus_stats['paper_count']} studies, "
        f"{corpus_stats['chunk_count']} IMRaD chunks ({corpus_stats['year_min']}-{corpus_stats['year_max']})."
    )

    # 2. Run 4-Agent LangGraph Pipeline
    state = run_ramara_pipeline(
        query=query,
        filters={"top_k": 24, "year_min": 2023, "year_max": 2025},
        db_path=db_path,
        index_dir=index_dir,
        max_iterations=T_MAX,
        prefer_offline_fallback=prefer_offline_fallback,
    )
    ragas_metrics = compute_ragas_metrics(state)
    print(
        f"[2/5] 4-Agent Pipeline Complete ({state['metrics']['total_latency_ms']} ms) | "
        f"Studies={state['metrics']['studies_synthesized']} | "
        f"Verified Gaps={state['metrics']['gaps_verified']} | "
        f"Eq. 3 Faithfulness F={ragas_metrics['faithfulness']:.4f}"
    )

    # 3. Run Adversarial Fault-Injection Audit (FAULT_01 - FAULT_05)
    fault_audit = run_fault_injection_audit(
        db_path=db_path,
        prefer_offline_fallback=prefer_offline_fallback,
    )
    print(
        f"[3/5] Fault-Injection Audit: {fault_audit['passed_cases']}/{fault_audit['total_cases']} PASSED | "
        f"Fault Rejection={fault_audit['fault_rejection_rate'] * 100:.1f}% | "
        f"Valid Acceptance={fault_audit['valid_acceptance_rate'] * 100:.1f}%"
    )

    # 4. Run 3-System Ablation Benchmark across n = 8 studies
    ablation = run_ablation_benchmark(
        db_path=db_path,
        index_dir=index_dir,
        prefer_offline_fallback=prefer_offline_fallback,
    )
    print("[4/5] 3-System Ablation Benchmark (n = 8 studies):")
    for row in ablation["summary_table"]:
        print(
            f"      - {row['system_name']:26s} | "
            f"Faith={row['faithfulness_mean']:.4f} | "
            f"Relev={row['answer_relevancy_mean']:.4f} | "
            f"CtxPrec={row['context_precision_mean']:.4f} | "
            f"CitVer={row['citation_verification_rate_mean']:.4f}"
        )

    # 5. Paired Inferential Statistics (Paired t-test & Wilcoxon signed-rank)
    paired_stats = compute_paired_statistics(ablation)
    sig_count = sum(1 for r in paired_stats if r["significant_at_0_05"])
    print(
        f"[5/5] SciPy Paired Statistics: {sig_count}/{len(paired_stats)} comparisons "
        f"statistically significant at p < 0.05."
    )

    output_payload: Dict[str, Any] = {
        "metadata": {
            "project": (
                "DESIGN, IMPLEMENTATION AND EVALUATION OF A RETRIEVAL-AUGMENTED "
                "MULTI-AGENT AI RESEARCH ASSISTANT FOR LITERATURE REVIEW AND "
                "EVIDENCE-BASED RESEARCH GAP IDENTIFICATION: A DESIGN SCIENCE STUDY (RAMARA)"
            ),
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cost_usd": 0.0,
            "cost_ngn": 0.0,
            "platform": platform.platform(),
            "python_version": sys.version.split()[0],
            "embedding_backend": state.get("embedding_backend", ""),
            "langgraph_engine": state["metrics"].get("langgraph_engine", ""),
        },
        "corpus_summary": {
            "seed_info": seed_info,
            "stats": corpus_stats,
        },
        "pipeline_session": {
            "session_id": state["session_id"],
            "query": state["query"],
            "crag_summary": state["crag_summary"],
            "metrics": state["metrics"],
            "ragas_metrics": ragas_metrics,
            "verification_report": state["verification_report"],
            "synthesis_matrix": state["synthesis_matrix"],
            "extracted_gaps": state["extracted_gaps"],
            "apa_references": state["apa_references"],
            "audit_logs": state["audit_logs"],
        },
        "fault_injection_audit": fault_audit,
        "ablation_benchmark": ablation,
        "paired_statistical_tests": paired_stats,
    }

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, indent=2, default=str), encoding="utf-8")

    print("-" * 78)
    print(f"Verified audit artifact written to: {output_path.resolve()}")
    print("=" * 78)
    return output_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="RAMARA Headless CLI Verification Audit Runner")
    parser.add_argument("--query", type=str, default=DEFAULT_AUDIT_QUERY, help="Research query to evaluate.")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_JSON), help="Output JSON file path.")
    parser.add_argument(
        "--neural-bge",
        action="store_true",
        help="Attempt to load neural BAAI/bge-small-en-v1.5 weights instead of offline fallback.",
    )
    args = parser.parse_args()

    payload = run_full_cli_audit(
        query=args.query,
        output_json=Path(args.output),
        prefer_offline_fallback=not args.neural_bge,
    )
    all_ok = (
        payload["fault_injection_audit"]["all_passed"]
        and payload["pipeline_session"]["ragas_metrics"]["faithfulness"] >= 0.95
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
