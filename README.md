# RAMARA: Retrieval-Augmented Multi-Agent AI Research Assistant

M.Sc. Information Technology Dissertation Software Artifact:
**"DESIGN, IMPLEMENTATION AND EVALUATION OF A RETRIEVAL-AUGMENTED MULTI-AGENT AI RESEARCH ASSISTANT FOR LITERATURE REVIEW AND EVIDENCE-BASED RESEARCH GAP IDENTIFICATION: A DESIGN SCIENCE STUDY (RAMARA)"**

## Compliance & Architecture
- **Financial Cost**: Exactly `$0.00 / NGN 0.00` (100% Free and Open-Source Software, zero paid commercial API keys).
- **Hardware Profile**: Optimized for consumer CPU laptops (Intel Core m3-7Y30, 8.00 GB RAM, integrated graphics).
- **Tier 1 (`ingestion_module.py`)**: SQLite 3 (`PRAGMA foreign_keys = ON`) relational store (`papers`, `document_chunks` with `ON DELETE CASCADE`, `extracted_gaps`), regex control-char and prompt-injection sanitization, deterministic SHA-256 hashing, PyMuPDF (`fitz`) IMRaD segmentation, arXiv REST API & Semantic Scholar Graph API pipelines, and the verified 8-study (2023-2025, 32 IMRaD chunks) benchmark corpus.
- **Tier 2 (`hybrid_index_module.py`)**: Persistent ChromaDB cosine index (`BAAI/bge-small-en-v1.5`), Rank-BM25 (`BM25Okapi`), Equation 1 Section-Weighted Hybrid RRF (`alpha = 1.25` for Limitation/Discussion), and Equation 2 CRAG Confidence Gating (`CORRECT >= 0.40`, `AMBIGUOUS [0.18, 0.40)`, `INCORRECT < 0.18`).
- **Tier 3 (`agents_module.py`)**: Four-agent LangGraph state machine (`Retriever-Indexer`, `Literature Synthesizer`, `Gap Extractor`, `Critic-Verifier`) with `T_max = 3`, NOUN 7-column Systematic Analysis Review Table, four gap taxonomy categories, Equation 3 Faithfulness verification, and APA 7th reference formatting strictly from SQLite.
- **Tier 4 (`evaluation_module.py` & `app_ui.py`)**: Automated RAGAS metrics, 3-system ablation benchmark (`n = 8`), adversarial fault-injection audit (`FAULT_01` - `FAULT_05`), SciPy paired inferential statistics (`ttest_rel` & `wilcoxon`), and 5-module Streamlit workbench with one-click `.docx` and `.csv` export.

## Quickstart
```powershell
# Activate virtual environment
.\.venv\Scripts\Activate.ps1

# Launch Master Menu
python run_all.py

# Or run commands directly
python run_all.py --test
python run_all.py --audit
python run_all.py --ui
```
