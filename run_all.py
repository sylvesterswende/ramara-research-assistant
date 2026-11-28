"""
RAMARA Master Terminal Launcher Menu (run_all.py).

Provides a unified zero-cost CLI entry point to:
1. Launch the 5-Module Streamlit Presentation Workbench (app_ui.py)
2. Execute the Headless CLI Verification Audit (run_ramara_cli_audit.py)
3. Run the Pytest Automated Test Suite (test_ramara.py)
4. Seed / Reset the Verified 8-Study Benchmark Database (32 IMRaD chunks)
5. Inspect System, Hardware, and Dependency Diagnostics
"""

from __future__ import annotations

import argparse
import importlib.util
import platform
import subprocess
import sys
from pathlib import Path

from ingestion_module import DEFAULT_DB_PATH, get_corpus_stats, seed_quickstart_corpus


BASE_DIR = Path(__file__).resolve().parent


def _run_subprocess(cmd: list[str]) -> int:
    print(f"\nExecuting: {' '.join(cmd)}\n")
    completed = subprocess.run(cmd, cwd=str(BASE_DIR))
    return completed.returncode


def launch_streamlit_ui() -> int:
    return _run_subprocess([sys.executable, "-m", "streamlit", "run", str(BASE_DIR / "app_ui.py")])


def run_cli_audit() -> int:
    return _run_subprocess([sys.executable, str(BASE_DIR / "run_ramara_cli_audit.py")])


def run_pytest_suite() -> int:
    return _run_subprocess([sys.executable, "-m", "pytest", "-v", str(BASE_DIR / "test_ramara.py")])


def seed_database(reset: bool = False) -> int:
    res = seed_quickstart_corpus(DEFAULT_DB_PATH, reset=reset)
    print(
        f"\nDatabase initialized at: {res['db_path']}\n"
        f"Papers seeded: {res['papers_seeded']} | IMRaD chunks seeded: {res['chunks_seeded']}\n"
    )
    return 0


def print_diagnostics() -> int:
    packages = [
        "streamlit",
        "fitz",
        "rank_bm25",
        "chromadb",
        "fastembed",
        "langgraph",
        "scipy",
        "pandas",
        "numpy",
        "docx",
        "requests",
        "pytest",
    ]
    print("\n" + "=" * 68)
    print("RAMARA ENVIRONMENT & HARDWARE DIAGNOSTICS")
    print("=" * 68)
    print(f"Python Executable : {sys.executable}")
    print(f"Python Version    : {sys.version.split()[0]}")
    print(f"Platform          : {platform.platform()}")
    print("Cost Compliance   : $0.00 / NGN 0.00 (100% FOSS)")
    print("-" * 68)
    for pkg in packages:
        status = "INSTALLED" if importlib.util.find_spec(pkg) is not None else "MISSING"
        print(f"  {pkg:16s} : {status}")
    stats = get_corpus_stats(DEFAULT_DB_PATH)
    print("-" * 68)
    print(
        f"SQLite Corpus     : {stats['paper_count']} papers | "
        f"{stats['chunk_count']} chunks | {stats['gap_count']} persisted gaps"
    )
    print("=" * 68 + "\n")
    return 0


def interactive_menu() -> int:
    while True:
        print("\n" + "=" * 68)
        print("RAMARA: RETRIEVAL-AUGMENTED MULTI-AGENT AI RESEARCH ASSISTANT")
        print("M.Sc. Information Technology Dissertation System (100% FOSS)")
        print("=" * 68)
        print("  [1] Launch Streamlit 5-Module Web Workbench (app_ui.py)")
        print("  [2] Run Headless CLI Verification Audit (run_ramara_cli_audit.py)")
        print("  [3] Run Pytest Automated Test Suite (test_ramara.py)")
        print("  [4] Seed / Reset 8-Study Benchmark Corpus (32 IMRaD Chunks)")
        print("  [5] Run Environment & Dependency Diagnostics")
        print("  [0] Exit")
        print("-" * 68)

        choice = input("Select an option [0-5]: ").strip()
        if choice == "1":
            launch_streamlit_ui()
        elif choice == "2":
            run_cli_audit()
        elif choice == "3":
            run_pytest_suite()
        elif choice == "4":
            seed_database(reset=True)
        elif choice == "5":
            print_diagnostics()
        elif choice == "0":
            print("Exiting RAMARA Launcher.")
            return 0
        else:
            print("Invalid option. Please choose a number between 0 and 5.")


def main() -> int:
    parser = argparse.ArgumentParser(description="RAMARA Master Launcher")
    parser.add_argument("--ui", action="store_true", help="Launch Streamlit UI directly.")
    parser.add_argument("--audit", action="store_true", help="Run headless CLI verification audit.")
    parser.add_argument("--test", action="store_true", help="Run pytest automated suite.")
    parser.add_argument("--seed", action="store_true", help="Seed/reset the 8-study benchmark corpus.")
    parser.add_argument("--diag", action="store_true", help="Print environment diagnostics.")
    args = parser.parse_args()

    if args.ui:
        return launch_streamlit_ui()
    if args.audit:
        return run_cli_audit()
    if args.test:
        return run_pytest_suite()
    if args.seed:
        return seed_database(reset=True)
    if args.diag:
        return print_diagnostics()
    return interactive_menu()


if __name__ == "__main__":
    raise SystemExit(main())
