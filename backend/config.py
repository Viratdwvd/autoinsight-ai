"""
backend/config.py
Central configuration for AutoInsight AI.
All settings read from environment variables with safe defaults.
"""
import os
import logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Layer 1: Problem Statement (AI Engineer Guide §5.1) ──────────────────────
PROBLEM_STATEMENT = (
    "Automatically analyze any uploaded CSV dataset and produce domain-agnostic "
    "data quality, statistical, ML readiness, signal ranking, and visualization "
    "insights — without requiring the user to write a single line of code."
)

# ── LLM (fixes Bug 5: hardcoded model in nodes.py) ───────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL    = os.getenv("OLLAMA_MODEL",    "qwen2.5:3b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).resolve().parent.parent
UPLOAD_DIR       = str(BASE_DIR / "data" / "uploads")
PROCESSED_DIR    = str(BASE_DIR / "data" / "processed")
CHARTS_DIR       = str(BASE_DIR / "data" / "processed" / "charts")
DOCS_DIR         = str(BASE_DIR / "data" / "docs")
VECTORSTORE_ROOT = str(BASE_DIR / "data" / "vectorstore")
LOGS_DIR         = str(BASE_DIR / "logs")
REPORTS_DIR      = str(BASE_DIR / "generated_reports")

for _d in (UPLOAD_DIR, PROCESSED_DIR, CHARTS_DIR, DOCS_DIR,
           VECTORSTORE_ROOT, LOGS_DIR, REPORTS_DIR):
    os.makedirs(_d, exist_ok=True)

# ── Agent limits (Checklist 10.2: MAX_ITERATIONS + termination) ──────────────
MAX_GRAPH_RECURSION = int(os.getenv("MAX_GRAPH_RECURSION", "25"))
ANALYSIS_TIMEOUT_S  = int(os.getenv("ANALYSIS_TIMEOUT_S",  "600"))   # 10 min wall-clock
LLM_TIMEOUT_S       = int(os.getenv("LLM_TIMEOUT_S",       "120"))   # per LLM call
TERMINATION_SIGNAL  = "ANALYSIS_COMPLETE"                              # 10.2 termination signal

# ── Observability ────────────────────────────────────────────────────────────
LOG_LEVEL  = os.getenv("LOG_LEVEL", "INFO")
TRACE_FILE = str(BASE_DIR / "logs" / "agent_traces.jsonl")

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)