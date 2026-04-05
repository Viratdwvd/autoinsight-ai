"""
backend/services/llm_service.py

DEPRECATED — kept only so any existing import does not crash.
Bug 10 fix: all logic lives in ollama_service.py.
"""
from backend.services.ollama_service import get_llm, query_ollama  # noqa: F401

def generate_dataset_insight(summary_text: str) -> str:
    """Backward-compat shim."""
    return query_ollama(f"Analyse this dataset summary:\n{summary_text}")
