"""
backend/services/ollama_service.py

Single LLM service module. Bug 10 fix: llm_service.py is now deprecated
and simply re-exports from here to avoid breaking any stale imports.
"""
from langchain_ollama import ChatOllama
from backend.config import OLLAMA_MODEL, LLM_TEMPERATURE


def get_llm() -> ChatOllama:
    return ChatOllama(model=OLLAMA_MODEL, temperature=LLM_TEMPERATURE)


def query_ollama(prompt: str) -> str:
    """
    Generic LLM call for main.py quick-insight endpoint.
    Returns plain text. Handles exceptions gracefully.
    """
    try:
        llm      = get_llm()
        response = llm.invoke(prompt)
        content  = response.content if hasattr(response, "content") else str(response)
        return content.strip()
    except Exception as exc:
        return f"[LLM error] {exc}"
