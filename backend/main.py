"""
backend/main.py

FastAPI application for AutoInsight AI.

Bugs fixed:
  Bug 2  — graph.invoke() now runs in asyncio thread pool (no event-loop blocking)
  Bug 3  — CHARTS_DIR mounted as /charts StaticFiles endpoint
  Bug 6  — Agent graph compiled ONCE at startup (singleton)
  Bug 7  — file_path validated against UPLOAD_DIR root (path traversal prevention)
  Bug 11 — RAG retrieval removed from here; planner_node is the only caller
  10.1   — /health endpoint added
  10.1   — Full error handling with proper HTTP status codes
  10.2   — run_id generated per request; trace summary returned in response
"""
import asyncio
import os
import shutil
import traceback
import uuid
from datetime import datetime
from functools import partial
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import (
    OLLAMA_MODEL, UPLOAD_DIR, DOCS_DIR, VECTORSTORE_ROOT,
    PROCESSED_DIR, CHARTS_DIR, ANALYSIS_TIMEOUT_S, PROBLEM_STATEMENT,
)
from backend.models import AskRequest
from backend.utils import save_upload_file, get_csv_summary, generate_dataset_profile
from backend.services.ollama_service import query_ollama
from backend.rag.ingest import ingest_document_to_chroma
from backend.rag.retrieve import retrieve_relevant_context
from backend.agents.graph import build_agent_graph
from backend.observability.logger import log_run_summary, get_run_trace


# ── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AutoInsight AI",
    description=PROBLEM_STATEMENT,
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Bug 3 fix: serve charts as static files so frontend can use URLs
app.mount("/charts", StaticFiles(directory=CHARTS_DIR), name="charts")


# ── Singleton Agent Graph (Bug 6 fix) ────────────────────────────────────────
_agent_graph = None


def get_agent_graph():
    global _agent_graph
    if _agent_graph is None:
        _agent_graph = build_agent_graph()
    return _agent_graph


# ── Startup: compile graph eagerly ────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    get_agent_graph()


# ── Path Validation (Bug 7 fix) ───────────────────────────────────────────────
_ALLOWED_ROOT = Path(UPLOAD_DIR).resolve()


def _validate_file_path(file_path: str) -> str:
    """Ensure the path is inside UPLOAD_DIR. Prevents path traversal attacks."""
    resolved = Path(file_path).resolve()
    if not str(resolved).startswith(str(_ALLOWED_ROOT)):
        raise HTTPException(status_code=400, detail="Invalid file path: outside upload directory.")
    if not resolved.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
    return str(resolved)


# ── Context-Dir Helpers (Windows-safe) ───────────────────────────────────────
CURRENT_CONTEXT_FILE = os.path.join(VECTORSTORE_ROOT, "current_context.txt")


def _create_new_context_dir() -> str:
    ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = uuid.uuid4().hex[:8]
    d   = os.path.join(VECTORSTORE_ROOT, f"context_{ts}_{uid}")
    os.makedirs(d, exist_ok=True)
    return d


def _set_current_context_dir(path: str) -> None:
    os.makedirs(VECTORSTORE_ROOT, exist_ok=True)
    with open(CURRENT_CONTEXT_FILE, "w", encoding="utf-8") as f:
        f.write(path)


def _get_current_context_dir() -> str | None:
    if not os.path.exists(CURRENT_CONTEXT_FILE):
        return None
    try:
        with open(CURRENT_CONTEXT_FILE, "r", encoding="utf-8") as f:
            path = f.read().strip()
            if path and os.path.exists(path):
                return path
    except Exception:
        return None
    return None


def _cleanup_old_context_dirs(keep_latest: int = 2) -> None:
    try:
        entries = [
            os.path.join(VECTORSTORE_ROOT, n)
            for n in os.listdir(VECTORSTORE_ROOT)
            if os.path.isdir(os.path.join(VECTORSTORE_ROOT, n)) and n.startswith("context_")
        ]
        entries.sort(key=os.path.getmtime, reverse=True)
        for old in entries[keep_latest:]:
            shutil.rmtree(old, ignore_errors=True)
    except Exception:
        pass


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/", tags=["Health"])
def root():
    return {"message": "AutoInsight AI backend is running", "model": OLLAMA_MODEL}


@app.get("/health", tags=["Health"])
def health():
    """10.1 checklist: /health endpoint for deployment monitoring."""
    return {"status": "ok", "model": OLLAMA_MODEL}


@app.post("/upload-csv", tags=["Data"])
async def upload_csv(file: UploadFile = File(...)):
    """Upload a CSV file. Returns dataset profile for frontend preview."""
    try:
        if not file.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Only CSV files are supported.")

        file_path       = save_upload_file(file, UPLOAD_DIR)
        summary_text    = get_csv_summary(file_path)
        dataset_profile = generate_dataset_profile(file_path)

        return {
            "message":         "CSV uploaded successfully",
            "filename":        os.path.basename(file_path),
            "file_path":       file_path,
            "summary_text":    summary_text,
            "dataset_profile": dataset_profile,
        }
    except HTTPException:
        raise
    except Exception as exc:
        print("UPLOAD CSV ERROR:\n", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"CSV upload failed: {exc}")


@app.post("/upload-doc", tags=["Data"])
async def upload_doc(file: UploadFile = File(...)):
    """Upload a .txt or .md context document for RAG."""
    try:
        if not (file.filename.lower().endswith(".txt") or file.filename.lower().endswith(".md")):
            raise HTTPException(status_code=400, detail="Only .txt or .md files supported.")

        file_path       = save_upload_file(file, DOCS_DIR)
        new_context_dir = _create_new_context_dir()

        ingest_result = ingest_document_to_chroma(
            file_path=file_path,
            persist_directory=new_context_dir,
        )
        _set_current_context_dir(new_context_dir)
        _cleanup_old_context_dirs(keep_latest=2)

        return {
            "message":           "Context document uploaded and indexed successfully",
            "filename":          os.path.basename(file_path),
            "file_path":         file_path,
            "active_context_dir": new_context_dir,
            "chunks_ingested":   ingest_result.get("chunks_ingested", 0),
        }
    except HTTPException:
        raise
    except Exception as exc:
        print("UPLOAD DOC ERROR:\n", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Document upload failed: {exc}")


@app.post("/dataset-insight", tags=["Analysis"])
async def dataset_insight(request: AskRequest):
    """Quick LLM insight from dataset summary + RAG context."""
    try:
        summary_text = request.summary_text or ""
        filename     = request.filename or "uploaded_dataset.csv"

        retrieved_context = retrieve_relevant_context(
            query=f"Provide domain context for dataset: {filename}"
        )

        prompt = f"""You are an expert data analyst AI.

Dataset: {filename}

Dataset summary:
{summary_text}

Retrieved domain context:
{retrieved_context}

Provide:
- What type of dataset this appears to be
- Likely analytical goals
- Potential target column candidates
- Possible business or ML use cases

Keep it practical and concise.
"""
        answer = query_ollama(prompt)
        return {"answer": answer, "retrieved_context": retrieved_context}

    except Exception as exc:
        print("DATASET INSIGHT ERROR:\n", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Dataset insight failed: {exc}")


@app.post("/agentic-analysis", tags=["Analysis"])
async def agentic_analysis(request: AskRequest):
    """
    Run the full 10-node LangGraph agentic analysis pipeline.

    Bug 2 fix: graph.invoke() runs in a thread pool via asyncio.to_thread
               so the FastAPI event loop is never blocked.
    Bug 6 fix: graph compiled once at startup (singleton).
    Bug 7 fix: file_path validated against UPLOAD_DIR root.
    """
    try:
        if not request.file_path:
            raise HTTPException(status_code=400, detail="file_path is required.")

        validated_path = _validate_file_path(request.file_path)  # Bug 7
        run_id         = uuid.uuid4().hex[:12]
        graph          = get_agent_graph()                         # Bug 6

        initial_state = {
            "filename":     request.filename or os.path.basename(validated_path),
            "file_path":    validated_path,
            "summary_text": request.summary_text or "",
            "run_id":       run_id,
            "user_target":  request.user_target,    # Phase 2: target override

            # RAG
            "retrieved_context": "",
            "planner_output":    "",

            # Tool analysis
            "tool_analysis_result": {},
            "tool_analysis_text":   "",

            # Agents
            "target_validation_output":     "",
            "target_validation_structured": {},
            "data_quality_output":          "",
            "data_quality_structured":      {},
            "kpi_output":                   "",
            "kpi_structured":               {},

            # Bug 1 fix: correct key names
            "signal_ranking_output":    "",
            "signal_ranking_structured": {},

            # Phase 2
            "model_comparison_output":    "",
            "model_comparison_structured": {},
            "shap_output":    "",
            "shap_structured": {},
            "mlflow_result":   {},
            "pdf_report_path": "",

            "visualizations":       [],
            "chart_paths":          [],
            "visualization_summary": "",

            "ml_readiness_output":    "",
            "ml_readiness_structured": {},

            "verifier_output": "",
            "final_report":    "",

            # Observability
            "node_trace":           [],
            "total_token_estimate": 0,
            "error_log":            [],
        }

        # Bug 2 fix: run synchronous graph.invoke in a thread pool
        result = await asyncio.wait_for(
            asyncio.to_thread(graph.invoke, initial_state),
            timeout=ANALYSIS_TIMEOUT_S,
        )

        # Write run summary to trace log
        node_trace = result.get("node_trace", [])
        total_ms   = sum(n.get("duration_ms", 0) for n in node_trace)
        summary    = log_run_summary(
            run_id=run_id,
            total_ms=total_ms,
            nodes_completed=len(node_trace),
            total_tokens=result.get("total_token_estimate", 0),
            success=True,
            filename=result.get("filename", ""),
        )

        return {
            "message": "Agentic analysis completed successfully",
            "run_id":  run_id,

            "planner_output":    result.get("planner_output", ""),
            "tool_analysis_text": result.get("tool_analysis_text", ""),

            "target_validation_output":     result.get("target_validation_output", ""),
            "target_validation_structured": result.get("target_validation_structured", {}),

            "data_quality_output":    result.get("data_quality_output", ""),
            "data_quality_structured": result.get("data_quality_structured", {}),

            "kpi_output":    result.get("kpi_output", ""),
            "kpi_structured": result.get("kpi_structured", {}),

            # Bug 1 fix: return signal_ranking_* keys
            "signal_ranking_output":    result.get("signal_ranking_output", ""),
            "signal_ranking_structured": result.get("signal_ranking_structured", {}),

            "visualizations":        result.get("visualizations", []),
            "chart_paths":           result.get("chart_paths", []),
            "visualization_summary": result.get("visualization_summary", ""),

            "ml_readiness_output":    result.get("ml_readiness_output", ""),
            "ml_readiness_structured": result.get("ml_readiness_structured", {}),

            "verifier_output": result.get("verifier_output", ""),
            "final_report":    result.get("final_report", ""),

            # Phase 2 outputs
            "model_comparison_output":    result.get("model_comparison_output", ""),
            "model_comparison_structured": result.get("model_comparison_structured", {}),
            "shap_output":    result.get("shap_output", ""),
            "shap_structured": result.get("shap_structured", {}),
            "mlflow_result":   result.get("mlflow_result", {}),
            "pdf_report_path": result.get("pdf_report_path", ""),

            # Observability outputs (Checklist 10.2)
            "node_trace":           node_trace,
            "error_log":            result.get("error_log", []),
            "run_summary":          summary,
        }

    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Analysis timed out after {ANALYSIS_TIMEOUT_S}s. Try a smaller dataset.",
        )
    except HTTPException:
        raise
    except Exception as exc:
        print("AGENTIC ANALYSIS ERROR:\n", traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Agentic analysis failed: {exc}")


@app.get("/download-pdf/{run_id}", tags=["Reports"])
async def download_pdf(run_id: str):
    """Download the generated PDF report for a completed analysis run."""
    import glob
    from fastapi.responses import FileResponse
    from backend.config import REPORTS_DIR
    matches = glob.glob(os.path.join(REPORTS_DIR, f"report_{run_id}.*"))
    if not matches:
        raise HTTPException(status_code=404, detail=f"No report found for run_id={run_id}")
    path = matches[0]
    media = "application/pdf" if path.endswith(".pdf") else "text/markdown"
    return FileResponse(path, media_type=media,
                        filename=os.path.basename(path))


@app.get("/trace/{run_id}", tags=["Observability"])
def get_trace(run_id: str):
    """
    10.2: Export the full JSONL trace for a given run_id.
    Useful for debugging and portfolio demos.
    """
    trace = get_run_trace(run_id)
    if not trace:
        raise HTTPException(status_code=404, detail=f"No trace found for run_id={run_id}")
    return {"run_id": run_id, "entries": trace, "count": len(trace)}
