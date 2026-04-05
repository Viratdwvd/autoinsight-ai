"""
backend/models.py

Pydantic request/response models with full type annotations.
Satisfies Checklist 10.2: tool inputs/outputs are typed.
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional


class AskRequest(BaseModel):
    """Request payload for /dataset-insight and /agentic-analysis."""
    filename:     Optional[str] = Field(None, description="Original filename of the CSV")
    file_path:    Optional[str] = Field(None, description="Server-side path returned by /upload-csv")
    summary_text: Optional[str] = Field(None, description="Plain-text summary from /upload-csv")
    user_target:  Optional[str] = Field(None, description="Phase 2: override auto-detected target column")


class DatasetSummaryResponse(BaseModel):
    filename:        str
    shape:           Dict[str, int]
    columns:         List[str]
    missing_values:  Dict[str, int]
    preview:         List[Dict[str, Any]]
    numeric_summary: Dict[str, Dict[str, Any]]


class NodeTraceEntry(BaseModel):
    node:        str
    duration_ms: int
    success:     bool


class RunSummary(BaseModel):
    run_id:                 str
    filename:               str
    total_duration_ms:      int
    nodes_completed:        int
    total_token_estimate:   int
    estimated_cost_usd:     float
    success:                bool


class AgenticAnalysisResponse(BaseModel):
    """Full typed response from /agentic-analysis."""
    message: str
    run_id:  str

    planner_output:    str
    tool_analysis_text: str

    target_validation_output:     str
    target_validation_structured: Dict[str, Any]

    data_quality_output:    str
    data_quality_structured: Dict[str, Any]

    kpi_output:    str
    kpi_structured: Dict[str, Any]

    # Bug 1 fix: correct field names
    signal_ranking_output:    str
    signal_ranking_structured: Dict[str, Any]

    visualizations:        List[Dict[str, Any]]
    chart_paths:           List[str]
    visualization_summary: str

    ml_readiness_output:    str
    ml_readiness_structured: Dict[str, Any]

    verifier_output: str
    final_report:    str

    node_trace:  List[NodeTraceEntry]
    error_log:   List[str]
    run_summary: RunSummary
