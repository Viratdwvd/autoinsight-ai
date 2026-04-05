"""
backend/agents/state.py  — Phase 2 update

Added fields:
  - user_target            : optional user-supplied target override
  - model_comparison_*     : Phase 2 model comparison node output
  - shap_*                 : Phase 2 SHAP explainability node output
  - mlflow_result          : MLflow run metadata
  - pdf_report_path        : path to generated PDF
"""
from typing import TypedDict, Dict, Any, List, Optional


class AgentState(TypedDict):
    # ── Input ────────────────────────────────────────────────────────────────
    filename:     str
    file_path:    str
    summary_text: str
    run_id:       str
    user_target:  Optional[str]    # Phase 2: user can override target detection

    # ── RAG / Planner ────────────────────────────────────────────────────────
    retrieved_context: str
    planner_output:    str

    # ── Tool Analysis ────────────────────────────────────────────────────────
    tool_analysis_result: Dict[str, Any]
    tool_analysis_text:   str

    # ── Target Validation ────────────────────────────────────────────────────
    target_validation_output:     str
    target_validation_structured: Dict[str, Any]

    # ── Data Quality ─────────────────────────────────────────────────────────
    data_quality_output:    str
    data_quality_structured: Dict[str, Any]

    # ── KPI ──────────────────────────────────────────────────────────────────
    kpi_output:    str
    kpi_structured: Dict[str, Any]

    # ── Signal Ranking ────────────────────────────────────────────────────────
    signal_ranking_output:    str
    signal_ranking_structured: Dict[str, Any]

    # ── Model Comparison (Phase 2) ────────────────────────────────────────────
    model_comparison_output:    str
    model_comparison_structured: Dict[str, Any]

    # ── SHAP Explainability (Phase 2) ─────────────────────────────────────────
    shap_output:    str
    shap_structured: Dict[str, Any]

    # ── Visualization ────────────────────────────────────────────────────────
    visualizations:        List[Dict[str, Any]]
    chart_paths:           List[str]
    visualization_summary: str

    # ── ML Readiness ─────────────────────────────────────────────────────────
    ml_readiness_output:    str
    ml_readiness_structured: Dict[str, Any]

    # ── Verifier + Final ─────────────────────────────────────────────────────
    verifier_output: str
    final_report:    str

    # ── Phase 2 outputs ───────────────────────────────────────────────────────
    mlflow_result:   Dict[str, Any]   # MLflow run metadata
    pdf_report_path: str              # path to generated PDF

    # ── Observability ────────────────────────────────────────────────────────
    node_trace:           List[Dict[str, Any]]
    total_token_estimate: int
    error_log:            List[str]
