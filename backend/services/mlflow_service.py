"""
backend/services/mlflow_service.py

Phase 2 — MLflow Experiment Tracking.

Satisfies AI Engineer Guide §5.9 (bonus — differentiator):
  "Experiment tracking (MLflow/W&B) — You iterate systematically, not randomly"

Logs every analysis run as an MLflow experiment with:
  - Parameters: filename, shape, domain, target, task_type
  - Metrics: quality score, best model CV score, SHAP top feature importance
  - Artifacts: final_report.md, charts
  - Tags: run_id, timestamp

Uses file-based tracking (./mlruns) — no separate server needed.
View UI: mlflow ui --port 5001
"""
import os
import logging
import tempfile
from typing import Any, Dict, Optional

_log = logging.getLogger("autoinsight.mlflow_service")

MLRUNS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "mlruns"
)


def log_analysis_run(
    run_id:           str,
    filename:         str,
    analysis_result:  Dict[str, Any],
    final_report:     str,
    model_comparison: Optional[Dict[str, Any]] = None,
    shap_result:      Optional[Dict[str, Any]] = None,
    data_quality:     Optional[Dict[str, Any]] = None,
    chart_paths:      Optional[list] = None,
) -> Dict[str, Any]:
    """
    Log a complete analysis run to MLflow.
    Returns dict with mlflow_run_id and ui_url (if server running).
    Falls back gracefully if mlflow is not installed.
    """
    try:
        import mlflow
    except ImportError:
        return {
            "available": False,
            "reason":    "mlflow not installed. Run: pip install mlflow",
        }

    try:
        db_path = os.path.join(os.path.abspath(MLRUNS_DIR), "mlflow.db")
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")
        mlflow.set_experiment("autoinsight-ai")

        with mlflow.start_run(run_name=f"{filename}_{run_id[:8]}") as run:
            mlflow_run_id = run.info.run_id

            # ── Parameters ────────────────────────────────────────────────
            shape  = analysis_result.get("shape", {})
            target = analysis_result.get("target_analysis", {})
            mlflow.log_params({
                "filename":   filename[:250],
                "rows":       shape.get("rows", 0),
                "columns":    shape.get("columns", 0),
                "domain":     analysis_result.get("domain_guess", "unknown")[:250],
                "target_col": (target.get("target_column") or "none")[:250],
                "task_type":  target.get("task_type", "unknown"),
                "confidence": target.get("confidence", "low"),
                "run_id":     run_id,
            })

            # ── Metrics ───────────────────────────────────────────────────
            if data_quality:
                mlflow.log_metric("quality_score", data_quality.get("quality_score", 0))

            if model_comparison and model_comparison.get("available"):
                primary = model_comparison.get("primary_metric", "cv_f1_macro")
                best_sc = model_comparison.get("best_score", 0) or 0
                mlflow.log_metric("best_cv_score",    float(best_sc))
                mlflow.log_metric("n_models_compared", len(model_comparison.get("rows", [])))
                mlflow.log_param("best_model", model_comparison.get("best_model", "")[:250])

            if shap_result and shap_result.get("available"):
                impacts = shap_result.get("feature_impacts", [])
                if impacts:
                    mlflow.log_metric("shap_top_feature_importance",
                                      float(impacts[0].get("importance", 0)))
                    mlflow.log_param("shap_top_feature", impacts[0].get("feature", "")[:250])

            duplicate_rows = analysis_result.get("duplicate_rows", 0)
            missing_count  = len(analysis_result.get("high_missing_columns", {}))
            mlflow.log_metric("duplicate_rows",       duplicate_rows)
            mlflow.log_metric("high_missing_columns", missing_count)

            # ── Artifacts: final report ───────────────────────────────────
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".md", delete=False, encoding="utf-8"
            ) as tmp:
                tmp.write(final_report)
                tmp_path = tmp.name
            mlflow.log_artifact(tmp_path, artifact_path="reports")
            os.unlink(tmp_path)

            # ── Artifacts: charts ─────────────────────────────────────────
            if chart_paths:
                for path in chart_paths:
                    if path and os.path.exists(path):
                        try:
                            mlflow.log_artifact(path, artifact_path="charts")
                        except Exception:
                            pass

            # ── Model artifact ─────────────────────────────────────────────
            if model_comparison and model_comparison.get("model_path"):
                mp = model_comparison["model_path"]
                if os.path.exists(mp):
                    try:
                        mlflow.log_artifact(mp, artifact_path="models")
                    except Exception:
                        pass

            return {
                "available":    True,
                "mlflow_run_id": mlflow_run_id,
                "experiment":   "autoinsight-ai",
                "ui_hint":      "Run `mlflow ui --port 5001` to view the experiment tracker.",
            }

    except Exception as exc:
        _log.warning("MLflow logging failed (non-fatal): %s", exc)
        return {"available": False, "reason": str(exc)}
