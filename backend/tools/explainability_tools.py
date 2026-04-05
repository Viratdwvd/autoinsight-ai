"""
backend/tools/explainability_tools.py

Phase 2 — SHAP Explainability Engine.

Satisfies AI Engineer Guide Checklist 10.1:
  ✓ At least one explainability method applied (SHAP / feature importance)
  ✓ Results stated with specific numbers
  ✓ "Why did your model predict X for this input?" — answerable from outputs

Uses SHAP TreeExplainer for tree-based models (RF, GB),
LinearExplainer for linear models, and falls back gracefully.
"""
import os
import uuid
import logging
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from typing import Any, Dict, Optional

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

from backend.config import CHARTS_DIR
from backend.tools.analysis_tools import safe_read_csv

warnings.filterwarnings("ignore")
_log = logging.getLogger("autoinsight.explainability")

os.makedirs(CHARTS_DIR, exist_ok=True)


def _chart_paths(prefix: str):
    name = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    return os.path.join(CHARTS_DIR, name), f"/charts/{name}"


def _save(fs_path: str):
    plt.tight_layout()
    plt.savefig(fs_path, bbox_inches="tight", dpi=100)
    plt.close()


def _prepare_X(df: pd.DataFrame, target_col: str, column_info: Dict) -> pd.DataFrame:
    """Strip non-feature columns, return feature-only DataFrame."""
    drop_cols = set(
        column_info.get("id_like_cols", []) +
        column_info.get("constant_cols", []) +
        column_info.get("datetime_cols", [])
    )
    drop_cols.discard(target_col)
    work = df.drop(columns=list(drop_cols), errors="ignore").copy()
    return work.drop(columns=[target_col], errors="ignore")


def _impute_encode(X: pd.DataFrame) -> np.ndarray:
    """Quick numeric impute+encode for SHAP (no scaling — SHAP is scale-invariant)."""
    X = X.copy()
    for col in X.columns:
        if pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].fillna(X[col].median())
        else:
            X[col] = X[col].astype(str).fillna("MISSING")
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
    return X.values.astype(float), X.columns.tolist()


def run_shap_analysis(
    file_path:       str,
    analysis_result: Dict[str, Any],
    model_path:      str,
    user_target:     Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load the best trained model, compute SHAP values, and generate:
    - SHAP summary bar chart (global feature importance by SHAP magnitude)
    - SHAP beeswarm summary chart (distribution + direction of each feature)
    - Per-feature impact list (positive / negative influence on prediction)

    Falls back gracefully if SHAP or model loading fails.
    """
    # ── Try to import SHAP ─────────────────────────────────────────────────
    try:
        import shap
    except ImportError:
        return {
            "available": False,
            "reason":    "shap not installed. Run: pip install shap",
            "charts":    {},
        }

    # ── Load model ─────────────────────────────────────────────────────────
    if not model_path or not os.path.exists(model_path):
        return {
            "available": False,
            "reason":    "No saved model found from model_comparison node.",
            "charts":    {},
        }

    try:
        pipeline: Pipeline = joblib.load(model_path)
    except Exception as exc:
        return {"available": False, "reason": f"Model load failed: {exc}", "charts": {}}

    # ── Prepare data ────────────────────────────────────────────────────────
    df = safe_read_csv(file_path)
    target_info = analysis_result.get("target_analysis", {})
    target_col  = user_target or target_info.get("target_column")
    column_info = analysis_result.get("column_types", {})

    if not target_col or target_col not in df.columns:
        return {"available": False, "reason": "No valid target column.", "charts": {}}

    X_df = _prepare_X(df, target_col, column_info)
    if X_df.empty:
        return {"available": False, "reason": "No features after filtering.", "charts": {}}

    X_arr, feature_names = _impute_encode(X_df)

    # Cap sample size to keep SHAP fast
    max_samples = min(300, len(X_arr))
    if len(X_arr) > max_samples:
        idx   = np.random.default_rng(42).choice(len(X_arr), max_samples, replace=False)
        X_arr = X_arr[idx]

    # ── Get the underlying estimator from the pipeline ──────────────────────
    estimator = pipeline.named_steps.get("model") or list(pipeline.named_steps.values())[-1]
    est_class = type(estimator).__name__

    charts: Dict[str, Any] = {}

    # ── Choose SHAP explainer ───────────────────────────────────────────────
    try:
        tree_based = any(t in est_class for t in
                         ("Forest", "Boosting", "Tree", "Bagging", "DecisionTree"))
        linear_based = any(t in est_class for t in
                           ("Logistic", "Ridge", "Lasso", "Linear", "SGD"))

        if tree_based:
            explainer   = shap.TreeExplainer(estimator)
            shap_values = explainer.shap_values(X_arr)
        elif linear_based:
            background  = shap.maskers.Independent(X_arr, max_samples=min(50, len(X_arr)))
            explainer   = shap.LinearExplainer(estimator, background)
            shap_values = explainer.shap_values(X_arr)
        else:
            background  = shap.kmeans(X_arr, min(10, len(X_arr)))
            explainer   = shap.KernelExplainer(estimator.predict, background)
            shap_values = explainer.shap_values(X_arr, nsamples=50)

    except Exception as exc:
        return {"available": False, "reason": f"SHAP explainer failed: {exc}", "charts": {}}

    # ── Handle multi-class (take class-1 or average across classes) ─────────
    if isinstance(shap_values, list):
        if len(shap_values) == 2:
            sv = shap_values[1]            # binary: positive class
        else:
            sv = np.mean(np.abs(np.array(shap_values)), axis=0)  # multiclass mean
    else:
        sv = shap_values

    if sv.ndim == 1:
        sv = sv.reshape(1, -1)

    # ── SHAP summary bar chart ───────────────────────────────────────────────
    try:
        mean_abs_shap = np.abs(sv).mean(axis=0)
        sorted_idx    = np.argsort(mean_abs_shap)[::-1]
        top_n         = min(15, len(feature_names))
        top_idx       = sorted_idx[:top_n]
        top_names     = [feature_names[i] for i in top_idx]
        top_vals      = mean_abs_shap[top_idx]

        fs_bar, url_bar = _chart_paths("shap_bar")
        plt.figure(figsize=(9, max(4, top_n * 0.4)))
        colors = ["#E07B39" if v == max(top_vals) else "#5B8CDB" for v in top_vals]
        plt.barh(top_names[::-1], top_vals[::-1], color=colors[::-1])
        plt.xlabel("Mean |SHAP value|  (impact on model output)")
        plt.title("SHAP Feature Importance — Top Features")
        _save(fs_bar)
        charts["shap_bar"] = {"path": fs_bar, "url": url_bar,
                              "title": "SHAP Feature Importance"}
    except Exception as exc:
        _log.warning("SHAP bar chart failed: %s", exc)

    # ── SHAP beeswarm / dot summary ──────────────────────────────────────────
    try:
        import shap as shap_mod
        fs_bee, url_bee = _chart_paths("shap_beeswarm")
        fig, ax = plt.subplots(figsize=(9, max(5, top_n * 0.45)))
        shap_mod.summary_plot(
            sv, X_arr, feature_names=feature_names,
            max_display=top_n, show=False, plot_type="dot",
        )
        plt.title("SHAP Summary — Feature Influence Direction")
        _save(fs_bee)
        charts["shap_beeswarm"] = {"path": fs_bee, "url": url_bee,
                                   "title": "SHAP Summary (Direction)"}
    except Exception as exc:
        _log.warning("SHAP beeswarm failed: %s", exc)

    # ── Build per-feature impact dict ────────────────────────────────────────
    mean_shap_signed = sv.mean(axis=0)   # signed mean: direction of influence
    mean_shap_abs    = np.abs(sv).mean(axis=0)

    feature_impacts = []
    for i in sorted_idx[:20]:
        feature_impacts.append({
            "feature":    feature_names[i],
            "importance": round(float(mean_shap_abs[i]),   4),
            "direction":  "positive" if mean_shap_signed[i] >= 0 else "negative",
            "signed":     round(float(mean_shap_signed[i]), 4),
        })

    # ── Text summary ─────────────────────────────────────────────────────────
    lines = [
        "SHAP EXPLAINABILITY REPORT",
        "=" * 50,
        f"Explainer: {'TreeExplainer' if tree_based else 'LinearExplainer' if linear_based else 'KernelExplainer'}",
        f"Model: {est_class}",
        f"Samples analysed: {len(X_arr)}",
        f"Features: {len(feature_names)}",
        "",
        "Top Features by SHAP Importance:",
    ]
    for fi in feature_impacts[:10]:
        arrow = "↑ positive" if fi["direction"] == "positive" else "↓ negative"
        lines.append(f"  {fi['feature']:<30} {fi['importance']:.4f}  ({arrow})")

    return {
        "available":       True,
        "explainer_type":  "TreeExplainer" if tree_based else "LinearExplainer",
        "model_class":     est_class,
        "n_samples":       len(X_arr),
        "feature_impacts": feature_impacts,
        "charts":          charts,
        "summary_text":    "\n".join(lines),
    }
