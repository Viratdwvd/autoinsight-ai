"""
backend/tools/visualization_tools.py

Autonomous visualization engine.

BUG FIX (Bug 3): Charts now expose a "url" key (/charts/{filename}) in addition
to the "path" key (filesystem path). The FastAPI backend mounts CHARTS_DIR as a
StaticFiles endpoint at /charts/, so any client can fetch the image via URL.
This breaks the co-location requirement that existed in the original code.
"""
import matplotlib
matplotlib.use("Agg")

import os
import uuid
import pandas as pd
import matplotlib.pyplot as plt

from backend.config import CHARTS_DIR
from backend.tools.analysis_tools import safe_read_csv

os.makedirs(CHARTS_DIR, exist_ok=True)


# ── Path / URL Helpers ────────────────────────────────────────────────────────
def _chart_paths(prefix: str) -> tuple[str, str]:
    """Return (filesystem_path, url_path) for a new chart file."""
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}.png"
    fs_path  = os.path.join(CHARTS_DIR, filename)
    url_path = f"/charts/{filename}"          # Bug 3 fix: URL for the frontend
    return fs_path, url_path


def _save(path: str) -> None:
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=100)
    plt.close()


def _numeric_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["number"]).columns.tolist()

def _categorical_cols(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

def _continuous_numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in _numeric_cols(df) if df[c].nunique(dropna=True) > 10]


# ── Chart Generators ──────────────────────────────────────────────────────────
def create_histogram(df: pd.DataFrame, column: str) -> dict | None:
    if column not in df.columns:
        return None
    series = df[column].dropna()
    if series.empty:
        return None

    fs_path, url = _chart_paths(f"hist_{column[:30]}")
    plt.figure(figsize=(8, 5))
    plt.hist(series, bins=20, color="#5B8CDB", edgecolor="white")
    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    _save(fs_path)

    return {
        "title":          f"Histogram: {column}",
        "chart_type":     "histogram",
        "columns":        [column],
        "path":           fs_path,
        "url":            url,           # Bug 3 fix
        "interpretation": (
            f"This histogram shows the distribution of '{column}'. "
            "Assess central tendency, spread, skewness, and extreme values."
        ),
    }


def create_boxplot(df: pd.DataFrame, column: str) -> dict | None:
    if column not in df.columns:
        return None
    series = df[column].dropna()
    if series.empty:
        return None

    fs_path, url = _chart_paths(f"box_{column[:30]}")
    plt.figure(figsize=(8, 5))
    plt.boxplot(series, vert=True)
    plt.title(f"Boxplot of {column}")
    plt.ylabel(column)
    _save(fs_path)

    return {
        "title":          f"Boxplot: {column}",
        "chart_type":     "boxplot",
        "columns":        [column],
        "path":           fs_path,
        "url":            url,
        "interpretation": (
            f"Boxplot of '{column}'. Points beyond whiskers represent "
            "potential outliers that warrant validation."
        ),
    }


def create_bar_chart(df: pd.DataFrame, column: str, top_n: int = 10) -> dict | None:
    if column not in df.columns:
        return None
    counts = df[column].astype(str).value_counts().head(top_n)
    if counts.empty:
        return None

    fs_path, url = _chart_paths(f"bar_{column[:30]}")
    plt.figure(figsize=(10, 5))
    counts.plot(kind="bar", color="#5B8CDB")
    plt.title(f"Top {top_n} Categories in {column}")
    plt.xlabel(column)
    plt.ylabel("Count")
    plt.xticks(rotation=45, ha="right")
    _save(fs_path)

    return {
        "title":          f"Bar Chart: {column}",
        "chart_type":     "bar",
        "columns":        [column],
        "path":           fs_path,
        "url":            url,
        "interpretation": (
            f"Most frequent categories in '{column}'. "
            "Identifies dominant categories and class imbalance."
        ),
    }


def create_scatter_plot(df: pd.DataFrame, x_col: str, y_col: str) -> dict | None:
    if x_col not in df.columns or y_col not in df.columns:
        return None
    plot_df = df[[x_col, y_col]].dropna()
    if plot_df.empty:
        return None

    fs_path, url = _chart_paths(f"scatter_{x_col[:20]}_{y_col[:20]}")
    plt.figure(figsize=(8, 5))
    plt.scatter(plot_df[x_col], plot_df[y_col], alpha=0.5, color="#5B8CDB", s=15)
    plt.title(f"{x_col} vs {y_col}")
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    _save(fs_path)

    return {
        "title":          f"Scatter Plot: {x_col} vs {y_col}",
        "chart_type":     "scatter",
        "columns":        [x_col, y_col],
        "path":           fs_path,
        "url":            url,
        "interpretation": (
            f"Scatter of '{x_col}' vs '{y_col}'. "
            "Visually assess direction, clustering, and potential association."
        ),
    }


# ── Main Engine ───────────────────────────────────────────────────────────────
def generate_recommended_visualizations(
    file_path:       str,
    analysis_result: dict,
) -> list[dict]:
    """
    Auto-generate up to 6 charts based on column types and correlation results.
    Returns a list of viz dicts with both 'path' and 'url' keys.
    """
    df = safe_read_csv(file_path)
    visualizations: list[dict] = []

    column_info = analysis_result.get("column_types", {})
    id_like     = set(column_info.get("id_like_cols", []))
    constants   = set(column_info.get("constant_cols", []))

    numeric_cols = [c for c in _numeric_cols(df)         if c not in id_like and c not in constants]
    continuous   = [c for c in _continuous_numeric_cols(df) if c not in id_like and c not in constants]
    cat_cols     = [
        c for c in _categorical_cols(df)
        if c not in id_like and c not in constants
        and df[c].nunique(dropna=True) <= 20
    ]

    # 1. Histogram
    hist_col = continuous[0] if continuous else (numeric_cols[0] if numeric_cols else None)
    if hist_col:
        viz = create_histogram(df, hist_col)
        if viz:
            visualizations.append(viz)

    # 2. Boxplot (column with most outliers, or fallback to hist_col)
    outlier_counts = {k: v for k, v in analysis_result.get("outlier_counts", {}).items()
                      if k in numeric_cols}
    box_col = hist_col
    if outlier_counts:
        top = sorted(outlier_counts.items(), key=lambda x: x[1], reverse=True)
        if top and top[0][1] > 0:
            box_col = top[0][0]
    if box_col:
        viz = create_boxplot(df, box_col)
        if viz:
            visualizations.append(viz)

    # 3. Bar chart (first usable categorical)
    if cat_cols:
        viz = create_bar_chart(df, cat_cols[0], top_n=10)
        if viz:
            visualizations.append(viz)

    # 4. Scatter (strongest correlation pair)
    for pair in analysis_result.get("top_correlations", []):
        x, y = pair.get("col1"), pair.get("col2")
        if x in numeric_cols and y in numeric_cols and x != y:
            viz = create_scatter_plot(df, x, y)
            if viz:
                visualizations.append(viz)
                break

    # 5. Correlation heatmap
    if len(numeric_cols) >= 3:
        corr = df[numeric_cols].corr()
        if corr.shape[0] >= 2:
            fs_path, url = _chart_paths("heatmap_corr")
            plt.figure(figsize=(10, 8))
            plt.imshow(corr, aspect="auto", cmap="coolwarm")
            plt.colorbar()
            plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
            plt.yticks(range(len(corr.columns)), corr.columns)
            plt.title("Correlation Heatmap (Filtered Numeric Features)")
            _save(fs_path)
            visualizations.append({
                "title":          "Correlation Heatmap",
                "chart_type":     "heatmap",
                "columns":        corr.columns.tolist(),
                "path":           fs_path,
                "url":            url,
                "interpretation": (
                    "Pairwise correlations excluding identifier-like and constant columns. "
                    "Warm = positive, cool = negative correlation."
                ),
            })

    # 6. Target distribution
    target_info = analysis_result.get("target_analysis", {})
    target_col  = target_info.get("target_column")
    if target_col and target_col in df.columns and target_col not in id_like:
        already_shown = any(v.get("columns") == [target_col] for v in visualizations)
        if not already_shown:
            if target_col in numeric_cols:
                viz = create_histogram(df, target_col)
                if viz:
                    viz["title"] = f"Target Distribution: {target_col}"
                    visualizations.append(viz)
            elif df[target_col].nunique(dropna=True) <= 20:
                viz = create_bar_chart(df, target_col, top_n=10)
                if viz:
                    viz["title"] = f"Target Class Distribution: {target_col}"
                    visualizations.append(viz)

    return visualizations[:6]
