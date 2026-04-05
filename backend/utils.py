"""
backend/utils.py

Shared utilities for file handling and dataset profiling.

BUG FIX (Bug 4): Removed ~180 lines of duplicated preprocessing code.
All preprocessing now imports from analysis_tools.py (single source of truth).
"""
import os
import uuid
import numpy as np
import pandas as pd
from typing import Dict, Any

# Single source of truth for preprocessing (Bug 4 fix)
from backend.tools.analysis_tools import (
    smart_preprocess_dataframe,
    safe_read_csv,
)


# ── File Save Helper ──────────────────────────────────────────────────────────
def save_upload_file(file, upload_dir: str) -> str:
    """
    Save uploaded FastAPI UploadFile to upload_dir with a unique filename.
    Returns the full file path.
    """
    os.makedirs(upload_dir, exist_ok=True)
    ext  = os.path.splitext(file.filename)[1]
    base = os.path.splitext(file.filename)[0]
    unique_name = f"{base}_{uuid.uuid4().hex[:8]}{ext}"
    file_path   = os.path.join(upload_dir, unique_name)
    with open(file_path, "wb") as f:
        f.write(file.file.read())
    return file_path


# ── CSV Summary Text ───────────────────────────────────────────────────────────
def get_csv_summary(file_path: str) -> str:
    """Produce a short plain-text summary of a CSV dataset."""
    df = safe_read_csv(file_path)
    rows, cols = df.shape
    columns = df.columns.tolist()

    numeric_cols  = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols      = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    missing       = {c: int(v) for c, v in df.isnull().sum().items() if v > 0}

    lines = [
        f"Dataset contains {rows} rows and {cols} columns.",
        f"Columns: {', '.join(map(str, columns))}",
        f"Numeric columns: {len(numeric_cols)}",
        f"Categorical columns: {len(cat_cols)}",
        f"Datetime columns: {len(datetime_cols)}",
    ]
    if missing:
        lines.append("Missing values detected in:")
        for col, cnt in missing.items():
            lines.append(f"- {col}: {cnt}")
    else:
        lines.append("No missing values detected.")
    return "\n".join(lines)


# ── Dataset Profile (for API response / frontend preview) ─────────────────────
def generate_dataset_profile(file_path: str) -> Dict[str, Any]:
    """
    Return a JSON-safe dict for the frontend dataset preview panel.
    """
    df = safe_read_csv(file_path)

    shape   = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    columns = df.columns.astype(str).tolist()
    missing = {c: int(v) for c, v in df.isnull().sum().to_dict().items()}

    preview = df.head(5).copy()
    for col in preview.columns:
        if pd.api.types.is_datetime64_any_dtype(preview[col]):
            preview[col] = preview[col].astype(str)
    preview = preview.replace({np.nan: None})
    preview_records = preview.to_dict(orient="records")

    numeric_summary: Dict[str, Any] = {}
    numeric_df = df.select_dtypes(include=["number"])
    if not numeric_df.empty:
        desc = numeric_df.describe().round(3)
        for col in desc.columns:
            numeric_summary[col] = {
                stat: (None if pd.isna(val) else float(val))
                for stat, val in desc[col].to_dict().items()
            }

    return {
        "filename":        os.path.basename(file_path),
        "shape":           shape,
        "columns":         columns,
        "missing_values":  missing,
        "preview":         preview_records,
        "numeric_summary": numeric_summary,
    }
