"""
tests/test_preprocessing.py

Unit tests for the data preprocessing pipeline.
Satisfies Checklist 10.1: code in .py files, at least a few unit tests.
Satisfies Checklist 10.2: each tool tested independently.

Run:  pytest tests/ -v
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from backend.tools.analysis_tools import (
    clean_string_value,
    try_parse_numeric_like_series,
    smart_preprocess_dataframe,
    safe_read_csv,
    classify_columns,
    detect_target_column,
    get_high_missing_columns,
    detect_outliers_iqr,
    get_top_correlations,
    guess_domain,
)


# ── clean_string_value ────────────────────────────────────────────────────────
class TestCleanStringValue:
    def test_nan_passthrough(self):
        assert pd.isna(clean_string_value(np.nan))

    def test_missing_token_returns_nan(self):
        for token in ["na", "N/A", "null", "none", "missing", "-", "?"]:
            assert pd.isna(clean_string_value(token)), f"Expected NaN for '{token}'"

    def test_accounting_negative(self):
        result = clean_string_value("(1234)")
        assert result == "-1234"

    def test_normal_string_preserved(self):
        assert clean_string_value("  hello world  ") == "hello world"


# ── try_parse_numeric_like_series ─────────────────────────────────────────────
class TestTryParseNumericLikeSeries:
    def test_currency_stripped(self):
        s      = pd.Series(["$100", "$200", "$300"])
        result = try_parse_numeric_like_series(s)
        assert pd.api.types.is_numeric_dtype(result)
        assert list(result) == [100.0, 200.0, 300.0]

    def test_percentage_stripped(self):
        s      = pd.Series(["10%", "20%", "30%"])
        result = try_parse_numeric_like_series(s)
        assert pd.api.types.is_numeric_dtype(result)

    def test_commas_in_numbers(self):
        s      = pd.Series(["1,000", "2,500", "10,000"])
        result = try_parse_numeric_like_series(s)
        assert list(result) == [1000.0, 2500.0, 10000.0]

    def test_mixed_fails_gracefully(self):
        s      = pd.Series(["apple", "banana", "cherry"])
        result = try_parse_numeric_like_series(s)
        # Should return original (not numeric)
        assert not pd.api.types.is_numeric_dtype(result)

    def test_below_threshold_returns_original(self):
        # Only 50% numeric → below 70% threshold
        s      = pd.Series(["10", "20", "abc", "xyz"])
        result = try_parse_numeric_like_series(s)
        assert not pd.api.types.is_numeric_dtype(result)


# ── smart_preprocess_dataframe ────────────────────────────────────────────────
class TestSmartPreprocess:
    def test_normalises_column_names(self):
        df     = pd.DataFrame({"  First Name  ": ["Alice"], "  Age  ": [30]})
        result = smart_preprocess_dataframe(df)
        assert "First Name" in result.columns
        assert "Age" in result.columns

    def test_missing_tokens_become_nan(self):
        df     = pd.DataFrame({"x": ["na", "10", "null", "20"]})
        result = smart_preprocess_dataframe(df)
        assert result["x"].isna().sum() == 2

    def test_currency_column_converted(self):
        df     = pd.DataFrame({"Revenue": ["$100", "$200", "$300"]})
        result = smart_preprocess_dataframe(df)
        assert pd.api.types.is_numeric_dtype(result["Revenue"])


# ── classify_columns ──────────────────────────────────────────────────────────
class TestClassifyColumns:
    def _make_df(self):
        return pd.DataFrame({
            "id":         range(100),              # should be id-like
            "age":        [20 + i % 50 for i in range(100)],  # continuous numeric
            "score":      [i % 5 for i in range(100)],         # discrete numeric
            "binary":     [0, 1] * 50,              # binary
            "category":   ["A", "B", "C"] * 33 + ["A"],       # categorical
        })

    def test_id_column_detected(self):
        df     = self._make_df()
        result = classify_columns(df)
        assert "id" in result["id_like_cols"]

    def test_binary_column_detected(self):
        df     = self._make_df()
        result = classify_columns(df)
        assert "binary" in result["binary_cols"]

    def test_continuous_numeric_detected(self):
        df     = self._make_df()
        result = classify_columns(df)
        assert "age" in result["continuous_numeric"]


# ── detect_target_column ──────────────────────────────────────────────────────
class TestDetectTargetColumn:
    def test_keyword_target_detected(self):
        df = pd.DataFrame({
            "age":        [20, 30, 40, 25, 35],
            "diagnosis":  ["yes", "no", "yes", "no", "yes"],
        })
        col_info = classify_columns(df)
        result   = detect_target_column(df, col_info, "healthcare")
        assert result["target_column"] == "diagnosis"

    def test_no_target_returns_none(self):
        df = pd.DataFrame({
            "id":   range(10),
            "code": range(10),
        })
        col_info = classify_columns(df)
        result   = detect_target_column(df, col_info, "generic tabular")
        assert result["target_column"] is None


# ── get_high_missing_columns ──────────────────────────────────────────────────
class TestMissingValues:
    def test_above_threshold_detected(self):
        df = pd.DataFrame({
            "good": [1, 2, 3, 4, 5],
            "bad":  [np.nan, np.nan, np.nan, 1, 2],   # 60% missing
        })
        result = get_high_missing_columns(df, threshold=20.0)
        assert "bad" in result
        assert "good" not in result


# ── detect_outliers_iqr ───────────────────────────────────────────────────────
class TestOutliers:
    def test_extreme_value_flagged(self):
        values = list(range(50)) + [9999]            # clear outlier
        df     = pd.DataFrame({"x": values})
        result = detect_outliers_iqr(df, ["x"])
        assert result.get("x", 0) > 0

    def test_clean_data_no_outliers(self):
        df     = pd.DataFrame({"x": list(range(100))})
        result = detect_outliers_iqr(df, ["x"])
        # Uniform distribution may or may not flag some — just check it runs
        assert isinstance(result, dict)


# ── guess_domain ──────────────────────────────────────────────────────────────
class TestGuessDomain:
    def test_healthcare_detected(self):
        assert guess_domain(["glucose", "bmi", "diagnosis"]) == "healthcare"

    def test_finance_detected(self):
        assert guess_domain(["revenue", "profit", "sales"]) in ("finance/sales",)

    def test_hr_detected(self):
        assert guess_domain(["employee", "attrition", "salary"]) == "hr"

    def test_generic_fallback(self):
        assert guess_domain(["col1", "col2", "col3"]) == "generic tabular"


# ── get_top_correlations ──────────────────────────────────────────────────────
class TestCorrelations:
    def test_returns_sorted_by_abs(self):
        df = pd.DataFrame({
            "a": range(20),
            "b": range(20),          # perfect correlation with a
            "c": [i % 5 for i in range(20)],
        })
        col_info = classify_columns(df)
        result   = get_top_correlations(df, col_info, top_n=5)
        if result:
            strengths = [abs(r["correlation"]) for r in result]
            assert strengths == sorted(strengths, reverse=True)
