"""
tests/test_tools_independent.py

Independent tests for each agent tool.
Satisfies Checklist 10.2: each tool tested independently before integration.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import tempfile
import csv
import pytest
import pandas as pd

from backend.tools.analysis_tools import (
    run_real_data_analysis,
    build_data_quality_report,
    build_data_quality_text,
    build_kpi_report,
    build_kpi_text,
    build_ml_readiness_report,
    build_ml_readiness_text,
)
from backend.tools.visualization_tools import (
    create_histogram,
    create_boxplot,
    create_bar_chart,
    create_scatter_plot,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def sample_csv(tmp_path):
    """Create a temp CSV file for tool tests."""
    path = tmp_path / "test_data.csv"
    rows = [
        {"age": 25, "salary": 50000, "attrition": "Yes", "department": "Sales"},
        {"age": 32, "salary": 75000, "attrition": "No",  "department": "IT"},
        {"age": 45, "salary": 90000, "attrition": "No",  "department": "HR"},
        {"age": 28, "salary": 55000, "attrition": "Yes", "department": "Sales"},
        {"age": 38, "salary": 82000, "attrition": "No",  "department": "IT"},
        {"age": 52, "salary": 95000, "attrition": "No",  "department": "HR"},
        {"age": 30, "salary": 60000, "attrition": "Yes", "department": "Sales"},
        {"age": 41, "salary": 88000, "attrition": "No",  "department": "IT"},
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return str(path)


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "age":        [25, 32, 45, 28, 38, 52, 30, 41],
        "salary":     [50000, 75000, 90000, 55000, 82000, 95000, 60000, 88000],
        "attrition":  ["Yes", "No", "No", "Yes", "No", "No", "Yes", "No"],
        "department": ["Sales", "IT", "HR", "Sales", "IT", "HR", "Sales", "IT"],
    })


# ── run_real_data_analysis ────────────────────────────────────────────────────
class TestRunRealDataAnalysis:
    def test_returns_expected_keys(self, sample_csv):
        result = run_real_data_analysis(sample_csv)
        for key in ("shape", "columns", "domain_guess", "duplicate_rows",
                    "column_types", "high_missing_columns", "outlier_counts",
                    "top_correlations", "target_analysis", "signal_ranking"):
            assert key in result, f"Missing key: {key}"

    def test_shape_correct(self, sample_csv):
        result = run_real_data_analysis(sample_csv)
        assert result["shape"]["rows"] == 8
        assert result["shape"]["columns"] == 4

    def test_no_exception_on_valid_csv(self, sample_csv):
        """Tool must not raise — must return error strings, not crash."""
        result = run_real_data_analysis(sample_csv)
        assert isinstance(result, dict)

    def test_hr_domain_detected(self, sample_csv):
        result = run_real_data_analysis(sample_csv)
        assert result["domain_guess"] == "hr"


# ── build_data_quality_report ─────────────────────────────────────────────────
class TestBuildDataQualityReport:
    def test_quality_score_in_range(self, sample_csv):
        analysis = run_real_data_analysis(sample_csv)
        dq       = build_data_quality_report(analysis)
        assert 0 <= dq["quality_score"] <= 100

    def test_returns_required_keys(self, sample_csv):
        analysis = run_real_data_analysis(sample_csv)
        dq       = build_data_quality_report(analysis)
        for key in ("quality_score", "rows", "columns", "critical_issues",
                    "moderate_issues", "recommendations"):
            assert key in dq

    def test_text_output_non_empty(self, sample_csv):
        analysis = run_real_data_analysis(sample_csv)
        dq       = build_data_quality_report(analysis)
        text     = build_data_quality_text(dq)
        assert len(text) > 20


# ── build_kpi_report ──────────────────────────────────────────────────────────
class TestBuildKPIReport:
    def test_domain_key_present(self, sample_csv):
        analysis = run_real_data_analysis(sample_csv)
        kpi      = build_kpi_report(sample_csv, analysis)
        assert "domain" in kpi
        assert "metrics" in kpi

    def test_text_non_empty(self, sample_csv):
        analysis = run_real_data_analysis(sample_csv)
        kpi      = build_kpi_report(sample_csv, analysis)
        text     = build_kpi_text(kpi)
        assert len(text) > 10


# ── build_ml_readiness_report ─────────────────────────────────────────────────
class TestBuildMLReadinessReport:
    def test_readiness_label_valid(self, sample_csv):
        analysis = run_real_data_analysis(sample_csv)
        mlr      = build_ml_readiness_report(analysis, sample_csv)
        assert mlr["readiness_label"] in ("Ready", "Conditionally Ready", "Not Ready")

    def test_class_imbalance_is_bool(self, sample_csv):
        analysis = run_real_data_analysis(sample_csv)
        mlr      = build_ml_readiness_report(analysis, sample_csv)
        assert isinstance(mlr["class_imbalance_flag"], bool)


# ── Visualization tools (independent) ────────────────────────────────────────
class TestVisualizationTools:
    def test_histogram_returns_dict(self, sample_df):
        result = create_histogram(sample_df, "age")
        assert result is not None
        assert result["chart_type"] == "histogram"
        assert "path" in result
        assert "url"  in result           # Bug 3 fix: url must be present

    def test_boxplot_returns_dict(self, sample_df):
        result = create_boxplot(sample_df, "salary")
        assert result is not None
        assert result["chart_type"] == "boxplot"
        assert "url" in result

    def test_bar_chart_returns_dict(self, sample_df):
        result = create_bar_chart(sample_df, "department")
        assert result is not None
        assert result["chart_type"] == "bar"

    def test_scatter_returns_dict(self, sample_df):
        result = create_scatter_plot(sample_df, "age", "salary")
        assert result is not None
        assert result["chart_type"] == "scatter"

    def test_missing_column_returns_none(self, sample_df):
        result = create_histogram(sample_df, "nonexistent_col")
        assert result is None

    def test_all_charts_have_interpretation(self, sample_df):
        for fn, args in [
            (create_histogram,  (sample_df, "age")),
            (create_boxplot,    (sample_df, "salary")),
            (create_bar_chart,  (sample_df, "department")),
            (create_scatter_plot, (sample_df, "age", "salary")),
        ]:
            result = fn(*args)
            if result:
                assert "interpretation" in result, f"{fn.__name__} missing interpretation"
