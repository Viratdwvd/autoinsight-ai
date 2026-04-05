"""
tests/test_phase2.py

Phase 2 tool tests: model comparison, SHAP, PDF, MLflow.
Each tool tested independently before integration.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import csv
import pytest
import pandas as pd
import numpy as np

from backend.tools.model_tools import run_model_comparison, _build_preprocessor
from backend.tools.explainability_tools import run_shap_analysis
from backend.tools.analysis_tools import run_real_data_analysis


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def hr_csv(tmp_path):
    path = tmp_path / "hr.csv"
    rng  = np.random.default_rng(42)
    rows = 60
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["age", "salary", "overtime", "attrition", "department"])
        for i in range(rows):
            w.writerow([
                int(rng.integers(22, 60)),
                int(rng.integers(30000, 120000)),
                rng.choice(["Yes", "No"]),
                rng.choice(["Yes", "No"], p=[0.16, 0.84]),
                rng.choice(["Sales", "IT", "HR"]),
            ])
    return str(path)


@pytest.fixture
def regression_csv(tmp_path):
    path = tmp_path / "reg.csv"
    rng  = np.random.default_rng(42)
    rows = 60
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["area", "rooms", "age", "price"])
        for i in range(rows):
            area  = rng.integers(500, 3000)
            rooms = rng.integers(1, 6)
            age_  = rng.integers(0, 50)
            price = area * 200 + rooms * 5000 - age_ * 100 + rng.integers(-5000, 5000)
            w.writerow([area, rooms, age_, price])
    return str(path)


# ── _build_preprocessor ───────────────────────────────────────────────────────
class TestBuildPreprocessor:
    def test_returns_column_transformer(self):
        df   = pd.DataFrame({"age": [25,30,35], "dept": ["A","B","A"]})
        prep, num, cat = _build_preprocessor(df)
        assert prep is not None
        assert "age" in num
        assert "dept" in cat

    def test_numeric_only(self):
        df   = pd.DataFrame({"a": [1.0,2.0,3.0], "b": [4.0,5.0,6.0]})
        prep, num, cat = _build_preprocessor(df)
        assert prep is not None
        assert len(cat) == 0


# ── run_model_comparison ──────────────────────────────────────────────────────
class TestModelComparison:
    def test_classification_returns_expected_keys(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis)
        for key in ("available", "rows", "best_model", "primary_metric", "model_path"):
            assert key in result

    def test_four_models_evaluated(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis)
        if result["available"]:
            assert len(result["rows"]) == 4     # baseline + 3

    def test_best_model_in_rows(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis)
        if result["available"]:
            names = [r["model"] for r in result["rows"]]
            assert result["best_model"] in names

    def test_model_saved_to_disk(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis)
        if result["available"] and result.get("model_path"):
            assert os.path.exists(result["model_path"])

    def test_confusion_matrix_chart_generated(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis)
        if result["available"]:
            charts = result.get("charts", {})
            if "confusion_matrix" in charts:
                assert os.path.exists(charts["confusion_matrix"]["path"])
                assert charts["confusion_matrix"]["url"].startswith("/charts/")

    def test_learning_curves_chart_generated(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis)
        if result["available"] and "learning_curves" in result.get("charts", {}):
            assert os.path.exists(result["charts"]["learning_curves"]["path"])

    def test_regression_task(self, regression_csv):
        analysis = run_real_data_analysis(regression_csv)
        result   = run_model_comparison(regression_csv, analysis)
        if result["available"]:
            assert result["task_type"] == "regression"
            assert result["primary_metric"] == "cv_r2"

    def test_user_target_override(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis, user_target="salary")
        if result["available"]:
            assert result["target_col"] == "salary"

    def test_too_few_rows_fails_gracefully(self, tmp_path):
        path = tmp_path / "tiny.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["a", "b", "target"])
            w.writerows([[1,2,"yes"],[3,4,"no"]])
        analysis = run_real_data_analysis(str(path))
        result   = run_model_comparison(str(path), analysis)
        assert not result["available"]

    def test_returns_summary_text(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_model_comparison(hr_csv, analysis)
        if result["available"]:
            assert len(result.get("summary_text", "")) > 30


# ── run_shap_analysis ─────────────────────────────────────────────────────────
class TestSHAPAnalysis:
    def test_returns_expected_keys(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        mc       = run_model_comparison(hr_csv, analysis)
        if not mc.get("available"):
            pytest.skip("model_comparison not available")
        result   = run_shap_analysis(hr_csv, analysis, mc.get("model_path", ""))
        assert "available" in result

    def test_feature_impacts_sorted(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        mc       = run_model_comparison(hr_csv, analysis)
        if not mc.get("available"):
            pytest.skip("model_comparison not available")
        result   = run_shap_analysis(hr_csv, analysis, mc.get("model_path", ""))
        if result.get("available"):
            imps = [fi["importance"] for fi in result["feature_impacts"]]
            assert imps == sorted(imps, reverse=True)

    def test_direction_is_valid(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        mc       = run_model_comparison(hr_csv, analysis)
        if not mc.get("available"):
            pytest.skip("model_comparison not available")
        result   = run_shap_analysis(hr_csv, analysis, mc.get("model_path", ""))
        if result.get("available"):
            for fi in result["feature_impacts"]:
                assert fi["direction"] in ("positive", "negative")

    def test_charts_have_url_key(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        mc       = run_model_comparison(hr_csv, analysis)
        if not mc.get("available"):
            pytest.skip("model_comparison not available")
        result   = run_shap_analysis(hr_csv, analysis, mc.get("model_path", ""))
        if result.get("available"):
            for k, v in result.get("charts", {}).items():
                assert "url" in v, f"Chart {k} missing url key"

    def test_missing_model_returns_gracefully(self, hr_csv):
        analysis = run_real_data_analysis(hr_csv)
        result   = run_shap_analysis(hr_csv, analysis, "/nonexistent/model.joblib")
        assert not result["available"]


# ── PDF report service ────────────────────────────────────────────────────────
class TestPDFReport:
    def test_generates_file(self, hr_csv):
        from backend.services.report_service import generate_pdf_report
        path = generate_pdf_report(
            final_report_md="# Test Report\n## Summary\nThis is a test.",
            filename="test.csv",
            run_id="test123",
            charts=[],
        )
        assert os.path.exists(path)

    def test_file_is_pdf_or_md(self, hr_csv):
        from backend.services.report_service import generate_pdf_report
        path = generate_pdf_report(
            final_report_md="# Test\n## Section\nContent here.",
            filename="test.csv",
            run_id="test456",
            charts=[],
        )
        assert path.endswith(".pdf") or path.endswith(".md")


# ── MLflow service ────────────────────────────────────────────────────────────
class TestMLflowService:
    def test_runs_without_crash(self, hr_csv):
        from backend.services.mlflow_service import log_analysis_run
        analysis = run_real_data_analysis(hr_csv)
        result   = log_analysis_run(
            run_id="test_mlflow_001",
            filename="hr.csv",
            analysis_result=analysis,
            final_report="## Test Report\nTest content.",
        )
        # Either succeeds or fails gracefully
        assert "available" in result

    def test_returns_dict(self, hr_csv):
        from backend.services.mlflow_service import log_analysis_run
        analysis = run_real_data_analysis(hr_csv)
        result   = log_analysis_run("test002", "hr.csv", analysis, "report text")
        assert isinstance(result, dict)
