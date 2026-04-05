"""
tests/test_api.py

FastAPI endpoint tests (no Ollama required — mocked where needed).
Satisfies Checklist 10.1: FastAPI endpoint created with input validation + error handling.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import csv
import pytest
from unittest.mock import patch
from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


# ── /health ───────────────────────────────────────────────────────────────────
def test_health_ok():
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_root_ok():
    res = client.get("/")
    assert res.status_code == 200
    assert "message" in res.json()


# ── /upload-csv ───────────────────────────────────────────────────────────────
def test_upload_csv_valid(tmp_path):
    path = tmp_path / "sample.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["age", "salary", "attrition"])
        w.writerows([[25, 50000, "Yes"], [32, 75000, "No"], [45, 90000, "No"]])

    with open(path, "rb") as f:
        res = client.post("/upload-csv", files={"file": ("sample.csv", f, "text/csv")})

    assert res.status_code == 200
    data = res.json()
    assert data["filename"].endswith(".csv")
    assert "file_path"       in data
    assert "summary_text"    in data
    assert "dataset_profile" in data


def test_upload_csv_wrong_type(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("not a csv")
    with open(path, "rb") as f:
        res = client.post("/upload-csv", files={"file": ("bad.txt", f, "text/plain")})
    assert res.status_code == 400


# ── /agentic-analysis input validation ───────────────────────────────────────
def test_agentic_analysis_missing_file_path():
    """Should return 400 when file_path is missing."""
    res = client.post("/agentic-analysis", json={"filename": "test.csv"})
    assert res.status_code == 400


def test_agentic_analysis_invalid_path():
    """Should return 400 for path outside UPLOAD_DIR."""
    res = client.post(
        "/agentic-analysis",
        json={"filename": "evil.csv", "file_path": "/etc/passwd"},
    )
    assert res.status_code == 400


def test_agentic_analysis_nonexistent_file(tmp_path):
    """Should return 404 for file that doesn't exist."""
    from backend.config import UPLOAD_DIR
    fake_path = os.path.join(UPLOAD_DIR, "definitely_does_not_exist.csv")
    res = client.post(
        "/agentic-analysis",
        json={"filename": "ghost.csv", "file_path": fake_path},
    )
    assert res.status_code == 404
