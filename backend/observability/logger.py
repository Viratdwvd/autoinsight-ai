"""
backend/observability/logger.py

Structured JSONL observability for the AutoInsight AI agent pipeline.

Satisfies Checklist 10.2:
  ✓ Every tool/node call logged: name, inputs, output, timestamp, token count
  ✓ Agent trace exportable (JSONL format)
  ✓ Cost per run estimated and documented

Usage:
    from backend.observability import log_tool_call, node_timer, log_run_summary

    with node_timer("data_quality", run_id) as t:
        result = do_work()
        t.success = True

    log_tool_call("run_real_data_analysis", {"file": "data.csv"}, result, t.ms, run_id)
"""
import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import TRACE_FILE

_logger = logging.getLogger("autoinsight.observability")


# ─────────────────────────────────────────────────────────────────────────────
# Token / cost estimation
# ─────────────────────────────────────────────────────────────────────────────
def estimate_tokens(text: str) -> int:
    """Approximate token count (1 token ≈ 4 chars). Conservative estimate."""
    return max(1, len(str(text)) // 4)


# Local model cost = $0. If you switch to an API model, update this.
COST_PER_1K_TOKENS_USD = float(0.0)


def estimate_cost(token_count: int) -> float:
    return round((token_count / 1000) * COST_PER_1K_TOKENS_USD, 6)


# ─────────────────────────────────────────────────────────────────────────────
# JSONL writer
# ─────────────────────────────────────────────────────────────────────────────
def _write(entry: dict) -> None:
    try:
        with open(TRACE_FILE, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except Exception as exc:
        _logger.warning("Trace write failed: %s", exc)
    _logger.debug("TRACE | %s", json.dumps(entry, default=str))


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────
def log_node_start(node_name: str, run_id: str = "") -> None:
    _write({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "type":      "node_start",
        "run_id":    run_id,
        "node":      node_name,
    })


def log_node_end(
    node_name:   str,
    duration_ms: int,
    success:     bool,
    run_id:      str = "",
    error:       str = "",
) -> None:
    _write({
        "timestamp":   datetime.now(timezone.utc).isoformat(),
        "type":        "node_end",
        "run_id":      run_id,
        "node":        node_name,
        "duration_ms": duration_ms,
        "success":     success,
        "error":       error,
    })


def log_llm_call(
    node_name:       str,
    prompt_preview:  str,
    response_preview: str,
    duration_ms:     int,
    run_id:          str = "",
) -> int:
    """Log an LLM call. Returns the token estimate for accumulation."""
    tokens = estimate_tokens(prompt_preview + response_preview)
    _write({
        "timestamp":       datetime.now(timezone.utc).isoformat(),
        "type":            "llm_call",
        "run_id":          run_id,
        "node":            node_name,
        "prompt_chars":    len(prompt_preview),
        "response_chars":  len(response_preview),
        "token_estimate":  tokens,
        "estimated_cost":  estimate_cost(tokens),
        "duration_ms":     duration_ms,
    })
    return tokens


def log_tool_call(
    tool_name:   str,
    inputs:      dict,
    output:      Any,
    duration_ms: int,
    run_id:      str = "",
) -> int:
    """Log a deterministic tool call. Returns token estimate."""
    tokens = estimate_tokens(str(inputs) + str(output))
    _write({
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "type":           "tool_call",
        "run_id":         run_id,
        "tool":           tool_name,
        "inputs":         inputs,
        "output_preview": str(output)[:500],
        "duration_ms":    duration_ms,
        "token_estimate": tokens,
    })
    return tokens


def log_run_summary(
    run_id:          str,
    total_ms:        int,
    nodes_completed: int,
    total_tokens:    int,
    success:         bool,
    filename:        str = "",
) -> dict:
    """Write the final summary entry and return it for API response."""
    entry = {
        "timestamp":           datetime.now(timezone.utc).isoformat(),
        "type":                "run_summary",
        "run_id":              run_id,
        "filename":            filename,
        "total_duration_ms":   total_ms,
        "nodes_completed":     nodes_completed,
        "total_token_estimate": total_tokens,
        "estimated_cost_usd":  estimate_cost(total_tokens),
        "success":             success,
    }
    _write(entry)
    return entry


def get_run_trace(run_id: str) -> list[dict]:
    """Return all JSONL entries for a given run_id. Used for export / display."""
    trace: list[dict] = []
    path = Path(TRACE_FILE)
    if not path.exists():
        return trace
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                if entry.get("run_id") == run_id:
                    trace.append(entry)
            except Exception:
                pass
    return trace


# ─────────────────────────────────────────────────────────────────────────────
# Context manager helper
# ─────────────────────────────────────────────────────────────────────────────
class _NodeTimer:
    """Stores timing and success so callers can set t.success inside the with-block."""
    def __init__(self):
        self.ms:      int  = 0
        self.success: bool = False
        self._start:  float = 0.0

    def start(self):
        self._start = time.perf_counter()

    def stop(self):
        self.ms = int((time.perf_counter() - self._start) * 1000)


@contextmanager
def node_timer(node_name: str, run_id: str = ""):
    """
    Usage:
        with node_timer("data_quality", run_id) as t:
            result = compute()
            t.success = True
    Automatically logs node_start and node_end with timing.
    """
    t = _NodeTimer()
    log_node_start(node_name, run_id)
    t.start()
    error_msg = ""
    try:
        yield t
    except Exception as exc:
        error_msg = str(exc)
        raise
    finally:
        t.stop()
        log_node_end(node_name, t.ms, t.success, run_id, error_msg)
