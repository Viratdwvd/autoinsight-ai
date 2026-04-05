"""
backend/agents/nodes.py

All 10 LangGraph node functions.

Fixes applied:
  Bug 5  — LLM now reads OLLAMA_MODEL from config (not hardcoded)
  Bug 9  — Every node wrapped in try/except; errors go to state["error_log"]
  Bug 11 — retrieve_relevant_context called only in planner_node (not duplicated)
  10.2   — Every node logs start/end/duration via observability module
  10.2   — System prompts are explicit and role-specific (Component 1: Brain)
"""
import time
import logging

from langchain_ollama import ChatOllama

from backend.config import OLLAMA_MODEL, LLM_TEMPERATURE
from backend.agents.state import AgentState
from backend.tools.analysis_tools import (
    run_real_data_analysis,
    build_tool_analysis_text,
    build_data_quality_report,
    build_data_quality_text,
    build_kpi_report,
    build_kpi_text,
    build_ml_readiness_report,
    build_ml_readiness_text,
)
from backend.tools.visualization_tools import generate_recommended_visualizations
from backend.rag.retrieve import retrieve_relevant_context
from backend.observability.logger import (
    node_timer, log_llm_call, log_tool_call
)

_log = logging.getLogger("autoinsight.nodes")

# ── Shared LLM — reads from config (Bug 5 fix) ───────────────────────────────
llm = ChatOllama(model=OLLAMA_MODEL, temperature=LLM_TEMPERATURE)


def _call_llm(node_name: str, prompt: str, run_id: str) -> str:
    """Invoke the LLM and log the call with timing and token estimate."""
    t0 = time.perf_counter()
    response = llm.invoke(prompt)
    ms = int((time.perf_counter() - t0) * 1000)
    content = response.content if hasattr(response, "content") else str(response)
    log_llm_call(node_name, prompt[:300], content[:300], ms, run_id)
    return content


def _append_error(state: AgentState, msg: str) -> None:
    state.setdefault("error_log", [])
    state["error_log"].append(msg)
    _log.warning("Node error: %s", msg)


def _record_trace(state: AgentState, node: str, ms: int, success: bool) -> None:
    state.setdefault("node_trace", [])
    state["node_trace"].append({"node": node, "duration_ms": ms, "success": success})


# ── 1. Planner Node ──────────────────────────────────────────────────────────
def planner_node(state: AgentState) -> AgentState:
    """
    ROLE: Analysis Planner
    Reads the dataset summary + retrieved domain context.
    Outputs a structured analysis plan for the downstream nodes.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        # Bug 11 fix: RAG retrieval happens ONLY here, not again in main.py
        context = retrieve_relevant_context(state["summary_text"], k=3)
        state["retrieved_context"] = context

        prompt = f"""You are the PLANNER AGENT for an autonomous data analytics system.

Your role:
- Read the dataset summary and domain context below
- Identify the most important analysis priorities
- Outline what the downstream agents should focus on
- Be concise, structured, and conservative — do NOT make unsupported claims

Dataset Summary:
{state["summary_text"]}

Retrieved Domain Context:
{context}

Output a short structured analysis plan covering:
1. Likely domain and business context
2. Key target/outcome questions
3. Data quality concerns to investigate
4. Signal ranking priorities
5. Recommended visualization angles
6. ML readiness considerations
"""
        state["planner_output"] = _call_llm("planner", prompt, run_id)
        ms = int((time.perf_counter() - t0) * 1000)
        _record_trace(state, "planner", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["planner_output"] = f"[Planner unavailable: {exc}]"
        _record_trace(state, "planner", ms, False)
        _append_error(state, f"planner: {exc}")
    return state


# ── 2. Tool Analysis Node ─────────────────────────────────────────────────────
def tool_analysis_node(state: AgentState) -> AgentState:
    """
    ROLE: Core Deterministic Analyst (tool-based, no LLM)
    Runs the full pandas/sklearn analysis pipeline on the CSV.
    Output is structured data — no hallucination possible.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        result = run_real_data_analysis(state["file_path"])
        text   = build_tool_analysis_text(result)
        ms = int((time.perf_counter() - t0) * 1000)
        log_tool_call("run_real_data_analysis", {"file_path": state["file_path"]}, text[:200], ms, run_id)
        state["tool_analysis_result"] = result
        state["tool_analysis_text"]   = text
        _record_trace(state, "tool_analysis", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["tool_analysis_result"] = {}
        state["tool_analysis_text"]   = f"[Tool analysis failed: {exc}]"
        _record_trace(state, "tool_analysis", ms, False)
        _append_error(state, f"tool_analysis: {exc}")
    return state


# ── 3. Target Validation Node ────────────────────────────────────────────────
def target_validation_node(state: AgentState) -> AgentState:
    """
    ROLE: Target Column Validator (deterministic)
    Reads target detection results from tool analysis and formats a structured report.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        target_info = state.get("tool_analysis_result", {}).get("target_analysis", {})

        lines = ["TARGET VALIDATION AGENT REPORT", "=" * 50]
        target_col    = target_info.get("target_column")
        task_type     = target_info.get("task_type", "unknown")
        confidence    = target_info.get("confidence", "low")
        ambiguous     = target_info.get("ambiguous", False)
        alt_targets   = target_info.get("alternate_targets", [])
        note          = target_info.get("note", "")

        lines += [
            f"Selected Target Column: {target_col}",
            f"Task Type: {task_type}",
            f"Confidence: {confidence}",
            f"Ambiguous Target: {ambiguous}",
        ]
        if alt_targets:
            lines.append(f"Alternate Targets: {alt_targets}")
        lines.append(f"Selection Note: {note}")
        lines.append("")

        candidates = target_info.get("candidates", [])
        if candidates:
            lines.append("Top Candidate Targets:")
            for c in candidates[:5]:
                reasons = ", ".join(c.get("reasons", []))
                lines.append(
                    f"- {c.get('column')} | score={c.get('score')} | "
                    f"nunique={c.get('nunique')} | dtype={c.get('dtype')} | reasons={reasons}"
                )
        else:
            lines.append("No strong target candidates found.")

        state["target_validation_output"]    = "\n".join(lines)
        state["target_validation_structured"] = target_info
        ms = int((time.perf_counter() - t0) * 1000)
        _record_trace(state, "target_validation", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["target_validation_output"]    = f"[Target validation failed: {exc}]"
        state["target_validation_structured"] = {}
        _record_trace(state, "target_validation", ms, False)
        _append_error(state, f"target_validation: {exc}")
    return state


# ── 4. Data Quality Node ──────────────────────────────────────────────────────
def data_quality_node(state: AgentState) -> AgentState:
    """
    ROLE: Data Quality Inspector (deterministic)
    Computes a quality score, issues list, and recommendations from tool analysis.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        analysis_result = state.get("tool_analysis_result", {})
        dq      = build_data_quality_report(analysis_result)
        dq_text = build_data_quality_text(dq)

        state["data_quality_structured"] = dq
        state["data_quality_output"]     = dq_text
        ms = int((time.perf_counter() - t0) * 1000)
        log_tool_call("build_data_quality_report", {}, dq_text[:200], ms, run_id)
        _record_trace(state, "data_quality", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["data_quality_structured"] = {}
        state["data_quality_output"]     = f"[Data quality failed: {exc}]"
        _record_trace(state, "data_quality", ms, False)
        _append_error(state, f"data_quality: {exc}")
    return state


# ── 5. KPI Node ───────────────────────────────────────────────────────────────
def kpi_node(state: AgentState) -> AgentState:
    """
    ROLE: KPI Calculator (deterministic, domain-aware)
    Computes domain-specific and generic numeric KPIs from the raw CSV.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        analysis_result = state.get("tool_analysis_result", {})
        kpi      = build_kpi_report(state["file_path"], analysis_result)
        kpi_text = build_kpi_text(kpi)

        state["kpi_structured"] = kpi
        state["kpi_output"]     = kpi_text
        ms = int((time.perf_counter() - t0) * 1000)
        log_tool_call("build_kpi_report", {"domain": kpi.get("domain")}, kpi_text[:200], ms, run_id)
        _record_trace(state, "kpi", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["kpi_structured"] = {}
        state["kpi_output"]     = f"[KPI calculation failed: {exc}]"
        _record_trace(state, "kpi", ms, False)
        _append_error(state, f"kpi: {exc}")
    return state


# ── 6. Signal Ranking Node (was: feature_importance_node) ────────────────────
def signal_ranking_node(state: AgentState) -> AgentState:
    """
    ROLE: Signal Ranking Analyst (deterministic, Random Forest-based)
    Computes model-based signal importance. Does NOT claim causality.
    BUG FIX: Now correctly writes to signal_ranking_* keys (was feature_importance_*)
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        sr = state.get("tool_analysis_result", {}).get("signal_ranking", {})

        lines = ["SIGNAL RANKING AGENT REPORT", "=" * 50]
        if sr.get("available", False):
            lines += [
                f"Target Used: {sr.get('target_column')}",
                f"Task Type: {sr.get('task_type', 'unknown')}",
                f"Method: {sr.get('method', 'unknown')} (model-based, not causal)",
                "Top Signals:",
            ]
            for feat in sr.get("top_signals", []):
                lines.append(f"- {feat['feature']}: {feat['importance']}")
        else:
            lines.append(f"Signal ranking unavailable: {sr.get('reason', 'Unknown reason')}")

        # BUG FIX: write to signal_ranking_* not feature_importance_*
        state["signal_ranking_output"]    = "\n".join(lines)
        state["signal_ranking_structured"] = sr
        ms = int((time.perf_counter() - t0) * 1000)
        _record_trace(state, "signal_ranking", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["signal_ranking_output"]    = f"[Signal ranking failed: {exc}]"
        state["signal_ranking_structured"] = {}
        _record_trace(state, "signal_ranking", ms, False)
        _append_error(state, f"signal_ranking: {exc}")
    return state


# ── 7. Visualization Tool Node ────────────────────────────────────────────────
def visualization_tool_node(state: AgentState) -> AgentState:
    """
    ROLE: Autonomous Visualization Engine (deterministic)
    Generates up to 6 charts based on column types and correlation results.
    Charts saved to CHARTS_DIR; URL paths returned for frontend display.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        analysis_result = state.get("tool_analysis_result", {})
        visualizations  = generate_recommended_visualizations(
            file_path=state["file_path"],
            analysis_result=analysis_result,
        )
        chart_paths = [viz["path"] for viz in visualizations if "path" in viz]

        summary_lines = ["AUTONOMOUS VISUALIZATION AGENT REPORT"]
        if visualizations:
            for viz in visualizations:
                summary_lines += [
                    f"- {viz.get('title', 'Untitled')}",
                    f"  Type: {viz.get('chart_type', 'N/A')}",
                    f"  Columns: {viz.get('columns', [])}",
                    f"  Interpretation: {viz.get('interpretation', 'No interpretation')}",
                ]
        else:
            summary_lines.append("- No suitable visualizations generated.")

        state["visualizations"]       = visualizations
        state["chart_paths"]          = chart_paths
        state["visualization_summary"] = "\n".join(summary_lines)
        ms = int((time.perf_counter() - t0) * 1000)
        log_tool_call("generate_recommended_visualizations",
                      {"file": state["file_path"]}, f"{len(visualizations)} charts", ms, run_id)
        _record_trace(state, "visualization_tool", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["visualizations"]       = []
        state["chart_paths"]          = []
        state["visualization_summary"] = f"[Visualization failed: {exc}]"
        _record_trace(state, "visualization_tool", ms, False)
        _append_error(state, f"visualization_tool: {exc}")
    return state


# ── 8. ML Readiness Node ──────────────────────────────────────────────────────
def ml_readiness_node(state: AgentState) -> AgentState:
    """
    ROLE: ML Readiness Assessor (deterministic)
    Evaluates whether the dataset is Ready / Conditionally Ready / Not Ready
    for supervised learning based on target quality, missing data, and duplicates.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        analysis_result = state.get("tool_analysis_result", {})
        mlr      = build_ml_readiness_report(analysis_result, state["file_path"])
        mlr_text = build_ml_readiness_text(mlr)

        state["ml_readiness_structured"] = mlr
        state["ml_readiness_output"]     = mlr_text
        ms = int((time.perf_counter() - t0) * 1000)
        log_tool_call("build_ml_readiness_report", {}, mlr_text[:200], ms, run_id)
        _record_trace(state, "ml_readiness", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["ml_readiness_structured"] = {}
        state["ml_readiness_output"]     = f"[ML readiness failed: {exc}]"
        _record_trace(state, "ml_readiness", ms, False)
        _append_error(state, f"ml_readiness: {exc}")
    return state


# ── 9. Verifier Node ──────────────────────────────────────────────────────────
def verifier_node(state: AgentState) -> AgentState:
    """
    ROLE: QA Reviewer (LLM-based)
    Critiques the analysis for weak claims, ambiguous targets, and chart issues.
    System prompt explicitly constrains the model to evidence-grounded critique only.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        prompt = f"""You are a strict senior data analyst and QA reviewer.

ROLE: Verify the correctness and honesty of the generated analysis.
RULES:
1. Identify weak claims, overstatements, or unsupported conclusions.
2. Check if the selected target is ambiguous — if so, flag it explicitly.
3. Distinguish model-based signal ranking from causal relationships.
4. Flag identifier-like columns used in charts as weak choices.
5. Be concise — focus only on critique, caveats, and validation notes.
6. Do NOT repeat the full report. Identify specific issues only.

ANALYSIS INPUTS:

Planner Output:
{state.get("planner_output", "")}

Tool Analysis:
{state.get("tool_analysis_text", "")}

Target Validation:
{state.get("target_validation_output", "")}

Data Quality:
{state.get("data_quality_output", "")}

KPI Summary:
{state.get("kpi_output", "")}

Signal Ranking:
{state.get("signal_ranking_output", "")}

Visualization Summary:
{state.get("visualization_summary", "")}

ML Readiness:
{state.get("ml_readiness_output", "")}

Retrieved Context:
{state.get("retrieved_context", "N/A")}

Return a concise markdown verification report with sections:
## Analysis Priorities
## Validation Notes
## Issues Found
## Risks / Cautions
## Recommendations
"""
        state["verifier_output"] = _call_llm("verifier", prompt, run_id)
        ms = int((time.perf_counter() - t0) * 1000)
        _record_trace(state, "verifier", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["verifier_output"] = f"[Verifier unavailable: {exc}]"
        _record_trace(state, "verifier", ms, False)
        _append_error(state, f"verifier: {exc}")
    return state


# ── 10. Final Report Node ─────────────────────────────────────────────────────
def final_report_node(state: AgentState) -> AgentState:
    """
    ROLE: Executive Report Writer (LLM-based)
    Synthesizes all deterministic tool outputs + verifier critique into
    a polished executive markdown report. Conservative — no overclaiming.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        mc_text   = state.get("model_comparison_output", "N/A")
        shap_text = state.get("shap_output", "N/A")

        prompt = f"""You are a senior data analyst writing a polished executive analytics report.

RULES:
1. Be accurate and conservative — do NOT exaggerate findings.
2. If target selection is ambiguous, say so and recommend manual confirmation.
3. Use the term "Signal Ranking" not "Feature Importance".
4. If ML readiness is not fully clean, say "Conditionally Ready" or "Requires preprocessing".
5. Do NOT repeat the verification section verbatim.
6. Do NOT claim causality from correlations or signal ranking scores.
7. Reference model comparison results and SHAP findings where relevant.

INPUTS:

Planner:
{state.get("planner_output", "N/A")}

Tool Analysis:
{state.get("tool_analysis_text", "N/A")}

Target Validation:
{state.get("target_validation_output", "N/A")}

Data Quality:
{state.get("data_quality_output", "N/A")}

KPI:
{state.get("kpi_output", "N/A")}

Signal Ranking:
{state.get("signal_ranking_output", "N/A")}

Model Comparison:
{mc_text}

SHAP Explainability:
{shap_text}

Visualization Summary:
{state.get("visualization_summary", "N/A")}

ML Readiness:
{state.get("ml_readiness_output", "N/A")}

Verifier Notes:
{state.get("verifier_output", "N/A")}

Retrieved Business Context:
{state.get("retrieved_context", "N/A")}

Write the report in markdown with exactly this structure:

# AutoInsight AI — Final Analysis Report

## Executive Summary

## Target Validation

## Key Data Quality Findings

## Key Statistical / Analytical Findings

## KPI Highlights

## Signal Ranking Highlights

## Model Comparison Results

## SHAP Explainability Insights

## Visualization Insights

## ML Readiness Assessment

## Risks / Cautions

## Actionable Recommendations

## Conclusion
"""
        state["final_report"] = _call_llm("final_report", prompt, run_id)

        # MLflow: log completed run
        all_charts = state.get("visualizations", [])
        mc = state.get("model_comparison_structured", {})
        if mc.get("charts"):
            for v in mc["charts"].values():
                all_charts.append(v)
        sr = state.get("shap_structured", {})
        if sr.get("charts"):
            for v in sr["charts"].values():
                all_charts.append(v)

        mlflow_result = log_analysis_run(
            run_id=run_id,
            filename=state.get("filename", ""),
            analysis_result=state.get("tool_analysis_result", {}),
            final_report=state["final_report"],
            model_comparison=mc,
            shap_result=sr,
            data_quality=state.get("data_quality_structured", {}),
            chart_paths=[v.get("path") for v in all_charts if v.get("path")],
        )
        state["mlflow_result"] = mlflow_result

        # PDF: generate downloadable report
        try:
            pdf_path = generate_pdf_report(
                final_report_md=state["final_report"],
                filename=state.get("filename", ""),
                run_id=run_id,
                charts=state.get("visualizations", []),
                model_comparison=mc,
                shap_result=sr,
                data_quality=state.get("data_quality_structured", {}),
            )
            state["pdf_report_path"] = pdf_path
        except Exception as pdf_exc:
            state["pdf_report_path"] = ""
            _append_error(state, f"pdf_generation: {pdf_exc}")

        ms = int((time.perf_counter() - t0) * 1000)
        _record_trace(state, "final_report", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["final_report"] = f"[Final report generation failed: {exc}]"
        _record_trace(state, "final_report", ms, False)
        _append_error(state, f"final_report: {exc}")
    return state


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 2 NODES
# ═════════════════════════════════════════════════════════════════════════════

from backend.tools.model_tools import run_model_comparison
from backend.tools.explainability_tools import run_shap_analysis
from backend.services.mlflow_service import log_analysis_run
from backend.services.report_service import generate_pdf_report


# ── 11. Model Comparison Node ─────────────────────────────────────────────────
def model_comparison_node(state: AgentState) -> AgentState:
    """
    ROLE: Model Comparison Engine (deterministic)
    Trains and cross-validates: Baseline, LogReg/Ridge, Random Forest,
    Gradient Boosting. Returns metrics table, confusion matrix, ROC, learning curves.
    Saves best model as .joblib.
    Satisfies Checklist 10.1: baseline + 3 models + CV + confusion matrix + ROC.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        result = run_model_comparison(
            file_path=state["file_path"],
            analysis_result=state.get("tool_analysis_result", {}),
            user_target=state.get("user_target"),
        )

        if result.get("available"):
            lines = [result.get("summary_text", "")]
            # Add chart summary
            for k, v in result.get("charts", {}).items():
                lines.append(f"Chart generated: {k} → {v.get('url', '')}")
            text = "\n".join(lines)
        else:
            text = f"Model comparison not available: {result.get('reason', 'unknown')}"

        state["model_comparison_structured"] = result
        state["model_comparison_output"]     = text
        ms = int((time.perf_counter() - t0) * 1000)
        log_tool_call("run_model_comparison",
                      {"target": result.get("target_col"), "task": result.get("task_type")},
                      text[:200], ms, run_id)
        _record_trace(state, "model_comparison", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["model_comparison_structured"] = {}
        state["model_comparison_output"]     = f"[Model comparison failed: {exc}]"
        _record_trace(state, "model_comparison", ms, False)
        _append_error(state, f"model_comparison: {exc}")
    return state


# ── 12. SHAP Node ─────────────────────────────────────────────────────────────
def shap_node(state: AgentState) -> AgentState:
    """
    ROLE: SHAP Explainability Analyst (deterministic + SHAP library)
    Loads saved model from model_comparison, computes SHAP values, generates
    summary bar chart and beeswarm plot, returns per-feature direction + impact.
    Satisfies Checklist 10.1: at least one explainability method applied.
    """
    run_id = state.get("run_id", "")
    t0 = time.perf_counter()
    try:
        mc = state.get("model_comparison_structured", {})
        model_path = mc.get("model_path", "")

        result = run_shap_analysis(
            file_path=state["file_path"],
            analysis_result=state.get("tool_analysis_result", {}),
            model_path=model_path,
            user_target=state.get("user_target"),
        )

        text = result.get("summary_text", "SHAP analysis not available.")
        state["shap_structured"] = result
        state["shap_output"]     = text
        ms = int((time.perf_counter() - t0) * 1000)
        log_tool_call("run_shap_analysis", {"model_path": model_path}, text[:200], ms, run_id)
        _record_trace(state, "shap", ms, True)
    except Exception as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        state["shap_structured"] = {}
        state["shap_output"]     = f"[SHAP analysis failed: {exc}]"
        _record_trace(state, "shap", ms, False)
        _append_error(state, f"shap: {exc}")
    return state
