"""
frontend/app.py

AutoInsight AI — Streamlit UI v2

Bugs fixed:
  Bug 1  — reads signal_ranking_output (not feature_importance_output)
  Bug 3  — charts loaded via backend URL (viz["url"]) not local filesystem path
  Bug 14 — spinner text updated: "signal ranking" not "feature importance"

Added (Checklist 10.2 observability):
  - Run ID display
  - Node execution trace table
  - Error log panel
  - Run summary (tokens, duration, nodes)
  - /trace/{run_id} export link
"""
import os
import requests
import streamlit as st
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="AutoInsight AI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_dataset_profile(csv_response: dict) -> dict:
    if not csv_response:
        return {}
    if "dataset_profile" in csv_response and isinstance(csv_response["dataset_profile"], dict):
        return csv_response["dataset_profile"]
    return {
        "filename":        csv_response.get("filename", "unknown.csv"),
        "shape":           csv_response.get("shape", {"rows": 0, "columns": 0}),
        "columns":         csv_response.get("columns", []),
        "missing_values":  csv_response.get("missing_values", {}),
        "preview":         csv_response.get("preview", []),
        "numeric_summary": csv_response.get("numeric_summary", {}),
    }


def backend_ok() -> bool:
    """Silent health-check against /health."""
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ── Session State ─────────────────────────────────────────────────────────────
for key in ("csv_response", "dataset_insight", "agentic_result"):
    if key not in st.session_state:
        st.session_state[key] = None
if "doc_uploaded" not in st.session_state:
    st.session_state.doc_uploaded = False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Workflow")
    st.markdown("""
1. **Upload context** (optional) — domain .txt/.md for RAG  
2. **Upload CSV** — any tabular dataset  
3. **Quick insight** — LLM + RAG summary  
4. **Deep analysis** — full 10-node agentic pipeline  
5. **Review** — charts, report, trace  
6. **Download** — final report (.md / .txt)
""")
    st.divider()

    # Backend status indicator
    if backend_ok():
        st.success("Backend: connected", icon="✅")
    else:
        st.error("Backend: unreachable\n\nRun: `uvicorn backend.main:app --reload`", icon="🔴")

    st.divider()
    st.caption(f"Backend: `{BACKEND_URL}`")


# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🤖 AutoInsight AI")
st.caption("Domain-Agnostic LLM + RAG + Agentic Data Analysis Platform")
st.divider()


# ═════════════════════════════════════════════════════════════════════════════
# STEP 1 — Upload Context Document
# ═════════════════════════════════════════════════════════════════════════════
st.header("1️⃣ Upload Business / Domain Context  *(optional)*")
st.caption("A .txt or .md file describing the dataset domain — indexed into ChromaDB for RAG.")

doc_file = st.file_uploader(
    "Upload context document",
    type=["txt", "md"],
    key="doc_uploader",
)

if doc_file is not None:
    if st.button("Upload Context Document", key="btn_upload_doc"):
        with st.spinner("Uploading and indexing context document…"):
            try:
                files = {"file": (doc_file.name, doc_file.getvalue(), doc_file.type)}
                res   = requests.post(f"{BACKEND_URL}/upload-doc", files=files, timeout=60)
                if res.status_code == 200:
                    data   = res.json()
                    chunks = data.get("chunks_ingested", data.get("chunks_added", 0))
                    st.success(f"✅ {data.get('message', 'Context uploaded.')}  |  Chunks indexed: **{chunks}**")
                    st.session_state.doc_uploaded = True
                else:
                    st.error(f"Upload failed ({res.status_code}): {res.text}")
            except Exception as exc:
                st.error(f"Connection error: {exc}")

if st.session_state.doc_uploaded:
    st.info("📚 Domain context is active — RAG will use it during analysis.", icon="ℹ️")

st.divider()


# ═════════════════════════════════════════════════════════════════════════════
# STEP 2 — Upload CSV
# ═════════════════════════════════════════════════════════════════════════════
st.header("2️⃣ Upload CSV Dataset")

csv_file = st.file_uploader("Upload a CSV file", type=["csv"], key="csv_uploader")

if csv_file is not None:
    if st.button("Upload CSV", key="btn_upload_csv"):
        with st.spinner("Uploading CSV and profiling dataset…"):
            try:
                files = {"file": (csv_file.name, csv_file.getvalue(), csv_file.type)}
                res   = requests.post(f"{BACKEND_URL}/upload-csv", files=files, timeout=60)
                if res.status_code == 200:
                    st.session_state.csv_response  = res.json()
                    st.session_state.dataset_insight = None
                    st.session_state.agentic_result  = None
                    st.success("✅ CSV uploaded and profiled successfully!")
                else:
                    st.error(f"Upload failed ({res.status_code}): {res.text}")
            except Exception as exc:
                st.error(f"Connection error: {exc}")

st.divider()


# ═════════════════════════════════════════════════════════════════════════════
# STEP 3 — Dataset Profile
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state.csv_response:
    csv_data = st.session_state.csv_response
    profile  = get_dataset_profile(csv_data)

    st.header("3️⃣ Dataset Profile")

    shape    = profile.get("shape", {})
    rows     = shape.get("rows", 0)
    cols     = shape.get("columns", 0)
    filename = csv_data.get("filename") or profile.get("filename", "unknown.csv")

    m1, m2, m3 = st.columns(3)
    m1.metric("Rows",     f"{rows:,}")
    m2.metric("Columns",  cols)
    m3.metric("Filename", filename)

    tab_cols, tab_missing, tab_preview, tab_numeric = st.tabs(
        ["📋 Columns", "❗ Missing Values", "👀 Preview", "📈 Numeric Summary"]
    )

    with tab_cols:
        columns = profile.get("columns", [])
        st.write(columns) if columns else st.info("No columns available.")

    with tab_missing:
        missing = profile.get("missing_values", {})
        if missing:
            mv_df = pd.DataFrame(
                [{"Column": k, "Missing Count": v} for k, v in missing.items()]
            )
            st.dataframe(mv_df, use_container_width=True, hide_index=True)
        else:
            st.success("No missing values detected.")

    with tab_preview:
        preview = profile.get("preview", [])
        if preview:
            st.dataframe(pd.DataFrame(preview), use_container_width=True)
        else:
            st.info("No preview available.")

    with tab_numeric:
        numeric_summary = profile.get("numeric_summary", {})
        if numeric_summary:
            ns_df = pd.DataFrame(numeric_summary).T
            st.dataframe(ns_df, use_container_width=True)
        else:
            st.info("No numeric columns found.")

    st.divider()


# ═════════════════════════════════════════════════════════════════════════════
# STEP 4 — Basic AI Insight
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state.csv_response:
    st.header("4️⃣ Quick AI Dataset Insight")
    st.caption("Fast LLM + RAG summary — no full pipeline.")

    if st.button("Generate Quick Insight", key="btn_insight"):
        with st.spinner("Generating insight…"):
            try:
                payload = {
                    "filename":     st.session_state.csv_response.get("filename"),
                    "summary_text": st.session_state.csv_response.get("summary_text", ""),
                }
                res = requests.post(f"{BACKEND_URL}/dataset-insight", json=payload, timeout=120)
                if res.status_code == 200:
                    data = res.json()
                    st.session_state.dataset_insight = (
                        data.get("answer") or data.get("insight") or "No insight returned."
                    )
                else:
                    st.error(f"Insight failed ({res.status_code}): {res.text}")
            except Exception as exc:
                st.error(f"Connection error: {exc}")

    if st.session_state.dataset_insight:
        st.markdown(st.session_state.dataset_insight)

    st.divider()


# ═════════════════════════════════════════════════════════════════════════════
# STEP 5 — Deep Agentic Analysis
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state.csv_response:
    st.header("5️⃣ Deep Agentic Analysis")
    st.caption(
        "Runs the full 10-node LangGraph pipeline: "
        "planner → tool analysis → target validation → data quality → KPI → "
        "signal ranking → visualizations → ML readiness → verifier → final report"
    )

    # Phase 2: user can override the auto-detected target column
    user_target_override = ""
    with st.expander("⚙️ Advanced Options", expanded=False):
        user_target_override = st.text_input(
            "Override target column (leave blank for auto-detection)",
            value="",
            placeholder="e.g.  Attrition  or  Profit",
            help="If the auto-detected target column is wrong, enter the correct column name here."
        )

    # Bug 14 fix: spinner text now says "signal ranking" not "feature importance"
    if st.button("🚀 Run Deep Agentic Analysis", key="btn_agentic", type="primary"):
        with st.spinner(
            "Running planner → tools → target validation → data quality → KPI → "
            "signal ranking → visualizations → ML readiness → verifier → final report…"
        ):
            try:
                payload = {
                    "filename":     st.session_state.csv_response.get("filename"),
                    "file_path":    st.session_state.csv_response.get("file_path"),
                    "summary_text": st.session_state.csv_response.get("summary_text", ""),
                    "user_target":  user_target_override.strip() or None,
                }
                res = requests.post(
                    f"{BACKEND_URL}/agentic-analysis",
                    json=payload,
                    timeout=660,   # slightly above server-side 600s timeout
                )
                if res.status_code == 200:
                    st.session_state.agentic_result = res.json()
                    st.success("✅ Deep agentic analysis completed!")
                elif res.status_code == 504:
                    st.error("Analysis timed out. Try a smaller dataset or increase ANALYSIS_TIMEOUT_S.")
                else:
                    st.error(f"Analysis failed ({res.status_code}): {res.text}")
            except requests.exceptions.Timeout:
                st.error("Request timed out. The analysis may still be running — refresh in a moment.")
            except Exception as exc:
                st.error(f"Connection error: {exc}")


# ═════════════════════════════════════════════════════════════════════════════
# STEP 6 — Show Results
# ═════════════════════════════════════════════════════════════════════════════
if st.session_state.agentic_result:
    result = st.session_state.agentic_result

    st.divider()
    st.header("6️⃣ Analysis Results")

    # ── Run metadata ─────────────────────────────────────────────────────────
    run_id      = result.get("run_id", "")
    run_summary = result.get("run_summary", {})
    error_log   = result.get("error_log", [])

    if run_summary:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Total duration",  f"{run_summary.get('total_duration_ms', 0) // 1000}s")
        r2.metric("Nodes completed", run_summary.get("nodes_completed", "—"))
        r3.metric("Token estimate",  f"~{run_summary.get('total_token_estimate', 0):,}")
        r4.metric("Est. cost",       f"${run_summary.get('estimated_cost_usd', 0.0):.4f}")

    if run_id:
        st.caption(f"Run ID: `{run_id}`  |  [View full trace]({BACKEND_URL}/trace/{run_id})")

    # ── Error log (non-fatal node errors) ────────────────────────────────────
    if error_log:
        with st.expander(f"⚠️ Non-fatal errors ({len(error_log)})", expanded=True):
            for err in error_log:
                st.warning(err)

    st.divider()

    # ── Agent output panels ───────────────────────────────────────────────────
    with st.expander("🧠 Planner Output", expanded=False):
        st.markdown(result.get("planner_output", "_No planner output._"))

    with st.expander("🛠️ Tool Analysis (deterministic)", expanded=False):
        st.text(result.get("tool_analysis_text", "_No tool analysis output._"))

    with st.expander("🎯 Target Validation", expanded=False):
        st.text(result.get("target_validation_output", "_No target validation output._"))

    with st.expander("🧹 Data Quality Agent", expanded=False):
        dq = result.get("data_quality_structured", {})
        if dq:
            score = dq.get("quality_score", "—")
            qs_col, _ = st.columns([1, 3])
            qs_col.metric("Quality Score", f"{score} / 100")

            if dq.get("critical_issues"):
                st.error("**Critical Issues**\n" + "\n".join(f"- {i}" for i in dq["critical_issues"]))
            if dq.get("moderate_issues"):
                st.warning("**Moderate Issues**\n" + "\n".join(f"- {i}" for i in dq["moderate_issues"]))
            if dq.get("recommendations"):
                st.info("**Recommendations**\n" + "\n".join(f"- {r}" for r in dq["recommendations"]))
        else:
            st.text(result.get("data_quality_output", "_No data quality output._"))

    with st.expander("📊 KPI Agent", expanded=False):
        kpi = result.get("kpi_structured", {})
        if kpi and kpi.get("metrics"):
            st.caption(f"Domain: **{kpi.get('domain', 'unknown')}**")
            kpi_df = pd.DataFrame(
                [{"Metric": k, "Value": v} for k, v in kpi["metrics"].items()]
            )
            st.dataframe(kpi_df, use_container_width=True, hide_index=True)
        else:
            st.text(result.get("kpi_output", "_No KPI output._"))

    # Bug 1 fix: reads signal_ranking_output (not feature_importance_output)
    with st.expander("⭐ Signal Ranking Agent", expanded=False):
        sr = result.get("signal_ranking_structured", {})
        if sr and sr.get("available") and sr.get("top_signals"):
            st.caption(
                f"Target: **{sr.get('target_column')}** | "
                f"Task: **{sr.get('task_type')}** | "
                f"Method: {sr.get('method', 'random_forest')}"
            )
            sr_df = pd.DataFrame(sr["top_signals"])
            st.bar_chart(sr_df.set_index("feature")["importance"])
            st.dataframe(sr_df, use_container_width=True, hide_index=True)
        else:
            st.text(result.get("signal_ranking_output", "_Signal ranking unavailable._"))

    with st.expander("📈 Visualization Agent Summary", expanded=False):
        st.text(result.get("visualization_summary", "_No visualization summary._"))

    with st.expander("🤖 ML Readiness Agent", expanded=False):
        mlr = result.get("ml_readiness_structured", {})
        if mlr:
            label = mlr.get("readiness_label", "Unknown")
            colour = (
                "green" if label == "Ready"
                else "orange" if "Conditionally" in label
                else "red"
            )
            st.markdown(f"**Readiness:** :{colour}[{label}]")
            if mlr.get("preprocessing_recommendations"):
                st.warning(
                    "**Preprocessing needed:**\n" +
                    "\n".join(f"- {r}" for r in mlr["preprocessing_recommendations"])
                )
            if mlr.get("baseline_model_suggestions"):
                st.info(
                    "**Suggested baseline models:**\n" +
                    "\n".join(f"- {m}" for m in mlr["baseline_model_suggestions"])
                )
            if mlr.get("class_imbalance_flag"):
                st.warning("⚠️ Class imbalance detected. Consider SMOTE or class_weight='balanced'.")
        else:
            st.text(result.get("ml_readiness_output", "_No ML readiness output._"))

    with st.expander("✅ Verifier Agent", expanded=False):
        st.markdown(result.get("verifier_output", "_No verifier output._"))

    # ── Final Report ──────────────────────────────────────────────────────────
    st.subheader("📌 Final Executive Report")
    final_report = result.get("final_report", "_No final report generated._")
    st.markdown(final_report)

    # ── Visualizations ────────────────────────────────────────────────────────
    visualizations = result.get("visualizations", [])
    if visualizations:
        st.subheader("📉 Generated Visualizations")
        for idx, viz in enumerate(visualizations, start=1):
            st.markdown(f"### {idx}. {viz.get('title', 'Untitled Visualization')}")

            meta_col, _ = st.columns([2, 1])
            with meta_col:
                st.caption(
                    f"Type: **{viz.get('chart_type', 'N/A')}**  |  "
                    f"Columns: `{', '.join(viz.get('columns', []))}`"
                )

            # Bug 3 fix: prefer URL path (served by FastAPI /charts/ endpoint)
            # Fall back to local filesystem path for co-located deployments
            url  = viz.get("url")
            path = viz.get("path")

            if url:
                try:
                    img_res = requests.get(f"{BACKEND_URL}{url}", timeout=10)
                    if img_res.status_code == 200:
                        st.image(img_res.content, use_column_width=True)
                    else:
                        # fallback to filesystem path if URL failed
                        if path and os.path.exists(path):
                            st.image(path, use_column_width=True)
                        else:
                            st.warning(f"Chart not available at {url}")
                except Exception:
                    if path and os.path.exists(path):
                        st.image(path, use_column_width=True)
            elif path and os.path.exists(path):
                st.image(path, use_column_width=True)

            interpretation = viz.get("interpretation")
            if interpretation:
                st.info(interpretation)

    # ── Agent Execution Trace (Checklist 10.2) ───────────────────────────────
    node_trace = result.get("node_trace", [])
    if node_trace:
        with st.expander("🔍 Agent Execution Trace", expanded=False):
            st.caption("Every node's execution time and outcome — satisfies Checklist 10.2 observability.")
            trace_df = pd.DataFrame(node_trace)
            trace_df["status"] = trace_df["success"].map({True: "✅", False: "❌"})
            trace_df["duration_s"] = (trace_df["duration_ms"] / 1000).round(2)
            st.dataframe(
                trace_df[["node", "status", "duration_s", "duration_ms"]].rename(
                    columns={"node": "Node", "status": "Status",
                             "duration_s": "Duration (s)", "duration_ms": "Duration (ms)"}
                ),
                use_container_width=True,
                hide_index=True,
            )
            if run_id:
                st.caption(f"Full JSONL trace: `GET {BACKEND_URL}/trace/{run_id}`")

    # ── Downloads ─────────────────────────────────────────────────────────────
    st.subheader("⬇️ Download Final Report")
    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="📄 Download as Markdown",
            data=final_report,
            file_name="autoinsight_final_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="📃 Download as Plain Text",
            data=final_report,
            file_name="autoinsight_final_report.txt",
            mime="text/plain",
            use_container_width=True,
        )


# ═════════════════════════════════════════════════════════════════════════════
# PHASE 2 ADDITIONS — rendered after the existing results section
# ═════════════════════════════════════════════════════════════════════════════

def _render_phase2_panels(result: dict, BACKEND_URL: str):
    """Render Phase 2 panels inside the existing results section."""

    def _show_chart(item: dict, caption: str = ""):
        """Fetch and display a chart using its URL, fall back to path."""
        url  = item.get("url")
        path = item.get("path")
        if url:
            try:
                r = requests.get(f"{BACKEND_URL}{url}", timeout=10)
                if r.status_code == 200:
                    st.image(r.content, use_column_width=True)
                    if caption: st.caption(caption)
                    return
            except Exception:
                pass
        if path and os.path.exists(path):
            st.image(path, use_column_width=True)
            if caption: st.caption(caption)

    # ── Model Comparison ─────────────────────────────────────────────────────
    mc = result.get("model_comparison_structured", {})
    with st.expander("🏆 Model Comparison  (Baseline + 3 models)", expanded=True):
        if not mc or not mc.get("available"):
            reason = mc.get("reason", "Not available") if mc else "Not available"
            st.info(f"Model comparison skipped: {reason}")
        else:
            # Metrics table
            rows       = mc.get("rows", [])
            best_model = mc.get("best_model", "")
            primary    = mc.get("primary_metric", "cv_f1_macro")
            task       = mc.get("task_type", "")

            st.caption(
                f"Target: **{mc.get('target_col')}**  |  Task: **{task}**  |  "
                f"CV folds: {mc.get('n_folds', 3)}  |  Features: {mc.get('n_features')}"
            )

            if rows:
                metric_cols = [k for k in rows[0].keys()
                               if k not in ("model", "error", "train_ms")]
                df_rows = []
                for r in rows:
                    row_data = {"Model": r["model"]}
                    for col in metric_cols:
                        row_data[col] = r.get(col, "—")
                    row_data["Train ms"] = r.get("train_ms", "—")
                    row_data["Best"]     = "✅" if r["model"] == best_model else ""
                    df_rows.append(row_data)

                mc_df = pd.DataFrame(df_rows)
                st.dataframe(mc_df, use_container_width=True, hide_index=True)

            # Charts
            charts = mc.get("charts", {})
            if charts:
                c1, c2 = st.columns(2)
                if "model_comparison" in charts:
                    with c1:
                        _show_chart(charts["model_comparison"], "CV Score by Model")
                if "confusion_matrix" in charts:
                    with c2:
                        _show_chart(charts["confusion_matrix"], "Confusion Matrix")
                if "roc_curve" in charts:
                    col, _ = st.columns(2)
                    with col:
                        auc = charts["roc_curve"].get("auc")
                        _show_chart(charts["roc_curve"],
                                    f"ROC Curve  |  AUC = {auc:.3f}" if auc else "ROC Curve")
                if "learning_curves" in charts:
                    col, _ = st.columns(2)
                    with col:
                        _show_chart(charts["learning_curves"],
                                    "Learning Curves — train vs validation (overfitting check)")

            # Best model callout
            bs = mc.get("best_score")
            if best_model:
                st.success(
                    f"**Best model:** {best_model}  |  "
                    f"{primary}: **{bs}**"
                )

    # ── SHAP Explainability ──────────────────────────────────────────────────
    shap = result.get("shap_structured", {})
    with st.expander("🔬 SHAP Explainability  (why the model predicts what it predicts)", expanded=True):
        if not shap or not shap.get("available"):
            reason = shap.get("reason", "Not available") if shap else "Not available"
            st.info(f"SHAP analysis skipped: {reason}")
        else:
            st.caption(
                f"Explainer: **{shap.get('explainer_type')}**  |  "
                f"Model: **{shap.get('model_class')}**  |  "
                f"Samples analysed: {shap.get('n_samples')}"
            )

            impacts = shap.get("feature_impacts", [])
            if impacts:
                imp_df = pd.DataFrame(impacts[:15])
                imp_df.columns = [c.title() for c in imp_df.columns]
                st.dataframe(imp_df, use_container_width=True, hide_index=True)

            charts = shap.get("charts", {})
            if "shap_bar" in charts:
                _show_chart(charts["shap_bar"], "SHAP Feature Importance (global)")
            if "shap_beeswarm" in charts:
                _show_chart(charts["shap_beeswarm"],
                            "SHAP Summary — direction of each feature's influence")

    # ── MLflow ───────────────────────────────────────────────────────────────
    mlflow = result.get("mlflow_result", {})
    if mlflow.get("available"):
        with st.expander("📊 MLflow Experiment Tracking", expanded=False):
            st.success(f"Run logged to MLflow — ID: `{mlflow.get('mlflow_run_id')}`")
            st.info(mlflow.get("ui_hint",
                               "Run `mlflow ui --port 5001` to view the experiment tracker."))
    elif mlflow and not mlflow.get("available"):
        with st.expander("📊 MLflow Experiment Tracking", expanded=False):
            st.warning(f"MLflow logging skipped: {mlflow.get('reason', 'Not available')}")

    # ── PDF Download ─────────────────────────────────────────────────────────
    pdf_path = result.get("pdf_report_path", "")
    run_id   = result.get("run_id", "")
    if run_id:
        st.subheader("📥 Download PDF Report")
        pdf_url = f"{BACKEND_URL}/download-pdf/{run_id}"
        try:
            r = requests.get(pdf_url, timeout=10)
            if r.status_code == 200:
                st.download_button(
                    label="📄 Download PDF Report",
                    data=r.content,
                    file_name=f"autoinsight_report_{run_id[:8]}.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    type="primary",
                )
            else:
                st.info("PDF not available — download the markdown report above.")
        except Exception:
            st.info("PDF download unavailable — use the markdown buttons above.")


# Inject Phase 2 panels into the existing results block
# (called automatically when agentic_result is populated)
_PHASE2_INJECTED = False
if st.session_state.agentic_result and not _PHASE2_INJECTED:
    _render_phase2_panels(st.session_state.agentic_result, BACKEND_URL)
