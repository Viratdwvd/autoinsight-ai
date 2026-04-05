"""
backend/services/report_service.py

Phase 2 — PDF Report Generator using fpdf2.

Converts the final markdown analysis report into a downloadable PDF with:
  - Header block (title, filename, date, run ID)
  - Executive summary section
  - Data quality score callout
  - Embedded visualisation images (charts)
  - Model comparison table
  - SHAP feature importance table
  - Consistent page numbering and footer
"""
import os
import re
import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

_log = logging.getLogger("autoinsight.report_service")

REPORTS_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "generated_reports"
)
os.makedirs(REPORTS_DIR, exist_ok=True)


def generate_pdf_report(
    final_report_md:    str,
    filename:           str,
    run_id:             str,
    charts:             List[Dict[str, Any]],
    model_comparison:   Optional[Dict[str, Any]] = None,
    shap_result:        Optional[Dict[str, Any]] = None,
    data_quality:       Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generate a PDF report and return its filesystem path.
    Falls back to a plain-text .md file if fpdf2 is not installed.
    """
    try:
        from fpdf import FPDF, XPos, YPos
    except ImportError:
        _log.warning("fpdf2 not installed — saving as .md instead")
        return _save_markdown_fallback(final_report_md, run_id)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()

    # ── Fonts (built-in only for portability) ─────────────────────────────
    TITLE_FONT   = ("Helvetica", "B", 18)
    HEAD2_FONT   = ("Helvetica", "B", 13)
    HEAD3_FONT   = ("Helvetica", "B", 11)
    BODY_FONT    = ("Helvetica", "",  10)
    SMALL_FONT   = ("Helvetica", "",   8)
    CAPTION_FONT = ("Helvetica", "I",  9)

    def set_font(spec):
        pdf.set_font(*spec)

    def add_heading(text: str, level: int = 2):
        spec = HEAD2_FONT if level == 2 else HEAD3_FONT
        pdf.set_fill_color(235, 241, 251)
        pdf.set_text_color(24, 95, 165)
        set_font(spec)
        pdf.cell(0, 8, _clean(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(2)

    def add_body(text: str):
        set_font(BODY_FONT)
        # wrap long lines
        for line in text.splitlines():
            clean = _clean(line)
            if clean:
                pdf.multi_cell(0, 5, clean, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

    def add_kv_row(key: str, value: str):
        set_font(("Helvetica", "B", 10))
        pdf.cell(60, 6, _clean(key) + ":", new_x=XPos.RIGHT)
        set_font(BODY_FONT)
        pdf.multi_cell(0, 6, _clean(str(value)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def _clean(s: str) -> str:
        """Strip markdown syntax and non-latin-1 chars for FPDF encoding."""
        s = str(s)
        # Replace common Unicode punctuation with ASCII equivalents
        s = s.replace("—", "-").replace("–", "-")   # em/en dash
        s = s.replace("’", "'").replace("‘", "'")   # smart quotes
        s = s.replace("“", '"').replace("”", '"')   # smart double quotes
        s = s.replace("→", "->").replace("←", "<-") # arrows
        s = s.replace("✓", "OK").replace("✗", "X")  # check/cross
        s = s.replace("✔", "OK").replace("✘", "X")
        s = s.replace("↑", "^").replace("↓", "v")   # up/down arrows
        s = s.replace("°", " deg")                        # degree sign
        # Strip markdown markers
        s = re.sub(r"[#*`_~>]", "", s)
        # Final fallback: encode to latin-1, replacing anything that remains
        s = s.encode("latin-1", errors="replace").decode("latin-1")
        return s.strip()

    # ── Cover block ─────────────────────────────────────────────────────────
    pdf.set_fill_color(24, 95, 165)
    pdf.rect(0, 0, 210, 38, "F")
    pdf.set_text_color(255, 255, 255)
    set_font(TITLE_FONT)
    pdf.set_xy(10, 8)
    pdf.cell(190, 12, "AutoInsight AI - Analysis Report", align="C",
             new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    set_font(SMALL_FONT)
    pdf.set_xy(10, 24)
    pdf.cell(190, 6,
             f"File: {_clean(filename)}   |   Run ID: {run_id}   |   {datetime.now().strftime('%Y-%m-%d %H:%M')}",
             align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_text_color(0, 0, 0)
    pdf.set_y(44)

    # ── Data quality callout ─────────────────────────────────────────────────
    if data_quality:
        score = data_quality.get("quality_score", "—")
        colour = (46, 139, 87) if int(score) >= 80 else (204, 121, 0) if int(score) >= 60 else (178, 34, 34)
        pdf.set_fill_color(*colour)
        pdf.set_text_color(255, 255, 255)
        set_font(("Helvetica", "B", 11))
        pdf.cell(0, 8, f"  Data Quality Score: {score} / 100",
                 new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        pdf.set_text_color(0, 0, 0)
        pdf.ln(3)

    # ── Markdown → sections ──────────────────────────────────────────────────
    current_section = ""
    for line in final_report_md.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("## "):
            current_section = stripped[3:]
            add_heading(current_section, 2)
        elif stripped.startswith("### "):
            add_heading(stripped[4:], 3)
        elif stripped.startswith("# "):
            pass  # top-level title already in header
        else:
            add_body(stripped)

    # ── Model comparison table ────────────────────────────────────────────────
    if model_comparison and model_comparison.get("available"):
        pdf.add_page()
        add_heading("Model Comparison", 2)
        rows = model_comparison.get("rows", [])
        if rows:
            primary = model_comparison.get("primary_metric", "cv_f1_macro")
            set_font(("Helvetica", "B", 9))
            pdf.set_fill_color(235, 241, 251)
            pdf.cell(80, 7, "Model",         border=1, fill=True, new_x=XPos.RIGHT)
            pdf.cell(40, 7, primary,          border=1, fill=True, new_x=XPos.RIGHT)
            pdf.cell(30, 7, "Train ms",       border=1, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            best_name = model_comparison.get("best_model", "")
            for r in rows:
                is_best = r["model"] == best_name
                if is_best:
                    pdf.set_fill_color(220, 237, 220)
                set_font(("Helvetica", "B" if is_best else "", 9))
                pdf.cell(80, 6, _clean(r["model"]),                 border=1, fill=is_best, new_x=XPos.RIGHT)
                pdf.cell(40, 6, str(r.get(primary,   "N/A")),       border=1, fill=is_best, new_x=XPos.RIGHT)
                pdf.cell(30, 6, str(r.get("train_ms","N/A")),       border=1, fill=is_best, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                if is_best:
                    pdf.set_fill_color(255, 255, 255)

    # ── SHAP table ────────────────────────────────────────────────────────────
    if shap_result and shap_result.get("available"):
        pdf.add_page()
        add_heading("SHAP Feature Importance", 2)
        impacts = shap_result.get("feature_impacts", [])[:15]
        if impacts:
            set_font(("Helvetica", "B", 9))
            pdf.set_fill_color(235, 241, 251)
            pdf.cell(90, 7, "Feature",        border=1, fill=True, new_x=XPos.RIGHT)
            pdf.cell(30, 7, "SHAP Value",     border=1, fill=True, new_x=XPos.RIGHT)
            pdf.cell(30, 7, "Direction",      border=1, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            set_font(BODY_FONT)
            for fi in impacts:
                dir_txt = "↑ Positive" if fi["direction"] == "positive" else "↓ Negative"
                pdf.cell(90, 6, _clean(fi["feature"]),       border=1, new_x=XPos.RIGHT)
                pdf.cell(30, 6, str(fi["importance"]),        border=1, new_x=XPos.RIGHT)
                pdf.cell(30, 6, _clean(dir_txt),              border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ── Embedded charts ───────────────────────────────────────────────────────
    priority_keys = ["shap_bar", "shap_beeswarm", "confusion_matrix",
                     "roc_curve", "learning_curves", "model_comparison"]
    chart_map: Dict[str, Dict] = {}
    for viz in charts:
        key = viz.get("chart_type", viz.get("title", ""))
        chart_map[key] = viz

    # Also add model comparison charts
    if model_comparison and model_comparison.get("available"):
        for k, v in model_comparison.get("charts", {}).items():
            chart_map[k] = v
    if shap_result and shap_result.get("available"):
        for k, v in shap_result.get("charts", {}).items():
            chart_map[k] = v

    all_chart_items = list(chart_map.values())
    if all_chart_items:
        pdf.add_page()
        add_heading("Visualisations", 2)
        for item in all_chart_items:
            path  = item.get("path", "")
            title = item.get("title", "")
            if path and os.path.exists(path):
                try:
                    set_font(CAPTION_FONT)
                    pdf.cell(0, 5, _clean(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                    pdf.image(path, w=170)
                    pdf.ln(4)
                except Exception as img_exc:
                    _log.warning("Chart embed failed (%s): %s", path, img_exc)

    # ── Footer ────────────────────────────────────────────────────────────────
    pdf.set_y(-15)
    set_font(SMALL_FONT)
    pdf.set_text_color(150, 150, 150)
    pdf.cell(0, 5, f"AutoInsight AI  |  {datetime.now().strftime('%Y-%m-%d')}  |  Page {pdf.page_no()}",
             align="C", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(REPORTS_DIR, f"report_{run_id}.pdf")
    pdf.output(out_path)
    return out_path


def _save_markdown_fallback(md: str, run_id: str) -> str:
    path = os.path.join(REPORTS_DIR, f"report_{run_id}.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(md)
    return path
