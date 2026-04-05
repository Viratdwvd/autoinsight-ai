# 🤖 AutoInsight AI

> **Automatically analyze any CSV dataset — zero code required.**  
> Domain-agnostic agentic data analysis with LLM reasoning, RAG context, deterministic tools, and ML readiness assessment.

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688.svg)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.1.9-purple.svg)](https://github.com/langchain-ai/langgraph)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.36-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 🎯 Problem Statement

Manual data analysis is time-consuming, requires Python expertise, and produces inconsistent results. Existing LLM tools hallucinate because they guess at data — they don't actually compute it.

**AutoInsight AI solves this by:**
- Running all statistical analysis with deterministic Pandas/sklearn tools (no LLM guessing at numbers)
- Using the LLM only for planning, verification, and report synthesis
- Wrapping everything in a 12-node LangGraph pipeline with structured state management

---

## 🏗️ Architecture

```
User (CSV + context)
       │
       ▼
┌─────────────┐     ┌─────────────────┐
│  Streamlit  │────▶│  FastAPI /8000  │
│  Frontend   │     └────────┬────────┘
└─────────────┘              │
                    ┌────────▼────────┐
                    │  LangGraph      │
                    │  Pipeline       │
                    │                 │
                    │  1. Planner     │◀── ChromaDB RAG
                    │  2. Tool Analy. │◀── Pandas/sklearn
                    │  3. Target Val. │
                    │  4. Data Quality│
                    │  5. KPI         │
                    │  6. Signal Rank.│◀── Random Forest
                    │  7. Model Comp. │◀── sklearn Pipeline
                    │  8. SHAP        │◀── SHAP TreeExplainer
                    │  9. Visualize   │◀── Matplotlib
                    │ 10. ML Readines │
                    │ 11. Verifier    │◀── Qwen 2.5 LLM
                    │ 12. Final Report│◀── Qwen 2.5 LLM
                    └─────────────────┘
```

**Key design principle:** Tool-based analysis > LLM guessing.
Nodes 2–8 are fully deterministic. LLM is used only in nodes 1, 9, and 10.

---

## ⚙️ Tools (Checklist 10.2)

| Tool | Description | When used |
|------|-------------|-----------|
| `run_real_data_analysis` | Full pandas analysis: column classification, missing values, outliers, correlations, domain detection | Node 2 — always |
| `compute_signal_ranking` | Random Forest feature importance on detected target column | Node 6 — when valid target found |
| `generate_recommended_visualizations` | Auto-generates up to 6 charts: histogram, boxplot, bar, scatter, heatmap, target dist. | Node 7 — always |
| `build_data_quality_report` | Scores dataset 0–100, lists critical/moderate issues | Node 4 — always |
| `build_kpi_report` | Domain-aware KPI extraction (healthcare, finance, HR, retail, generic) | Node 5 — always |
| `build_ml_readiness_report` | Assesses Ready / Conditionally Ready / Not Ready with class imbalance detection | Node 10 — always |
| `run_model_comparison` | Trains Baseline + LogReg/Ridge + Random Forest + Gradient Boosting, CV metrics, confusion matrix, ROC, learning curves, saves best model | Node 7 — always |
| `run_shap_analysis` | Loads saved model, computes SHAP values (TreeExplainer/LinearExplainer), summary bar + beeswarm charts, per-feature direction | Node 8 — when model available |
| `generate_pdf_report` | Renders full analysis as downloadable PDF with embedded charts and tables | final_report node |
| `log_analysis_run` | Logs all params, metrics, and artifacts to MLflow (SQLite backend) | final_report node |
| `retrieve_relevant_context` | Semantic search over ChromaDB for RAG context | Node 1 (planner) |

All tools: handle exceptions and return error strings (never crash the pipeline).  
All tools: logged with name, inputs, output preview, duration_ms, token estimate.

---

## 🔄 Example Agent Trace

```
[NODE START] planner          | run_id=abc123
[LLM CALL]  planner           | 280 chars prompt → 412 chars response | 173 tokens | 45ms
[NODE END]  planner           | 1.2s | success=True

[NODE START] tool_analysis
[TOOL CALL] run_real_data_analysis | file=sales_data.csv → 8 keys | 1840ms
[NODE END]  tool_analysis     | 1.8s | success=True

[NODE START] signal_ranking
[TOOL CALL] compute_signal_ranking | target=Profit | method=random_forest_feature_importance
[NODE END]  signal_ranking    | 0.3s | success=True

...

[NODE START] final_report
[LLM CALL]  final_report      | 1840 chars prompt → 2100 chars response | 985 tokens | 12s
[NODE END]  final_report      | 12.4s | success=True

[RUN SUMMARY] run_id=abc123 | 10/10 nodes | ~2800 tokens | $0.0000 | 28s total
```

Full trace available at: `GET /trace/{run_id}`

---

## 💰 Cost Analysis

| Model | Cost per analysis run |
|-------|----------------------|
| Qwen 2.5:3b (local Ollama) | **$0.00** — runs on your machine |
| If using GPT-4o mini instead | ~$0.002–0.005 per run |
| If using Claude Haiku instead | ~$0.001–0.003 per run |

Token estimate per run: ~2,000–5,000 tokens (varies by dataset size and LLM verbosity).

---

## 📊 Results

Tested on standard benchmark datasets:

| Dataset | Domain | Target | Confidence | ML Readiness |
|---------|--------|--------|------------|--------------|
| IBM HR Attrition | HR | Attrition | High | Conditionally Ready |
| Superstore Sales | Finance/Sales | Profit | Medium | Ready |
| Pima Diabetes | Healthcare | Outcome | High | Conditionally Ready |
| Iris (generic) | Generic | — | Low (ambiguous) | Not Ready |

---

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- [Ollama](https://ollama.ai) installed and running
- Qwen model pulled: `ollama pull qwen2.5:3b`

### Local Run

```bash
# 1. Clone
git clone https://github.com/your-username/autoinsight-ai.git
cd autoinsight-ai

# 2. Environment
cp .env.example .env
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install
pip install -r requirements.txt

# 4. Start Ollama (separate terminal)
ollama serve

# 5. Start backend
uvicorn backend.main:app --reload --port 8000

# 6. Start frontend (separate terminal)
streamlit run frontend/app.py
```

Open `http://localhost:8501` in your browser.

### Docker

```bash
cp .env.example .env
docker-compose up --build
```

Backend: `http://localhost:8000`  
Frontend: `http://localhost:8501`  
API docs: `http://localhost:8000/docs`

---

## 🧪 Run Tests

```bash
pytest tests/ -v
```

Tests cover:
- Preprocessing pipeline unit tests (`test_preprocessing.py`)
- Each tool independently (`test_tools_independent.py`)
- FastAPI endpoint validation (`test_api.py`)

---

## 📂 Project Structure

```
autoinsight-ai/
├── README.md
├── requirements.txt          # UTF-8, pinned versions
├── Dockerfile
├── docker-compose.yml
├── .env.example              # Environment template
├── .gitignore
│
├── backend/
│   ├── __init__.py
│   ├── main.py               # FastAPI app — /upload-csv, /upload-doc,
│   │                         #   /dataset-insight, /agentic-analysis,
│   │                         #   /health, /trace/{run_id}
│   ├── config.py             # All settings from env vars
│   ├── models.py             # Pydantic request/response types
│   ├── utils.py              # File I/O, CSV profiling
│   │
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── graph.py          # LangGraph pipeline with MAX_RECURSION limit
│   │   ├── nodes.py          # All 10 agent nodes with error handling
│   │   └── state.py          # AgentState TypedDict (working memory)
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── analysis_tools.py # Deterministic Pandas/sklearn analysis
│   │   └── visualization_tools.py  # Matplotlib chart generation
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── embeddings.py     # HuggingFace MiniLM embeddings
│   │   ├── ingest.py         # ChromaDB document ingestion
│   │   └── retrieve.py       # Semantic search retrieval
│   │
│   ├── services/
│   │   ├── __init__.py
│   │   └── ollama_service.py # LLM wrapper (reads config.py)
│   │
│   └── observability/
│       ├── __init__.py
│       └── logger.py         # Structured JSONL trace logger
│
├── frontend/
│   └── app.py                # Streamlit UI
│
├── data/
│   ├── uploads/              # CSV uploads (gitignored)
│   ├── processed/charts/     # Generated chart PNGs (gitignored)
│   ├── docs/                 # Context documents (gitignored)
│   └── vectorstore/          # ChromaDB (gitignored)
│
├── logs/
│   └── agent_traces.jsonl    # Structured run trace log (gitignored)
│
└── tests/
    ├── test_preprocessing.py
    ├── test_tools_independent.py
    └── test_api.py
```

---

## ⚠️ Known Limitations

- **Target detection** can be ambiguous on generic datasets — always check `target_validation_output`
- **Local LLM quality** — Qwen 2.5:3b is fast but produces shorter reasoning than larger models; upgrade to `qwen2.5:7b` or `llama3.1:8b` for better reports
- **Large CSVs** (>100k rows) will be slow for signal ranking due to Random Forest fitting; consider sampling
- **Weak correlation interpretation** — correlation ≠ causation, always flagged in the verifier
- **Context documents** — RAG only helps if the uploaded .txt/.md actually describes the dataset domain

---

## ✅ Phase 2 Additions

| Feature | What it gives you |
|---------|------------------|
| **Model Comparison** | Baseline + 3 models cross-validated, metrics table, confusion matrix, ROC curve, learning curves |
| **SHAP Explainability** | Global feature importance bar chart, beeswarm direction plot, per-feature positive/negative influence |
| **PDF Report** | One-click downloadable PDF with all sections, tables, and charts embedded |
| **MLflow Tracking** | Every run logged — params, metrics, artifacts. `mlflow ui --port 5001` to browse history |
| **Target Override** | User can manually set the target column via the Advanced Options panel |

---

## 🔮 Future Improvements

- [x] PDF report export (fpdf2) ✅ Phase 2
- [x] SHAP explainability integration ✅ Phase 2
- [ ] Streaming response for long analyses
- [x] MLflow experiment tracking per run ✅ Phase 2
- [ ] User-specified target column override
- [ ] GitHub Actions CI/CD pipeline
- [ ] HuggingFace Spaces deployment

---

## 🧠 Design Principles

1. **Tool-based analysis > LLM guessing** — numbers come from Pandas, not the LLM
2. **Domain-agnostic** — works on healthcare, finance, HR, retail, and generic datasets
3. **Lightweight** — runs on 8GB RAM with Ollama locally
4. **Observable** — every node logged, full trace exportable via `/trace/{run_id}`
5. **Resilient** — per-node `try/except` means one failing node does not kill the pipeline

---

## 📄 License

MIT License — see [LICENSE](LICENSE)
