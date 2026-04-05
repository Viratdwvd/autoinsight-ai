# ─────────────────────────────────────────────────────────────────────────────
# AutoInsight AI — Dockerfile
# Satisfies Checklist 10.1: Dockerfile present and functional
#
# Usage:
#   docker build -t autoinsight-ai .
#   docker run -p 8000:8000 --env-file .env autoinsight-ai
#
# Ollama must be running separately (host or sidecar).
# Point OLLAMA_BASE_URL to it via .env.
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

WORKDIR /app

# System deps for matplotlib / numpy
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY . .

# Create runtime directories (volumes can be mounted over these)
RUN mkdir -p data/uploads data/processed/charts data/docs data/vectorstore logs generated_reports

# Expose FastAPI port
EXPOSE 8000

# Non-root user for security
RUN useradd -m appuser && chown -R appuser:appuser /app
USER appuser

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
