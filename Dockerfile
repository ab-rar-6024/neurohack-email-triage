FROM python:3.11-slim

# Metadata
LABEL maintainer="NeuroHack"
LABEL description="Email Triage Agent — OpenEnv environment"

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source
COPY email_triage_env.py .
COPY app.py .
COPY openenv.yaml .
COPY inference.py .
COPY README.md .

# HF Spaces runs on port 7860
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]