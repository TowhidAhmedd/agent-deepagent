# ============================================================
# AgentForge AI — Backend Dockerfile
# Multi-stage build for lean production image
# ============================================================

# ----- Stage 1: Builder -----
FROM python:3.11-slim AS builder

WORKDIR /build

# System dependencies for ML libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    g++ \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    --target /build/packages

# ----- Stage 2: Runtime -----
FROM python:3.11-slim

WORKDIR /app

# Runtime system deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages
COPY --from=builder /build/packages /usr/local/lib/python3.11/site-packages/

# Copy application code
COPY backend/ ./backend/
COPY documents/ ./documents/

# Non-root user for security
RUN useradd -m -u 1000 agentforge && chown -R agentforge:agentforge /app
USER agentforge

# Create directories
RUN mkdir -p documents/reports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "2", \
     "--log-level", "info"]
