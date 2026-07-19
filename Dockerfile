# Stage 1: Builder — installs Python packages (includes gcc/g++ for compiled extensions)
FROM python:3.11-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt

# Stage 2: Runtime — minimal image without build tools
FROM python:3.11-slim

LABEL maintainer="MLOps Portfolio Project"
LABEL description="Smart Grid Demand Forecasting API"
LABEL version="2.0"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/install/bin:${PATH}" \
    PYTHONPATH="/install/lib/python3.11/site-packages:${PYTHONPATH}"

WORKDIR /app

COPY --from=builder /install /install

# curl is required for the docker-compose healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -u 1000 mlops \
    && chown -R mlops:mlops /app

# Only copy what the API needs at runtime — pipeline scripts are not needed in the image
COPY --chown=mlops:mlops src/api/ ./src/api/
COPY --chown=mlops:mlops src/__init__.py ./src/__init__.py
COPY --chown=mlops:mlops src/paths.py ./src/paths.py
COPY --chown=mlops:mlops src/features.py ./src/features.py
COPY --chown=mlops:mlops models/ ./models/
COPY --chown=mlops:mlops data/reference/ ./data/reference/

RUN mkdir -p logs reports data/current && \
    chown -R mlops:mlops logs reports data

USER mlops

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "src.api.app:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "4", \
     "--log-level", "info", \
     "--access-log"]
