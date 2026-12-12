# syntax=docker/dockerfile:1.7
# Serving image: FastAPI + LightGBM + ONNX Runtime. No PyTorch, no training libraries.

# ---- build stage: resolve the locked runtime dependencies into a venv -----------------------
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS build
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN uv sync --frozen --no-default-groups

# ---- runtime stage ----------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app src ./src
COPY --chown=app:app params.yaml ./
COPY --chown=app:app models ./models
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 MODELS_DIR=/app/models
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/ready || exit 1
CMD ["uvicorn", "churn_intel.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
