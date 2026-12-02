FROM python:3.12.10-slim-bookworm@sha256:fd95fa221297a88e1cf49c55ec1828edd7c5a428187e67b5d1805692d11588db

COPY --from=ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    TELCO_SERVING_DIR=/app/artifacts/serving

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY telco_churn ./telco_churn
RUN uv sync --locked --no-dev --no-editable

COPY artifacts/serving/pipeline.joblib artifacts/serving/model_info.json ./artifacts/serving/

RUN useradd --system --uid 10001 --no-create-home appuser
USER appuser

EXPOSE 8000
CMD ["/app/.venv/bin/python", "-m", "uvicorn", "telco_churn.api:app", "--host", "0.0.0.0", "--port", "8000"]
