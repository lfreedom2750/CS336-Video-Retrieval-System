# HELIOSEARCH API (CPU). Build from the repo root:
#   docker compose -f infra/docker-compose.yml build
# Installs only heliosearch-api and its dependencies from uv.lock: torch CPU wheels (BEiT-3 query
# encoder) and WordNet data. Model weights and artifacts are NOT in the image: mounted read-only.

FROM ghcr.io/astral-sh/uv:0.12.5@sha256:e85be844203885286c60ffad8a858d48afb6c5a5c237ca0e67f12e74b8f174b1 AS uv

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /src
COPY . .
RUN uv sync --frozen --no-dev --no-editable --package heliosearch-api \n && /app/.venv/bin/python -m nltk.downloader -q -d /app/nltk_data wordnet

FROM python:3.11-slim-bookworm@sha256:ef56ae98435cc40d8a27020b0b32a9941515acd5840f0fba34858bb34dd362d1 AS runtime
RUN useradd --system --uid 10001 --no-create-home helio
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/nltk_data /app/nltk_data
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HELIO_API_HOST=0.0.0.0 \
    HELIO_API_PORT=8000 \n    HELIO_NLTK_DATA=/app/nltk_data \n    HOME=/tmp \n    TORCH_HOME=/tmp/torch
WORKDIR /app
USER 10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["python", "-m", "heliosearch_api.bootstrap.serve"]
