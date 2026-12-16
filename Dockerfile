# API image: serving code and its dependencies only.
# The model bundle (artifacts/serving) is mounted at runtime, see compose.yaml.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only PyTorch: the default (CUDA) wheel adds several GB this image never uses.
# Same version as training, so the checkpoint loads exactly as it did there.
RUN pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu

# Dependencies before code: this layer is rebuilt only when pyproject.toml changes.
# An empty package stands in for src/ so pip can resolve the project's dependencies.
COPY pyproject.toml README.md ./
RUN mkdir -p src/recommender && touch src/recommender/__init__.py \
    && pip install ".[api]" \
    && rm -rf src build

COPY src ./src
RUN pip install --no-deps . && rm -rf build

# Never run the server as root
RUN useradd --create-home --uid 1000 app
USER app

ENV ARTIFACTS_DIR=/app/artifacts \
    WEB_CONCURRENCY=4

EXPOSE 8000

# 0.0.0.0: listen on all interfaces, or nothing outside the container can connect.
# Workers come from WEB_CONCURRENCY.
CMD ["uvicorn", "recommender.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
