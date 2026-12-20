# ShipSafe service image: slim, pinned, non-root, health-checked.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    SHIPSAFE_ROOT=/app

RUN apt-get update && apt-get install -y --no-install-recommends curl git \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 shipsafe && useradd --uid 1000 --gid shipsafe --create-home shipsafe

WORKDIR /app

COPY requirements.txt pyproject.toml README.md ./
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY src ./src
COPY backend ./backend
COPY config ./config
COPY scripts ./scripts
COPY pipelines ./pipelines
COPY frontend ./frontend
COPY docs/diagnosis_numbers.md ./docs/diagnosis_numbers.md
COPY data ./data
RUN pip install --no-deps . && mkdir -p /app/reports /app/mlruns && chown -R shipsafe:shipsafe /app

# Last, so that a new commit does not rebuild the layers above. Saved with every trained model.
ARG GIT_COMMIT=""
ENV SHIPSAFE_GIT_COMMIT=$GIT_COMMIT

USER shipsafe
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
