# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS runtime

ARG APP_UID=1000
ARG APP_GID=1000

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/workspace/src

WORKDIR /workspace
COPY requirements.txt .
RUN --mount=type=cache,id=nyc-taxi-pip,target=/root/.cache/pip \
    pip install -r requirements.txt
RUN groupadd --gid "$APP_GID" app \
    && useradd --uid "$APP_UID" --gid "$APP_GID" --create-home app \
    && mkdir -p /mlflow \
    && chown -R app:app /workspace /mlflow
COPY --chown=app:app src ./src
COPY --chown=app:app params.yaml .

USER app
CMD ["python", "-m", "taxi_ml.pipeline", "bootstrap"]

FROM runtime AS tools
USER root
COPY requirements-dev.txt .
RUN --mount=type=cache,id=nyc-taxi-pip,target=/root/.cache/pip \
    pip install -r requirements-dev.txt
USER app
