FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# git is used only to record the commit in MLflow runs. The image has no .git directory
# (see .dockerignore), so DVC is switched to its no-Git mode at runtime by
# pipelines/kubeflow/components/common.py.
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# kfp is installed here, at the version the pipeline is compiled with, so lightweight KFP
# components do not download it again every time a task starts.
COPY requirements/base.txt requirements/orchestration.txt requirements/
RUN pip install -r requirements/base.txt -r requirements/orchestration.txt

COPY configs/ configs/
COPY dvc.yaml dvc.lock ./
COPY .dvc/ .dvc/
COPY data/raw/imdb_reviews.csv.dvc data/raw/imdb_reviews.csv.dvc
COPY src/ src/
COPY pipelines/ pipelines/

# Credentials are injected at runtime through a Kubernetes Secret and are never
# baked into this image.
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser
