# MLOps Sentiment Analysis Project

Sentiment analysis and text classification (IMDB movie reviews) with an end-to-end MLOps workflow:
data validation, a reproducible DVC pipeline, MLflow tracking and a gated model registry, a
Flask prediction API with Prometheus metrics, Prometheus/Grafana monitoring with drift checks, Docker,
GitHub Actions CI, and drift-gated retraining orchestrated by Airflow and Kubeflow Pipelines.

- GitHub: `bilal-ahmed-7/MLOps-Sentiment-Project`
- DVC remote and MLflow on DagsHub: `bilal-ahmed-7/Mlops-sentiment-project`
  (the capitalisation differs between the two names; use each one exactly as written)

## Project status

| Area | Status |
| --- | --- |
| Data ingestion + validation (Pandera), preprocessing, stratified 70/15/15 split | Done |
| Training (TF-IDF + Logistic Regression), tuning (8-run grid), MLflow tracking | Done |
| MLflow Model Registry: quality gate, champion/previous aliases, promotion, rollback | Done |
| Flask API (`/health`, `/model-info`, `/predict`, `/metrics`) | Done |
| Docker image, Docker Compose (API + MLflow + PostgreSQL) | Done |
| GitHub Actions CI (lint, tests, security reports, image build and publish) | Done |
| Prometheus and Grafana dashboard, alert rules, KS-test drift monitor | Done (section 7) |
| Airflow DAG and Kubeflow pipeline: drift check, then retraining, gated by the same quality gate | Done for the local stack (section 9); not run against a cluster in CI |
| Hugging Face DistilBERT: evaluation and fine-tuning as a challenger (never auto-promoted) | Done (section 5) |
| Kubernetes manifests, AWS-style deployment | Planned (placeholders in `k8s/`, `.github/workflows/deploy.yml`) |
| Feast feature store, BentoML service | Planned (placeholders in `feature_store/`, `src/serving/bentoml_service.py`) |
| Final report | Skeleton in `REPORT.md` |

Files marked "Placeholder" in their first line are intentionally empty for now.

## Repository layout

```text
configs/        pipeline_config.yaml (data, labels, split) and model_params.yaml (model, gate, tuning grid)
data/           raw/ and processed/ (managed by DVC, not committed to Git)
src/data/       ingestion and Pandera validation
src/features/   text cleaning (shared by training and serving) and preprocessing
src/models/     train, evaluate, tune, register (MLflow registry), Hugging Face evaluation and fine-tuning
src/serving/    Flask API and model loader
src/monitoring/ prediction log, drift monitor, traffic simulator
pipelines/      airflow/dags (drift-gated DAG) and kubeflow (components, pipeline definition, run submitter)
monitoring/     Prometheus config and alert rules, Grafana provisioning and dashboard
tests/          pytest suite (data, preprocessing, model, MLflow, registry, API, loader, monitoring, orchestration, consistency)
docker/         Dockerfiles: api, mlflow, airflow (orchestrator) and ml (Kubeflow task image)
artifacts/      metrics.json and tuning outputs (Git); model.joblib (DVC)
.github/        CI workflow and a manual deploy placeholder
requirements*.txt  runtime (full), dev (runtime + pytest + ruff), ci, api image, and orchestration (kfp)
```

## 1. Setup (Windows PowerShell, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

On Linux/macOS activate with `source .venv/bin/activate`. `requirements-dev.txt` is `requirements.txt` plus
pytest and ruff. `requirements.txt` includes PyTorch from the CPU index; it is not needed for the tests or the
API. `requirements-ci.txt` is the smaller set used by CI and `requirements-api.txt` is what the API image
installs.

Pinning rules (tests check them): scikit-learn, numpy, scipy and joblib are identical in `requirements.txt`,
`requirements-ci.txt` and `requirements-api.txt` because the saved model is a pickle. pandas and mlflow are
identical in `requirements.txt` and `requirements-ci.txt`, and the mlflow version equals the server image tag
in `docker/Dockerfile.mlflow`. pytest and ruff are identical in `requirements-dev.txt` and `requirements-ci.txt`.
Bump a pinned version in all of its files in one commit, then run `dvc repro` if it affects the model.

## 2. Get the data and the trained model (DVC + DagsHub)

Store your DagsHub credentials locally. They go into `.dvc/config.local`, which is git-ignored.
Never commit it and never paste a token into a tracked file:

```powershell
dvc remote modify origin --local auth basic
dvc remote modify origin --local user <your-dagshub-username>
dvc remote modify origin --local password <your-dagshub-token>
dvc pull
```

`dvc pull` downloads the raw dataset (`data/raw/imdb_reviews.csv`) and the DVC-tracked outputs, including
`artifacts/model.joblib`.

## 3. Reproduce the pipeline

```powershell
dvc repro                      # preprocess -> train (see dvc.yaml)
python -m src.models.tune      # optional: 8-run grid, winner chosen by VALIDATION F1
python -m src.models.register  # register the last trained model; promote only if it passes the gate and beats the champion
                                # add --use-tuning-winner only if the trained run is missing from MLflow (registers a different model)
python -m src.models.register --rollback   # make the previous champion the champion again
```

- Quality gate: validation F1 must be at least `quality_gate.min_f1` in `configs/model_params.yaml`.
- Tracking location comes from `MLFLOW_TRACKING_URI`; if it is not set, a local `mlflow.db` (SQLite) is used.
- After `tune`, copy the best values from `artifacts/best_params.yaml` into `configs/model_params.yaml`, then run `dvc repro`.

## 4. Run the tests and the linter

```powershell
ruff check src tests pipelines feature_store
python -m pytest
```

Tests that need the raw dataset are skipped when `data/raw/imdb_reviews.csv` is not present (run `dvc pull` to
include them). The DAG-structure and pipeline-compile tests in `tests/test_orchestration.py` are skipped unless
Airflow is installed and `KFP_PYTHON` points at an environment with kfp (CI's `orchestration` job provides both;
see section 8). No test needs a network connection or the trained model.

## 5. Fine-tune the Hugging Face challenger (free GPU)

Use a free **Google Colab** (GPU runtime) or **Kaggle Notebook** (GPU accelerator). Clone this repository
there, configure DVC credentials as in section 2, then run from the repository root:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt   # torch is unpinned, so the GPU build Colab and Kaggle ship is kept
dvc pull
python -m src.models.hf_finetune --smoke  # optional: 1 epoch / 1,000 rows confirms the GPU setup
python -m src.models.hf_finetune
```

For Colab, select **Runtime → Change runtime type → T4 GPU** first. For Kaggle, select
**Settings → Accelerator → GPU** and enable Internet only long enough to download the base model and Python
packages. `nvidia-smi` should show a GPU before the run. The defaults in `configs/hf_params.yaml` are intended
for a free T4/P100 session; change only that file if you need a smaller batch size or a faster subset run.

The command uses the project's existing 70/15/15 splits, logs a `hf-distilbert-finetune` run to MLflow, saves
the reusable Hugging Face files under `artifacts/hf_finetuned/`, and writes
`artifacts/hf_finetune_report.json`. The report says whether it passes the quality gate and beats the baseline
on validation F1. It deliberately does **not** change the live Flask champion: Flask currently serves sklearn
models, while the fine-tuned transformer will be introduced through the planned BentoML service. This prevents
a registry promotion from producing an API that cannot load its champion.

## 6. Prediction API

Local development server (binds to `127.0.0.1` only):

```powershell
python -m src.serving.app
```

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | `200` when a model is loaded, `503` otherwise |
| GET | `/model-info` | model name, version, source and metadata |
| GET | `/predict?text=...` | one text in the query string (convenient for quick checks; see the note below) |
| POST | `/predict` | body `{"text": "..."}` or `{"texts": ["...", "..."]}` |
| GET | `/metrics` | Prometheus metrics |

```powershell
Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post `
  -ContentType "application/json" -Body '{"text":"This movie was excellent"}'
```

The response contains `model_version` and a `predictions` list with `label`, `class_id` and `confidence`.
Limits: at most 10,000 characters per text, 32 texts per request, 1 MB request body. Errors are JSON.
Review text is never written to the application logs. A GET request puts the text in the URL, which web servers,
proxies and gunicorn's own access log (if enabled) may record, so use POST for anything private.

Which model is served is controlled by environment variables (see `src/serving/model_loader.py`):
`MODEL_SOURCE` (`auto`, `registry` or `file`), `MODEL_PATH`, `MODEL_NAME`, `MODEL_ALIAS`, `MLFLOW_TRACKING_URI`.
In `auto` mode the registry `champion` is tried first and `artifacts/model.joblib` is the fallback.

## 7. Docker

The API image copies `artifacts/model.joblib`, so get it first (`dvc pull` or `dvc repro`).
Optionally copy `.env.example` to `.env` to set `MLFLOW_DB_PASSWORD`.

```powershell
docker build -f docker/Dockerfile.api -t sentiment-api:local .
docker compose up --build
```

This starts the API (<http://localhost:8000/health>), an MLflow tracking server (<http://localhost:5000>)
and its PostgreSQL backend, plus Prometheus (<http://localhost:9090>), the Pushgateway (port 9091) and Grafana
(<http://localhost:3000>, user `admin`, password from `GRAFANA_ADMIN_PASSWORD` in `.env`). The API container
serves the saved model file (`MODEL_SOURCE=file`); it does not read the registry. To train against the containerised MLflow:

```powershell
docker compose up -d mlflow-db mlflow
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python -m src.models.train
```

All published ports are bound to `127.0.0.1`. PostgreSQL is reachable only inside the Compose network.
If `MLFLOW_DB_PASSWORD` is not set, a local-only default password is used; never reuse it in a deployed
environment. Stop with `docker compose down`. Add `-v` only if you want to delete the MLflow database
and artifact volumes.

### Monitoring stack and drift checks

The API writes one JSON line per prediction to `logs/predictions.jsonl` (numeric text features only, never the
review text). The drift monitor compares them with a sample of the training data using a Kolmogorov-Smirnov test
per feature and reports drift when more than 30% of features differ. It needs at least 30 recent predictions.

```powershell
python -m src.monitoring.simulate_traffic --mode normal --n 100               # needs the API on :8000
python -m src.monitoring.simulate_traffic --mode drift --n 100 --invalid 5
python -m src.monitoring.monitor --pushgateway http://localhost:9091          # writes artifacts/drift_report.json
```

Add `--labels <csv with prediction_id,label>` to also report accuracy and F1 against ground truth. Prometheus
alerts (`monitoring/prometheus/alert_rules.yml`) cover error rate, p95 latency, API down, no model loaded,
rejected-request rate, input drift, and `DriftMonitorStale` (the Pushgateway keeps the last value forever, so
this fires when the monitor has not reported for 8 days). The Grafana dashboard is provisioned read-only from
`monitoring/grafana/dashboards/`; change it by editing the JSON file, not in the UI.

## 8. Continuous integration

`.github/workflows/ci.yml` runs on pull requests to `main` and on pushes to `main`:

1. **quality**: `ruff`, `pytest`, then `pip-audit` and `bandit` (report only).
2. **orchestration**: installs Airflow 2.10.5 under its constraints file and kfp in a separate environment (the
   same layout as `docker/Dockerfile.airflow`), then runs `tests/test_orchestration.py`: DAG import and wiring,
   Kubeflow pipeline compilation, DVC and MLflow settings used by the pipeline tasks.
3. **docker** (only if `quality` passed): `dvc pull` of the model, image build, container smoke test,
   Trivy scan (report only), and publish to GitHub Container Registry on pushes to `main`.

The `docker` job needs the repository secrets `DAGSHUB_USER` and `DAGSHUB_TOKEN`.
`.github/workflows/deploy.yml` is a manual placeholder until the deployment step exists.

## 9. Free local Airflow + Kubeflow Pipelines

This project uses **standalone Kubeflow Pipelines (KFP)** on Docker Desktop Kubernetes, not the much larger
full Kubeflow distribution. Airflow runs locally in Docker and schedules the KFP pipeline only after the drift
monitor detects enough drifted production-style traffic. The KFP pipeline has three containerized stages:
`preprocess` (DVC pull, validate, split), `train` (baseline or configured Hugging Face candidate), and
`evaluate` (quality gate and a BentoML-promotion recommendation). It never deploys a model itself.

First ensure Docker Desktop Kubernetes is enabled and the node is ready:

```powershell
kubectl get nodes
```

Install the KFP standalone development backend (the version placeholder deliberately resolves to the supported
release), then wait for its pods and leave its UI/API port-forward running in a separate PowerShell window:

```powershell
$env:KFP_VERSION = "2.18.2"
kubectl apply -k "https://github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=$env:KFP_VERSION"
kubectl wait --for=condition=established --timeout=60s crd/applications.app.k8s.io
kubectl apply -k "https://github.com/kubeflow/pipelines/manifests/kustomize/env/dev?ref=$env:KFP_VERSION"
kubectl get pods -n kubeflow --watch
kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8081:80
```

Create a Kubernetes secret once. It is injected only into the preprocessing task, never committed or embedded in
an image. Replace the placeholders locally; PowerShell will not store them in this repository.

```powershell
kubectl create secret generic dagshub-credentials -n kubeflow `
  --from-literal=DAGSHUB_USER="<your-dagshub-user>" `
  --from-literal=DAGSHUB_TOKEN="<your-dagshub-token>"
```

Build the task image in Docker Desktop (the local Kubernetes cluster can use this image directly):

```powershell
docker build -f docker/Dockerfile.ml -t sentiment-ml-pipeline:local .
```

Start the existing local MLflow service if it is not already running, then initialize Airflow. Keep the KFP
port-forward window open while Airflow is running.

```powershell
docker compose up -d mlflow-db mlflow
docker compose -f docker-compose.airflow.yml up airflow-init
docker compose -f docker-compose.airflow.yml up -d airflow-webserver airflow-scheduler
```

Open <http://localhost:8080> and log in with `airflow` / `airflow`. The DAG is
`sentiment_retraining_orchestrator`; it runs every Monday at 03:00, or can be triggered manually. With no drift,
the submit task is skipped. For a first KFP smoke run, compile the package and upload/run it in the KFP UI at
<http://localhost:8081> with `model_family=baseline`:

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace sentiment-airflow:local `
  /home/airflow/kfp-venv/bin/python -m pipelines.kubeflow.pipeline_definition --output artifacts/sentiment_retraining.yaml
```

kfp lives in its own environment inside the Airflow image (`/home/airflow/kfp-venv`) because its dependencies
conflict with Airflow's pinned set. To submit the compiled package and wait for the result without Airflow
(exit code 0 only if the run succeeded):

```powershell
docker run --rm -v "${PWD}:/workspace" -w /workspace sentiment-airflow:local `
  /home/airflow/kfp-venv/bin/python -m pipelines.kubeflow.submit_run `
  --package artifacts/sentiment_retraining.yaml --host http://host.docker.internal:8081 `
  --mlflow-tracking-uri http://host.docker.internal:5000
```

The DAG's drift check reads `logs/predictions.jsonl` and `data/processed/train.csv` from your working copy
(mounted read-only), so run `dvc pull` or `dvc repro` first; without `train.csv` the drift task is skipped with a
warning instead of failing. The MLflow server only accepts requests whose Host header is in `--allowed-hosts` in
`docker-compose.yml`; add your hostname there if you reach MLflow under another name.

Use `model_family=huggingface` only on a Kubernetes cluster with a GPU; the free local cluster is intended for
baseline and workflow demonstration. Full transformer fine-tuning remains the free Colab workflow in section 5.
Stop local orchestration with `docker compose -f docker-compose.airflow.yml down`; add `-v` only when you
intentionally want to delete the local Airflow database.

## 10. Security notes

- Secrets live only in `.env`, `.dvc/config.local` or repository secrets, all of which are git-ignored or external.
- The model file is a joblib/pickle file. Unpickling can run code, so only load files you produced yourself.
- The API container runs as a non-root user; in Docker Compose it also drops all Linux capabilities and sets `no-new-privileges`.

## Dataset

Reviews come from the Kaggle "IMDB Dataset of 50K Movie Reviews" (`IMDB Dataset.csv`), a copy of the
Large Movie Review Dataset released by Stanford. When using it, cite:

> Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., and Potts, C. (2011).
> Learning Word Vectors for Sentiment Analysis. *Proceedings of the 49th Annual Meeting of the Association
> for Computational Linguistics: Human Language Technologies*, pp. 142-150.

The dataset is not committed to Git (DVC remote only). It has no standard open-source licence attached;
check the dataset page's terms before redistributing it.
