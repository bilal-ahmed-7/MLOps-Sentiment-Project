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
| Kubernetes manifests (`k8s/`) and AWS OIDC/ECS/EKS deployment (`.github/workflows/deploy.yml`, `infra/`) | Done (sections 11–12) |
| Feast feature store (`feature_store/`), BentoML serving (`src/serving/bentoml_service.py`) | Done (sections 10–11) |
| Architecture diagrams & final technical report | Done (`docs/diagrams/architecture.md`, `REPORT.md`) |

## Repository layout

```text
configs/         pipeline_config.yaml (data, labels, split), model_params.yaml (model, gate, tuning grid), hf_params.yaml
data/            raw/ and processed/ (managed by DVC, not committed to Git)
src/data/        ingestion and Pandera validation
src/features/    text cleaning (shared by training and serving), text features, preprocessing
src/models/      train, evaluate, tune, register (MLflow registry), Hugging Face evaluation and fine-tuning
src/serving/     Flask API, BentoML service and the model loader
src/monitoring/  prediction log, drift monitor, traffic simulator
feature_store/   Feast repository and the materialization script
pipelines/       airflow/dags (drift-gated DAG) and kubeflow (components, pipeline definition, run submitter)
monitoring/      Prometheus config and alert rules, Grafana provisioning and dashboard, CloudWatch agent config
docker/          Dockerfiles: api, bentoml, mlflow, airflow (orchestrator) and ml (Kubeflow task image)
k8s/             Kubernetes Deployment and Service for the API
infra/           AWS: ECS task definition and the two IAM/OIDC CloudFormation templates (ECS/EKS and EC2)
scripts/         EC2 deployment helpers run through SSM
requirements/    every pip requirements file (see section 1)
artifacts/       metrics.json, tuning and Hugging Face reports (Git); model.joblib and hf_finetuned/ (DVC)
docs/            architecture diagrams and evidence captured from the local Kubernetes and Feast runs
tests/           pytest suite
.github/         CI workflow and the manual, approval-gated Deploy workflow
docker-compose.yml, docker-compose.airflow.yml   local API, MLflow, monitoring stack; local Airflow
bentofile.yaml, dvc.yaml, dvc.lock, pytest.ini, ruff.toml   tool configuration at the root where the tools expect it
REPORT.md        final technical report, including the hand-off notes
```

## 1. Setup (Windows PowerShell, Python 3.11)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements/dev.txt
```

On Linux/macOS activate with `source .venv/bin/activate`. All requirements files live in `requirements/`:

| File | Used for |
| --- | --- |
| `base.txt` | the full project (training, tuning, Hugging Face, MLflow, DVC). Includes PyTorch from the CPU index; not needed for the tests or the API |
| `dev.txt` | `base.txt` plus pytest and ruff: what to install to work on the project |
| `ci.txt` | the smaller set the CI quality job installs |
| `api.txt` | the API image (`docker/Dockerfile.api`) |
| `bentoml.txt` | BentoML serving, installed on top of `api.txt` |
| `orchestration.txt` | Kubeflow Pipelines SDK, kept apart because its dependencies conflict with Airflow's |
| `feast.txt` | Feast, kept apart because it needs pandas below 3 |

Pinning rules (tests check them): scikit-learn, numpy, scipy and joblib are identical in `base.txt`, `ci.txt`
and `api.txt` because the saved model is a pickle. pandas and mlflow are identical in `base.txt` and `ci.txt`, and
the mlflow version equals the server image tag in `docker/Dockerfile.mlflow`. pytest and ruff are identical in
`dev.txt` and `ci.txt`.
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
python -m pip install -r requirements/base.txt   # torch is unpinned, so the GPU build Colab and Kaggle ship is kept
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

To additionally scrape a deployed API, create `monitoring/prometheus/targets/ec2-demo.yml` with:

```yaml
- targets:
    - <public-ip>:8000
  labels:
    deployment: ec2
```

Then start the monitoring services with `docker compose up -d prometheus grafana`. Target files in this directory
are git-ignored because addresses are environment-specific. The deployed API's security group must allow port
8000 from the machine running Prometheus. Grafana is at
<http://localhost:3000>; its default local-only login is `admin` / `changeme-local-only` unless
`GRAFANA_ADMIN_PASSWORD` is set in `.env`.

```powershell
python -m src.monitoring.simulate_traffic --mode normal --n 100               # needs the API on :8000
python -m src.monitoring.simulate_traffic --mode drift --n 100 --invalid 5
python -m src.monitoring.monitor --pushgateway http://localhost:9091          # writes artifacts/drift_report.json
```

To start retraining automatically when drift is found, set `AIRFLOW_WEBHOOK_URL`, `AIRFLOW_USER=drift-monitor`
and `AIRFLOW_PASSWORD` (the value of `AIRFLOW_WEBHOOK_PASSWORD` that the Airflow stack was started with; the
default is `drift-monitor-local`) and add `--airflow-webhook "$AIRFLOW_WEBHOOK_URL"`. The monitor then POSTs a
DAG run to Airflow's REST API, which the compose file enables with Basic auth for the `drift-monitor` user
(role `User`). The DAG is paused when first created, and a run triggered while it is paused stays queued, so
unpause `sentiment_retraining_orchestrator` once in the Airflow UI. The monitor refuses non-http(s) URLs and
refuses to send credentials over plain http to any host other than this machine.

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

This project uses **standalone Kubeflow Pipelines (KFP)** on a local Kubernetes cluster (Docker Desktop or kind),
not the much larger full Kubeflow distribution. Airflow runs locally in Docker and schedules the KFP pipeline only
after the drift monitor detects enough drifted production-style traffic. The KFP pipeline has three containerized stages:
`preprocess` (DVC pull, validate, split), `train` (baseline or configured Hugging Face candidate), and
`evaluate` (quality gate, live MLflow champion comparison, and gated registry promotion). KFP registers
passing candidates and updates the `champion` alias only when validation F1 is strictly better than the
current champion. A tie or worse score stays unpromoted. This updates the MLflow registry only; it does not
build or deploy BentoML, or switch the running API model.

First ensure your local Kubernetes cluster is running and the node is ready:

```bash
kubectl get nodes
```

Install the versioned KFP standalone platform-agnostic backend. Keep this version consistent across the
manifests; the `env/dev` overlay uses moving development images and can leave incompatible component versions.
Leave the UI/API port-forward running in a separate terminal:

```bash
export KFP_VERSION=2.18.2
kubectl apply -k "https://github.com/kubeflow/pipelines/manifests/kustomize/cluster-scoped-resources?ref=${KFP_VERSION}"
kubectl wait --for=condition=established --timeout=120s crd/applications.app.k8s.io
kubectl apply -k "https://github.com/kubeflow/pipelines/manifests/kustomize/env/platform-agnostic?ref=${KFP_VERSION}"
kubectl get pods -n kubeflow
```

For kind on Linux, let both the host browser and Airflow containers reach the UI/API forward:

```bash
KIND_GATEWAY="$(docker inspect sentiment-control-plane --format '{{range .NetworkSettings.Networks}}{{.Gateway}}{{end}}')"
kubectl port-forward --address "127.0.0.1,${KIND_GATEWAY}" -n kubeflow svc/ml-pipeline-ui 8081:80
```

If `kubectl apply -k` times out fetching remote Git repositories, download the KFP release archive and apply
the same overlay locally, for example `kubectl apply -k /tmp/kfp-2.18.2/manifests/kustomize/env/platform-agnostic`.

Create a Kubernetes secret once. It is injected only into the preprocessing task, never committed or embedded in
an image. Replace the placeholders locally; do not commit the token.

```bash
kubectl create secret generic dagshub-credentials -n kubeflow \
  --from-literal=DAGSHUB_USER="<your-dagshub-user>" \
  --from-literal=DAGSHUB_TOKEN="<your-dagshub-token>"
```

Build the task image. With kind, load it into the cluster node after building:

```bash
docker build -f docker/Dockerfile.ml -t sentiment-ml-pipeline:local .
kind load docker-image sentiment-ml-pipeline:local --name sentiment
```

For kind on Linux, pipeline pods cannot resolve `host.docker.internal`, and an MLflow port bound only to
`127.0.0.1` is not reachable from the cluster. Bind MLflow to kind's Docker network gateway and pass that URI
to the pipeline. These values go into the ignored `.env` file so later Compose commands reuse them:

```bash
KIND_GATEWAY="$(docker inspect sentiment-control-plane --format '{{range .NetworkSettings.Networks}}{{.Gateway}}{{end}}')"
KIND_GATEWAY="$KIND_GATEWAY" python3 - <<'PY'
import os
from pathlib import Path

gateway = os.environ["KIND_GATEWAY"]
values = {
    "MLFLOW_BIND_ADDRESS": gateway,
    "MLFLOW_ALLOWED_HOSTS": f"localhost:5000,127.0.0.1:5000,mlflow:5000,host.docker.internal:5000,{gateway}:5000",
    "MLFLOW_TRACKING_URI": f"http://{gateway}:5000",
    "KFP_HOST": f"http://{gateway}:8081",
}
path = Path(".env")
lines = path.read_text().splitlines() if path.exists() else []
for key, value in values.items():
    lines = [line for line in lines if not line.startswith(f"{key}=")]
    lines.append(f"{key}={value}")
path.write_text("\n".join(lines) + "\n")
PY
```

Start or recreate MLflow so it listens on that gateway, then initialize Airflow. Keep the KFP port-forward
window open while Airflow is running:

```bash
docker compose up -d mlflow-db
docker compose up -d --force-recreate mlflow
docker compose -f docker-compose.airflow.yml up airflow-init
docker compose -f docker-compose.airflow.yml up -d airflow-webserver airflow-scheduler
```

Open <http://localhost:8080> and log in with `airflow` / `airflow`. The DAG is
`sentiment_retraining_orchestrator`; it runs every Monday at 03:00, or can be triggered manually. With no drift,
the submit task is skipped. For a first KFP smoke run, compile the package and upload/run it in the KFP UI at
<http://localhost:8081> with `model_family=baseline`. On kind, load the gateway URLs from the ignored `.env`:

```bash
MLFLOW_TRACKING_URI="$(sed -n 's/^MLFLOW_TRACKING_URI=//p' .env)"
KFP_HOST="$(sed -n 's/^KFP_HOST=//p' .env)"
docker run --rm --user 0:0 \
  -e MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://host.docker.internal:5000}" \
  --entrypoint /home/airflow/kfp-venv/bin/python \
  -v "${PWD}:/workspace" -w /workspace sentiment-airflow:local \
  -m pipelines.kubeflow.pipeline_definition --output artifacts/sentiment_retraining.yaml
```

kfp lives in its own environment inside the Airflow image (`/home/airflow/kfp-venv`) because its dependencies
conflict with Airflow's pinned set. To submit the compiled package and wait for the result without Airflow
(exit code 0 only if the run succeeded):

```bash
docker run --rm --user 0:0 \
  -e MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-http://host.docker.internal:5000}" \
  -e KFP_HOST="${KFP_HOST:-http://host.docker.internal:8081}" \
  --entrypoint /home/airflow/kfp-venv/bin/python \
  -v "${PWD}:/workspace" -w /workspace sentiment-airflow:local \
  -m pipelines.kubeflow.submit_run \
  --package artifacts/sentiment_retraining.yaml --host "$KFP_HOST" \
  --mlflow-tracking-uri "$MLFLOW_TRACKING_URI"
```

The DAG's drift check reads `logs/predictions.jsonl` and `data/processed/train.csv` from your working copy
(mounted read-only), so run `dvc pull` or `dvc repro` first; without `train.csv` the drift task is skipped with a
warning instead of failing. The MLflow server only accepts requests whose Host header is in `--allowed-hosts` in
`docker-compose.yml`; add your hostname there if you reach MLflow under another name.

Use `model_family=huggingface` only on a Kubernetes cluster with a GPU; the free local cluster is intended for
baseline and workflow demonstration. Full transformer fine-tuning remains the free Colab workflow in section 5.
Stop local orchestration with `docker compose -f docker-compose.airflow.yml down`; add `-v` only when you
intentionally want to delete the local Airflow database.

## 10. Feast Feature Store

`feature_store/feature_repo/` defines the `review` entity (`review_id`), shared numeric text features
(`char_length`, `word_count`, `avg_word_length`, `exclamation_count`, `question_count`, `uppercase_ratio`),
a Parquet `FileSource` offline store, and a SQLite online store (mapping to S3 + DynamoDB/Redis in AWS).
Because Feast requires `pandas < 3`, run it in a separate virtual environment:

```bash
uv venv .venv-feast --python 3.11
uv pip install --python .venv-feast/bin/python -r requirements/feast.txt pyyaml pandas
.venv-feast/bin/python -m feature_store.materialize
```

## 11. BentoML Serving & Kubernetes Scaling

Flask (`src/serving/app.py`) remains the required primary API. As an alternative inference path,
`src/serving/bentoml_service.py` wraps `load_model_bundle()` and `clean_text()` in a BentoML service:

```bash
uv venv .venv-bentoml --python 3.11
uv pip install --python .venv-bentoml/bin/python -r requirements/api.txt -r requirements/bentoml.txt
.venv-bentoml/bin/bentoml serve src.serving.bentoml_service:SentimentService --port 3000
```

Deploy and test multi-replica scaling (3 pods with readiness/liveness probes on `/health`) on local `kind`:

```bash
docker tag sentiment-api:local ghcr.io/bilal-ahmed-7/mlops-sentiment-api:latest
kind load docker-image ghcr.io/bilal-ahmed-7/mlops-sentiment-api:latest --name sentiment
kubectl apply -f k8s/api-deployment.yaml -f k8s/api-service.yaml
kubectl rollout status deployment/sentiment-api
```

## 12. AWS Deployment & Cost Controls

The manual `Deploy` GitHub Actions workflow supports ECS Fargate/EKS and the current EC2 demo host. The EC2
target uses GitHub OIDC plus AWS Systems Manager (no SSH private key or long-lived AWS key in GitHub), deploys
an already-published, versioned public GHCR image, and retains the previous container for rollback. Configure
the `production` GitHub Environment with `AWS_ROLE_TO_ASSUME` and `EC2_INSTANCE_ID`; set `AWS_REGION` to the
instance's region. Use `ec2-ssm`, a versioned image tag such as `champion-v2-20261206` rather than `latest`,
and the promoted model's expected MLflow source run ID. The deployment verifies that run ID before reporting
success and restores the previous container if it doesn't match.

For EC2, create the stack in `infra/ec2-deployment-iam.yaml` with the AWS account ID and instance ID. The
`GitHubOIDCSubject` parameter must exactly match the `sub` claim emitted for the production environment; its
default is pinned to this repository's current immutable owner/repository IDs.
The account must already have the GitHub Actions OIDC provider
(`token.actions.githubusercontent.com`). Attach the stack's `Ec2InstanceProfileName` output to the EC2 instance,
and set its `GitHubDeploymentRoleArn` output as the production environment's `AWS_ROLE_TO_ASSUME` secret.
The EC2 instance must be a Systems Manager managed node, have Docker installed, and be able to pull the public
GHCR image. The workflow installs/configures the CloudWatch Agent, collecting CPU, memory, root-disk metrics and
Docker container logs. The CloudFormation stack creates the log group with 14-day retention.

The EC2 deployment script pulls the selected image before replacing the running container. It checks `/health`;
on failure it restores the prior container. On success, the old container is kept stopped as a rollback option.
The existing ECS/EKS workflow path remains available and authenticates via the production environment's
`AWS_ROLE_TO_ASSUME`, pushes to ECR, and deploys `infra/ecs-task-definition.json` (or `k8s/` to EKS).

Cost controls:
- Fargate task uses minimal sizing (`256` CPU units / `512` MiB RAM).
- Configure and verify an AWS Budget alert before deploying; the EC2 instance and EBS storage can incur charges.
- Restrict EC2 security-group ingress to the required client IPs and ports; never expose SSH or monitoring ports
  broadly. Prefer SSM Session Manager over public SSH for administration.
- Scale down or delete billable resources after demos (`aws ecs update-service --cluster sentiment-mlops --service sentiment-api --desired-count 0`).
- For cleanup, stop or terminate the demo EC2 instance, remove its instance profile association, and delete the
  IAM/CloudWatch CloudFormation stack only after the deployment and log evidence are no longer needed.

## 13. Security notes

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
