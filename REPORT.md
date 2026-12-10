# Final Technical Report — End-to-End MLOps Sentiment Analysis System

## 1. Problem Definition & Dataset
- **Objective**: Classify movie reviews as `negative` (`0`) or `positive` (`1`) with a reproducible, automated, tested, containerized, cloud-ready, and monitored end-to-end MLOps platform.
- **Dataset**: IMDB Dataset of 50K Movie Reviews (`data/raw/imdb_reviews.csv`), tracked via DVC (`data/raw/imdb_reviews.csv.dvc`) against the DagsHub remote (`bilal-ahmed-7/Mlops-sentiment-project`).
- **Modular Codebase (`src/`)**:
  - Data ingestion & Pandera schema validation: `src/data/ingestion.py`, `src/data/validation.py`
  - Shared cleaning & preprocessing (70/15/15 stratified split, duplicate removal, stable `review_id`): `src/features/text_cleaning.py`, `src/features/preprocessing.py`, `src/features/text_features.py`
  - Training, tuning, evaluation & gated registry: `src/models/train.py`, `src/models/tune.py`, `src/models/evaluate.py`, `src/models/register.py`
  - Hugging Face transformer evaluation & fine-tuning challenger: `src/models/hf_model.py`, `src/models/hf_eval.py`, `src/models/hf_finetune.py`
  - Serving & monitoring: `src/serving/app.py`, `src/serving/bentoml_service.py`, `src/serving/model_loader.py`, `src/monitoring/monitor.py`, `src/monitoring/prediction_log.py`, `src/monitoring/simulate_traffic.py`

## 2. Version Control, DVC & Reproducibility
- GitHub repository (`bilal-ahmed-7/MLOps-Sentiment-Project`) using feature branches and PRs (`feature/kfp-mlflow-promotion`, `fix/api-registry`, etc.).
- DVC (`dvc.yaml`, `dvc.lock`) manages `preprocess` and `train` stages, tracking `data/raw/imdb_reviews.csv`, `data/processed/{train,val,test}.csv`, and `artifacts/model.joblib`. The fine-tuned Hugging Face model directory `artifacts/hf_finetuned/` is tracked through its own pointer, `artifacts/hf_finetuned.dvc`; the fine-tune itself is run on demand with `python -m src.models.hf_finetune` and is not a stage of `dvc.yaml`.
- Earlier dataset and code versions can be recovered via `git checkout <commit>` followed by `dvc checkout` / `dvc pull`.
- Merge conflicts on `.dvc` or `dvc.lock` files are resolved by selecting the authoritative branch pointer, running `dvc checkout`, and re-running `dvc repro` when upstream code or parameters changed.

## 3. Experiment Tracking, Tuning & Gated Model Registry (MLflow)
- Every training and tuning run logs parameters, Git commit/dirty flags, DVC raw dataset MD5, training duration, evaluation metrics, and confusion matrix figures to MLflow (`mlflow.db` locally or PostgreSQL-backed MLflow server in Docker Compose).
- **Baseline Model (`configs/model_params.yaml`)**: TF-IDF (`max_features=20000`, `ngram_range=[1, 2]`, `min_df=2`) + Logistic Regression (`C=2.0`, `max_iter=1000`):
  - Recorded `artifacts/metrics.json`:
    - Validation: accuracy `0.9017`, precision `0.8915`, recall `0.9156`, **F1 `0.9034`**
    - Test: accuracy `0.9041`, precision `0.8959`, recall `0.9153`, **F1 `0.9055`**
- **Quality Gate & Promotion (`src/models/register.py`)**:
  - Candidates below `quality_gate.min_f1` (`0.85`) are rejected before registration.
  - Passing candidates are registered as `sentiment-classifier` and receive the `champion` alias only when `val_f1 > champion_val_f1` (previous champion moves to `previous`).
  - `python -m src.models.register --rollback` swaps `champion` back to `previous`.
- **Hugging Face Challenger**: `src/models/hf_eval.py` and `src/models/hf_finetune.py` evaluate and fine-tune DistilBERT on the identical 70/15/15 splits, logging a comparison report (`artifacts/hf_comparison.json`, `artifacts/hf_finetune_report.json`) without blindly replacing the Flask sklearn champion.

## 4. Feature Store (Feast)
- **Repository (`feature_store/feature_repo/`)**:
  - `feature_store.yaml`: local file/Parquet offline store and SQLite online store (`data/online_store.db`). In AWS production, these map to Amazon S3 (Parquet) and DynamoDB/ElastiCache Redis.
  - `entities.py`: `review` entity keyed by `review_id` (`Int64`).
  - `features.py`: computes `char_length`, `word_count`, `avg_word_length`, `exclamation_count`, `question_count`, and `uppercase_ratio` using the exact shared `extract_features()` and `clean_text()` functions used in serving and drift monitoring—preventing training-serving skew and excluding raw review text.
  - `feature_views.py`: `sentiment_text_features` `FeatureView` backed by `FileSource` (`data/review_text_features.parquet`) with `event_timestamp` and 365-day TTL.
  - `feature_store/materialize.py`: exports validated Parquet features, runs `store.apply(...)`, verifies offline `get_historical_features(...)`, materializes to the online store, and verifies `get_online_features(...)`.

## 5. Dual Orchestration (Apache Airflow + Kubeflow Pipelines)
- **Apache Airflow (`pipelines/airflow/dags/ml_orchestrator_dag.py`)**:
  - Runs weekly (`0 3 * * 1`) or on-demand/webhook via Airflow's REST API (`dag_run.conf`).
  - `detect_drift` (`@task.short_circuit`) checks recent prediction logs against `data/processed/train.csv` (or honors a webhook payload) and skips downstream tasks when no drift is detected.
  - `compile_pipeline` compiles the KFP IR YAML inside `/home/airflow/kfp-venv`; `submit_and_wait` (`retries=0`) submits the run to KFP and waits for completion.
- **Kubeflow Pipelines (`pipelines/kubeflow/`)**:
  - Standalone KFP 2.18.2 running on the local `kind` Kubernetes cluster (`sentiment`).
  - Three containerized components (`sentiment-ml-pipeline:local`):
    1. `preprocess_component`: pulls DVC data (via Kubernetes Secret `dagshub-credentials`), validates, and emits split artifacts.
    2. `train_component`: trains baseline or Hugging Face candidate and logs to MLflow.
    3. `evaluate_component`: checks `quality_gate.min_f1`, compares against the live MLflow `champion`, and calls `register_and_gate()` to update MLflow aliases without altering live serving directly.

## 6. Model Serving, Containerization, Kubernetes & AWS Deployment
- **Flask REST API (`src/serving/app.py`, Gunicorn)**:
  - Endpoints: `GET /health`, `GET /model-info`, `GET|POST /predict`, `GET /metrics`.
  - Input limits: max 10,000 chars per text, max 32 texts per batch, max 1 MB request body; cleans text identically to training and never logs review text.
- **BentoML Serving (`src/serving/bentoml_service.py`, `bentofile.yaml`, `docker/Dockerfile.bentoml`)**:
  - `SentimentService` wraps `load_model_bundle()`, `clean_text()`, and `parse_texts()` to expose `/health`, `/model-info`, and `/predict` with consistent validation and HTTP error handling.
- **Docker & Compose (`docker-compose.yml`, `docker-compose.airflow.yml`)**:
  - Runs API, MLflow + PostgreSQL, Prometheus, Pushgateway, Grafana, and Airflow locally with localhost-bound ports. The API container is hardened (non-root, `no-new-privileges:true`, `cap_drop: ALL`); the other services use their upstream images' defaults.
- **Kubernetes Scaling (`k8s/`)**:
  - `k8s/api-deployment.yaml`: 3 replicas, `RollingUpdate` (`maxUnavailable: 1`, `maxSurge: 1`), `readinessProbe` and `livenessProbe` on `/health:8000`, CPU/memory requests & limits, non-root `securityContext`, `readOnlyRootFilesystem: true` with `/tmp` `emptyDir`.
  - `k8s/api-service.yaml`: LoadBalancer service mapping port 80 to `http` (8000).
- **CI/CD & AWS Cloud (`/.github/workflows/ci.yml`, `/.github/workflows/deploy.yml`, `infra/ecs-task-definition.json`, `infra/ecs-eks-deployment-iam.yaml`, `infra/ec2-deployment-iam.yaml`)**:
  - CI runs `ruff`, `pytest`, `pip-audit`, `bandit`, orchestration tests, Feast/BentoML/K8s tests, Docker build + smoke test, Trivy scan, and GHCR publish on `main`.
  - CD (`deploy.yml`) uses `workflow_dispatch` with GitHub `production` environment approval, OIDC AWS authentication (`aws-actions/configure-aws-credentials@v4`; the IAM trust policies match an exact `environment:production` subject, the OIDC token is granted to the deploy job only, and deploys run only from `main`), ECR push, ECS Fargate (or EKS) deploy, rollback support (`rollback_task_definition`), and post-deploy smoke testing.
  - **AWS Cost & Cleanup Controls**: Uses minimal Fargate sizing (`256` CPU / `512` MiB), and two manual steps documented in the README: create an AWS Budgets alert before deploying, and scale the ECS service to zero (`aws ecs update-service --desired-count 0`) after demonstrations. Neither is automated in this repository.

## 7. Monitoring, Drift Detection & Automated Retraining
- **Prometheus & Grafana (`monitoring/`)**:
  - Metrics: `api_requests_total`, `api_request_latency_seconds`, `predictions_total`, `input_validation_failures_total`, `input_text_length_chars`, `model_loaded`, plus Pushgateway drift gauges (`input_drift_detected`, `input_drift_share`, `input_drift_ks_statistic`, `model_labeled_f1`, `drift_monitor_last_run_timestamp_seconds`).
  - Alert rules (`monitoring/prometheus/alert_rules.yml`): `HighErrorRate` (>5% 5xx), `HighLatencyP95` (>500ms), `ApiDown`, `ModelNotLoaded`, `HighValidationFailureRate`, `InputDataDrift`, and `DriftMonitorStale`.
- **Drift & Webhook (`src/monitoring/monitor.py`)**:
  - Runs two-sample KS tests across all 6 text features against `data/processed/train.csv` (drift when >30% of features shift below `p < 0.05`, minimum 30 rows).
  - Supports `--pushgateway`, `--labels` (ground-truth evaluation when labels arrive), and `--airflow-webhook` to trigger Airflow retraining automatically upon drift. The local Airflow stack enables Basic auth for a dedicated `drift-monitor` user (role `User`); the monitor accepts only http(s) URLs and refuses to send credentials over plain http beyond this machine. The DAG must be unpaused once for triggered runs to execute.

## 8. Security, Privacy, Ethics & Risk Assessment
- **Implemented Controls**:
  - Secrets are never committed (`.env`, `.dvc/config.local` git-ignored; OIDC + GitHub Secrets for CI/CD; Kubernetes Secret for DVC in KFP).
  - Review text is excluded from `logs/predictions.jsonl`, application logs, and the Feast feature store.
  - The API container and the Kubernetes pod run as non-root UID 1000 with dropped Linux capabilities; input sizes and types are strictly validated.
  - Dataset citation and license notes are documented in `README.md` (Maas et al., 2011; IMDB Large Movie Review Dataset).
- **Project-Specific Risks & Mitigations**:
  1. **Model Pickle / Deserialization Execution Risk**: `artifacts/model.joblib` uses pickle serialization, which can execute arbitrary code if tampered with. *Mitigation*: Only load models produced by the verified DVC/MLflow pipeline, enforce `contents: read` permissions and DagsHub token secrets in CI, and migrate to SafeTensors for Hugging Face challengers.
  2. **Silent Training-Serving Skew or Bad Candidate Promotion**: Inconsistent text cleaning or unvalidated retraining could degrade production sentiment predictions. *Mitigation*: Both `app.py` and `bentoml_service.py` call the shared `clean_text()` and `extract_features()` modules; `register_and_gate()` blocks candidates below `val_f1 = 0.85` or not strictly better than the live `champion`, and `deploy.yml` requires manual approval before updating production serving.
  3. **Sarcasm, Domain Shift & Bias in Movie Reviews**: Models trained on 2011 IMDB reviews can misclassify slang, short social posts, or nuanced sentiment, and may reflect dataset biases. *Mitigation*: KS-test drift monitoring detects shifts in review length, punctuation, and casing; ground-truth `--labels` evaluation tracks real-world F1; and `predictions.jsonl` strips raw text to preserve user privacy.

## 9. Team Responsibilities (3-Student Matrix)
| Role | Primary Responsibilities |
| --- | --- |
| **Student 1 — Data & ML Engineering** | Dataset selection, Pandera validation (`src/data/`), preprocessing (`src/features/`), Feast feature store (`feature_store/`), DVC data versioning, baseline/HF training & MLflow tracking (`src/models/`). |
| **Student 2 — MLOps & Automation Engineering** | Git/DagsHub workflow, DVC pipeline (`dvc.yaml`), Apache Airflow DAG (`pipelines/airflow/`), Kubeflow Pipelines (`pipelines/kubeflow/`), Pytest suite (`tests/`), GitHub Actions CI/CD (`.github/workflows/`). |
| **Student 3 — Deployment & Reliability Engineering** | Flask REST API (`src/serving/app.py`), BentoML service (`src/serving/bentoml_service.py`), Docker/Compose (`docker/`), Kubernetes manifests (`k8s/`), AWS ECR/ECS/IAM deployment (`infra/`), Prometheus/Grafana/drift monitoring (`monitoring/`, `src/monitoring/`). |

## 10. Hand-off Notes

This section replaces the former `CODEX.md` change log: the operational decisions that are still true, and what is still open.

**Decisions that shape how the system behaves**
- The fine-tuned Hugging Face model is evaluated and logged but never replaces the Flask champion automatically. The Flask loader serves scikit-learn MLflow models only; `eligible_for_bentoml_promotion` in `artifacts/hf_finetune_report.json` is the signal for a human to move it to the BentoML service.
- Neither the Airflow DAG nor the Kubeflow pipeline deploys anything. They train, apply the quality gate and champion comparison, and update MLflow aliases; promoting a model to serving is a separate, approval-gated `Deploy` run.
- The Kubeflow SDK and Kubernetes extension are pinned to `2.18.2`, matching the standalone backend manifest. kfp lives in its own environment (`requirements/orchestration.txt`) because its dependencies conflict with Airflow's.
- The pipeline image receives DVC metadata and the raw-data pointer but never the dataset, `.dvc/config.local` credentials or model artifacts (`.dockerignore`, `docker/Dockerfile.ml`).
- A model version that an operator rolled back is not promoted again by re-registering the same run; train a new run instead.

**Open items at hand-off**
- `dvc.lock` is out of date (`configs/pipeline_config.yaml`, `configs/model_params.yaml`, and the dependencies added to `dvc.yaml`). Run `dvc repro`, commit the new lock, and `dvc push` if the model hash changed.
- Enable branch protection on `main` requiring the `quality` and `orchestration` checks, and delete merged branches.
- Not hardened yet: `k8s/api-deployment.yaml` uses the `:latest` tag and the service is a public `LoadBalancer`; `scripts/deploy_ec2.sh` publishes port 8000 on all interfaces; GitHub Actions are pinned by tag, not by commit SHA; `bentofile.yaml` repeats pins that `requirements/api.txt` also holds.
