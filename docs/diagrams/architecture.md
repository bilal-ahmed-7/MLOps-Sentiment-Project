# System Architecture & Workflow Diagrams

## 1. End-to-End 12-Phase MLOps Architecture

```mermaid
flowchart LR
    RAW["Raw Data (IMDB 50k CSV)\nDVC + DagsHub Remote"] --> ING["1. Ingestion & Validation\nsrc/data/ingestion.py + Pandera"]
    ING --> PREP["2. Preprocessing & Split\nsrc/features/preprocessing.py\n70 / 15 / 15 Stratified"]
    PREP --> FEAST["3. Feature Store (Feast)\nfeature_store/feature_repo/\nParquet Offline + SQLite Online"]
    PREP --> TRAIN["4. Training & Tuning\nsrc/models/train.py, tune.py\nhf_eval.py, hf_finetune.py"]
    TRAIN --> MLFLOW["5. MLflow Tracking & Registry\nchampion / previous aliases\nQuality Gate: val_f1 >= 0.85"]
    MLFLOW --> CI["6. CI Quality Gates\nGitHub Actions: ruff, pytest,\npip-audit, bandit, Trivy, Docker"]
    CI --> SERVE["7. Serving & Containers\nFlask API (:8000) + BentoML (:3000)\nDocker + Compose + K8s"]
    SERVE --> CLOUD["8. Cloud & Scaling\nAWS ECR + ECS Fargate / EKS\nk8s/api-deployment.yaml (3 replicas)"]
    CLOUD --> OBS["9. Observability\nPrometheus + Pushgateway + Grafana\nPrediction Log (no raw text)"]
    OBS --> DRIFT["10. Drift Detection\nsrc/monitoring/monitor.py\nKS-test (share > 0.30)"]
    DRIFT -->|Webhook or Schedule| AF["11. Apache Airflow DAG\nml_orchestrator_dag.py"]
    AF --> KFP["12. Kubeflow Pipelines\npreprocess -> train -> evaluate\nGated MLflow Promotion"]
    KFP --> MLFLOW
```

## 2. Closed-Loop Monitoring & Retraining Sequence

```mermaid
sequenceDiagram
    participant Client
    participant API as Flask / BentoML API
    participant Log as logs/predictions.jsonl
    participant Prom as Prometheus + Grafana
    participant Mon as Drift Monitor (KS-Test)
    participant AF as Apache Airflow DAG
    participant KFP as Kubeflow Pipelines
    participant Reg as MLflow Registry

    Client->>API: POST /predict {"text": "..."}
    API-->>Client: 200 OK (label, confidence, model_version)
    API->>Log: Write numeric text features only (no raw text)
    Prom->>API: Scrape /metrics (5xx rate, p95 latency, model_loaded)
    Mon->>Log: Compare recent traffic vs reference train.csv
    Mon->>Prom: Push drift gauges to Pushgateway
    alt Drift Score > 0.30
        Mon->>AF: POST dagRuns webhook (dataset_drift=true)
        AF->>KFP: Compile & submit sentiment_retraining_pipeline
        KFP->>KFP: preprocess -> train -> evaluate
        KFP->>Reg: Register & compare candidate vs live champion
        Note over Reg: Promote only if val_f1 >= 0.85 AND val_f1 > champion_f1
    else No Drift
        AF->>AF: Short-circuit skip KFP submission
    end
```

## 3. CI/CD Quality Gate & Controlled Promotion Flow

```mermaid
flowchart TD
    PR["Push / Pull Request to main"] --> Q["CI Job: quality\nruff + pytest + pip-audit + bandit"]
    PR --> O["CI Job: orchestration\nAirflow DAG + KFP compile tests"]
    PR --> FS["CI Job: feature-store-and-serving\nFeast + BentoML + K8s manifest tests"]
    Q -->|Pass| D["CI Job: docker\ndvc pull -> build -> smoke test -> Trivy -> GHCR"]
    Q -->|Fail| BLOCK["Block Merge / Publish"]
    D --> CD["CD Workflow (deploy.yml)\nManual workflow_dispatch + production approval"]
    CD -->|AWS OIDC| ECR["Push to Amazon ECR"]
    ECR --> ECS["Deploy to Amazon ECS Fargate / EKS"]
    ECS --> SMOKE["Post-deploy /health & /predict smoke check"]
```
