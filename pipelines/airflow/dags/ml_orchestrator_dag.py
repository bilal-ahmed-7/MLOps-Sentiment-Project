"""Schedule drift-gated Kubeflow retraining in the free local development stack.

Airflow detects data drift and submits a compiled KFP package. KFP preprocesses
and trains, then promotes an MLflow registry candidate only if it passes the
quality gate and beats the live champion. This DAG does not deploy a serving
model; deployment and BentoML health checks remain a separate step.

kfp lives in its own virtual environment (KFP_PYTHON) because its dependencies conflict with
Airflow's pinned set; the DAG reaches it only through subprocesses.
"""
import json
import logging
import os
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

from airflow.decorators import dag, task
from airflow.operators.python import get_current_context

logger = logging.getLogger(__name__)

PROJECT_DIR = Path("/opt/airflow/project")
TASK_TMP_DIR = Path("/tmp/sentiment-orchestrator")
PACKAGE = TASK_TMP_DIR / "sentiment_retraining.yaml"
REFERENCE_DATA = PROJECT_DIR / "data/processed/train.csv"
DRIFT_REPORT = TASK_TMP_DIR / "drift_report.json"
KFP_PYTHON = os.getenv("KFP_PYTHON", "/home/airflow/kfp-venv/bin/python")
KFP_HOST = os.getenv("KFP_HOST", "http://host.docker.internal:8081")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000")


@dag(
    dag_id="sentiment_retraining_orchestrator",
    description="Check drift and submit a gated KFP retraining run.",
    schedule="0 3 * * 1",  # Monday 03:00 local Docker host time
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["mlops", "kubeflow", "retraining"],
)
def sentiment_retraining_orchestrator():
    @task.short_circuit
    def detect_drift() -> bool:
        """Continue when a drift webhook payload asks for retraining or the monitor detects drift."""
        context = get_current_context()
        dag_run = context.get("dag_run")
        conf = (dag_run.conf or {}) if dag_run else {}
        if conf.get("dataset_drift") or conf.get("force_retrain"):
            logger.info("Retraining triggered via webhook/conf payload: %s", conf)
            return True

        TASK_TMP_DIR.mkdir(parents=True, exist_ok=True)
        if not REFERENCE_DATA.exists():
            logger.warning(
                "%s is missing, so there is no reference data to compare with. Run `dvc repro` on the host "
                "(README section 9) and the next run will check drift. Skipping retraining.",
                REFERENCE_DATA,
            )
            return False
        subprocess.run(
            ["python", "-m", "src.monitoring.monitor", "--output", str(DRIFT_REPORT)],
            cwd=PROJECT_DIR,
            check=True,
        )
        report = json.loads(DRIFT_REPORT.read_text(encoding="utf-8"))
        return report.get("status") == "ok" and bool(report.get("dataset_drift"))

    @task
    def compile_pipeline() -> str:
        TASK_TMP_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [KFP_PYTHON, "-m", "pipelines.kubeflow.pipeline_definition", "--output", str(PACKAGE)],
            cwd=PROJECT_DIR,
            check=True,
        )
        return str(PACKAGE)

    # No retries: a failure after submission would otherwise start a second training run in KFP.
    @task(retries=0)
    def submit_and_wait(package_path: str) -> None:
        subprocess.run(
            [
                KFP_PYTHON, "-m", "pipelines.kubeflow.submit_run",
                "--package", package_path,
                "--host", KFP_HOST,
                "--mlflow-tracking-uri", MLFLOW_TRACKING_URI,
            ],
            cwd=PROJECT_DIR,
            check=True,
        )

    drift = detect_drift()
    package = compile_pipeline()
    submit_and_wait(package)
    drift >> package  # compile and submit only when drift was detected


sentiment_retraining_orchestrator()
