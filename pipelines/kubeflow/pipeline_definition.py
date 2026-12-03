"""Compile the standalone Kubeflow pipeline used by local Airflow.

Run: python -m pipelines.kubeflow.pipeline_definition --output artifacts/sentiment_retraining.yaml
"""
import argparse
import os
from pathlib import Path

import yaml
from kfp import compiler, dsl, kubernetes

from pipelines.kubeflow.components.evaluate_component import evaluate_component
from pipelines.kubeflow.components.preprocess_component import preprocess_component
from pipelines.kubeflow.components.train_component import train_component

PIPELINE_NAME = "sentiment-retraining"
DVC_SECRET = "dagshub-credentials"
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def quality_gate_min_f1() -> float:
    """The gate threshold lives in configs/model_params.yaml only; the pipeline reads it from there."""
    params = yaml.safe_load((PROJECT_ROOT / "configs/model_params.yaml").read_text(encoding="utf-8"))
    return float(params["quality_gate"]["min_f1"])


def add_dvc_secret(task):
    """Inject DVC credentials into the only task that pulls raw data."""
    kubernetes.use_secret_as_env(
        task,
        secret_name=DVC_SECRET,
        secret_key_to_env={"DAGSHUB_USER": "DAGSHUB_USER", "DAGSHUB_TOKEN": "DAGSHUB_TOKEN"},
    )
    return task


@dsl.pipeline(name=PIPELINE_NAME, description="Reproducible train/evaluate pipeline with a gated decision artifact.")
def sentiment_retraining_pipeline(
    model_family: str = "baseline",
    # Validation F1 of the current registry champion. Keep it in step with
    # artifacts/registry_decision.json after each promotion, or pass it when submitting a run.
    champion_val_f1: float = 0.9034,
    min_f1: float = quality_gate_min_f1(),
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://host.docker.internal:5000"),
):
    preprocess = add_dvc_secret(preprocess_component())
    train = train_component(
        splits=preprocess.outputs["splits"],
        model_family=model_family,
        mlflow_tracking_uri=mlflow_tracking_uri,
    )
    train.set_caching_options(enable_caching=False)
    evaluate_component(
        candidate=train.outputs["model_report"],
        champion_val_f1=champion_val_f1,
        min_f1=min_f1,
    ).set_caching_options(enable_caching=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile the Kubeflow retraining pipeline.")
    parser.add_argument("--output", default="artifacts/sentiment_retraining.yaml")
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(sentiment_retraining_pipeline, str(output))
    print(f"Compiled {PIPELINE_NAME} to {output}")


if __name__ == "__main__":
    main()
