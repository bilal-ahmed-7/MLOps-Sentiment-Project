"""KFP evaluation component: gate a candidate against and promote relative to MLflow's champion."""
from kfp import dsl


@dsl.component(base_image="sentiment-ml-pipeline:local")
def evaluate_component(
    candidate: dsl.Input[dsl.Artifact],
    min_f1: float,
    mlflow_tracking_uri: str,
    decision: dsl.Output[dsl.Artifact],
) -> None:
    """Write the live registry decision and update aliases only for a qualifying improvement."""
    import json
    from pathlib import Path

    import mlflow
    from mlflow.tracking import MlflowClient

    from src.models.register import CHAMPION, get_by_alias, get_champion_f1, register_and_gate

    report = json.loads(Path(candidate.path).read_text(encoding="utf-8"))
    val_f1 = float(report["val_f1"])
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=mlflow_tracking_uri)

    champion = get_by_alias(client, CHAMPION)
    champion_f1 = get_champion_f1(client, champion)
    registry = register_and_gate(
        run_id=report["mlflow_run_id"],
        val_f1=val_f1,
        min_f1=min_f1,
        client=client,
    )
    promoted_champion = get_by_alias(client, CHAMPION)

    quality_gate_passed = val_f1 >= min_f1
    beats_champion = champion_f1 is None or val_f1 > champion_f1
    result = {
        **report,
        "champion_val_f1": champion_f1,
        "quality_gate_passed": quality_gate_passed,
        "beats_champion": beats_champion,
        "eligible_for_bentoml_promotion": quality_gate_passed and beats_champion,
        "registry_decision": registry["decision"],
        "registered_model_version": registry.get("version"),
        "champion_version": promoted_champion.version if promoted_champion else None,
        "registry_promoted": registry["decision"] == "promoted",
        "serving_action": "none; MLflow registry promotion does not deploy or switch the serving API",
    }
    Path(decision.path).write_text(json.dumps(result, indent=2), encoding="utf-8")
