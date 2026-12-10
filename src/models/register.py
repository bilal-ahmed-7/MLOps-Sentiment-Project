"""Model registry with a gated promotion workflow and rollback.

Aliases used in the MLflow Model Registry:
    champion  - the version currently approved for serving
    previous  - the version that was champion before the last promotion (rollback target)

Usage (from the project root, with the same MLFLOW_TRACKING_URI used for training):
    python -m src.models.register             # register the last trained model; promote only if it passes
    python -m src.models.register --rollback  # make `previous` the champion again
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import mlflow
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST
from mlflow.tracking import MlflowClient

from src.models.train import load_params, setup_tracking
from src.serving.model_loader import DEFAULT_ALIAS, DEFAULT_MODEL_NAME

logger = logging.getLogger(__name__)
# The registry name and the champion alias are defined once, in the serving loader, so the code that
# promotes a model and the code that serves it cannot drift apart.
MODEL_NAME = DEFAULT_MODEL_NAME
CHAMPION, PREVIOUS = DEFAULT_ALIAS, "previous"


def should_promote(candidate_f1: float, champion_f1: float | None, min_f1: float) -> bool:
    """Promote only if the candidate passes the gate AND beats the current champion."""
    if candidate_f1 < min_f1:
        return False
    return champion_f1 is None or candidate_f1 > champion_f1


def get_by_alias(client: MlflowClient, alias: str) -> ModelVersion | None:
    """Return the model version that holds `alias`, or None if the alias is not set."""
    try:
        return client.get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException as exc:
        # MLflow's REST API currently exposes this code as a string, while older
        # clients expose the protobuf enum value. Accept both forms so a fresh
        # registry (where the registered model itself does not exist yet) is a
        # valid first-promotion case.
        error_code = exc.error_code
        if error_code == RESOURCE_DOES_NOT_EXIST or str(error_code).upper() in {
            "RESOURCE_DOES_NOT_EXIST",
            "RESOURCE_NOT_FOUND",
        }:
            return None
        if (
            str(error_code).upper() == "INVALID_PARAMETER_VALUE"
            and f"alias {alias.lower()} not found" in str(exc).lower()
        ):
            return None
        raise


def get_champion_f1(client: MlflowClient, champion: ModelVersion | None = None) -> float | None:
    """Read the live champion score, falling back to its source run's validation metric.

    A champion without a recoverable validation score is an unsafe comparison. Raise instead of
    treating it as if there were no champion and promoting a candidate blindly.
    """
    champion = champion or get_by_alias(client, CHAMPION)
    if champion is None:
        return None
    tagged_score = champion.tags.get("val_f1")
    if tagged_score is not None:
        return float(tagged_score)
    if champion.run_id:
        run = client.get_run(champion.run_id)
        run_score = run.data.metrics.get("val_f1")
        if run_score is not None:
            return float(run_score)
    raise RuntimeError(
        f"Champion model version {champion.version} has no val_f1 tag or source-run metric; "
        "refusing to compare or promote a candidate."
    )


def promote(client: MlflowClient, version: str) -> None:
    """Make `version` the champion; the old champion (if any) becomes `previous`."""
    current = get_by_alias(client, CHAMPION)
    if current is not None:
        client.set_registered_model_alias(MODEL_NAME, PREVIOUS, current.version)
        client.set_model_version_tag(MODEL_NAME, current.version, "status", "previous")
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    client.set_model_version_tag(MODEL_NAME, version, "status", "champion")


def rollback(client: MlflowClient) -> dict:
    """Swap champion and previous. Raises if there is nothing to roll back to."""
    previous, current = get_by_alias(client, PREVIOUS), get_by_alias(client, CHAMPION)
    if previous is None:
        raise RuntimeError("No previous version to roll back to.")
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, previous.version)
    client.set_model_version_tag(MODEL_NAME, previous.version, "status", "champion")
    if current is not None:
        client.set_registered_model_alias(MODEL_NAME, PREVIOUS, current.version)
        client.set_model_version_tag(MODEL_NAME, current.version, "status", "rolled_back")
    return {"decision": "rolled_back", "champion_version": previous.version}


def get_registration_candidate(client: MlflowClient, allow_tuning_winner: bool = False) -> tuple[str, float]:
    """The run behind artifacts/model.joblib, or (only when asked) the saved tuning winner.

    The tuning winner is a different model from the one `dvc repro` produced and the API file
    serves. Registering it silently would make the gate and the champion alias describe a model
    nobody deploys, so it needs the explicit `--use-tuning-winner` flag.
    """
    metrics = json.loads(Path("artifacts/metrics.json").read_text(encoding="utf-8"))
    run_id = metrics.get("mlflow_run_id")
    if run_id:
        try:
            client.get_run(run_id)
            return run_id, float(metrics["val_f1"])
        except MlflowException:
            logger.warning("Training run %s is not in the active MLflow store.", run_id)
        except (KeyError, TypeError, ValueError):
            logger.warning("artifacts/metrics.json has no usable val_f1.")

    if not allow_tuning_winner:
        raise RuntimeError(
            "The training run recorded in artifacts/metrics.json is not in the active MLflow store. "
            "Run `dvc repro` against this tracking store to train again, or pass --use-tuning-winner "
            "to register the saved tuning winner instead (a different model from artifacts/model.joblib)."
        )

    best_path = Path("artifacts/best_params.yaml")
    if best_path.exists():
        import yaml

        best = yaml.safe_load(best_path.read_text(encoding="utf-8")) or {}
        tuned_run_id = best.get("selected_run_id")
        if tuned_run_id:
            try:
                client.get_run(tuned_run_id)
                return tuned_run_id, float(best["val_f1"])
            except (MlflowException, KeyError, TypeError, ValueError):
                logger.warning("Saved tuning winner %s is not available in the active MLflow store.", tuned_run_id)

    raise RuntimeError(
        "No usable MLflow run was found. Run `dvc repro` to train a model in the active tracking store, "
        "or run `python -m src.models.tune` to create a tuning winner there."
    )


def register_and_gate(run_id: str, val_f1: float, min_f1: float, client: MlflowClient | None = None) -> dict:
    """Register a trained run as a new model version and promote it only if eligible."""
    client = client or MlflowClient()
    if val_f1 < min_f1:  # failing models are not registered at all
        return {"decision": "rejected_quality_gate", "val_f1": val_f1, "min_f1": min_f1}

    champion = get_by_alias(client, CHAMPION)
    champion_f1 = get_champion_f1(client, champion)
    for existing in client.search_model_versions(f"name='{MODEL_NAME}'"):
        if existing.tags.get("source_run_id") == run_id:  # re-running must not create duplicates
            if existing.tags.get("status") == "rolled_back":
                # An operator rolled this version back on purpose. Registering the same run again (a
                # CI re-run, a repeated pipeline step) must not silently undo that; train a new run instead.
                logger.warning(
                    "Version %s of run %s was rolled back; not promoting it again. "
                    "Train a new run to replace the champion.",
                    existing.version, run_id,
                )
                decision = "already_registered_rolled_back"
            elif should_promote(val_f1, champion_f1, min_f1):
                promote(client, existing.version)
                decision = "promoted"
            else:
                decision = "already_registered"
            return {
                "decision": decision,
                "version": existing.version,
                "val_f1": val_f1,
                "previous_champion_f1": champion_f1,
            }

    mv = mlflow.register_model(f"runs:/{run_id}/model", MODEL_NAME)
    client.set_model_version_tag(MODEL_NAME, mv.version, "val_f1", str(val_f1))
    client.set_model_version_tag(MODEL_NAME, mv.version, "source_run_id", run_id)

    if should_promote(val_f1, champion_f1, min_f1):
        promote(client, mv.version)
        decision = "promoted"
    else:
        client.set_model_version_tag(MODEL_NAME, mv.version, "status", "rejected_not_better")
        decision = "rejected_not_better"
    return {
        "decision": decision,
        "version": mv.version,
        "val_f1": val_f1,
        "previous_champion_f1": champion_f1,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollback", action="store_true", help="restore the previous champion")
    parser.add_argument(
        "--use-tuning-winner", action="store_true",
        help="if the training run is missing from MLflow, register the saved tuning winner instead",
    )
    args = parser.parse_args()

    params = load_params()
    setup_tracking(params)
    client = MlflowClient()

    if args.rollback:
        try:
            result = rollback(client)
        except RuntimeError as exc:
            logger.error("%s", exc)
            return 1
    else:
        metrics_file = Path("artifacts/metrics.json")
        if not metrics_file.exists():
            logger.error("artifacts/metrics.json not found. Run `dvc repro` first.")
            return 1
        try:
            run_id, val_f1 = get_registration_candidate(client, args.use_tuning_winner)
        except RuntimeError as exc:
            logger.error("%s", exc)
            return 1
        result = {**register_and_gate(run_id, val_f1, params["quality_gate"]["min_f1"], client), "run_id": run_id}

    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/registry_decision.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Registry result: %s", result)
    return 1 if result["decision"] == "rejected_quality_gate" else 0


if __name__ == "__main__":
    sys.exit(main())
