"""Tests for gated promotion and rollback in the MLflow Model Registry."""
import mlflow
import numpy as np
import pytest
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from src.models.register import (
    CHAMPION, MODEL_NAME, PREVIOUS, get_by_alias, register_and_gate, rollback, should_promote,
)


def test_should_promote_rules():
    assert should_promote(0.90, None, 0.85)        # first model that passes the gate
    assert should_promote(0.92, 0.90, 0.85)        # better than champion
    assert not should_promote(0.90, 0.90, 0.85)    # equal is not better
    assert not should_promote(0.88, 0.90, 0.85)    # worse
    assert not should_promote(0.80, None, 0.85)    # below the gate


@pytest.fixture
def client(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp_id = mlflow.create_experiment("registry-test", artifact_location=str(tmp_path / "artifacts"))
    mlflow.set_experiment(experiment_id=exp_id)
    return MlflowClient()


def _logged_run() -> str:
    model = LogisticRegression().fit(np.array([[0.0], [1.0], [0.0], [1.0]]), [0, 1, 0, 1])
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(model, name="model")
    return run.info.run_id


def test_promotion_rejection_and_rollback_lifecycle(client):
    r1 = register_and_gate(_logged_run(), 0.90, 0.85, client)
    assert r1["decision"] == "promoted"
    assert get_by_alias(client, CHAMPION).version == r1["version"]

    r2 = register_and_gate(_logged_run(), 0.88, 0.85, client)  # worse than champion
    assert r2["decision"] == "rejected_not_better"
    assert get_by_alias(client, CHAMPION).version == r1["version"]

    r3 = register_and_gate(_logged_run(), 0.93, 0.85, client)  # better
    assert r3["decision"] == "promoted"
    assert get_by_alias(client, CHAMPION).version == r3["version"]
    assert get_by_alias(client, PREVIOUS).version == r1["version"]

    assert rollback(client)["champion_version"] == r1["version"]
    assert get_by_alias(client, CHAMPION).version == r1["version"]


def test_model_below_quality_gate_is_not_registered(client):
    result = register_and_gate(_logged_run(), 0.70, 0.85, client)
    assert result["decision"] == "rejected_quality_gate"
    assert client.search_model_versions(f"name='{MODEL_NAME}'") == []


def test_rollback_without_previous_raises(client):
    register_and_gate(_logged_run(), 0.90, 0.85, client)
    with pytest.raises(RuntimeError):
        rollback(client)


def test_registering_same_run_twice_does_not_duplicate(client):
    run_id = _logged_run()
    first = register_and_gate(run_id, 0.90, 0.85, client)
    again = register_and_gate(run_id, 0.90, 0.85, client)
    assert again["decision"] == "already_registered"
    assert again["version"] == first["version"]
    assert len(client.search_model_versions(f"name='{MODEL_NAME}'")) == 1


def _write_run_files(tmp_path, monkeypatch, metrics_run_id, tuned_run_id=None):
    import json

    monkeypatch.chdir(tmp_path)
    (tmp_path / "artifacts").mkdir(exist_ok=True)
    (tmp_path / "artifacts/metrics.json").write_text(
        json.dumps({"mlflow_run_id": metrics_run_id, "val_f1": 0.91}), encoding="utf-8"
    )
    if tuned_run_id:
        (tmp_path / "artifacts/best_params.yaml").write_text(
            f"selected_run_id: {tuned_run_id}\nval_f1: 0.88\n", encoding="utf-8"
        )


def test_registration_candidate_prefers_the_trained_run(client, tmp_path, monkeypatch):
    from src.models.register import get_registration_candidate

    trained, tuned = _logged_run(), _logged_run()
    _write_run_files(tmp_path, monkeypatch, trained, tuned)
    assert get_registration_candidate(client) == (trained, 0.91)


def test_registration_candidate_never_silently_switches_to_the_tuning_winner(client, tmp_path, monkeypatch):
    from src.models.register import get_registration_candidate

    _write_run_files(tmp_path, monkeypatch, "0" * 32, _logged_run())
    with pytest.raises(RuntimeError, match="--use-tuning-winner"):
        get_registration_candidate(client)


def test_registration_candidate_uses_the_tuning_winner_when_explicitly_allowed(client, tmp_path, monkeypatch):
    from src.models.register import get_registration_candidate

    tuned = _logged_run()
    _write_run_files(tmp_path, monkeypatch, "0" * 32, tuned)
    assert get_registration_candidate(client, allow_tuning_winner=True) == (tuned, 0.88)


def test_registration_candidate_fails_clearly_when_no_run_exists(client, tmp_path, monkeypatch):
    from src.models.register import get_registration_candidate

    _write_run_files(tmp_path, monkeypatch, "0" * 32)
    with pytest.raises(RuntimeError, match="No usable MLflow run"):
        get_registration_candidate(client, allow_tuning_winner=True)


def test_registering_a_rolled_back_run_again_does_not_undo_the_rollback(client):
    first_run, second_run = _logged_run(), _logged_run()
    first = register_and_gate(first_run, 0.90, 0.85, client)
    second = register_and_gate(second_run, 0.92, 0.85, client)
    rollback(client)
    assert get_by_alias(client, CHAMPION).version == first["version"]

    again = register_and_gate(second_run, 0.92, 0.85, client)  # e.g. a CI re-run with the same metrics.json

    assert again["decision"] == "already_registered_rolled_back"
    assert again["version"] == second["version"]
    assert get_by_alias(client, CHAMPION).version == first["version"]
    assert get_by_alias(client, PREVIOUS).version == second["version"]


def test_a_new_better_run_can_still_replace_the_champion_after_a_rollback(client):
    first_run, second_run, third_run = _logged_run(), _logged_run(), _logged_run()
    register_and_gate(first_run, 0.90, 0.85, client)
    register_and_gate(second_run, 0.92, 0.85, client)
    rollback(client)

    third = register_and_gate(third_run, 0.95, 0.85, client)

    assert third["decision"] == "promoted"
    assert get_by_alias(client, CHAMPION).version == third["version"]
