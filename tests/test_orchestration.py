"""Guards for the Airflow / Kubeflow / MLflow wiring, which used to be invisible to CI.

Most tests need nothing beyond the CI dependency set. Two need the orchestration stack and are
skipped unless it is present (the `orchestration` CI job provides it):
    KFP_PYTHON  path of a Python that has kfp installed (the pipeline compile test)
    airflow     importable (the DAG structure test)
"""
import os
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from pipelines.kubeflow import submit_run
from pipelines.kubeflow.components import common

ROOT = Path(__file__).resolve().parents[1]


def _compose(name: str) -> dict:
    return yaml.safe_load((ROOT / name).read_text(encoding="utf-8"))


# ---- DVC inside the pipeline image ---------------------------------------------------------
@pytest.fixture
def dvc_calls(monkeypatch, tmp_path):
    """Run in an empty directory and record every command the helper would execute."""
    calls = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DAGSHUB_USER", raising=False)
    monkeypatch.delenv("DAGSHUB_TOKEN", raising=False)
    monkeypatch.setattr(common.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    return calls


def test_dvc_is_switched_to_no_git_mode_when_there_is_no_git_directory(dvc_calls):
    common.configure_dvc_from_env()
    assert dvc_calls == [["dvc", "config", "--local", "core.no_scm", "true"]]


def test_dvc_keeps_git_mode_inside_a_git_repository(dvc_calls, tmp_path):
    (tmp_path / ".git").mkdir()
    common.configure_dvc_from_env()
    assert dvc_calls == []


def test_dvc_remote_credentials_are_written_locally(dvc_calls, monkeypatch):
    monkeypatch.setenv("DAGSHUB_USER", "someone")
    monkeypatch.setenv("DAGSHUB_TOKEN", "secret-token")
    common.configure_dvc_from_env()
    remote_commands = [cmd for cmd in dvc_calls if cmd[:3] == ["dvc", "remote", "modify"]]
    assert len(remote_commands) == 3 and all("--local" in cmd for cmd in remote_commands)


def test_dvc_needs_both_credentials(dvc_calls, monkeypatch):
    monkeypatch.setenv("DAGSHUB_USER", "someone")
    with pytest.raises(RuntimeError):
        common.configure_dvc_from_env()


# ---- MLflow reachability from containers ---------------------------------------------------
def _allowed_mlflow_hosts() -> set[str]:
    command = _compose("docker-compose.yml")["services"]["mlflow"]["command"]
    hosts = command[command.index("--allowed-hosts") + 1]
    # Compose allows an ignored local .env override for the kind gateway address.
    if hosts.startswith("${") and ":-" in hosts:
        hosts = hosts.split(":-", 1)[1].removesuffix("}")
    return set(hosts.split(","))


def test_mlflow_accepts_the_host_name_that_airflow_and_kfp_use_by_default():
    airflow_env = _compose("docker-compose.airflow.yml")["services"]["airflow-init"]["environment"]
    default_uri = re.search(r":-(http://[^}]+)}", airflow_env["MLFLOW_TRACKING_URI"]).group(1)
    assert default_uri.removeprefix("http://") in _allowed_mlflow_hosts()
    assert "host.docker.internal:5000" in _allowed_mlflow_hosts()


# ---- Airflow container wiring ---------------------------------------------------------------
def test_airflow_init_does_not_hide_a_failed_migration():
    command = _compose("docker-compose.airflow.yml")["services"]["airflow-init"]["command"]
    folded = " ".join(command.split())
    assert "airflow db migrate && airflow sync-perm && (airflow users create" in folded


def test_monitor_runs_without_scikit_learn():
    """The Airflow image does not ship scikit-learn, and the drift task imports the monitor there."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); sys.modules['sklearn'] = None; "
        "import src.monitoring.monitor"
    )
    result = subprocess.run([sys.executable, "-c", code, str(ROOT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


# ---- Submitting a run to Kubeflow ------------------------------------------------------------
def _fake_kfp(monkeypatch, final_state: str) -> dict:
    seen = {}

    class Client:
        def __init__(self, host):
            seen["host"] = host

        def create_run_from_pipeline_package(self, package, arguments, experiment_name):
            seen.update(package=package, arguments=arguments, experiment=experiment_name)
            return types.SimpleNamespace(run_id="run-1")

        def wait_for_run_completion(self, run_id, timeout):
            seen["timeout"] = timeout
            return types.SimpleNamespace(state=final_state)

    monkeypatch.setitem(sys.modules, "kfp", types.SimpleNamespace(Client=Client))
    return seen


ARGS = ["--package", "p.yaml", "--host", "http://kfp:8081", "--mlflow-tracking-uri", "http://mlflow:5000"]


def test_submit_run_succeeds_only_when_the_run_succeeds(monkeypatch):
    seen = _fake_kfp(monkeypatch, "SUCCEEDED")
    assert submit_run.main(ARGS) == 0
    assert seen["host"] == "http://kfp:8081" and seen["package"] == "p.yaml"
    assert seen["arguments"] == {"model_family": "baseline", "mlflow_tracking_uri": "http://mlflow:5000"}


@pytest.mark.parametrize("state", ["FAILED", "CANCELED", "SKIPPED"])
def test_submit_run_fails_for_any_other_final_state(monkeypatch, state):
    _fake_kfp(monkeypatch, state)
    assert submit_run.main(ARGS) == 1


# ---- Needs the orchestration stack (skipped in the normal CI job) ---------------------------
@pytest.mark.skipif(not os.getenv("KFP_PYTHON"), reason="set KFP_PYTHON to a Python with kfp installed")
def test_kubeflow_pipeline_compiles_and_passes_mlflow_uri_to_training(tmp_path):
    output = tmp_path / "pipeline.yaml"
    result = subprocess.run(
        [os.environ["KFP_PYTHON"], "-m", "pipelines.kubeflow.pipeline_definition", "--output", str(output)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    spec = next(yaml.safe_load_all(output.read_text(encoding="utf-8")))
    train_inputs = spec["root"]["dag"]["tasks"]["train-component"]["inputs"]["parameters"]
    assert "mlflow_tracking_uri" in train_inputs
    gate = yaml.safe_load((ROOT / "configs/model_params.yaml").read_text(encoding="utf-8"))["quality_gate"]
    assert spec["root"]["inputDefinitions"]["parameters"]["min_f1"]["defaultValue"] == gate["min_f1"]


def test_retraining_dag_only_compiles_and_submits_after_drift(tmp_path, monkeypatch):
    pytest.importorskip("airflow")
    monkeypatch.setenv("AIRFLOW_HOME", str(tmp_path))
    from airflow.models import DagBag

    bag = DagBag(str(ROOT / "pipelines/airflow/dags"), include_examples=False)
    assert bag.import_errors == {}
    dag = bag.dags["sentiment_retraining_orchestrator"]  # not get_dag(): that needs an initialised database
    tasks = {task.task_id: task for task in dag.tasks}
    assert tasks["compile_pipeline"].upstream_task_ids == {"detect_drift"}
    assert tasks["submit_and_wait"].upstream_task_ids == {"compile_pipeline"}
    assert tasks["submit_and_wait"].retries == 0  # a retry would start a second training run


def test_airflow_rest_api_accepts_the_basic_auth_the_drift_monitor_sends():
    env = _compose("docker-compose.airflow.yml")["services"]["airflow-init"]["environment"]
    assert "airflow.api.auth.backend.basic_auth" in env["AIRFLOW__API__AUTH_BACKENDS"].split(",")


def test_drift_monitor_account_is_not_an_admin_and_a_failed_creation_fails_the_init_container():
    command = " ".join(_compose("docker-compose.airflow.yml")["services"]["airflow-init"]["command"].split())
    creation = re.search(r"airflow users create --username drift-monitor .*?--email \S+\)", command)
    assert creation, "the drift-monitor user must be created by airflow-init"
    assert "--role User" in creation.group(0) and "Admin" not in creation.group(0)
    assert "airflow users list | grep -qw drift-monitor ||" in command  # idempotent without `|| true`
    # A fresh database only has the Admin role until sync-perm creates the default ones (found by running it).
    assert command.index("airflow sync-perm") < command.index("--username drift-monitor")


def test_webhook_settings_are_documented_where_users_look_for_them():
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("AIRFLOW_WEBHOOK_URL", "AIRFLOW_USER", "AIRFLOW_PASSWORD", "AIRFLOW_WEBHOOK_PASSWORD"):
        assert name in env_example and name in readme
    assert "sentiment_retraining_orchestrator" in env_example
