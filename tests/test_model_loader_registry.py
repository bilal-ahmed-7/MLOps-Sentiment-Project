"""Loading the champion from a real (local SQLite) MLflow registry."""
import mlflow
import mlflow.sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.serving.model_loader import load_from_registry


def _register_one_version(tmp_path, name):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    experiment_id = mlflow.create_experiment("loader-test", artifact_location=str(tmp_path / "artifacts"))
    mlflow.set_experiment(experiment_id=experiment_id)
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
    pipeline.fit(["good great", "bad awful", "good fine", "bad poor"], [1, 0, 1, 0])
    with mlflow.start_run() as run:
        mlflow.sklearn.log_model(pipeline, name="model")
    version = mlflow.register_model(f"runs:/{run.info.run_id}/model", name)
    client = mlflow.MlflowClient()
    client.set_registered_model_alias(name, "champion", version.version)
    client.set_model_version_tag(name, version.version, "val_f1", "0.91")
    return uri, str(version.version)


def test_registry_load_pins_the_resolved_version_and_reports_the_registry_name(tmp_path, monkeypatch):
    uri, version = _register_one_version(tmp_path, "custom-name")
    requested = []
    real_load = mlflow.sklearn.load_model

    def spy(model_uri, *args, **kwargs):
        requested.append(model_uri)
        return real_load(model_uri, *args, **kwargs)

    monkeypatch.setattr(mlflow.sklearn, "load_model", spy)
    bundle = load_from_registry("custom-name", "champion", tracking_uri=uri)

    # Loading "@champion" again would race with a promotion between the two lookups.
    assert requested == [f"models:/custom-name/{version}"]
    assert bundle.source == "registry" and bundle.version == version and bundle.name == "custom-name"
    assert bundle.metadata["val_f1"] == "0.91"
    assert bundle.model.predict(["good great"])[0] == 1
