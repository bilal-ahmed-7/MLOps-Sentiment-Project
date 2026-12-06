"""Tests for the BentoML serving path: schema validation, cleaning parity, metadata, and runtime."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.serving.app import ValidationError
from src.serving.bentoml_service import (
    ServiceNotReadyError,
    health_payload,
    model_info_payload,
    predict_payload,
)
from src.serving.model_loader import ModelBundle

ROOT = Path(__file__).resolve().parents[1]
POS = ["great wonderful loved it", "amazing brilliant acting", "fantastic moving film"] * 10
NEG = ["awful boring waste", "terrible dull plot", "hated horrible movie"] * 10


@pytest.fixture(scope="module")
def bundle():
    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
    pipe.fit(POS + NEG, [1] * len(POS) + [0] * len(NEG))
    return ModelBundle(model=pipe, version="5", source="registry", metadata={"val_f1": "0.91"})


def test_bentoml_health_and_model_info_payloads(bundle):
    health = health_payload(bundle)
    assert health == {"status": "ok", "model_loaded": True, "model_version": "5", "source": "registry"}

    info = model_info_payload(bundle)
    assert info["model_version"] == "5"
    assert info["source"] == "registry"
    assert info["labels"] == {"0": "negative", "1": "positive"}
    assert info["metadata"]["val_f1"] == "0.91"


def test_bentoml_predict_matches_cleaning_and_handles_batches(bundle):
    single = predict_payload({"text": "great<br /><br />wonderful   film"}, bundle=bundle)
    clean = predict_payload({"text": "great wonderful film"}, bundle=bundle)
    assert single == clean
    assert single["model_version"] == "5"
    assert single["predictions"][0]["label"] == "positive"
    assert single["predictions"][0]["class_id"] == 1
    assert 0.5 <= single["predictions"][0]["confidence"] <= 1.0

    batch = predict_payload({"texts": ["great film", "awful boring waste"]}, bundle=bundle)
    assert [p["label"] for p in batch["predictions"]] == ["positive", "negative"]


@pytest.mark.parametrize(
    "bad_payload",
    [{}, {"text": ""}, {"text": "<br />"}, {"texts": []}, {"text": "a", "texts": ["b"]}],
)
def test_bentoml_predict_rejects_invalid_inputs(bundle, bad_payload):
    with pytest.raises(ValidationError):
        predict_payload(bad_payload, bundle=bundle)


def test_bentoml_missing_model_raises_service_not_ready(monkeypatch):
    monkeypatch.setattr(
        "src.serving.bentoml_service.load_model_bundle",
        lambda: (_ for _ in ()).throw(FileNotFoundError("missing")),
    )
    with pytest.raises(ServiceNotReadyError):
        health_payload()


def _bentoml_python() -> str | None:
    if os.getenv("BENTOML_PYTHON"):
        return os.environ["BENTOML_PYTHON"]
    if importlib.util.find_spec("bentoml") is not None:
        return sys.executable
    candidate = ROOT / ".venv-bentoml/bin/python"
    return str(candidate) if candidate.exists() else None


def test_bentoml_service_class_instantiates_and_predicts(tmp_path):
    bento_py = _bentoml_python()
    if not bento_py:
        pytest.skip("BentoML not installed; set BENTOML_PYTHON or create .venv-bentoml")

    import joblib

    pipe = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
    pipe.fit(POS + NEG, [1] * len(POS) + [0] * len(NEG))
    model_path = tmp_path / "model.joblib"
    joblib.dump(pipe, model_path)

    script = (
        "import json, os, sys; sys.path.insert(0, sys.argv[1]); "
        "os.environ['MODEL_SOURCE'] = 'file'; "
        "os.environ['MODEL_PATH'] = sys.argv[2]; "
        "from src.serving.bentoml_service import SentimentService; "
        "svc = SentimentService(); "
        "print(json.dumps({'health': svc.health(), 'info': svc.model_info(), "
        "'pred': svc.predict(text='great wonderful film')}))"
    )
    result = subprocess.run([bento_py, "-c", script, str(ROOT), str(model_path)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["health"]["status"] == "ok"
    assert out["info"]["model_version"] == "local-file"
    assert out["pred"]["predictions"][0]["label"] == "positive"
