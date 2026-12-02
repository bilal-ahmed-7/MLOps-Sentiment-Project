"""The prediction path: one model call per request, honest model info, and complete rejection metrics."""
import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.serving.app import classify, create_app
from src.serving.model_loader import ModelBundle

POS = ["great wonderful loved it", "amazing brilliant acting", "fantastic moving film"] * 10
NEG = ["awful boring waste", "terrible dull plot", "hated horrible movie"] * 10


class CountingModel:
    """A stand-in model that records how often it is called."""

    def __init__(self, classes=None, probabilities=((0.2, 0.8),)):
        if classes is not None:
            self.classes_ = np.array(classes)
        self.probabilities = np.array(probabilities)
        self.calls = {"predict": 0, "predict_proba": 0}

    def predict(self, texts):
        self.calls["predict"] += 1
        return np.zeros(len(texts), dtype=int)

    def predict_proba(self, texts):
        self.calls["predict_proba"] += 1
        return np.repeat(self.probabilities, len(texts), axis=0)


def test_classify_calls_the_model_once():
    model = CountingModel(classes=[0, 1])
    class_ids, confidences = classify(model, ["a", "b"])
    assert model.calls == {"predict": 0, "predict_proba": 1}
    assert list(class_ids) == [1, 1] and list(confidences) == pytest.approx([0.8, 0.8])


def test_classify_maps_the_best_column_through_classes():
    model = CountingModel(classes=[5, 9], probabilities=((0.9, 0.1),))
    class_ids, _ = classify(model, ["a"])
    assert list(class_ids) == [5]


def test_classify_uses_the_column_index_when_the_model_has_no_classes():
    """The Hugging Face wrapper has no `classes_`; its columns are class 0 and class 1."""
    class_ids, _ = classify(CountingModel(classes=None), ["a"])
    assert list(class_ids) == [1]


def test_classify_without_predict_proba_returns_no_confidence():
    class PredictOnly:
        def predict(self, texts):
            return np.array([1] * len(texts))

    class_ids, confidences = classify(PredictOnly(), ["a", "b"])
    assert list(class_ids) == [1, 1] and confidences == [None, None]


def test_classify_agrees_with_predict_on_a_real_pipeline():
    pipeline = Pipeline([("tfidf", TfidfVectorizer()), ("clf", LogisticRegression())])
    pipeline.fit(POS + NEG, [1] * len(POS) + [0] * len(NEG))
    texts = POS[:3] + NEG[:3] + ["words the model never saw", "great awful"]
    class_ids, _ = classify(pipeline, texts)
    assert list(class_ids) == list(pipeline.predict(texts))


def test_model_info_reports_the_loaded_models_own_name():
    bundle = ModelBundle(model=CountingModel(), version="3", source="registry", name="some-other-model")
    body = create_app(bundle=bundle, load=False).test_client().get("/model-info").get_json()
    assert body["model_name"] == "some-other-model"


def test_every_kind_of_rejected_prediction_request_is_counted():
    client = create_app(bundle=ModelBundle(model=CountingModel(), version="1", source="test"), load=False).test_client()
    client.post("/predict", json={"text": ""})  # 400 invalid text
    client.post("/predict", data="x", content_type="application/json")  # 400 malformed JSON
    client.post("/predict", data="great film", content_type="text/plain")  # 415
    client.post("/predict", data="x" * 1_100_000, content_type="application/json")  # 413
    assert "input_validation_failures_total 4.0" in client.get("/metrics").get_data(as_text=True)


def test_get_predict_works_without_a_content_type_and_counts_bad_requests():
    client = create_app(bundle=ModelBundle(model=CountingModel(), version="1", source="test"), load=False).test_client()
    assert client.get("/predict", query_string={"text": "great film"}).status_code == 200
    assert client.get("/predict").status_code == 400  # no text parameter
    assert client.get("/predict", query_string={"text": "  "}).status_code == 400  # blank text
    assert "input_validation_failures_total 2.0" in client.get("/metrics").get_data(as_text=True)


def test_get_predict_never_writes_the_review_text_to_the_logs(caplog):
    client = create_app(bundle=ModelBundle(model=CountingModel(), version="1", source="test"), load=False).test_client()
    with caplog.at_level("DEBUG"):
        client.get("/predict", query_string={"text": "secret-review-words"})
        client.get("/predict", query_string={"text": " "})
    assert "secret-review-words" not in caplog.text
