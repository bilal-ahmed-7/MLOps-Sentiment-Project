"""BentoML serving path wrapping the same model loader and preprocessing as the Flask API.

Keeps Flask (`src/serving/app.py`) as the primary required API while providing a
BentoML service (`SentimentService`) with `/health`, `/model-info`, and `/predict`.
This module remains import-safe when BentoML is not installed in the active environment;
install `requirements-bentoml.txt` (or use `.venv-bentoml`) to serve with `bentoml serve`.
"""
import logging
from typing import Any

from src.features.text_cleaning import clean_text
from src.serving.app import LABELS, ValidationError, classify, parse_texts
from src.serving.model_loader import ModelBundle, load_model_bundle

logger = logging.getLogger(__name__)

try:
    import bentoml
    from bentoml.exceptions import InvalidArgument, ServiceUnavailable
except ImportError:
    bentoml = None
    InvalidArgument = ValueError
    ServiceUnavailable = RuntimeError


class ServiceNotReadyError(RuntimeError):
    """Raised when no model bundle is available for serving."""


def _load_bundle_or_raise() -> ModelBundle:
    try:
        return load_model_bundle()
    except Exception as exc:
        raise ServiceNotReadyError(f"Model not loaded: {exc}") from exc


def health_payload(bundle: ModelBundle | None = None) -> dict[str, Any]:
    """Return health status and model readiness metadata."""
    resolved = bundle if bundle is not None else _load_bundle_or_raise()
    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": resolved.version,
        "source": resolved.source,
    }


def model_info_payload(bundle: ModelBundle | None = None) -> dict[str, Any]:
    """Return loaded model name, version, source, and registry/file metadata."""
    resolved = bundle if bundle is not None else _load_bundle_or_raise()
    return {
        "model_name": resolved.name,
        "model_version": resolved.version,
        "source": resolved.source,
        "loaded_at": resolved.loaded_at,
        "labels": {str(k): v for k, v in LABELS.items()},
        "metadata": resolved.metadata,
    }


def predict_payload(payload: dict[str, Any], bundle: ModelBundle | None = None) -> dict[str, Any]:
    """Validate input, clean text identically to training, and return predictions."""
    texts = parse_texts(payload)
    resolved = bundle if bundle is not None else _load_bundle_or_raise()
    cleaned = [clean_text(t) for t in texts]
    class_ids, confidences = classify(resolved.model, cleaned)
    predictions = []
    for class_id, confidence in zip(class_ids, confidences):
        cid = int(class_id)
        item: dict[str, Any] = {"label": LABELS[cid], "class_id": cid}
        if confidence is not None:
            item["confidence"] = round(float(confidence), 4)
        predictions.append(item)
    return {
        "model_name": resolved.name,
        "model_version": resolved.version,
        "source": resolved.source,
        "predictions": predictions,
    }


if bentoml is not None:

    @bentoml.service(name="sentiment-classifier-service", resources={"cpu": "1"}, traffic={"timeout": 60})
    class SentimentService:
        """BentoML inference service for sentiment classification."""

        def __init__(self) -> None:
            try:
                self._bundle: ModelBundle | None = load_model_bundle()
                logger.info(
                    "BentoML loaded model version=%s source=%s",
                    self._bundle.version,
                    self._bundle.source,
                )
            except Exception:
                logger.exception("BentoML could not load a model at startup")
                self._bundle = None

        def _require_bundle(self) -> ModelBundle:
            if self._bundle is None:
                try:
                    self._bundle = load_model_bundle()
                except Exception as exc:
                    raise ServiceUnavailable("No model is loaded") from exc
            return self._bundle

        @bentoml.api(route="/health")
        def health(self) -> dict[str, Any]:
            try:
                return health_payload(self._require_bundle())
            except ServiceNotReadyError as exc:
                raise ServiceUnavailable(str(exc)) from exc

        @bentoml.api(route="/model-info")
        def model_info(self) -> dict[str, Any]:
            try:
                return model_info_payload(self._require_bundle())
            except ServiceNotReadyError as exc:
                raise ServiceUnavailable(str(exc)) from exc

        @bentoml.api(route="/predict")
        def predict(self, text: str | None = None, texts: list[str] | None = None) -> dict[str, Any]:
            payload: dict[str, Any] = {}
            if text is not None:
                payload["text"] = text
            if texts is not None:
                payload["texts"] = texts
            try:
                return predict_payload(payload, bundle=self._require_bundle())
            except ValidationError as exc:
                raise InvalidArgument(str(exc)) from exc
            except ServiceNotReadyError as exc:
                raise ServiceUnavailable(str(exc)) from exc
