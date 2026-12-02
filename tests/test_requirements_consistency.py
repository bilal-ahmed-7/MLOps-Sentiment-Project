"""Guard: packages that affect the saved model are pinned identically everywhere.

The model file is a joblib/pickle, so training, CI and the API image must use the same
scikit-learn, numpy, scipy and joblib versions.
"""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = ("requirements.txt", "requirements-ci.txt", "requirements-api.txt")
MODEL_PACKAGES = ("scikit-learn", "numpy", "scipy", "joblib")
PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s#;]+)")


def read_pins(name: str) -> dict[str, str]:
    pins = {}
    for line in (ROOT / name).read_text(encoding="utf-8").splitlines():
        match = PIN.match(line.strip())
        if match:
            pins[match.group(1).lower()] = match.group(2)
    return pins


@pytest.mark.parametrize("package", MODEL_PACKAGES)
def test_model_affecting_package_is_pinned_identically(package):
    versions = {name: read_pins(name).get(package) for name in FILES}
    assert all(versions.values()), f"{package} must be pinned (==) in every requirements file: {versions}"
    assert len(set(versions.values())) == 1, f"{package} versions differ between files: {versions}"


SHARED_PACKAGES = {  # package: files that must pin it to the same version
    "pandas": ("requirements.txt", "requirements-ci.txt"),
    "mlflow": ("requirements.txt", "requirements-ci.txt"),
    "pytest": ("requirements-dev.txt", "requirements-ci.txt"),
    "ruff": ("requirements-dev.txt", "requirements-ci.txt"),
}


@pytest.mark.parametrize("package", SHARED_PACKAGES)
def test_shared_package_is_pinned_identically(package):
    versions = {name: read_pins(name).get(package) for name in SHARED_PACKAGES[package]}
    assert all(versions.values()), f"{package} must be pinned (==) in {list(versions)}: {versions}"
    assert len(set(versions.values())) == 1, f"{package} versions differ between files: {versions}"


def test_mlflow_client_matches_the_tracking_server_image():
    tag = re.search(r"^FROM\s+\S+/mlflow:v([\w.]+)\s*$", (ROOT / "docker/Dockerfile.mlflow").read_text(), re.M)
    assert tag, "docker/Dockerfile.mlflow must start from a pinned ghcr.io/mlflow/mlflow:vX.Y.Z image"
    assert read_pins("requirements.txt")["mlflow"] == tag.group(1)


def test_dev_requirements_include_the_runtime_requirements_and_nothing_unused_is_listed():
    assert "-r requirements.txt" in (ROOT / "requirements-dev.txt").read_text()
    runtime = (ROOT / "requirements.txt").read_text().lower()
    for unused in ("evidently", "dagshub", "pytest", "ruff"):
        assert not re.search(rf"^{unused}\b", runtime, re.M), f"{unused} is not used by the runtime requirements"
