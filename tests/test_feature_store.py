"""Tests for the Feast feature repository: config, Parquet export, and offline/online retrieval."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from feature_store.feature_repo.features import export_offline_features
from src.features.text_features import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def test_feature_store_yaml_defines_offline_and_online_stores():
    cfg = yaml.safe_load((ROOT / "feature_store/feature_repo/feature_store.yaml").read_text(encoding="utf-8"))
    assert cfg["project"] == "sentiment_feature_store"
    assert cfg["provider"] == "local"
    assert cfg["offline_store"]["type"] == "file"
    assert cfg["online_store"]["type"] == "sqlite"
    assert cfg["registry"].endswith("registry.db")


def test_export_offline_features_creates_valid_parquet_from_splits(tmp_path):
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame({"review_id": [0, 1], "text": ["Great movie!", "Awful film?"], "label": [1, 0]}).to_csv(
        processed / "train.csv", index=False
    )
    pd.DataFrame({"review_id": [2], "text": ["Decent watch"], "label": [1]}).to_csv(
        processed / "val.csv", index=False
    )

    parquet_path = tmp_path / "features.parquet"
    out = export_offline_features(processed_dir=processed, output_path=parquet_path, splits=("train", "val"))
    assert out == parquet_path and parquet_path.exists()

    df = pd.read_parquet(parquet_path)
    assert len(df) == 3
    assert {"review_id", "event_timestamp", "created", *FEATURE_NAMES} <= set(df.columns)
    assert "text" not in df.columns


def _feast_python() -> str | None:
    if os.getenv("FEAST_PYTHON"):
        return os.environ["FEAST_PYTHON"]
    if importlib.util.find_spec("feast") is not None:
        return sys.executable
    candidate = ROOT / ".venv-feast/bin/python"
    return str(candidate) if candidate.exists() else None


def test_feast_apply_offline_and_online_retrieval(tmp_path):
    feast_py = _feast_python()
    if not feast_py:
        pytest.skip("Feast not installed; set FEAST_PYTHON or create .venv-feast with requirements/feast.txt")

    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame(
        {"review_id": [10, 11, 12], "text": ["Amazing film!!", "Terrible plot", "Ok movie?"], "label": [1, 0, 1]}
    ).to_csv(processed / "train.csv", index=False)

    repo = tmp_path / "feature_repo"
    data_dir = repo / "data"
    data_dir.mkdir(parents=True)
    for name in ("feature_store.yaml", "entities.py", "features.py", "feature_views.py"):
        content = (ROOT / "feature_store/feature_repo" / name).read_text(encoding="utf-8")
        (repo / name).write_text(content, encoding="utf-8")

    parquet_path = data_dir / "review_text_features.parquet"
    script = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "from feature_store.materialize import run_materialization; "
        "summary = run_materialization(processed_dir=sys.argv[2], repo_path=sys.argv[3], parquet_path=sys.argv[4]); "
        "print(json.dumps(summary))"
    )
    result = subprocess.run(
        [feast_py, "-c", script, str(ROOT), str(processed), str(repo), str(parquet_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads(result.stdout.strip().splitlines()[-1])
    assert summary["rows_exported"] == 3
    assert summary["historical_rows"] == 3
    assert "char_length" in summary["online_keys"]
