"""Export offline features, apply Feast definitions, and materialize into the online store.

Run from the project root using a Python environment with Feast installed:
    .venv-feast/bin/python -m feature_store.materialize
"""
import argparse
import importlib.util
import json
import logging
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

from feature_store.feature_repo.features import DEFAULT_PARQUET_PATH, export_offline_features

logger = logging.getLogger(__name__)

FEATURE_COLUMNS = [
    "sentiment_text_features:char_length",
    "sentiment_text_features:word_count",
    "sentiment_text_features:avg_word_length",
    "sentiment_text_features:exclamation_count",
    "sentiment_text_features:question_count",
    "sentiment_text_features:uppercase_ratio",
]


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _dvc_data_md5(config_path: Path = Path("configs/pipeline_config.yaml")) -> str:
    try:
        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        pointer = Path(cfg["data"]["raw_path"] + ".dvc")
        return yaml.safe_load(pointer.read_text(encoding="utf-8"))["outs"][0]["md5"]
    except (OSError, KeyError, IndexError, TypeError):
        return "unknown"


def _load_repo_objects(repo_path: str):
    """Load `review` Entity and `text_features` FeatureView from the target repo directory."""
    repo_dir = Path(repo_path).resolve()
    pkg_name = "_dynamic_feature_repo"
    entities_spec = importlib.util.spec_from_file_location(f"{pkg_name}.entities", repo_dir / "entities.py")
    views_spec = importlib.util.spec_from_file_location(f"{pkg_name}.feature_views", repo_dir / "feature_views.py")
    if entities_spec is None or entities_spec.loader is None or views_spec is None or views_spec.loader is None:
        raise RuntimeError(f"Invalid Feast repo directory: {repo_dir}")

    import types

    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(repo_dir)]
    sys.modules[pkg_name] = pkg

    entities_mod = importlib.util.module_from_spec(entities_spec)
    sys.modules[f"{pkg_name}.entities"] = entities_mod
    entities_spec.loader.exec_module(entities_mod)

    views_mod = importlib.util.module_from_spec(views_spec)
    sys.modules[f"{pkg_name}.feature_views"] = views_mod
    views_spec.loader.exec_module(views_mod)
    return entities_mod.review, views_mod.text_features


def run_materialization(
    processed_dir: str = "data/processed",
    repo_path: str = "feature_store/feature_repo",
    parquet_path: str = str(DEFAULT_PARQUET_PATH),
    sample_size: int = 3,
) -> dict:
    """Build offline Parquet features, apply Feast repo, materialize online, and verify both paths."""
    try:
        from feast import FeatureStore
    except ImportError as exc:
        raise RuntimeError("Feast is not installed; install requirements/feast.txt") from exc

    now = datetime.now(timezone.utc)
    parquet = export_offline_features(
        processed_dir=processed_dir,
        output_path=parquet_path,
        event_timestamp=now - timedelta(minutes=5),
    )

    review, text_features = _load_repo_objects(repo_path)
    store = FeatureStore(repo_path=repo_path)
    store.apply([review, text_features])

    df = pd.read_parquet(parquet)
    sample_ids = df["review_id"].head(sample_size).tolist()
    entity_df = pd.DataFrame({"review_id": sample_ids, "event_timestamp": [now] * len(sample_ids)})
    historical = store.get_historical_features(entity_df=entity_df, features=FEATURE_COLUMNS).to_df()

    store.materialize(start_date=now - timedelta(days=1), end_date=now)
    online = store.get_online_features(
        features=FEATURE_COLUMNS,
        entity_rows=[{"review_id": int(rid)} for rid in sample_ids],
    ).to_dict()

    return {
        "rows_exported": int(len(df)),
        "sample_review_ids": [int(rid) for rid in sample_ids],
        "historical_rows": int(len(historical)),
        "online_keys": sorted(online.keys()),
        "git_commit": _git_commit(),
        "dvc_data_md5": _dvc_data_md5(),
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--repo", default="feature_store/feature_repo")
    parser.add_argument("--parquet", default=str(DEFAULT_PARQUET_PATH))
    args = parser.parse_args()

    try:
        summary = run_materialization(
            processed_dir=args.processed_dir,
            repo_path=args.repo,
            parquet_path=args.parquet,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
