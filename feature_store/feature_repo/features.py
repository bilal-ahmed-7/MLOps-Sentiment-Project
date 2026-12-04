"""Shared derived text features, schema validation, and Parquet export for Feast.

Reuses `src.features.text_features.extract_features` so offline training/monitoring
and online serving compute identical values (no training-serving skew).
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.features.text_cleaning import clean_text
from src.features.text_features import FEATURE_NAMES, extract_features

FEATURE_TYPES: dict[str, str] = {name: "float32" for name in FEATURE_NAMES}

FEATURE_METADATA: dict[str, dict[str, str]] = {
    "char_length": {
        "dtype": "float32",
        "source": "cleaned review text",
        "transformation": "len(clean_text)",
        "freshness": "materialized on dataset update / retraining",
        "owner": "student-1-data-ml",
    },
    "word_count": {
        "dtype": "float32",
        "source": "cleaned review text",
        "transformation": "len(clean_text.split())",
        "freshness": "materialized on dataset update / retraining",
        "owner": "student-1-data-ml",
    },
    "avg_word_length": {
        "dtype": "float32",
        "source": "cleaned review text",
        "transformation": "mean(len(word) for word in words)",
        "freshness": "materialized on dataset update / retraining",
        "owner": "student-1-data-ml",
    },
    "exclamation_count": {
        "dtype": "float32",
        "source": "cleaned review text",
        "transformation": "clean_text.count('!')",
        "freshness": "materialized on dataset update / retraining",
        "owner": "student-1-data-ml",
    },
    "question_count": {
        "dtype": "float32",
        "source": "cleaned review text",
        "transformation": "clean_text.count('?')",
        "freshness": "materialized on dataset update / retraining",
        "owner": "student-1-data-ml",
    },
    "uppercase_ratio": {
        "dtype": "float32",
        "source": "cleaned review text",
        "transformation": "uppercase_alpha / total_alpha in [0, 1]",
        "freshness": "materialized on dataset update / retraining",
        "owner": "student-1-data-ml",
    },
}

DEFAULT_PARQUET_PATH = Path("feature_store/feature_repo/data/review_text_features.parquet")


class FeatureValidationError(ValueError):
    """Raised when derived feature records fail schema, null, range, or freshness checks."""


def build_feature_dataframe(
    df: pd.DataFrame,
    event_timestamp: datetime | None = None,
    clean_input: bool = False,
) -> pd.DataFrame:
    """Compute Feast-ready feature records from a dataframe containing `review_id` and `text`.

    Raw review text is intentionally excluded from the returned dataframe so the
    feature store holds numeric derived features only.
    """
    missing = {"review_id", "text"} - set(df.columns)
    if missing:
        raise FeatureValidationError(f"Input dataframe missing required columns: {sorted(missing)}")

    ts = pd.Timestamp(event_timestamp or datetime.now(timezone.utc))
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")

    texts = df["text"].astype(str).map(clean_text) if clean_input else df["text"].astype(str)
    rows = [extract_features(text) for text in texts]
    features_df = pd.DataFrame(rows, columns=list(FEATURE_NAMES))
    for col in FEATURE_NAMES:
        features_df[col] = features_df[col].astype("float32")

    out = pd.DataFrame({"review_id": df["review_id"].astype("int64").reset_index(drop=True)})
    out = pd.concat([out, features_df.reset_index(drop=True)], axis=1)
    out["event_timestamp"] = ts
    out["created"] = ts
    return validate_feature_dataframe(out)


def validate_feature_dataframe(
    df: pd.DataFrame,
    max_age_days: int | None = None,
    now: datetime | None = None,
) -> pd.DataFrame:
    """Verify entity keys, event timestamps, non-nulls, numeric bounds, and optional freshness."""
    required = {"review_id", "event_timestamp", *FEATURE_NAMES}
    missing = required - set(df.columns)
    if missing:
        raise FeatureValidationError(f"Missing feature columns: {sorted(missing)}")
    if df.empty:
        raise FeatureValidationError("Feature dataframe must not be empty")
    if df["review_id"].isna().any():
        raise FeatureValidationError("Entity key 'review_id' contains null values")
    if df["review_id"].duplicated().any():
        raise FeatureValidationError("Entity key 'review_id' must be unique")
    if df["event_timestamp"].isna().any():
        raise FeatureValidationError("Column 'event_timestamp' contains null values")

    for col in FEATURE_NAMES:
        if df[col].isna().any():
            raise FeatureValidationError(f"Feature '{col}' contains null values")
        if (df[col] < 0).any():
            raise FeatureValidationError(f"Feature '{col}' must be non-negative")

    if (df["uppercase_ratio"] > 1.0001).any():
        raise FeatureValidationError("Feature 'uppercase_ratio' must be <= 1.0")

    if max_age_days is not None:
        ref_now = pd.Timestamp(now or datetime.now(timezone.utc))
        if ref_now.tzinfo is None:
            ref_now = ref_now.tz_localize("UTC")
        timestamps = pd.to_datetime(df["event_timestamp"], utc=True)
        if (timestamps < ref_now - timedelta(days=max_age_days)).any():
            raise FeatureValidationError(f"Features exceed freshness limit of {max_age_days} days")

    return df


def export_offline_features(
    processed_dir: str | Path = "data/processed",
    output_path: str | Path = DEFAULT_PARQUET_PATH,
    splits: tuple[str, ...] = ("train", "val", "test"),
    event_timestamp: datetime | None = None,
) -> Path:
    """Build and validate the Parquet offline feature table from preprocessed dataset splits."""
    frames = []
    base = Path(processed_dir)
    for split in splits:
        csv_path = base / f"{split}.csv"
        if csv_path.exists():
            frames.append(pd.read_csv(csv_path, usecols=["review_id", "text"]))
    if not frames:
        raise FileNotFoundError(f"No processed split CSVs found in {base}")

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["review_id"])
    feature_df = build_feature_dataframe(combined, event_timestamp=event_timestamp)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(out, index=False)
    return out
