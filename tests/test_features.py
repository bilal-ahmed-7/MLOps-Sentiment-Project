"""Tests for derived text features, schema checks, and training-serving parity."""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from feature_store.feature_repo.features import (
    FEATURE_METADATA,
    FEATURE_TYPES,
    FeatureValidationError,
    build_feature_dataframe,
    validate_feature_dataframe,
)
from src.features.text_cleaning import clean_text
from src.features.text_features import FEATURE_NAMES, extract_features


def test_feature_types_and_metadata_cover_all_features():
    assert set(FEATURE_TYPES) == set(FEATURE_NAMES)
    assert set(FEATURE_METADATA) == set(FEATURE_NAMES)
    for meta in FEATURE_METADATA.values():
        assert {"dtype", "source", "transformation", "freshness", "owner"} <= set(meta)


def test_build_feature_dataframe_excludes_raw_text_and_matches_serving():
    raw_text = "Great<br /><br />MOVIE!! Loved it?"
    df = pd.DataFrame({"review_id": [101], "text": [raw_text]})
    features_df = build_feature_dataframe(df, clean_input=True)

    assert "text" not in features_df.columns
    assert list(features_df["review_id"]) == [101]
    assert pd.notna(features_df["event_timestamp"]).all()

    serving = extract_features(clean_text(raw_text))
    for name in FEATURE_NAMES:
        assert float(features_df.loc[0, name]) == pytest.approx(serving[name], abs=1e-4)


def test_validation_rejects_nulls_duplicates_and_stale_features():
    valid = build_feature_dataframe(
        pd.DataFrame({"review_id": [1, 2], "text": ["Good film", "Bad movie"]}),
        event_timestamp=datetime.now(timezone.utc),
    )
    validate_feature_dataframe(valid, max_age_days=7)

    with_null = valid.copy()
    with_null.loc[0, "word_count"] = None
    with pytest.raises(FeatureValidationError, match="null"):
        validate_feature_dataframe(with_null)

    with_dup = pd.concat([valid, valid.iloc[[0]]], ignore_index=True)
    with pytest.raises(FeatureValidationError, match="unique"):
        validate_feature_dataframe(with_dup)

    with_negative = valid.copy()
    with_negative.loc[0, "char_length"] = -1.0
    with pytest.raises(FeatureValidationError, match="non-negative"):
        validate_feature_dataframe(with_negative)

    stale = build_feature_dataframe(
        pd.DataFrame({"review_id": [1], "text": ["Old review"]}),
        event_timestamp=datetime.now(timezone.utc) - timedelta(days=30),
    )
    with pytest.raises(FeatureValidationError, match="freshness"):
        validate_feature_dataframe(stale, max_age_days=7)
