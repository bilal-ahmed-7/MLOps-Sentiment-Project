"""Feast FileSource and FeatureView definitions for review text features.

While the baseline TF-IDF + Logistic Regression model consumes cleaned text directly,
these shared numeric features prevent training-serving skew between drift monitoring,
offline analysis, and online feature lookups.
"""
from datetime import timedelta
from pathlib import Path

DATA_PARQUET_PATH = Path(__file__).resolve().parent / "data" / "review_text_features.parquet"

try:
    from feast import FeatureView, Field, FileSource
    from feast.types import Float32

    from .entities import review

    review_features_source = FileSource(
        name="review_text_features_source",
        path=str(DATA_PARQUET_PATH),
        timestamp_field="event_timestamp",
        created_timestamp_column="created",
        description="Parquet offline store of numeric features derived from cleaned IMDB reviews.",
    )

    text_features = FeatureView(
        name="sentiment_text_features",
        entities=[review],
        ttl=timedelta(days=365),
        schema=[
            Field(name="char_length", dtype=Float32),
            Field(name="word_count", dtype=Float32),
            Field(name="avg_word_length", dtype=Float32),
            Field(name="exclamation_count", dtype=Float32),
            Field(name="question_count", dtype=Float32),
            Field(name="uppercase_ratio", dtype=Float32),
        ],
        online=True,
        source=review_features_source,
        tags={
            "owner": "student-1-data-ml",
            "source": "src/features/text_features.py",
            "freshness": "materialized-on-retrain",
        },
        description="Numeric text features shared by monitoring, offline training, and online serving.",
    )
except ImportError:
    review_features_source = None
    text_features = None
