"""Feast entity definition for review-level features."""
try:
    from feast import Entity
    from feast.value_type import ValueType

    review = Entity(
        name="review",
        join_keys=["review_id"],
        value_type=ValueType.INT64,
        description="Stable integer identifier for one preprocessed IMDB review.",
    )
except ImportError:
    review = None
