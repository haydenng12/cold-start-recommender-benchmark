"""Popularity baseline: rank by training-set count of ratings >= 4."""
from __future__ import annotations

import pandas as pd

from src.preprocessing import POS_THRESHOLD


class PopularityRanker:
    """Descending count of training ratings >= 4, then ascending movie id."""

    def __init__(self):
        self.counts: dict[int, int] = {}

    def fit(self, train_ratings: pd.DataFrame) -> "PopularityRanker":
        pos = train_ratings[train_ratings["rating"] >= POS_THRESHOLD]
        self.counts = {int(m): int(c) for m, c in pos.groupby("movie_id").size().items()}
        return self

    def rank(self, user_history: list[dict], candidate_movies: list[int]) -> list[int]:
        # History is ignored: popularity is non-personalized.
        return sorted((int(m) for m in candidate_movies),
                      key=lambda m: (-self.counts.get(m, 0), m))
