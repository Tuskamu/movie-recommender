"""Cache-aside wrapper with the same interface as Recommender."""

from __future__ import annotations

from typing import Any

from recommender.cache.recommendation_cache import RecommendationCache
from recommender.inference.service import Recommendations, Recommender


class CachedRecommender:
    def __init__(self, recommender: Recommender, cache: RecommendationCache | None) -> None:
        self.recommender = recommender
        self.cache = cache

    @property
    def card(self) -> dict[str, Any]:
        return self.recommender.card

    def recommend(self, user_id: int, k: int) -> Recommendations:
        if self.cache is None:
            return self.recommender.recommend(user_id, k)

        # Every unknown user gets the same popularity list, so they share one key
        known = self.recommender.user_index(user_id) is not None
        subject = f"user:{user_id}" if known else "popular"

        cached = self.cache.get(subject, k)
        if cached is not None:
            return cached
        recs = self.recommender.recommend(user_id, k)
        self.cache.set(subject, k, recs)
        return recs
