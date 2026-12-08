"""FastAPI dependencies: hand shared objects to route handlers."""

from __future__ import annotations

from fastapi import Request

from recommender.cache.cached_recommender import CachedRecommender


def get_recommender(request: Request) -> CachedRecommender:
    return request.app.state.recommender
