from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends

from recommender.api.deps import get_recommender
from recommender.api.schemas import HealthResponse
from recommender.cache.cached_recommender import CachedRecommender

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(
    recommender: Annotated[CachedRecommender, Depends(get_recommender)],
) -> HealthResponse:
    card = recommender.card
    return HealthResponse(
        status="ok",
        model=card["source_checkpoint"],
        n_users=card["n_users"],
        n_movies=card["n_movies"],
    )
