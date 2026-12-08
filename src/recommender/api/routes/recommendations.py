from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Query

from recommender.api.deps import get_recommender
from recommender.api.schemas import Movie, RecommendationsResponse
from recommender.cache.cached_recommender import CachedRecommender

MAX_K = 100

router = APIRouter(tags=["recommendations"])


@router.get("/recommendations/{user_id}", response_model=RecommendationsResponse)
def get_recommendations(
    user_id: Annotated[int, Path(ge=1, description="MovieLens userId")],
    recommender: Annotated[CachedRecommender, Depends(get_recommender)],
    k: Annotated[int, Query(ge=1, le=MAX_K, description="Number of movies")] = 10,
) -> RecommendationsResponse:
    result = recommender.recommend(user_id, k)
    return RecommendationsResponse(
        user_id=user_id,
        source=result.source,
        items=[Movie(movie_id=m.movie_id, title=m.title) for m in result.items],
    )
