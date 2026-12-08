"""FastAPI application.

Run locally:
    uvicorn recommender.api.main:app --reload
Then open http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import redis
import torch
from fastapi import FastAPI

from recommender.api.routes import health, recommendations
from recommender.cache.cached_recommender import CachedRecommender
from recommender.cache.circuit_breaker import CircuitBreaker
from recommender.cache.client import make_client
from recommender.cache.recommendation_cache import RecommendationCache
from recommender.config import Settings
from recommender.inference.service import Recommender

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Runs once at startup: load the bundle a single time, share it across all requests
    settings = Settings()
    torch.set_num_threads(settings.torch_threads)
    start = time.perf_counter()
    recommender = Recommender(settings.bundle_dir, torch.device(settings.device))
    card = recommender.card
    logger.info(
        "loaded %s (%d users, %d movies) in %.2fs",
        card["source_checkpoint"],
        card["n_users"],
        card["n_movies"],
        time.perf_counter() - start,
    )

    client = None
    cache = None
    if settings.cache_enabled:
        client = make_client(settings.redis_url, settings.redis_timeout_seconds)
        # The model name namespaces the keys: a new model never serves the old model's lists
        cache = RecommendationCache(
            client,
            card["source_checkpoint"],
            settings.cache_ttl_seconds,
            CircuitBreaker(settings.cache_cooldown_seconds),
        )
        try:
            client.ping()
            logger.info("redis cache at %s", settings.redis_url)
        except redis.RedisError as e:
            # Start anyway: the cache is optional, requests fall back to the model
            logger.warning("redis unavailable at startup (%s); serving without cache", e)
    else:
        logger.info("cache disabled (CACHE_ENABLED=false)")

    app.state.recommender = CachedRecommender(recommender, cache)
    yield
    # Runs once at shutdown
    if client is not None:
        client.close()


app = FastAPI(title="Movie Recommender API", version="0.1.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(recommendations.router)
