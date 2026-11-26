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

import torch
from fastapi import FastAPI

from recommender.api.routes import health, recommendations
from recommender.config import Settings
from recommender.inference.service import Recommender

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Runs once at startup: load the bundle a single time, share it across all requests
    settings = Settings()
    torch.set_num_threads(settings.torch_threads)
    start = time.perf_counter()
    app.state.recommender = Recommender(settings.bundle_dir, torch.device(settings.device))
    card = app.state.recommender.card
    logger.info(
        "loaded %s (%d users, %d movies) in %.2fs",
        card["source_checkpoint"],
        card["n_users"],
        card["n_movies"],
        time.perf_counter() - start,
    )
    yield
    # Runs once at shutdown


app = FastAPI(title="Movie Recommender API", version="0.1.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(recommendations.router)
