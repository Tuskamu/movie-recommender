"""Request/response shapes of the HTTP API (the public contract)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class Movie(BaseModel):
    movie_id: int
    title: str


class RecommendationsResponse(BaseModel):
    user_id: int
    source: Literal["mf+pop", "popularity"]
    items: list[Movie]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model: str
    n_users: int
    n_movies: int
