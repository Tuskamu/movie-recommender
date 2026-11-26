"""FastAPI dependencies: hand shared objects to route handlers."""

from __future__ import annotations

from fastapi import Request

from recommender.inference.service import Recommender


def get_recommender(request: Request) -> Recommender:
    return request.app.state.recommender
