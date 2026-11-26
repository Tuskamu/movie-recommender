"""API tests with a fake Recommender: no model bundle needed, no lifespan."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from recommender.api.deps import get_recommender
from recommender.api.main import app
from recommender.inference.service import Recommendations, RecommendedMovie

KNOWN_USER = 1


class FakeRecommender:
    card = {"source_checkpoint": "fake.pt", "n_users": 2, "n_movies": 3}

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []

    def recommend(self, user_id: int, k: int) -> Recommendations:
        self.calls.append((user_id, k))
        source = "mf+pop" if user_id == KNOWN_USER else "popularity"
        items = [RecommendedMovie(movie_id=i, title=f"Movie {i}") for i in range(k)]
        return Recommendations(source, items)


@pytest.fixture
def fake() -> FakeRecommender:
    return FakeRecommender()


@pytest.fixture
def client(fake: FakeRecommender):
    # TestClient without `with` skips the lifespan, so the real bundle is never loaded
    app.dependency_overrides[get_recommender] = lambda: fake
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model": "fake.pt", "n_users": 2, "n_movies": 3}


def test_known_user(client: TestClient, fake: FakeRecommender) -> None:
    response = client.get(f"/recommendations/{KNOWN_USER}", params={"k": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == KNOWN_USER
    assert body["source"] == "mf+pop"
    assert body["items"] == [{"movie_id": i, "title": f"Movie {i}"} for i in range(3)]
    assert fake.calls == [(KNOWN_USER, 3)]


def test_unknown_user_falls_back_to_popularity(client: TestClient) -> None:
    response = client.get("/recommendations/999999")
    assert response.status_code == 200
    assert response.json()["source"] == "popularity"


def test_default_k_is_10(client: TestClient, fake: FakeRecommender) -> None:
    client.get(f"/recommendations/{KNOWN_USER}")
    assert fake.calls == [(KNOWN_USER, 10)]


@pytest.mark.parametrize(
    "path",
    [
        "/recommendations/1?k=0",
        "/recommendations/1?k=101",
        "/recommendations/1?k=abc",
        "/recommendations/0",
        "/recommendations/abc",
    ],
)
def test_invalid_input_is_rejected(client: TestClient, fake: FakeRecommender, path: str) -> None:
    response = client.get(path)
    assert response.status_code == 422
    assert fake.calls == [], "invalid requests must never reach the recommender"
