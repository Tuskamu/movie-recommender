"""Cache tests with in-memory fake Redis clients: no Redis server needed."""

from __future__ import annotations

import redis

from recommender.cache.cached_recommender import CachedRecommender
from recommender.cache.circuit_breaker import CircuitBreaker
from recommender.cache.recommendation_cache import RecommendationCache
from recommender.inference.service import Recommendations, RecommendedMovie

KNOWN_USERS = {1, 2}


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}
        self.ttls: dict[str, int] = {}

    def get(self, key: str) -> bytes | None:
        return self.store.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value.encode()
        self.ttls[key] = ex


class BrokenRedis:
    def __init__(self) -> None:
        self.calls = 0

    def get(self, key: str) -> bytes | None:
        self.calls += 1
        raise redis.ConnectionError("redis is down")

    def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.calls += 1
        raise redis.ConnectionError("redis is down")


class CountingRecommender:
    card = {"source_checkpoint": "fake.pt"}

    def __init__(self) -> None:
        self.calls = 0

    def user_index(self, user_id: int) -> int | None:
        return user_id if user_id in KNOWN_USERS else None

    def recommend(self, user_id: int, k: int) -> Recommendations:
        self.calls += 1
        source = "mf+pop" if user_id in KNOWN_USERS else "popularity"
        return Recommendations(source, [RecommendedMovie(i, f"Movie {i}") for i in range(k)])


def make(client) -> tuple[CachedRecommender, CountingRecommender]:
    model = CountingRecommender()
    cache = RecommendationCache(client, "fake.pt", ttl_seconds=60, breaker=CircuitBreaker(60.0))
    return CachedRecommender(model, cache), model


def test_round_trip_keeps_types_and_ttl():
    client = FakeRedis()
    cache = RecommendationCache(client, "ns", ttl_seconds=60, breaker=CircuitBreaker(60.0))
    recs = Recommendations("mf+pop", [RecommendedMovie(7, "Vertigo (1958)")])
    cache.set("user:1", 1, recs)
    assert cache.get("user:1", 1) == recs
    assert client.ttls["rec:ns:user:1:1"] == 60


def test_miss_then_hit_runs_model_once():
    cached, model = make(FakeRedis())
    first = cached.recommend(1, 5)
    second = cached.recommend(1, 5)
    assert first == second
    assert model.calls == 1


def test_different_k_is_a_different_key():
    cached, model = make(FakeRedis())
    cached.recommend(1, 5)
    cached.recommend(1, 10)
    assert model.calls == 2


def test_unknown_users_share_the_popular_key():
    client = FakeRedis()
    cached, model = make(client)
    a = cached.recommend(500, 5)
    b = cached.recommend(600, 5)
    assert a.source == b.source == "popularity"
    assert model.calls == 1
    assert list(client.store) == ["rec:fake.pt:popular:5"]


def test_broken_redis_falls_back_to_model():
    cached, model = make(BrokenRedis())
    recs = cached.recommend(1, 5)
    assert recs.source == "mf+pop" and len(recs.items) == 5
    assert model.calls == 1


def test_no_cache_passes_through():
    model = CountingRecommender()
    cached = CachedRecommender(model, cache=None)
    cached.recommend(1, 5)
    cached.recommend(1, 5)
    assert model.calls == 2


def test_breaker_skips_redis_after_a_failure():
    client = BrokenRedis()
    cached, model = make(client)
    for _ in range(5):
        assert cached.recommend(1, 5).source == "mf+pop"
    assert client.calls == 1, "only the first get should reach a broken Redis"
    assert model.calls == 5


def test_breaker_retries_after_cooldown(monkeypatch):
    now = [100.0]
    monkeypatch.setattr("recommender.cache.circuit_breaker.time.monotonic", lambda: now[0])
    breaker = CircuitBreaker(cooldown_seconds=5.0)
    assert breaker.allow()

    breaker.record_failure()
    now[0] = 104.9
    assert not breaker.allow()

    now[0] = 105.0
    assert breaker.allow()
