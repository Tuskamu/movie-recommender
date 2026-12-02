"""Cache-aside storage for recommendations in Redis. Redis errors never reach the caller."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict

import redis

from recommender.inference.service import Recommendations, RecommendedMovie

logger = logging.getLogger(__name__)

class RecommendationCache:
    def __init__(self, client: redis.Redis, namespace: str, ttl_seconds: int) -> None: 
        self.client = client
        self.namespace = namespace
        self.ttl_seconds = ttl_seconds

    def _key(self, subject: str, k: int) -> str:
        return f"rec:{self.namespace}:{subject}:{k}" 


    def get(self, subject: str, k: int) -> Recommendations | None:
        try:
            raw = self.client.get(self._key(subject, k)) 
        except redis.RedisError as e:
            logger.warning("redis get failed: %s", e)
            return None
        if raw is None:
            return raw
        data = json.loads(raw)
        items = [RecommendedMovie(**m) for m in data["items"]]
        return Recommendations(source=data["source"], items=items)

    def set(self, subject: str, k: int, recs: Recommendations) -> None:
        payload = json.dumps(asdict(recs))
        try:
            self.client.set(self._key(subject, k), payload, ex=self.ttl_seconds)
        except redis.RedisError as e:
            logger.warning("redis set failed: %s", e)

if __name__ == "__main__":
    import time

    logging.basicConfig(level=logging.INFO)

    client = redis.Redis()
    cache = RecommendationCache(client, namespace="test", ttl_seconds=60)
    recs = Recommendations(
        "mf+pop", [RecommendedMovie(1, "Toy Story (1995)"), RecommendedMovie(2, "Jumanji (1995)")]
    )

    client.delete(cache._key("user:1", 2))
    assert cache.get("user:1", 2) is None, "expected a miss on an empty key"

    cache.set("user:1", 2, recs)
    back = cache.get("user:1", 2)
    print("round trip:", back)
    assert back == recs, "value changed on the way through Redis"
    assert type(back.items[0].movie_id) is int

    ttl = client.ttl(cache._key("user:1", 2))
    print("ttl:", ttl)
    assert 0 < ttl <= 60

    bad = RecommendationCache(
        redis.Redis(port=6390, socket_connect_timeout=0.1), namespace="test", ttl_seconds=60
    )
    start = time.perf_counter()
    assert bad.get("user:1", 2) is None
    bad.set("user:1", 2, recs)
    print(f"broken redis handled in {time.perf_counter() - start:.2f}s")
    print("all checks passed")