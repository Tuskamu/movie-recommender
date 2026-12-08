"""Redis client tuned for a cache: fail fast instead of retrying."""

from __future__ import annotations

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry


def make_client(url: str, timeout: float) -> redis.Redis:
    # redis-py's default retries a failed call 10 times with backoff (seconds per request when
    # Redis is down). A cache miss is cheap, so give up after one short attempt.
    return redis.Redis.from_url(
        url,
        socket_timeout=timeout,
        socket_connect_timeout=timeout,
        retry=Retry(NoBackoff(), retries=0),
    )
