from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


class CircuitBreaker:
    def __init__(self, cooldown_seconds: float) -> None:
        self.cooldown_seconds = cooldown_seconds
        self.open_until = 0.0

    def allow(self) -> bool:
        return time.monotonic() >= self.open_until

    def record_failure(self) -> None:
        self.open_until = time.monotonic() + self.cooldown_seconds
        logger.warning("redis skipped for %.1fs", self.cooldown_seconds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    b = CircuitBreaker(cooldown_seconds=0.2)
    assert b.allow(), "a new breaker must be closed"

    b.record_failure()
    assert not b.allow(), "breaker must be open right after a failure"

    time.sleep(0.25)
    assert b.allow(), "breaker must let a request through after the cooldown"

    b.record_failure()
    assert not b.allow(), "a failed retry must open the breaker again"
    print("all checks passed")
