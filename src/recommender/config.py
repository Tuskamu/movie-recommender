"""Runtime settings, read from environment variables or a .env file."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

from recommender.paths import ARTIFACTS_DIR


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    artifacts_dir: Path = ARTIFACTS_DIR
    device: str = "cpu"
    torch_threads: int = 1

    # Empty REDIS_URL disables the cache
    redis_url: str = "redis://localhost:6379/0"
    redis_timeout_seconds: float = 0.05
    cache_ttl_seconds: int = 3600
    # After a Redis failure, skip Redis for this long instead of paying a timeout per request
    cache_cooldown_seconds: float = 5.0

    @property
    def bundle_dir(self) -> Path:
        return self.artifacts_dir / "serving"
