from __future__ import annotations

import time
from typing import Protocol


class CacheStore(Protocol):
    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str, ttl_seconds: int) -> None: ...
    def set_nx(self, key: str, value: str, ttl_seconds: int) -> bool: ...
    def delete(self, key: str) -> None: ...


class InMemoryCache:
    """Zero-dependency TTL cache used by default in tests and offline evals."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[str, float]] = {}

    def _evict_if_expired(self, key: str) -> None:
        item = self._data.get(key)
        if item is not None and time.monotonic() >= item[1]:
            self._data.pop(key, None)

    def get(self, key: str) -> str | None:
        self._evict_if_expired(key)
        item = self._data.get(key)
        return item[0] if item is not None else None

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._data[key] = (value, time.monotonic() + max(1, ttl_seconds))

    def set_nx(self, key: str, value: str, ttl_seconds: int) -> bool:
        self._evict_if_expired(key)
        if key in self._data:
            return False
        self._data[key] = (value, time.monotonic() + max(1, ttl_seconds))
        return True

    def delete(self, key: str) -> None:
        self._data.pop(key, None)


class RedisCache:
    """Thin Redis adapter enabled automatically when REDIS_URL is configured."""

    def __init__(self, redis_url: str) -> None:
        import redis

        self._client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=2.0)

    def get(self, key: str) -> str | None:
        val = self._client.get(key)
        return str(val) if val is not None else None

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._client.set(key, value, ex=max(1, ttl_seconds))

    def set_nx(self, key: str, value: str, ttl_seconds: int) -> bool:
        return bool(self._client.set(key, value, ex=max(1, ttl_seconds), nx=True))

    def delete(self, key: str) -> None:
        self._client.delete(key)


def build_cache(redis_url: str = "") -> CacheStore:
    if not redis_url.strip():
        return InMemoryCache()
    cache = RedisCache(redis_url.strip())
    cache._client.ping()
    return cache
