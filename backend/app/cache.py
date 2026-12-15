from __future__ import annotations

import time
from contextlib import suppress
from typing import Protocol

from app.db import DEFAULT_USER_ID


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
        # Resolve legacy local lookups without storing a second, unscoped copy.
        if key.startswith("shelfscout:session:"):
            key = session_key(key.removeprefix("shelfscout:session:"))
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

        from redis.backoff import NoBackoff
        from redis.retry import Retry

        self._client = redis.Redis.from_url(
            redis_url, decode_responses=True, socket_timeout=1.0, socket_connect_timeout=1.0,
            retry=Retry(NoBackoff(), 0),
        )

    def get(self, key: str) -> str | None:
        val = self._client.get(key)
        return str(val) if val is not None else None

    def set(self, key: str, value: str, ttl_seconds: int) -> None:
        self._client.set(key, value, ex=max(1, ttl_seconds))

    def set_nx(self, key: str, value: str, ttl_seconds: int) -> bool:
        return bool(self._client.set(key, value, ex=max(1, ttl_seconds), nx=True))

    def delete(self, key: str, *others: str) -> None:
        self._client.delete(key, *others)


def build_cache(redis_url: str = "") -> CacheStore:
    if not redis_url.strip():
        return InMemoryCache()
    cache = RedisCache(redis_url.strip())
    cache._client.ping()
    return cache


def session_key(session_id: str, user_id: str = DEFAULT_USER_ID) -> str:
    return f"shelfscout:u:{user_id}:session:{session_id}"


def invalidate_sessions(cache, conn, session_id=None, *, user_id: str = DEFAULT_USER_ID):
    """Invalidate one session or all sessions sharing this shopper's defaults."""
    if cache is None:
        return
    keys = [session_key(session_id, user_id)] if session_id is not None else [
        session_key(row[0], user_id) for row in conn.execute(
            "SELECT session_id FROM sessions WHERE user_id=?", (user_id,)
        )
    ]
    with suppress(Exception):
        if keys and isinstance(cache, RedisCache):
            cache.delete(*keys)
        else:
            for key in keys:
                cache.delete(key)
