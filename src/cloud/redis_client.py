"""Optional Redis / Valkey connection (ElastiCache on AWS)."""

from __future__ import annotations

import os
import threading

_client = None
_lock = threading.Lock()


def get_redis():
    """Return a redis.Redis client when REDIS_URL is set, else None."""
    global _client
    url = os.getenv("REDIS_URL", "").strip()
    if not url and os.getenv("REDIS_HOST", "").strip():
        # ElastiCache with in-transit encryption + AUTH token (token injected from Secrets Manager)
        from urllib.parse import quote

        token = os.getenv("REDIS_AUTH_TOKEN", "")
        auth = f":{quote(token, safe='')}@" if token else ""
        url = f"rediss://{auth}{os.environ['REDIS_HOST'].strip()}:{os.getenv('REDIS_PORT', '6379')}/0"
    if not url:
        return None
    if _client is None:
        with _lock:
            if _client is None:
                import redis

                _client = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2,
                                               health_check_interval=30, decode_responses=True)
    return _client


def reset_redis_client() -> None:
    global _client
    _client = None
