"""
Per-caller rate limits and a daily query budget  (finding 5 — APP-03, LLM-14, MON-07)
====================================================================================
In-memory sliding windows keyed by (caller, bucket). Good for one server process;
put a shared store (Redis) behind `RateLimiter` when running several replicas.
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from src.utils.config import cfg

# bucket -> (config key, default limit, window seconds)
BUCKETS = {
    "request": ("requests_per_minute", 120, 60),
    "query": ("queries_per_minute", 20, 60),
    "query_day": ("queries_per_day", 500, 86400),
    "upload": ("uploads_per_hour", 20, 3600),
}


class RateLimiter:

    def __init__(self):
        self._hits: dict[tuple[str, str], deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, caller: str, bucket: str) -> float | None:
        """Record a hit. Returns None if allowed, else seconds until a slot frees up."""
        if not cfg("security.rate_limits.enabled", True):
            return None
        key_name, default, window = BUCKETS[bucket]
        limit = int(cfg(f"security.rate_limits.{key_name}", default))
        if limit <= 0:
            return None

        from src.cloud.redis_client import get_redis
        r = get_redis()
        if r is not None:
            # Shared across every API container: fixed window counter per caller
            try:
                start = int(time.time() // window) * window
                key = f"rag:rl:{bucket}:{caller}:{start}"
                count = r.incr(key)
                if count == 1:
                    r.expire(key, window + 5)
                return None if count <= limit else max(1.0, start + window - time.time())
            except Exception:
                pass          # Redis unavailable -> fall back to this container's own counters

        now = time.monotonic()
        with self._lock:
            q = self._hits[(caller, bucket)]
            while q and now - q[0] >= window:
                q.popleft()
            if len(q) >= limit:
                return max(1.0, window - (now - q[0]))
            q.append(now)
            return None


limiter = RateLimiter()
