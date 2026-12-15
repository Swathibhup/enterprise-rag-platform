"""
Indexing job store — lets any API container report the status of an upload
that another container is indexing. Postgres when configured, else Redis,
else in memory (single process).
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone

STATUSES = ("queued", "running", "indexed", "skipped", "failed")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryJobs:
    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def create(self, document: str, principal: str) -> dict:
        job = {"id": uuid.uuid4().hex, "document": document, "principal": principal, "status": "queued",
               "detail": None, "result": None, "created_at": _now(), "updated_at": _now()}
        with self._lock:
            self._jobs[job["id"]] = job
        return dict(job)

    def update(self, job_id: str, status: str, detail: str | None = None, result: dict | None = None) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.update(status=status, detail=detail, result=result, updated_at=_now())

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None


class RedisJobs(MemoryJobs):
    TTL = 7 * 86400

    def __init__(self, client):
        self.r = client

    def _save(self, job: dict) -> None:
        self.r.set(f"rag:job:{job['id']}", json.dumps(job, default=str), ex=self.TTL)

    def create(self, document: str, principal: str) -> dict:
        job = {"id": uuid.uuid4().hex, "document": document, "principal": principal, "status": "queued",
               "detail": None, "result": None, "created_at": _now(), "updated_at": _now()}
        self._save(job)
        return job

    def update(self, job_id: str, status: str, detail: str | None = None, result: dict | None = None) -> None:
        job = self.get(job_id)
        if job:
            job.update(status=status, detail=detail, result=result, updated_at=_now())
            self._save(job)

    def get(self, job_id: str) -> dict | None:
        raw = self.r.get(f"rag:job:{job_id}")
        return json.loads(raw) if raw else None


class PostgresJobs(MemoryJobs):
    def __init__(self):
        from src.cloud import db
        self.db = db

    def create(self, document: str, principal: str) -> dict:
        job_id = uuid.uuid4().hex
        with self.db.connect() as conn:
            conn.execute("INSERT INTO indexing_jobs (id, document, principal, status) VALUES (%s, %s, %s, 'queued')",
                         (job_id, document, principal))
        return self.get(job_id)

    def update(self, job_id: str, status: str, detail: str | None = None, result: dict | None = None) -> None:
        from psycopg.types.json import Jsonb

        with self.db.connect() as conn:
            conn.execute("UPDATE indexing_jobs SET status=%s, detail=%s, result=%s, updated_at=now() WHERE id=%s",
                         (status, detail, Jsonb(result) if result is not None else None, job_id))

    def get(self, job_id: str) -> dict | None:
        with self.db.connect() as conn:
            row = conn.execute("SELECT id, document, principal, status, detail, result, created_at, updated_at "
                               "FROM indexing_jobs WHERE id=%s", (job_id,)).fetchone()
        if not row:
            return None
        keys = ("id", "document", "principal", "status", "detail", "result", "created_at", "updated_at")
        job = dict(zip(keys, row))
        job["created_at"], job["updated_at"] = str(job["created_at"]), str(job["updated_at"])
        return job


_store = None


def job_store():
    global _store
    if _store is None:
        from src.cloud import db
        from src.cloud.redis_client import get_redis

        if db.enabled():
            _store = PostgresJobs()
        elif get_redis() is not None:
            _store = RedisJobs(get_redis())
        else:
            _store = MemoryJobs()
    return _store


def reset_job_store() -> None:
    global _store
    _store = None


# ---------------------------------------------------------------- cluster-wide indexing lock

LOCK_KEY = "rag:indexing-lock"


class IndexingLock:
    """
    One indexing job at a time across ALL containers (they share the index on
    EFS). Redis SET NX with a SHORT expiry that a heartbeat thread keeps
    extending while the job runs - if the container dies, the lock clears
    within ~ttl seconds instead of blocking every upload for an hour.
    The lock value is the job id, so a "running" job whose id no longer holds
    the lock is known to have been interrupted. Process-local lock without Redis.
    """

    _local = threading.Lock()
    _EXTEND = ("if redis.call('get', KEYS[1]) == ARGV[1] then "
               "return redis.call('pexpire', KEYS[1], ARGV[2]) end return 0")
    _DELETE = "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) end return 0"

    def __init__(self, ttl_sec: int = 90, token: str | None = None):
        from src.cloud.redis_client import get_redis

        self.r = get_redis()
        self.ttl = ttl_sec
        self.token = token or uuid.uuid4().hex
        self._stop = threading.Event()
        self._beat: threading.Thread | None = None

    def acquire(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        if not self._local.acquire(timeout=max(0.0, timeout)):
            return False
        if self.r is None:
            return True
        while True:
            if self.r.set(LOCK_KEY, self.token, nx=True, ex=self.ttl):
                self._beat = threading.Thread(target=self._heartbeat, daemon=True, name="indexing-lock-heartbeat")
                self._beat.start()
                return True
            if time.monotonic() >= deadline:
                break
            time.sleep(2)
        self._local.release()
        return False

    def _heartbeat(self) -> None:
        while not self._stop.wait(self.ttl / 3):
            try:
                if not self.r.eval(self._EXTEND, 1, LOCK_KEY, self.token, int(self.ttl * 1000)):
                    return          # lost the lock (expired) - nothing left to extend
            except Exception:
                pass                # transient Redis error: try again next beat

    def release(self) -> None:
        self._stop.set()
        try:
            if self.r is not None:
                self.r.eval(self._DELETE, 1, LOCK_KEY, self.token)   # delete only if we still own it
        finally:
            self._local.release()

    @staticmethod
    def holder() -> str | None:
        """Token (job id) currently holding the cluster lock; None if free or no Redis."""
        from src.cloud.redis_client import get_redis

        r = get_redis()
        if r is None:
            return None
        v = r.get(LOCK_KEY)
        return v.decode() if isinstance(v, bytes) else v
