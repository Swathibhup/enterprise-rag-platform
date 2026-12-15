"""
Optional Postgres (Amazon RDS) store for indexing jobs and the audit trail.

Connection settings: DATABASE_URL, or DB_HOST + DB_USER + DB_PASSWORD
(+ DB_NAME, DB_PORT). TLS is required (sslmode=require) unless DB_SSLMODE says otherwise.
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager

_schema_ready = False
_lock = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS indexing_jobs (
    id          TEXT PRIMARY KEY,
    document    TEXT NOT NULL,
    principal   TEXT,
    status      TEXT NOT NULL,
    detail      TEXT,
    result      JSONB,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS indexing_jobs_principal ON indexing_jobs (principal, created_at DESC);
CREATE TABLE IF NOT EXISTS audit_events (
    id         BIGSERIAL PRIMARY KEY,
    ts         TIMESTAMPTZ NOT NULL,
    event      TEXT NOT NULL,
    principal  TEXT,
    ip         TEXT,
    data       JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_events_ts ON audit_events (ts DESC);
CREATE INDEX IF NOT EXISTS audit_events_event ON audit_events (event, ts DESC);
"""


def dsn() -> str | None:
    url = os.getenv("DATABASE_URL", "").strip()
    if url:
        return url
    host = os.getenv("DB_HOST", "").strip()
    if not host:
        return None
    from psycopg.conninfo import make_conninfo

    return make_conninfo(host=host, port=os.getenv("DB_PORT", "5432"), dbname=os.getenv("DB_NAME", "rag"),
                         user=os.getenv("DB_USER", "rag"), password=os.getenv("DB_PASSWORD", ""),
                         sslmode=os.getenv("DB_SSLMODE", "require"), connect_timeout=5)


def enabled() -> bool:
    return dsn() is not None


@contextmanager
def connect():
    import psycopg

    global _schema_ready
    with psycopg.connect(dsn(), autocommit=True) as conn:
        if not _schema_ready:
            with _lock:
                if not _schema_ready:
                    conn.execute(SCHEMA)
                    _schema_ready = True
        yield conn
