"""
Security audit log  (finding 9 — MON-01, MON-03, MON-04)
========================================================
One JSON object per line in logs/audit.jsonl (rotated by size):

    {"ts": "...", "event": "query", "principal": "alice", "role": "user",
     "ip": "10.0.0.5", "status": 200, "question_sha256": "...", "chunks": [...]}

Raw questions and document text are never written — only hashes, lengths,
document names, chunk ids and guardrail verdicts — so the log holds no PII.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler

from src.utils.config import cfg, resolve_path

_logger: logging.Logger | None = None
_path = None


def _get_logger() -> logging.Logger:
    global _logger, _path
    path = resolve_path("security.audit.path", "logs/audit.jsonl")
    if _logger is None or path != _path:
        path.parent.mkdir(parents=True, exist_ok=True)
        logger = logging.getLogger(f"audit:{path}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
        handler = RotatingFileHandler(path, maxBytes=int(cfg("security.audit.max_bytes", 10 * 2**20)),
                                      backupCount=int(cfg("security.audit.backups", 5)), encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        _logger, _path = logger, path
    return _logger


def text_fingerprint(text: str | None) -> dict:
    text = text or ""
    return {"sha256": hashlib.sha256(text.encode("utf-8", "ignore")).hexdigest()[:16], "chars": len(text)}


def audit(event: str, principal=None, ip: str | None = None, **fields) -> None:
    if not cfg("security.audit.enabled", True):
        return
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": event,
        "principal": getattr(principal, "id", None),
        "role": getattr(principal, "role", None),
        "ip": ip,
        **fields,
    }
    line = json.dumps(record, default=str, ensure_ascii=False)
    try:
        _get_logger().info(line)
    except Exception:  # auditing must never take the API down
        logging.getLogger("api").exception("audit write failed")
    _extra_sinks(record, line)


def _extra_sinks(record: dict, line: str) -> None:
    """On AWS: stdout -> CloudWatch Logs (metric filters / alarms) and Postgres."""
    import os
    import sys

    if os.getenv("AUDIT_STDOUT", "").lower() in ("1", "true", "yes"):
        # one bare JSON object per line, so CloudWatch metric filters like
        # { $.event = "auth_failed" } can match it
        print(line, file=sys.stdout, flush=True)
    try:
        from src.cloud import db
        if db.enabled():
            from psycopg.types.json import Jsonb
            with db.connect() as conn:
                conn.execute("INSERT INTO audit_events (ts, event, principal, ip, data) VALUES (%s, %s, %s, %s, %s)",
                             (record["ts"], record["event"], record.get("principal"), record.get("ip"), Jsonb(record)))
    except Exception:
        logging.getLogger("api").exception("audit database write failed")
