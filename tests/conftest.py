import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _offline_security(monkeypatch, tmp_path):
    """Keep every test offline and isolated: no moderation calls, fresh rate limits, temp audit log."""
    from src.guardrails.input_guard import InputGuard
    from src.security import audit
    from src.security.rate_limit import limiter

    monkeypatch.setattr(InputGuard, "moderation_flags", lambda self, text: [])
    limiter.reset()
    monkeypatch.setattr(audit, "resolve_path", lambda dotted, default: tmp_path / "audit.jsonl")
    yield
    limiter.reset()
