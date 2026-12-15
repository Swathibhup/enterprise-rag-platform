"""
API-key authentication and roles  (finding 1 — IAM-01/02, APP-01/02)
====================================================================
Keys are read from the environment on every request, so rotating a key only
needs a restart of nothing but the env:

    API_KEYS=alice:k3y-for-alice,bob:another-key      role "user"
    ADMIN_API_KEYS=ops:admin-key                      role "admin"

A key without a "name:" prefix gets a stable id derived from its hash, so the
raw key never appears in logs.

No keys configured  ->  only loopback clients are accepted (as "local", admin),
so a fresh checkout works on your own machine but is closed to the network.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass

from src.utils.config import cfg

_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


@dataclass(frozen=True)
class Principal:
    id: str
    role: str                     # "admin" | "user"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


LOCAL_ADMIN = Principal("local", "admin")


def _parse(env_value: str, role: str) -> list[tuple[str, str, str]]:
    out = []
    for item in (env_value or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, key = item.partition(":")
        if not sep:
            key, name = item, "key-" + hashlib.sha256(item.encode()).hexdigest()[:10]
        if len(key) < 16:
            # Short keys are trivially guessable — ignore them rather than accept them.
            continue
        out.append((name.strip(), key.strip(), role))
    return out


def configured_keys() -> list[tuple[str, str, str]]:
    keys = _parse(os.getenv("ADMIN_API_KEYS", ""), "admin") + _parse(os.getenv("API_KEYS", ""), "user")
    # Single raw keys (how AWS Secrets Manager injects them into the container)
    single_admin = os.getenv("ADMIN_API_KEY", "").strip()
    if single_admin:
        keys += _parse(f"admin:{single_admin}", "admin")
    return keys


def auth_enabled() -> bool:
    return bool(configured_keys())


def extract_key(headers) -> str | None:
    key = headers.get("x-api-key")
    if key:
        return key.strip()
    authz = headers.get("authorization", "")
    if authz.lower().startswith("bearer "):
        return authz[7:].strip()
    return None


def authenticate(headers, client_host: str | None) -> Principal | None:
    """Return the caller, or None when the request must be rejected (401)."""
    keys = configured_keys()
    presented = extract_key(headers)

    if keys:
        if not presented:
            return None
        match = None
        for name, key, role in keys:
            # compare every key (constant time) so timing doesn't reveal which matched
            if hmac.compare_digest(presented.encode(), key.encode()) and match is None:
                match = Principal(name, role)
        return match

    if cfg("security.auth.allow_local_without_key", True) and (client_host or "") in _LOOPBACK:
        return LOCAL_ADMIN
    return None
