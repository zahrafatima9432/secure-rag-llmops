"""Per-tenant API keys for machine clients.

Format: `srk_<prefix>_<secret>`. Only sha256(key) is stored. Resolution goes
through the SECURITY DEFINER function resolve_api_key(), so the app role never
reads the key table.
"""

from __future__ import annotations

import hashlib
import secrets

import psycopg

from .principal import InvalidPrincipal, Principal

KEY_PREFIX = "srk_"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_key(conn: psycopg.Connection, principal: Principal, label: str | None = None) -> str:
    """Admin connection. Returns the plaintext key (shown once)."""
    prefix = secrets.token_hex(4)
    key = f"{KEY_PREFIX}{prefix}_{secrets.token_urlsafe(24)}"
    conn.execute(
        "INSERT INTO api_keys (prefix, key_sha256, user_id, tenant_id, groups, label) "
        "VALUES (%s, %s, %s, %s, %s, %s)",
        (prefix, hash_key(key), principal.user_id, principal.tenant_id, list(principal.groups), label),
    )
    return key


def revoke_key(conn: psycopg.Connection, prefix: str) -> bool:
    row = conn.execute(
        "UPDATE api_keys SET revoked_at = now() WHERE prefix = %s AND revoked_at IS NULL RETURNING id",
        (prefix,),
    ).fetchone()
    return row is not None


def resolve_key(conn: psycopg.Connection, key: str) -> Principal | None:
    """App-role connection. None for unknown, malformed or revoked keys."""
    if not key.startswith(KEY_PREFIX) or len(key) > 200:
        return None
    row = conn.execute("SELECT * FROM resolve_api_key(%s)", (hash_key(key),)).fetchone()
    if row is None:
        return None
    try:
        return Principal(row[0], row[1], tuple(row[2]))
    except InvalidPrincipal:
        return None
